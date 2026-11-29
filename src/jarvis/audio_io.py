import os
import re
import threading

import numpy as np
import pyttsx3
import sounddevice as sd
from dotenv import load_dotenv

from jarvis.paths import PROJECT_ROOT

# Ensure environment variables are loaded
_base_dir = str(PROJECT_ROOT)
_env_path = os.path.join(_base_dir, '.env')
if os.path.exists(_env_path):
    load_dotenv(_env_path)

# Suppress Hugging Face symlink warnings on Windows
os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'
default_cache = os.path.join(os.path.expanduser('~'), '.cache', 'huggingface')
if 'HF_HOME' not in os.environ:
    os.environ['HF_HOME'] = default_cache
if 'HF_HUB_CACHE' not in os.environ:
    os.environ['HF_HUB_CACHE'] = os.path.join(default_cache, 'hub')


class SpeechEngine:
    def __init__(self, model_size='base.en', device='cpu', compute_type='int8'):
        self._tts_lock = threading.Lock()
        self.kokoro = None
        self.tts = None

        # Primary TTS: Kokoro-ONNX (identical female neural voice online & offline)
        self.tts_voice = os.environ.get('JARVIS_TTS_VOICE', 'bf_emma').strip() or 'bf_emma'
        default_lang = 'en-gb' if self.tts_voice.startswith(('bf_', 'bm_')) else 'en-us'
        self.tts_lang = os.environ.get('JARVIS_TTS_LANG', default_lang).strip() or default_lang
        try:
            self.tts_speed = float(os.environ.get('JARVIS_TTS_SPEED', '1.0'))
        except ValueError:
            self.tts_speed = 1.0

        kokoro_model = os.environ.get(
            'JARVIS_KOKORO_MODEL',
            os.path.join(_base_dir, 'models', 'kokoro', 'kokoro-v1.0.onnx'),
        )
        kokoro_voices = os.environ.get(
            'JARVIS_KOKORO_VOICES',
            os.path.join(_base_dir, 'models', 'kokoro', 'voices-v1.0.bin'),
        )
        if os.path.exists(kokoro_model) and os.path.exists(kokoro_voices):
            try:
                from kokoro_onnx import Kokoro

                self.kokoro = Kokoro(kokoro_model, kokoro_voices)
                available_voices = self.kokoro.get_voices()
                if self.tts_voice not in available_voices:
                    fallback_female = next(
                        (
                            v
                            for v in ('bf_emma', 'af_heart', 'bf_isabella', 'af_bella')
                            if v in available_voices
                        ),
                        next((v for v in available_voices if v.startswith(('bf_', 'af_'))), None),
                    )
                    if fallback_female:
                        self.tts_voice = fallback_female
                        self.tts_lang = 'en-gb' if fallback_female.startswith('bf_') else 'en-us'
                print(
                    f'[TTS] Kokoro neural voice active: {self.tts_voice} ({self.tts_lang})',
                    flush=True,
                )
            except Exception as e:
                print(f'[Warning] Kokoro TTS unavailable ({e}); using SAPI5 fallback.', flush=True)

        # Fallback TTS: offline Windows SAPI5 (female voice preference)
        try:
            self.tts = pyttsx3.init()
            voices = self.tts.getProperty('voices') or []
            female_markers = (
                'hazel',
                'zira',
                'sonia',
                'aria',
                'libby',
                'susan',
                'helena',
                'female',
            )
            preferred_voice = None
            for marker in female_markers:
                for v in voices:
                    if marker in v.name.lower():
                        preferred_voice = v.id
                        break
                if preferred_voice:
                    break
            if preferred_voice:
                self.tts.setProperty('voice', preferred_voice)

            # JARVIS pacing: measured, crisp, calm
            self.tts.setProperty('rate', 175)
            self.tts.setProperty('volume', 0.95)
        except Exception as e:
            print(f'[Warning] SAPI5 configuration note: {e}')

        # Initialize STT engine (faster-whisper)
        self.whisper_model = None
        try:
            from faster_whisper import WhisperModel

            hf_hub = os.environ.get('HF_HUB_CACHE', r'E:\.cache\huggingface\hub')
            if not os.path.exists(hf_hub):
                hf_hub = os.path.join(os.path.expanduser('~'), '.cache', 'huggingface', 'hub')
            try:
                self.whisper_model = WhisperModel(
                    model_size,
                    download_root=hf_hub,
                    device=device,
                    compute_type=compute_type,
                    local_files_only=True,
                )
            except Exception:
                self.whisper_model = WhisperModel(
                    model_size, download_root=hf_hub, device=device, compute_type=compute_type
                )
        except Exception as e:
            print(f'[Warning] Could not initialize faster_whisper: {e}')

    @staticmethod
    def _prepare_spoken_text(text: str) -> str:
        """Normalizes acronyms so TTS pronounces them smoothly."""
        return re.sub(r'\bJ\.A\.R\.V\.I\.S\.?', 'Jarvis', text).strip()

    def speak(self, text: str):
        """Converts text to speech (identical voice online & offline) and prints response.

        The blocking audio output runs on a background thread so the main wake/VAD
        loop keeps running while J.A.R.V.I.S. is speaking.
        """
        print(f'[J.A.R.V.I.S.]: {text}', flush=True)
        spoken_text = self._prepare_spoken_text(text)
        if not spoken_text:
            return
        threading.Thread(target=self._speak_blocking, args=(spoken_text,), daemon=True).start()

    def _speak_blocking(self, spoken_text: str):
        """Blocking TTS output, intended to run on a background thread."""
        from jarvis.emotion import analyze, prosody

        emotion = analyze(spoken_text)
        pros = prosody(emotion.label)

        with self._tts_lock:
            if self.kokoro is not None:
                try:
                    samples, sample_rate = self.kokoro.create(
                        spoken_text,
                        voice=self.tts_voice,
                        speed=max(0.5, self.tts_speed * pros['rate'] / 175.0),
                        lang=self.tts_lang,
                    )
                    if samples is not None and len(samples) > 0:
                        sd.play(samples, samplerate=sample_rate)
                        sd.wait()
                    return
                except Exception as e:
                    print(f'[TTS Kokoro Error]: {e}', flush=True)

            if self.tts is not None:
                old_rate = old_pitch = None
                try:
                    old_rate = self.tts.getProperty('rate')
                    old_pitch = self.tts.getProperty('pitch')
                    self.tts.setProperty('rate', pros['rate'])
                    self.tts.setProperty('pitch', pros['pitch'])
                    self.tts.say(spoken_text)
                    self.tts.runAndWait()
                except Exception as e:
                    print(f'[TTS Error]: {e}', flush=True)
                finally:
                    if old_rate is not None:
                        try:
                            self.tts.setProperty('rate', old_rate)
                            self.tts.setProperty('pitch', old_pitch)
                        except Exception:
                            pass

    def transcribe(self, audio_bytes: bytes) -> str:
        """Transcribes PCM 16-bit mono audio bytes into text."""
        if not self.whisper_model:
            print('[SpeechEngine] Whisper model unavailable.', flush=True)
            return ''

        try:
            # Convert 16-bit PCM audio bytes to float32 NumPy array normalized to [-1, 1]
            audio_np = (
                np.asarray(np.frombuffer(audio_bytes, dtype=np.int16), dtype=np.float32) / 32768.0
            )
            segments, _ = self.whisper_model.transcribe(
                audio_np,
                beam_size=5,
                language='en',
                vad_filter=True,
                vad_parameters=dict(min_silence_duration_ms=400),
                initial_prompt=(
                    'Jarvis AI assistant. Commands: launch VS Code, Chrome, Terminal, Notepad, Spotify, '
                    "what is the time, what is today's date, weather in London, play music on YouTube, "
                    'system briefing, system status, battery level, CPU, RAM, volume up, volume down, mute, '
                    'take a screenshot, minimize window, lock workstation, coding mode, break mode, remember that.'
                ),
            )
            raw_text = ' '.join([segment.text for segment in segments]).strip()

            # Filter known Whisper phantom hallucination artifacts
            hallucinations = [
                'thank you for watching',
                'thanks for watching',
                'please subscribe',
                'like and subscribe',
                'subtitles by',
                '[music]',
                '(music)',
                '[applause]',
                '(bell chime)',
                'you',
            ]
            clean = raw_text.strip()
            for h in hallucinations:
                if clean.lower() == h:
                    return ''
                clean = re.sub(re.escape(h), '', clean, flags=re.IGNORECASE).strip()
            return clean
        except Exception as e:
            print(f'[Transcribe Error]: {e}', flush=True)
            return ''

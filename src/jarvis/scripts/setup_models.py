"""
setup_models.py
===============
Utility script to automatically download and unpack the offline Vosk speech model
required for low-power wake-word detection.
"""

import os
import sys
import urllib.request
import zipfile

from jarvis.paths import root

MODEL_URL = 'https://alphacephei.com/vosk/models/vosk-model-small-en-in-0.4.zip'
MODEL_DIR = root('models')
MODEL_NAME = 'vosk-model-small-en-in-0.4'
TARGET_PATH = os.path.join(MODEL_DIR, MODEL_NAME)
ZIP_PATH = os.path.join(MODEL_DIR, f'{MODEL_NAME}.zip')


KOKORO_RELEASE_BASE = (
    'https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0'
)
KOKORO_DIR = os.path.join(MODEL_DIR, 'kokoro')
KOKORO_FILES = {
    'kokoro-v1.0.onnx': f'{KOKORO_RELEASE_BASE}/kokoro-v1.0.onnx',
    'voices-v1.0.bin': f'{KOKORO_RELEASE_BASE}/voices-v1.0.bin',
}


def _download_with_progress(url: str, dest_path: str):
    """Downloads a remote file to dest_path while printing MB progress."""

    def progress(blocks, block_size, total_size):
        downloaded = blocks * block_size
        pct = (downloaded / total_size) * 100 if total_size > 0 else 0
        sys.stdout.write(
            f'\r      Progress: {downloaded / (1024*1024):.1f} MB / '
            f'{total_size / (1024*1024):.1f} MB ({pct:.1f}%)'
        )
        sys.stdout.flush()

    urllib.request.urlretrieve(url, dest_path, reporthook=progress)
    print()


def setup_vosk_model():
    os.makedirs(MODEL_DIR, exist_ok=True)

    if os.path.exists(TARGET_PATH):
        print(f"[+] Vosk model already exists at '{TARGET_PATH}'. No action required.")
        return

    print('=======================================================')
    print(' J.A.R.V.I.S. Offline Model Setup')
    print('=======================================================')
    print(f'[1/3] Downloading offline speech model from:\n      {MODEL_URL}...')

    try:
        _download_with_progress(MODEL_URL, ZIP_PATH)
        print('[2/3] Extracting archive...')
        with zipfile.ZipFile(ZIP_PATH, 'r') as zip_ref:
            zip_ref.extractall(MODEL_DIR)

        if os.path.exists(ZIP_PATH):
            os.remove(ZIP_PATH)

        print(f"[3/3] Done! Vosk model successfully installed to '{TARGET_PATH}'.")
    except Exception as e:
        print(f'\n[!] Error during model setup: {e}')
        print('[!] You can manually download the model from:')
        print(f'    {MODEL_URL}')
        print(f"    and extract it into the '{MODEL_DIR}/' directory.")


def setup_kokoro_tts():
    """Downloads Kokoro-ONNX model files for identical female TTS online and offline."""
    os.makedirs(KOKORO_DIR, exist_ok=True)
    for filename, url in KOKORO_FILES.items():
        dest = os.path.join(KOKORO_DIR, filename)
        if os.path.exists(dest) and os.path.getsize(dest) > 0:
            print(f"[+] Kokoro TTS asset already exists at '{dest}'. No action required.")
            continue
        print(f"[+] Downloading Kokoro TTS asset '{filename}' from:\n    {url}")
        try:
            _download_with_progress(url, dest)
            print(f"[+] Installed '{dest}'.")
        except Exception as e:
            print(f'\n[!] Error downloading {filename}: {e}')


if __name__ == '__main__':
    setup_vosk_model()
    setup_kokoro_tts()

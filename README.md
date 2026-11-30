# J.A.R.V.I.S. — Open Source Offline Voice AI Assistant

![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue?logo=python)
![Privacy](https://img.shields.io/badge/Privacy-Offline%20First-green?logo=shield)
![Biometrics](https://img.shields.io/badge/Security-Voice%20Biometrics-red?logo=fingerprint)
![Architecture](https://img.shields.io/badge/Architecture-OpenJarvis%20Compliant-purple)
![License](https://img.shields.io/badge/License-MIT-yellow)

**A local-first, privacy-first personal desktop AI assistant inspired by Iron Man's J.A.R.V.I.S. and the OpenJarvis architecture.**

---

## 🌟 Overview

**J.A.R.V.I.S. (Offline-First Edition)** is an on-device personal voice assistant that runs on your local hardware. Speech recognition, reasoning, desktop control, media editing, and scheduling are fully local; an optional online mode adds web research when a connection is available.

### What it does

| Area | Capabilities |
|------|--------------|
| **Voice** | Vosk wake-word spotting, faster-whisper transcription, emotion-aware TTS (Kokoro / SAPI5) |
| **Security** | Optional voice-biometric owner verification with a rejection cooldown |
| **Desktop** | Launch apps, manage windows, control media and volume, capture screenshots, run allowlisted shell commands |
| **Telemetry** | CPU, RAM, disk, battery, and NVIDIA GPU status |
| **Calls** | Detect Zoom/Teams/Skype/Phone windows; ask before answering when you are present, auto-answer when away (opt-in) |
| **Media** | Cut, trim, reframe, and auto-clip long videos into 9:16 shorts (requires `ffmpeg`) |
| **Scheduler** | Local job queue — reminders and scheduled tool calls that persist across restarts |
| **Online (optional)** | Web search, Wikipedia summaries, page fetch, and a multi-step planner — all gated by connectivity |
| **Memory** | Persistent facts and recent history across reboots; interaction traces for the QLoRA training loop |
| **Reliability** | Exponential-backoff retry and a circuit breaker around flaky calls |

> [!NOTE]
> The core is fully offline. Online features activate only when a network connection is available and are never required for core operation.

---

## 🎬 Launch Demo

![J.A.R.V.I.S. Launch Demo](brag-output/demo.gif)

> 🔊 **Prefer full 1080p video with audio & soundtrack?**  
> ▶️ **[Watch & Listen to `brag.mp4`](brag-output/brag.mp4)** *(or download the raw file directly)*

---

## 🏛️ System Architecture

J.A.R.V.I.S. is built on the **six core primitives** of the [OpenJarvis](https://github.com/open-jarvis/OpenJarvis) research framework:

```text
 ┌────────────────────────────────────────────────────────┐
 │                   MICROPHONE STREAM                    │
 └───────────────────────────┬────────────────────────────┘
                             │
                             ▼
 ┌────────────────────────────────────────────────────────┐
 │           1. WAKE-WORD SPOTTER (Vosk / Kaldi)          │
 │       Continuous low-power keyword recognition         │
 └───────────────────────────┬────────────────────────────┘
                             │ "Jarvis" / "Hey Jarvis"
                             ▼
 ┌────────────────────────────────────────────────────────┐
 │    2. VOICE BIOMETRIC VERIFIER (Speaker Embeddings)    │
 │       Cosine similarity against voice_profile.npy      │
 └─────────────┬────────────────────────────┬─────────────┘
               │ (Match < 0.62)             │ (Match >= 0.62)
               ▼                            ▼
      [ REJECT COMMAND ]           [ ACCEPT & CAPTURE ]
                                            │
                                            ▼
 ┌────────────────────────────────────────────────────────┐
 │       3. SPEECH-TO-TEXT (faster-whisper base.en)       │
 │            Offline PCM to text transcription           │
 └───────────────────────────┬────────────────────────────┘
                             │
                             ▼
 ┌────────────────────────────────────────────────────────┐
 │            4. LOCAL LLM BRAIN & PERSISTENT MEMORY      │
 │  Ollama (Qwen2.5 / Llama 3.2) + jarvis_memory.json     │
 └───────────────────────────┬────────────────────────────┘
                             │ Tool Calling & Reasoning
                             ▼
 ┌────────────────────────────────────────────────────────┐
 │        5. UNIVERSAL DESKTOP CONTROLLER & TTS           │
 │  OS control, telemetry, apps, pyttsx3 vocal feedback   │
 └───────────────────────────┬────────────────────────────┘
                             │
                             ▼
 ┌────────────────────────────────────────────────────────┐
 │             6. OPENJARVIS TRACE LOGGER                 │
 │       traces.jsonl -> Closed-Loop QLoRA Training       │
 └────────────────────────────────────────────────────────┘
```

---

## ✨ Key Features

- **🔐 Offline-First & Private:** Audio and queries stay on your machine; the optional weather feature is the only network call.
- **🎙️ Speaker Voice Biometrics:** Enrolls 3–5 samples of your voice; rejects unauthorized speakers and background chatter.
- **⚡ Instant Wake-Word Spotting:** Listens continuously in low-power idle mode for *"Jarvis"* or *"Hey Jarvis"*.
- **🧠 Local Small Language Model Brain:** Connects to local Ollama (`jarvis`, `qwen2.5:1.5b`, `qwen2.5:3b`, or `llama3.2:3b`) with native JSON function calling.
- **💾 OpenJarvis Persistent Memory:** Remembers your name, preferences, and facts indefinitely across machine reboots.
- **📊 Real-Time Hardware & GPU Telemetry:** Reports live CPU, RAM, and disk usage, battery status, and NVIDIA GPU temperature and load.
- **🖥️ Universal Desktop Automation:** Controls volume, windows, and applications (VS Code, Chrome, Terminal, etc.); runs safe shell commands; and captures screenshots.
- **🎨 Draggable Floating HUD:** Translucent Tkinter status pill displaying real-time states (`IDLE`, `LISTENING`, `VERIFYING`, `THINKING`, `SPEAKING`, `REJECTED`).
- **🔁 Closed-Loop QLoRA Training Suite:** Logs interaction traces and provides a built-in fine-tuning pipeline for your local GPU.

---

## 📋 System Requirements

| Component | Minimum Specification | Recommended Specification |
| :--- | :--- | :--- |
| **Operating System** | Windows 10 or 11 (64-bit) | Windows 11 (64-bit) |
| **Processor** | Quad-core x64 CPU | 8-core or better modern CPU |
| **Memory (RAM)** | 8 GB RAM | 16 GB or more of RAM |
| **GPU** | Integrated graphics | NVIDIA GPU with 4 GB or more of VRAM (e.g., RTX 3050 or newer) |
| **Python** | Python 3.10–3.13 | Python 3.11 or 3.12 |
| **Inference Engine** | [Ollama](https://ollama.com/) | Ollama (latest) |

---

## 🚀 Installation & Quickstart

> **Windows (recommended):** run `powershell -ExecutionPolicy Bypass -File .\install.ps1` — it creates the virtual environment, installs dependencies, downloads the offline models, and adds Desktop/Start Menu shortcuts. The manual steps below are for other platforms or custom setups.

### 1. Clone the Repository

```powershell
git clone https://github.com/kamalraj5566688-dev/JARVIS_OPEN_SOURCE.git
cd JARVIS_OPEN_SOURCE
```

### 2. Create and Activate Virtual Environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install Python Dependencies

```powershell
pip install -r requirements.txt
# Optional: QLoRA fine-tuning dependencies
pip install -r requirements-training.txt
```

### 4. Setup Offline Speech Model

Run the automated model setup script to download and unpack the offline Vosk speech model:

```powershell
python setup_models.py
```

### 5. Enroll Your Voice Profile (One-Time Setup)

To secure J.A.R.V.I.S. so it responds **only to your voice**, run the enrollment tool and record 3 to 5 clear samples when prompted:

```powershell
python enroll_voice.py
```

> This creates your local voice profile: `voice_profile.npy`.

### 6. Compile the J.A.R.V.I.S. Ollama Model

Ensure the [Ollama application](https://ollama.com/) is running in your system tray or background, then compile the custom model:

```powershell
ollama create jarvis -f jarvis.modelfile
```

---

## 🎮 Running J.A.R.V.I.S.

Launch the assistant:

```powershell
python main.py
```

1. Look for the floating HUD overlay pill showing `IDLE`.
2. Say: **"Jarvis"** or **"Hey Jarvis"**.
3. If voice verification is enabled, J.A.R.V.I.S. verifies your voice biometrics and replies: *"At your service, sir."*
4. Give your command!

---

## 🗣️ Voice Command Examples

| Voice Command | Action Executed |
| :--- | :--- |
| *"Jarvis, give me a system briefing."* | Reports time, CPU, RAM, battery, and GPU telemetry. |
| *"Launch VS Code."* | Opens Visual Studio Code. |
| *"Open Terminal."* | Opens Windows Terminal / PowerShell. |
| *"What is our battery level?"* | Reports battery charge percentage and power state. |
| *"Turn up the volume."* | Increases master sound output. |
| *"Mute the audio."* | Toggles audio mute. |
| *"Minimize all windows."* | Shows desktop. |
| *"Lock the workstation."* | Locks Windows workstation. |
| *"Jarvis, remember that my project is in D drive."* | Stores the fact persistently in `jarvis_memory.json`. |
| *"Activate coding mode."* | Opens VS Code, Terminal, and GitHub simultaneously. |
| *"Take a screenshot."* | Captures desktop screenshot to your Desktop folder. |

---

## 🔬 The OpenJarvis Learning & Training Loop

J.A.R.V.I.S. logs every spoken command, transcription, and tool execution into `traces.jsonl`. You can continuously train and adapt your model:

1. **Compile your usage traces into an SFT dataset:**

   ```powershell
   python train_jarvis.py --generate
   ```

2. **Fine-tune the QLoRA adapter on your GPU:**

   ```powershell
   python train_jarvis.py --train
   ```

3. **Deploy the updated model to Ollama:**

   ```powershell
   python train_jarvis.py --deploy
   ```

---

## 📁 Repository Structure

```text
JARVIS_OPEN_SOURCE/
├── install.ps1                 # One-command Windows installer (venv + deps + models + shortcuts)
├── uninstall.ps1               # Removes venv + shortcuts (optional data removal)
├── main.py                     # Entry-point shim -> jarvis.main
├── train_jarvis.py             # Entry-point shim -> jarvis.scripts.train_jarvis
├── enroll_voice.py             # Entry-point shim -> jarvis.scripts.enroll_voice
├── setup_models.py             # Entry-point shim -> jarvis.scripts.setup_models
├── pyproject.toml              # Ruff / mypy / pytest / coverage configuration
├── requirements.txt            # Default install (runtime)
├── requirements-runtime.txt    # Pinned runtime dependencies
├── requirements-training.txt   # Pinned QLoRA fine-tuning dependencies
├── requirements-test.txt       # Minimal CI test dependencies
├── requirements-dev.txt        # Lint / type / test tooling
├── jarvis.modelfile            # Ollama definition for the J.A.R.V.I.S. persona
├── .env.example                # Configuration template
├── src/
│   └── jarvis/                 # Application package
│       ├── main.py             # Central orchestrator (wake, VAD, verify, LLM, TTS)
│       ├── jarvis_brain.py     # Cognitive engine, prompt, tool schemas, fallback
│       ├── actions.py          # Desktop controller, telemetry, offline gates
│       ├── audio_io.py         # TTS (Kokoro/pyttsx3) + STT (faster-whisper)
│       ├── speaker_verifier.py # Resemblyzer voice biometrics
│       ├── voice_auth.py       # Biometric gate with rejection cooldown
│       ├── call_handler.py     # Incoming-call detection + ask / auto-answer
│       ├── emotion.py          # Offline sentiment + TTS prosody
│       ├── resilience.py       # Retry + circuit breaker
│       ├── jarvis_memory.py    # Atomic persistent long-term memory
│       ├── trace_logger.py     # Interaction trace collector
│       ├── auto_trainer.py     # Background fine-tuning daemon
│       ├── overlay.py          # Tkinter floating HUD status pill
│       ├── settings.py         # Env flag / float / int / str parsing
│       └── scripts/            # train_jarvis, enroll_voice, setup_models
├── tests/                      # Offline + adversarial verification suite
├── tools/                      # Manual diagnostics (mic check, voice AI check)
├── docs/                       # Guides, reconciliation, branch protection
├── LICENSE                     # MIT License
└── README.md                   # Project documentation
```

---

## 🗺️ Roadmap

See [`docs/ROADMAP.md`](docs/ROADMAP.md) for the full phased plan.

- [x] 100% Offline Core (Vosk + Whisper + Ollama)
- [x] OpenJarvis Persistent Memory & Trace Logging
- [x] Hardware & NVIDIA GPU Sensor Telemetry
- [x] Closed-Loop QLoRA Fine-Tuning Pipeline (adapter attach + deploy verification)
- [x] Security Hardening (allowlisted command exec, memory sanitization, safe deserialization)
- [x] Runtime Stability (non-blocking TTS, lazy init, telemetry caching, bounded audio queue)
- [x] CI Pipeline (ruff lint, mypy types, gitleaks + pip-audit security, pytest on Windows)
- [x] Biometric Voice Authentication (owner-only execution; opt-in via JARVIS_REQUIRE_VOICE_AUTH=1)
- [x] Call Handling — Phase 1 (detect Zoom/Teams/Skype, ask or auto-answer, answer/decline)
- [x] Online Mode — web search, Wikipedia summaries, page fetch, multi-step planner
- [x] Intent Golden Set — 15 offline + 3 hardware regression cases
- [x] Media Foundation — ffmpeg cut/trim/reframe + auto-clip to 9:16 shorts (requires ffmpeg)
- [x] Scheduler — local job queue (schedule / list / cancel, persists across restarts)
- [ ] Online Hybrid Mode (DuckDuckGo Live Search, Real-Time News API)
- [ ] Multimodal Vision (camera screenshot OCR and visual reasoning via LLaVA)
- [ ] Mobile companion sync (Local WebSocket bridge)

---

## 📄 License

This project is open-source under the [MIT License](LICENSE).

---

## 👤 Author

- **Author:** Kamal Raj
- **GitHub:** [@kamalraj5566688-dev](https://github.com/kamalraj5566688-dev)
- **Repository:** [JARVIS_OPEN_SOURCE](https://github.com/kamalraj5566688-dev/JARVIS_OPEN_SOURCE)

# J.A.R.V.I.S. — Final Roadmap

**Status:** 2026-11-29 · Windows · offline-first voice assistant
**Niche:** private, hands-free, offline desktop control. Not a chat platform, not a research framework.

---

## 1. Completed (shipped)

| Area | Delivered |
|---|---|
| Offline core | Vosk wake word, faster-whisper STT, Ollama brain, pyttsx3/Kokoro TTS |
| Desktop control | 19 tools: apps, windows, media, volume, screenshots, allowlisted shell |
| Telemetry | CPU, RAM, disk, battery, NVIDIA GPU |
| Voice security | Biometric verification + rejection cooldown (opt-in) |
| Calls | Detect Zoom/Teams/Skype/Phone; ask or auto-answer (opt-in) |
| Online (optional) | Web search, Wikipedia, page fetch, multi-step planner |
| Emotion | Sentiment-aware TTS prosody |
| Reliability | Retry + circuit breaker |
| Memory | Persistent facts, history, trace logging |
| Learning | QLoRA loop with adapter deployment + verification |
| Quality | 66 tests + golden set, ruff/mypy, GitHub Actions, branch protection |
| Structure | `src/jarvis` package, `tests/`, `tools/`, `docs/`, pinned deps |

---

## 2. Next (ordered)

### Phase 3 — Package & distribute (now)
- [ ] `install.ps1` — venv, deps, models, shortcuts
- [ ] `uninstall.ps1`
- [ ] README install section
- [ ] Optional: PyInstaller one-file `.exe` build script

**Exit:** a new user can install and run with one command.

### Phase 4 — Trust & safety
- [ ] Tool-review layer: policy/LLM check before destructive tools
- [ ] Structured logs with `trace_id` + rotation
- [ ] Retention/redaction for traces and memory

**Exit:** destructive actions require review; logs are bounded.

### Phase 5 — Proof
- [ ] Extend golden set to real LLM tool-selection (semantic assertions)
- [ ] Publish p50/p95 latency + eval pass rate
- [ ] Nightly eval job on a self-hosted runner

**Exit:** "stable" is measured, not claimed.

### Phase 6 — Reach (optional, online)
- [ ] Telegram/Discord bridge (opt-in)
- [ ] Skills/plugin registry (local)
- [ ] Cross-platform seam (Linux/macOS)

**Exit:** new channels without touching the offline core.

---

## 3. Non-goals

- Cloud STT or cloud reasoning as a default.
- 50+ tools / 6 agent backends.
- Becoming a research framework.
- Unconfirmed destructive commands.

---

## 4. Success metrics

| Metric | Target |
|---|---|
| Install success rate | ≥ 95% first-try |
| p95 turn latency | ≤ 2.5 s |
| Tool-call accuracy (LLM) | ≥ 95% |
| False activations | ≤ 1/hour |
| Change failure rate | < 15% |
| Escaped S1 defects | 0 |
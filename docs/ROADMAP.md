# J.A.R.V.I.S. — Master Roadmap (re-planned)

**Goal:** a feature-rich, stable, offline-first assistant that can also do online media work (YouTube, WhatsApp, editing, clipping, scheduling) without becoming fragile.

**Plan rule:** every phase is a small, shippable slice with a clear "done" test. No phase depends on an account until the local version is proven.

---

## Principles

1. **Local first.** Every feature works offline before it works online.
6. **Small slices.** Each phase ≤ 1–2 days; each has a demo and a test.
7. **Reuse.** Build on the existing brain, tools, memory, scheduler, and CI.
8. **Fail closed.** Missing dependency (ffmpeg, API key) → clear message, never a crash.
9. **Official APIs first.** WhatsApp Business API over Web automation; YouTube Data API over scraping.

---

## Completed (foundation)

- Offline core (Vosk + Whisper + Ollama + TTS)
- 19 desktop tools, telemetry, memory, traces
- Security hardening (allowlist, sanitization, `allow_pickle=False`)
- Voice biometrics, call handling, emotion, online search/planner
- 66 tests + golden set, CI, installer, MIT license

---

## Phase 1 — Media foundation (local, no accounts)

**Goal:** clip and edit video locally.

| Task | File |
|---|---|
| ffmpeg wrapper: `cut`, `trim`, `concat`, `reframe_9x16`, `overlay` | `src/jarvis/media/ffmpeg.py` |
| Auto-clip: scene detection → clip list → 9:16 shorts | `src/jarvis/media/clip.py` |
| Tools: `clip_video`, `edit_video` | `actions.py` + schema |
| Test fixture (generated 5 s clip) | `tests/fixtures/` |
| Graceful error when ffmpeg missing | `media/ffmpeg.py` |

**Done:** *"clip this video into shorts"* produces 9:16 clips offline.
**Deps:** `ffmpeg`, `PySceneDetect`. **Risk:** low.

---

## Phase 2 — Scheduler (local, no accounts)

**Goal:** run jobs at a time.

| Task | File |
|---|---|
| Job store (JSON) + worker thread | `src/jarvis/scheduler.py` |
| Tools: `schedule_task`, `list_jobs`, `cancel_job` | `actions.py` + schema |
| Persist jobs across restarts | `scheduler.py` |

**Done:** *"remind me at 6pm"* / *"run X in 10 minutes"* works.
**Deps:** stdlib. **Risk:** low.

---

## Phase 3 — YouTube (free Google OAuth)

**Goal:** search, download your own content, upload, schedule publish.

| Task | File |
|---|---|
| Search + download (yt-dlp) | `src/jarvis/channels/youtube.py` |
| Upload + scheduled publish (Data API `publishAt`) | `youtube.py` |
| Tools: `youtube_search`, `youtube_download`, `youtube_upload` | schema |
| OAuth helper | `scripts/youtube_auth.py` |

**Done:** upload a clip and schedule it for a future time.
**Deps:** `yt-dlp`, `google-api-python-client`, OAuth. **Risk:** quota (10k/day), copyright (own content only).

---

## Phase 4 — WhatsApp (official API preferred)

**Goal:** send and schedule messages.

| Task | File |
|---|---|
| WhatsApp Business API client (official) | `src/jarvis/channels/whatsapp.py` |
| Optional Web bridge (Playwright) behind a flag + ToS warning | `whatsapp.py` |
| Tools: `whatsapp_send`, `whatsapp_schedule` | schema |

**Done:** send a message from the assistant.
**Deps:** Meta Business account (API) or Playwright (Web). **Risk:** **high** for Web automation (ban); official API is safe.

---

## Phase 5 — Orchestration (the "do all" flow)

**Goal:** one command chains everything.

| Task | File |
|---|---|
| Extend `plan_task` to chain media + schedule + publish | `planner.py` |
| Example: *"take this video, clip it, edit it, schedule the shorts for 6pm"* | — |

**Done:** a single spoken command runs download → clip → edit → schedule.
**Deps:** Phases 1–4. **Risk:** medium (long-running job).

---

## Phase 6 — Package & release

| Task | File |
|---|---|
| Installer checks ffmpeg | `install.ps1` |
| Docs + demo | `docs/`, README |
| Tag `v1.0.0` | — |

**Done:** one-command install + release.

---

## Execution order (easiest first)

```
Phase 1 (media) → Phase 2 (scheduler) → Phase 3 (YouTube) → Phase 4 (WhatsApp) → Phase 5 (orchestration) → Phase 6 (release)
```

Each phase is independent and shippable. If you stop after any phase, you still have a working product.

---

## Non-goals

- Cloud STT/reasoning as default.
- WhatsApp Web automation as the primary path (ToS/ban risk).
- Downloading copyrighted content.
- 50+ tools / research-framework scope.

---

## Metrics

| Metric | Target |
|---|---|
| Install success | ≥ 95% |
| p95 turn latency | ≤ 2.5 s |
| Tool accuracy | ≥ 95% |
| Clip job success | ≥ 90% |
| Escaped S1 | 0 |
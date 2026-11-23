# Phase 2 — Documentation–Code Reconciliation

**Date:** 2026-11-23
**Scope:** `README.md` factual claims vs. the implementation in this repository.
**Method:** read the cited source, classify each claim as true / false / conditionally true, then apply the cheapest verdict that makes the document honest.

Verdicts used: **Make true** (code already supports it), **Qualify** (true only under a stated condition), **Remove** (not supported).

---

## 1. Decision table

| ID | README line | Current claim | Verdict | Required change | Evidence |
|---|---|---|---|---|---|
| C1 | 15, 86 | "zero cloud dependencies", "100% Offline & Private", "No audio or queries leave your machine" | **Qualify** | State that speech and reasoning are local; name the weather feature as the only network call | `actions.py:46-53` (TCP DNS probes), `actions.py:571` (ipapi.co), `actions.py:590-593` (open-meteo) |
| C2 | 17, 171 | "responds strictly to its enrolled owner" | **Qualify** | Make owner-only response conditional on enabling verification | `main.py:51` (defaults off), `main.py:71-79` (verifier constructed), `main.py:530-559` (no verify call in `handle_wake`) |
| C3 | 9, 35 | "Stanford's OpenJarvis"; framework link | **Qualify** | Drop the unverified institutional attribution; keep the link (resolves, HTTP 200) | `GET https://github.com/open-jarvis/OpenJarvis` → 200; no Stanford reference in code |
| C4 | 53 | Threshold `0.70` | **Qualify** | State the real default (0.62) and that it is configurable | `speaker_verifier.py:22` (`DEFAULT_THRESHOLD = 0.62`) |
| C5 | 93 | HUD states list omits `REJECTED` | **Make true** | Add `REJECTED` to the list | `overlay.py:13-50` defines six states incl. `REJECTED` |
| C6 | 149 | "encrypted local biometric profile" | **Remove** | Delete "encrypted" | `speaker_verifier.py:140-155` writes a plaintext dict via `np.save`; no key material anywhere |
| C7 | 248 | "[x] Biometric Voice Authentication (Owner-only execution)" | **Remove** (uncheck) | Mark as not complete; note it is opt-in | Same evidence as C2 |
| C8 | 251 | "[x] Closed-Loop QLoRA Fine-Tuning Pipeline" | **Qualify** (uncheck) | Mark incomplete; note adapter deployment is pending | `jarvis.modelfile:5` has `FROM qwen2.5:1.5b` and no `ADAPTER` line; `train_jarvis.py:398-423` rebuilds the base model |

Not changed, verified accurate: line 234 ("33-test automated offline verification suite") — `test_offline_suite.py` defines 33 test methods.

---

## 2. Decision log

**C1 — Offline claim.** The core pipeline is genuinely local: Vosk and faster-whisper run on-device, Ollama is local, and no audio leaves the machine. The exception is the weather tool, which performs a client-IP lookup (`ipapi.co`) when the city is "auto" and queries `open-meteo.com` for coordinates and forecast. A generic connectivity probe also opens TCP connections to `1.1.1.1:53` and `8.8.8.8:53`. "Zero cloud dependencies" and "no queries leave your machine" are therefore false as written. Qualifying preserves the real strength (local speech and reasoning) without asserting something the code contradicts.

**C2 — Owner-only response.** The verifier is implemented and the enrollment flow works, but `main.py` defaults `JARVIS_REQUIRE_VOICE_AUTH` to `"0"`, and `handle_wake` never calls `verify()`. The `speaker` object is constructed and then unused. The claim is conditionally true, not true. Qualifying is preferable to removing because the capability exists and can be enabled; it must not be described as the default behavior.

**C3 — OpenJarvis attribution.** The link resolves, so it stays. "Stanford's" is an institutional claim with no support in the repository, the linked project, or the code. Removing two words is the minimal honest fix.

**C4 — Threshold.** The diagram states 0.70; the code default is 0.62, and `.env.example` documents a third value (0.70) that is never read. The diagram is corrected to the actual default. The broader config drift (three sources of truth) is a code issue tracked separately and is out of scope for a documentation pass.

**C5 — HUD states.** `overlay.py` defines `IDLE`, `LISTENING`, `VERIFYING`, `THINKING`, `SPEAKING`, and `REJECTED`. The README listed five. This is a straightforward omission; the sixth state is added.

**C6 — "Encrypted" profile.** `save_profile` serializes a Python dict containing the embedding and metadata with `np.save`. There is no cipher, no key derivation, and no OS credential-store integration. The file is protected only by filesystem permissions, and it is correctly gitignored. Removing "encrypted" is required; implementing encryption would be a feature, not a documentation fix.

**C7 — Biometric roadmap item.** Checked items should be demonstrably complete. Owner-only execution is not enforced by default, so the checkbox is cleared and annotated as opt-in.

**C8 — QLoRA roadmap item.** Training runs and produces an adapter, but `jarvis.modelfile` contains no `ADAPTER` directive, so `ollama create` rebuilds the base model and the adapter is never loaded. The pipeline exists; the closed loop does not. The checkbox is cleared and annotated.

---

## 3. Verification log

| ID | Verification performed | Result |
|---|---|---|
| C1 | Read `actions.py:34-57`, `:560-607`; confirmed outbound calls | Confirmed: ipapi.co, open-meteo, DNS TCP probes |
| C2 | Read `main.py:47-81` and `:530-559`; grepped for `verify(` | Confirmed: `speaker` never used; no verify call |
| C3 | `Invoke-WebRequest -Method Head https://github.com/open-jarvis/OpenJarvis` | HTTP 200 |
| C4 | Read `speaker_verifier.py:20-24` | `DEFAULT_THRESHOLD = 0.62` |
| C5 | Read `overlay.py:13-50` | Six states present |
| C6 | Read `speaker_verifier.py:140-155` | `np.save(self.profile_path, record)`, no encryption |
| C7 | Same as C2 | Not enforced |
| C8 | Read `jarvis.modelfile` (36 lines) and `train_jarvis.py:398-423` | No `ADAPTER` line; deploy rebuilds base model |

---

## 4. Follow-ups (not part of this pass)

1. Reconcile the threshold across `speaker_verifier.py`, `enroll_voice.py`, `.env.example`, and the README — one constant, one source.
2. Either enforce voice verification in `handle_wake` or delete the verifier path.
3. Add an `ADAPTER` directive to `jarvis.modelfile` and make `deploy_to_ollama` fail loudly when the adapter is missing.
4. Remove or gate the ipapi.co auto-location call.
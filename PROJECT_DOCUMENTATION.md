# JARVIS — Multi-Persona Offline Linux Desktop AI Companion

**Repository Path:** `/home/sabhari/JARVIS`  
**Last Updated:** 2026-12-17  
**Verification Status:** 97/97 automated unit tests passing (`venv/bin/python -m unittest discover -s tests -v`)

---

## 1. What Is This Project About?

**JARVIS** is a privacy-first, offline-capable AI desktop assistant and multi-persona platform built for Linux (targeting Linux Mint / desktop Linux setups with modest hardware such as ~4 GB VRAM and 8 GB RAM). It combines wake-word activation, low-latency multilingual speech-to-text, structured local LLM reasoning, natural local neural text-to-speech, isolated per-persona memory, risk-tiered OS/package execution, and smart browser/media automation inside a custom `pywebview` HUD.

Unlike cloud-only assistants, JARVIS runs its core intelligence stack locally:
- **Wake Word:** `openwakeword` (`hey_jarvis` pre-trained model)
- **Speech-to-Text (STT):** `faster-whisper` (`small`, `int8`, multilingual auto-detection for English, Tamil, and Tanglish)
- **LLM Reasoning & Tool Orchestration:** Local `Ollama` (`http://localhost:11434`, defaulting to `llama3.2:3b`, with structured JSON action selection and streaming chat)
- **Text-to-Speech (TTS):** Local `Piper` ONNX neural voices (`en_US-ryan-low.onnx` as the default deep, measured JARVIS profile, plus `en_US-libritts_r-medium.onnx`, `en_US-joe-medium.onnx`, `en_US-kusal-medium.onnx`, and `en_US-lessac-low.onnx`), with sentence-by-sentence streaming playback, barge-in interruption, and visible playback failure status
- **Multi-Persona Architecture:** Four distinct personas—**JARVIS** (primary assistant), **FRIDAY** (productivity & tasks), **KAREN** (code analysis & syntax/git diagnostics), and **EDITH** (tactical security & hardware telemetry)—each with isolated SQLite conversation turns, private facts, dedicated UI HUD templates (`ui/persona_*.html`), and strict tool allowlists.

Speech generation uses installed local Piper ONNX or local eSpeak voices; replies do not use Google Translate TTS or another hosted speech service. Selecting an uninstalled voice no longer downloads it automatically. The explicit `download voice <name>` command remains an optional model-install action; once installed, the voice runs locally. Web search and other permissioned network tools are separate from local model inference.

---

## 2. Architecture & Module Overview

| Component | Path | Responsibility |
| :--- | :--- | :--- |
| Main Desktop App & Audio/Browser Pipeline | [`jarvis.py`](file:///home/sabhari/JARVIS/jarvis.py) | Wake-word loop, VAD pre-roll/cutoff audio capture, Whisper STT priming & hallucination suppression, fast-path media/website/live-info routing, `pywebview` HUD & approval modal |
| Persona Definitions & Registry | [`persona_manager.py`](file:///home/sabhari/JARVIS/persona_manager.py) | Built-in persona configs (`jarvis`, `friday`, `karen`, `edith`), prompt defaults, voice profiles, themes, and per-persona `permitted_tools` |
| Isolated SQLite Memory | [`memory_manager.py`](file:///home/sabhari/JARVIS/memory_manager.py) | SQLite storage (`turns`, `actions`, `facts`, `shared_memory`, `meta`) with `persona_id` scoping so persona histories and private facts never leak across personas |
| Local Ollama Engine & Guardrails | [`ollama_service.py`](file:///home/sabhari/JARVIS/ollama_service.py) | `build_messages()`, structured `decide_action()`, `generate_chat()`, `summarize_tool_result()`, real system date/year injection, non-local URL blocking, and `psutil` + `nvidia-smi` RAM/VRAM guardrails |
| Role-Based Tool Registry | [`tool_registry.py`](file:///home/sabhari/JARVIS/tool_registry.py) | Strict tool permission & argument validation, command risk classification (`blocked` / `system_risky` / `user_mutating` / `read_only`), package alias mapping, site alias resolution (`SITE_ALIASES`), and web search |
| Offline-First Network Security | [`network_permission.py`](file:///home/sabhari/JARVIS/network_permission.py) | Default-offline lock (`_offline_lock = True`), per-host/action session approvals ("Allow for Session"), local loopback verification, and security audit logging |
| Offline Neural Speech Engine | [`voice_manager.py`](file:///home/sabhari/JARVIS/voice_manager.py) | Local Piper `.onnx` and eSpeak fallback, Ryan as the default deep JARVIS voice profile, prosody tuning (`--length_scale`, `--noise_scale`, `--noise_w`, `--sentence_silence`), `SpeechStreamer` queue + barge-in, Tamil script detection & `JARVIS_TAMIL_SPEECH` toggle; no hosted TTS requests |
| Launcher Script | [`run_jarvis.sh`](file:///home/sabhari/JARVIS/run_jarvis.sh) | Activates virtual environment, wires CUDA 12 libraries if present, checks Ollama status, and launches `jarvis.py` |
| Automated Test Suite | [`tests/`](file:///home/sabhari/JARVIS/tests) | Unit tests for isolation ([`test_isolation.py`](file:///home/sabhari/JARVIS/tests/test_isolation.py)), permissions ([`test_offline_permission.py`](file:///home/sabhari/JARVIS/tests/test_offline_permission.py)), tools/Ollama ([`test_tools.py`](file:///home/sabhari/JARVIS/tests/test_tools.py)), and voice/capture/media ([`test_voices.py`](file:///home/sabhari/JARVIS/tests/test_voices.py)) |

---

## 3. Core Objectives

Based on the platform design and iterative hardening work, JARVIS is built around five foundational objectives:

1. **Offline-First Privacy & Explicit Authorization**
   - Default to strict offline mode (`network_permission._offline_lock = True`) and loopback-only LLM endpoints (`localhost` / `127.0.0.1` / `::1`).
   - Require explicit approval for outbound web access and mutating OS commands in locked/restricted modes, with an audit trail (`audit.log`), while streamlining repeated prompts via `Allow for Session` and `ACCESS: FULL` (still guarding destructive/sensitive paths and never storing external passwords).
2. **Modular Multi-Persona Isolation**
   - Support specialized assistant roles (JARVIS, FRIDAY, KAREN, EDITH) sharing one local LLM while strictly separating private memories, conversation turns, and permitted tools.
3. **Low-Latency, Natural Multilingual Voice Experience (English, Tamil, Tanglish)**
   - Capture first syllables reliably via a pre-roll ring buffer, trim trailing silence quickly after speech stops, suppress Whisper silence/YouTube subtitle hallucinations, prime domain & Tanglish vocabulary (`initial_prompt` + `hotwords`), match natural English/Tanglish reply style (using Tamil script only on explicit request), and speak smoothly via medium Piper voices with sentence-level streaming and barge-in.
4. **Hardware-Aware Efficiency for Consumer Laptops**
   - Dynamically scale Ollama `num_ctx`, `keep_alive`, `num_predict`, and Whisper CPU vs. GPU offloading based on live `psutil` RAM and `nvidia-smi` VRAM telemetry to prevent OOMs on 4 GB VRAM / 8 GB RAM systems.
5. **Reliable Real-World Desktop, Media & Web Grounding**
   - Execute common actions deterministically (website aliases, reusable browser search & single-song playback tabs, portable browser autoplay setup, song correction cleanup, live release/theatre web lookup with real `datetime.now()` date context) rather than failing on missing `.desktop` apps or letting small local LLMs hallucinate stale facts/movie names.

---

## 4. Feature Goals

### A. Completed / Delivered Milestones
- **Core Voice & HUD Loop:** Wake-word trigger (`hey_jarvis`), earcon beep, `pywebview` animated orb UI, compound command splitter, app launching/closing, typing dictation mode, and companion/buddy mode.
- **Multi-Persona Engine & Security Controls:** 4 personas with SQLite memory isolation, role-gated tools, risk-tiered `run_command` / `install_package`, editable confirmation command previews, session-scoped approvals, and `ACCESS: FULL` smart permission bypass for routine safe actions.
- **Voice Quality & Latency Upgrades:** Unified TTS on `voice_manager.py` with `SpeechStreamer` + barge-in, 300 ms pre-roll capture + 500 ms early silence cutoff + 250 ms post-TTS cooldown, medium-quality Piper voice preference (`libritts_r-medium`, `joe-medium`, `kusal-medium`), prosody flags, markdown sanitization, and strict `espeak-ng` fallback gating.
- **Multilingual & Tanglish Pipeline:** Multilingual Whisper `small` (`language=None`, `task="transcribe"`) with domain + Tanglish hotword priming, YouTube subtitle hallucination filtering, explicit-only Tamil output gating (`JARVIS_TAMIL_SPEECH`), and fluent Tanglish TTS phonetic smoothing.
- **Smart Browser, Media & Live Grounding:** Single reusable song tab (watch URL lookup + portable Firefox `user.js` / Chromium `--autoplay-policy=no-user-gesture-required` + delayed `playerctl`/`xdotool` play fallback), separate reusable search tab (`new tab` override), website alias map (`ChatGPT`, `YouTube`, `GitHub`, `Gmail`, `Gemini`, etc.) with Firefox password-safety notice, conversational song-correction stripping (`not <x>, it's <y>` / `actually it's <y>`), real date injection in `ollama_service.py`, and live movie/release lookup routing.

### B. Next / Target Feature Goals
- **Complete Persona Tool Implementations:** Implement the remaining declared persona tools visible in `persona_manager.py` that do not yet have handlers in `tool_registry.py`:
  - **FRIDAY:** `document_summarizer`, `quick_actions`
  - **KAREN:** `inspect_directory`, `read_log`, `system_diagnostic`, `run_approved_test`
  - **EDITH:** `network_status`, `permission_review`, `process_inspector`, `toggle_offline_lock`
- **Dedicated Local Tamil Neural TTS Model:** Bundle or provide a setup script for an offline Tamil Piper `.onnx` model (checked automatically by `resolve_tamil_voice_paths()` / `JARVIS_TAMIL_VOICE`) so explicit Tamil replies avoid robotic `espeak-ng` speech without suppression.
- **Multi-Persona Live Switching Polish in HUD:** Wire full hot-swap UI transitions across `ui/persona_friday.html`, `ui/persona_karen.html`, and `ui/persona_edith.html` alongside unified action/stream callbacks.
- **Packaging & Portable Installer Validation:** Add automated preflight setup checks for `ffmpeg` / `playerctl` / `xdotool` / Ollama model pulls (`llama3.2:3b`) across fresh Ubuntu/Linux Mint installs.

---

## 5. Development Timeline & Changes

### Phase 1 — Initial Desktop Assistant & Command Core (Oct 9, 2026)
- **`9f18fd3` (2026-10-09 08:02):** Initial commit introducing core features, `pywebview` HUD GUI, speed optimizations, and desktop typing fixes.
- **`2b96600` (2026-10-09 08:06):** Added Companion/Buddy mode sandboxing, latency optimizations, and prompt refinements.
- **`7718bfe` (2026-10-09 08:13):** Consolidated initial JARVIS baseline commit.
- **`dc1a496` & `e49ffd6` & `62b7165` (2026-10-09 09:57–12:26):** Fixed Companion mode LLM fallthrough, added explicit `handle_hey_jarvis()` wake/greeting handler, and fixed `_buddy` scoping in `_process_command()`.
- **`438e83b` & `e7ba00b` (2026-10-09 13:34–13:54):** Prevented voice commands from hijacking web search terms, reset UI status properly after text input, improved `_split_compound_command()`, and added `go` search keyword.

### Phase 2 — Validation Scripts & Local Harness (Oct 12, 2026)
- **`3b4d464` (2026-10-12 15:55):** Added standalone validation and mock test helpers (`mock_run.py`, `mock_webview.py`, `test_browser.py`, `test_fast.py`, `test_gio.py`, `test_hey_jarvis.py`, `test_input.py`, `test_jarvis.py`).

### Phase 3 — Multi-Persona Offline Platform Architecture (Nov 21, 2026)
- **`a8b237c` (2026-11-21 21:21):** Major architectural expansion (+3,775 lines across 17 files):
  - Created `persona_manager.py`, `memory_manager.py`, `network_permission.py`, `ollama_service.py`, `tool_registry.py`, and `voice_manager.py`.
  - Added dedicated persona HUD views (`ui/persona_friday.html`, `ui/persona_karen.html`, `ui/persona_edith.html`, `ui/index_2d_backup.html`).
  - Added formal `unittest` suites under `tests/` (`test_isolation.py`, `test_offline_permission.py`, `test_tools.py`, `test_voices.py`).

### Phase 4 — Reliability, Voice, Security, Media & Multilingual Refinements (Nov 27, 2026 Working Tree)
1. **Tool Guardrails & Persona Tone Cleanups:**
   - Restricted `decide_action()` against speculative `install_package` calls during general chat, normalized null/empty/unknown tool args in `tool_registry.py`, added package aliases (`pytorch` -> `torch`) and dummy/stdlib blocking, replaced pip stdout dumps with concise status lines, and removed remaining `"Sir"` phrasing across prompts.
2. **Stage 2 — Unified Streaming TTS, Editable Confirmations & Resource Guardrails:**
   - Unified `jarvis.py` TTS onto `voice_manager.SpeechStreamer` with sentence streaming and barge-in interruption, added an editable command preview field to the `#perm` confirmation modal, and added `psutil` + `nvidia-smi` RAM/VRAM guardrails for 4 GB VRAM / 8 GB RAM hardware.
3. **Speech Capture Clipping & Whisper Tuning:**
   - Added a pre-roll ring buffer in `record_audio()`, tuned silence/padding thresholds + `TTS_COOLDOWN = 0.25s`, added `"end conversation, stop listening, Jarvis"` to `WHISPER_PROMPT`, and set `WHISPER_BEAM = 2`.
4. **Fast Browser Media, Watch URL Resolution, Session Permissions & Autoplay:**
   - Replaced slow `mpv` popups with fast-path media intent parsing (`fast_path_media_intent`), direct YouTube watch-URL lookup (`resolve_youtube_watch_url`) with search fallback, single-song tab vs. reusable search tab (`open_url_in_slot`), portable Firefox (`user.js` + backup) / Chromium (`--autoplay-policy=no-user-gesture-required`) autoplay helpers + delayed play fallback, standby non-drop response handling, `Allow for Session` permission persistence, and `ACCESS: FULL` smart permission bypass.
5. **Voice Smoothness & Deliberate Tamil Gating:**
   - Gated Tamil script replies to explicit user requests only (`is_explicit_tamil_request`), added Tamil Piper model resolution + `JARVIS_TAMIL_SPEECH` toggle, prioritized medium-quality Piper voices (`libritts_r-medium`, `joe-medium`, `kusal-medium`), added `--length_scale` / `--noise_scale` / `--noise_w` / `--sentence_silence` tuning, sanitized markdown symbols for TTS, and restricted `espeak-ng` fallback strictly to missing Piper binary/model cases.
6. **STT Hotwords, Website Alias Routing & Song Correction Stripping:**
   - Added `WHISPER_HOTWORDS` + domain priming (`ChatGPT`, `Firefox`, `YouTube`, `GitHub`, `Gemini`, `Spotify`, `Venmadhiye`, `Mudhal Nee Mudivum Nee`, `Minnale`), added `SITE_ALIASES` + `resolve_site_alias()` + `tool_open_website` + `"open browser and search for <X>"` unsplit routing with Firefox password-safety notices, added `_strip_correction_noise()` for phrases like `"not <x>, it's <y>"` / `"actually it's <y>"`, and fixed word deduplication to collapse only consecutive Whisper stutters.
7. **Multilingual Auto-Detect, Hallucination Filtering & Live Release Lookup:**
   - Set default Whisper to multilingual `small` (`language=None`, `task="transcribe"`) with Tanglish vocabulary priming (`ippo, enna, padam, release, aayirukku, theatre, oditu, irukku, sollu, pannu, current, Tamil, movies`), filtered YouTube subtitle hallucinations (`"you can see the link in the description below"`, `"thanks for watching"`, etc.), injected `datetime.datetime.now()` date/year context into `ollama_service.py`, and routed current release / theatre queries (`build_live_info_search_query` / `handle_live_info_lookup`) to live search or the reusable Firefox search tab.
8. **Project Documentation (`PROJECT_DOCUMENTATION.md`):**
   - Documented system scope, architecture, objectives, feature roadmap goals, and full commit-to-working-tree timeline.

### Phase 5 — Compact HUD, Daily Chat Sessions, New Modes & Screenshot Fixes (Dec 17, 2026)
1. **Daily Chat History, Clean Reset & Export:**
   - Added one-time legacy chat reset (`daily_chat_reset_v1`), `chat_sessions` per-day storage (`YYYY-MM-DD`), automatic continuation of today's active chat on startup, `"create new chat"` / `"clear chat history"` commands, day-chip switcher in the `#log-drawer`, and real `.txt` chat export to `~/Documents` (`export_chat_to_document()`).
2. **Compact HUD & New Modes:**
   - Redesigned `HTML_GUI` with a non-overlapping flex `#hud-header`, collapsible `#modes-drawer` and `#log-drawer`, flex `#bottom-dock` (fixing subtitle clipping), and `COMPACT` layout mode (`body.compact-hud`).
   - Added `coder`, `study`, and `fast` conversation modes plus `QUIET` mode (text-only replies without TTS output).
3. **Screenshot Bug & Voice/LLM Reliability Fixes:**
   - Added Unicode repetition hallucination filtering and English fallback on unexpected/low-confidence Whisper language guesses; prevented diagnostic voice mentions from hijacking `handle_voice_command()`; prevented truncated mid-sentence replies across `decide_action()` and `chat_streaming()`; added `handle_audio_diagnostic()`; and kept `type ... search in browser` routing to live web search.

---

## 6. Quick Start & Verification

```bash
# Run JARVIS desktop assistant
./run_jarvis.sh

# Run full unit test suite (97 tests)
venv/bin/python -m unittest discover -s tests -v
```

# Changelog

This changelog summarizes notable project milestones from the Git history. JARVIS does not yet publish formal semantic versions or GitHub Releases; each entry therefore identifies its original commit or commit range instead of assigning an invented release number. See the [complete commit history](https://github.com/sabhari2004/JARVIS_LM/commits/main) for every recorded change.

## 2026-12-17 — Compact HUD and daily chats

**Git snapshot:** [5af8855](https://github.com/sabhari2004/JARVIS_LM/commit/5af8855)

- Added daily chat sessions, history switching, text export, and commands to create or clear chats.
- Redesigned the HUD with a compact layout and collapsible drawers.
- Added Coder, Study, and Fast conversation modes plus Quiet mode.
- Improved screenshot handling, voice diagnostics, speech-recognition filtering, and response completeness.

## 2026-12-16 — Voice, desktop interaction, and reliability

**Git snapshots:** [58df8f4](https://github.com/sabhari2004/JARVIS_LM/commit/58df8f4) through [c13723f](https://github.com/sabhari2004/JARVIS_LM/commit/c13723f)

- Added the OpenUltron voice-session pipeline, CUDA-aware Whisper configuration, and security redaction improvements.
- Added Skydive desktop context, guidance, and interaction support with GTK/X11 threading safeguards.
- Improved microphone capture, speech interruption, and recognition reliability, including DC-offset and hallucination handling.
- Added multilingual neural speech routing and audio playback fallbacks.
- Improved VRAM-aware model selection, memory sanitization, language consistency, live desktop answers, and empty/truncated response handling.
- Added a WAV synthesis helper for voice output.

## 2026-11-27 — Multilingual and browser refinements

**Git snapshot:** [5979c07](https://github.com/sabhari2004/JARVIS_LM/commit/5979c07)

- Improved multilingual speech recognition and voice smoothness.
- Refined browser and media routing, permission handling, and project documentation.

## 2026-11-21 — Multi-persona offline platform

**Git snapshot:** [a8b237c](https://github.com/sabhari2004/JARVIS_LM/commit/a8b237c)

- Introduced the JARVIS, FRIDAY, KAREN, and EDITH persona architecture.
- Added persona-scoped SQLite memory, local Ollama orchestration, tool permissions, and offline-first network controls.
- Added local voice management, persona HUD templates, and an initial automated test suite.

## 2026-10-12 — Test and mock harness

**Git snapshot:** [3b4d464](https://github.com/sabhari2004/JARVIS_LM/commit/3b4d464)

- Added standalone tests and mock helpers for validating core assistant behavior.

## 2026-10-09 — Initial desktop assistant

**Git snapshots:** [9f18fd3](https://github.com/sabhari2004/JARVIS_LM/commit/9f18fd3), [2b96600](https://github.com/sabhari2004/JARVIS_LM/commit/2b96600), and [7718bfe](https://github.com/sabhari2004/JARVIS_LM/commit/7718bfe)

- Established the initial desktop assistant and graphical interface.
- Added early companion mode, interaction and typing improvements, and latency-focused refinements.

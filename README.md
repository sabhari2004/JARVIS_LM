# JARVIS

**An offline-first, voice-enabled AI assistant for Linux desktops.**

JARVIS combines locally run language and speech models with a desktop HUD, configurable assistant personas, persistent chat history, and permission-gated tools. It is designed to keep core conversation and speech processing on the user's machine while requiring explicit approval for network access and higher-risk actions.

> **Project status:** Active development. The current launcher targets Linux desktop environments. Review the setup requirements and limitations below before installing.

## Highlights

- **Local voice interaction:** `hey_jarvis` wake-word detection, multilingual speech recognition, and local Piper neural text-to-speech with interruption support.
- **Local language model:** Ollama provides chat and tool selection; `llama3.2:3b` is the launcher's default and can be changed with `JARVIS_LLM`.
- **Four configurable personas:** JARVIS, FRIDAY, KAREN, and EDITH have distinct prompts, voices, themes, and tool permissions.
- **Privacy controls:** Network access is permission-gated and offline mode is enabled by default. Persona-scoped conversation and memory data is stored locally.
- **Desktop and browser tools:** Permission-aware app, browser, media, and desktop interactions, including the Skydive desktop-control and guidance components.
- **Chat and HUD controls:** Daily chat sessions, history export, a compact HUD, quiet mode, and Coder, Study, and Fast conversation modes.
- **Hardware-aware operation:** Runtime resource checks adjust model settings to reduce memory pressure on consumer hardware.

Core model inference and speech synthesis run locally. Features such as web search require network access and explicit permission; the project is not fully network-independent when those features are used.

## Recent updates

### December 17, 2026

- Added daily chat sessions, chat-history switching and export, and commands for creating or clearing chats.
- Redesigned the HUD layout and added Compact and Quiet controls plus Coder, Study, and Fast modes.
- Improved screenshot-related flows, voice diagnostics, speech-recognition filtering, and response completeness.

### December 16, 2026

- Improved multilingual voice routing, local neural speech output, playback fallback, and interruption behavior.
- Hardened speech recognition and live desktop-context answers; added the Skydive desktop interaction and guidance engine.
- Improved model resource guardrails, memory sanitization, and persona response-language handling.

For the detailed architecture and development history, see [PROJECT_DOCUMENTATION.md](PROJECT_DOCUMENTATION.md). These notes summarize recent development commits; they are not formal release notes.

## Personas and modes

| Persona | Focus |
| --- | --- |
| **JARVIS** | General-purpose personal and technical assistant |
| **FRIDAY** | Productivity and workflows |
| **KAREN** | Code and diagnostics |
| **EDITH** | System awareness and security-oriented assistance |

Conversation modes (Coder, Study, and Fast) adjust the response style independently of persona selection.

## Requirements

- Linux desktop with a working microphone and audio output.
- Python 3 and a pre-created virtual environment with the project's runtime dependencies installed.
- [Ollama](https://ollama.com/) and a local model. The default is `llama3.2:3b`.
- Piper voice model files for local neural speech. Voice model files are not tracked in this repository.
- Additional desktop libraries and utilities may be needed for GUI, audio, browser, and desktop-control features.

**Dependency setup note:** This repository does not currently include a `requirements.txt` or `pyproject.toml`; the launcher expects an existing Python environment and does not install dependencies. System-level setup can vary by Linux distribution and hardware.

## Quick start

1. Install Ollama and download the default model:

   ```bash
   ollama pull llama3.2:3b
   ```

2. Create and populate a Python virtual environment with the dependencies required by this project.

3. Start Ollama if it is not already running, then launch JARVIS with the environment path:

   ```bash
   ollama serve
   ```

   In another terminal, from the repository directory:

   ```bash
   JARVIS_VENV="$PWD/.venv" bash ./run_jarvis.sh
   ```

   Replace `.venv` with the path to your environment. The launcher can use CUDA libraries available in that environment; otherwise, speech recognition can fall back to CPU.

To select another Ollama model, set `JARVIS_LLM`, for example:

```bash
JARVIS_VENV="$PWD/.venv" JARVIS_LLM=llama3.2:1b bash ./run_jarvis.sh
```

## Development and tests

Run the unit tests from the repository root using the project's environment:

```bash
venv/bin/python -m unittest discover -s tests -v
```

The test suite covers persona memory isolation, network permissions, tools, voice behavior, and daily chat/mode features.

## Repository map

| Path | Purpose |
| --- | --- |
| [jarvis.py](jarvis.py) | Desktop app, voice loop, HUD, and interaction routing |
| [persona_manager.py](persona_manager.py) | Persona configuration and permissions |
| [memory_manager.py](memory_manager.py) | Local conversation, session, and memory storage |
| [ollama_service.py](ollama_service.py) | Local model orchestration and resource guardrails |
| [tool_registry.py](tool_registry.py) | Tool definitions, validation, and execution |
| [network_permission.py](network_permission.py) | Network permission and offline-mode controls |
| [voice_manager.py](voice_manager.py) | Local speech synthesis and playback |
| [voice_session.py](voice_session.py) | Voice-session audio processing |
| [skydive_engine.py](skydive_engine.py) | Desktop context, guidance, and interaction |
| [ui/](ui/) | Persona HUD templates |
| [tests/](tests/) | Automated tests |
| [PROJECT_DOCUMENTATION.md](PROJECT_DOCUMENTATION.md) | Detailed architecture, goals, and development history |

## Privacy and safety

- Local inference does not by itself provide web access; network-backed actions are separately permission-gated.
- Review tool confirmations before allowing commands that change system state.
- Local chat, persona, and audit data may be written to the JARVIS data directory (typically `~/.jarvis` or `.jarvis/`). Keep that directory private and do not publish its contents.
- This project is under active development. Review its behavior and permissions before relying on it for important tasks.

## Contributing

Issues and pull requests are welcome. Please include a concise description of the change, steps to reproduce bugs, and relevant test results. Avoid sharing personal data, local databases, recordings, credentials, or audit logs in public issues.


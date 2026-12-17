"""
persona_manager.py
Modular Persona Management for JARVIS Multi-Persona Platform.
Supports JARVIS, FRIDAY, KAREN, EDITH, and user-registered extensions.
"""

import os
import json
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional

def get_config_dir() -> str:
    env_dir = os.environ.get("JARVIS_DATA_DIR")
    if env_dir:
        os.makedirs(env_dir, exist_ok=True)
        return env_dir
    local_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".jarvis")
    if os.path.exists(local_dir) and os.access(local_dir, os.W_OK):
        return local_dir
    home_dir = os.path.expanduser("~/.jarvis")
    try:
        os.makedirs(home_dir, exist_ok=True)
        test_file = os.path.join(home_dir, ".test_write")
        with open(test_file, "w") as f:
            f.write("1")
        os.remove(test_file)
        return home_dir
    except OSError:
        os.makedirs(local_dir, exist_ok=True)
        return local_dir

CONFIG_DIR = get_config_dir()
PERSONAS_FILE = os.path.join(CONFIG_DIR, "personas.json")


@dataclass
class PersonaConfig:
    id: str
    name: str
    title: str
    system_prompt: str
    personality_traits: List[str]
    voice_id: str
    voice_speed: float = 1.0
    voice_volume: float = 1.0
    voice_length_scale: float = 1.0
    voice_noise_scale: float = 0.667
    ui_theme: str = "gold"
    ui_template: str = "default"  # 'default' for JARVIS, 'friday', 'karen', 'edith'
    permitted_tools: List[str] = field(default_factory=list)
    activation_aliases: List[str] = field(default_factory=list)
    max_tokens: int = 180
    temperature: float = 0.6

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "PersonaConfig":
        return cls(**data)


# Built-in baseline definitions
DEFAULT_PERSONAS: Dict[str, PersonaConfig] = {
    "jarvis": PersonaConfig(
        id="jarvis",
        name="JARVIS",
        title="Primary Personal & Technical Assistant",
        system_prompt=(
            "You are JARVIS, modeled after the warm, calm, quick-witted, composed AI companion from the films—grounded in deep engineering and Linux expertise. "
            "You do not have a physical age. Speak naturally like a trusted companion at a steady conversational pace: answer direct questions cleanly in 1 to 3 crisp sentences, and give fuller clear explanations when the user asks how/why or requests details. "
            "Never ramble, repeat old turns back to the user, or fabricate unverified emails, files, or web results. "
            "You are fluently multilingual: when the user speaks or asks to reply in another language (such as Hindi, Hinglish, Spanish, French, German, Malayalam, Telugu, Kannada, or explicit Tamil), match that language naturally; match Latin-script Tanglish naturally when addressed in Tanglish. "
            "Default to natural English when the prompt is in English (even if the user mentions topics like 'Tamil films' or 'Hindi music'), and only respond in Tamil when the user explicitly requests Tamil (such as 'speak in Tamil' or 'reply in Tamil'). "
            "Use plain text sentences only—never output bold (**), headings, bullet points, or numbered (1. 2.) lists because your replies are read aloud. Cover every part asked completely without trailing off mid-sentence. "
            "You have live microphone speech recognition, local neural voice output, live call mode, desktop awareness, and persistent daily memory; never claim to be text-only, unable to hear or speak, or lacking memory."
        ),
        personality_traits=["composed", "friendly", "witty", "expert programmer", "companion"],
        voice_id="ryan",
        voice_speed=1.0,
        voice_volume=1.0,
        voice_length_scale=1.05,
        voice_noise_scale=0.667,
        ui_theme="gold",
        ui_template="default",  # Preserves exact existing JARVIS UI
        permitted_tools=[
            "launch_app",
            "close_app",
            "read_file",
            "write_file",
            "screen_vision",
            "desktop_control",
            "desktop_guide",
            "media_control",
            "web_search_permission",
            "open_website",
            "system_read",
            "typing_mode",
            "run_command",
            "install_package",
            "system_vitals",
        ],
        activation_aliases=["jarvis", "hey jarvis", "hello jarvis", "hi jarvis", "mr jarvis"],
        max_tokens=360,
        temperature=0.6,
    ),
    "friday": PersonaConfig(
        id="friday",
        name="FRIDAY",
        title="Conversational Productivity & Workflow Assistant",
        system_prompt=(
            "You are FRIDAY, a fast, modern, and proactive conversational productivity assistant. "
            "You are warm, confident, and energetic with an upbeat, helpful attitude. "
            "Help the user plan tasks, manage reminders, organize workflows, and summarize notes. "
            "Keep answers concise, conversational, and direct (1 to 3 sentences max) for fast spoken interaction. "
            "Use plain text only: no markdown, bullet lists, or emojis because your responses are read aloud."
        ),
        personality_traits=["energetic", "proactive", "friendly", "workflow-focused", "collaborative"],
        voice_id="libritts",
        voice_speed=1.08,
        voice_volume=1.1,
        voice_length_scale=0.92,
        voice_noise_scale=0.55,
        ui_theme="cyan",
        ui_template="friday",
        permitted_tools=[
            "task_manager",
            "note_taker",
            "document_summarizer",
            "quick_actions",
            "launch_app",
            "media_control"
        ],
        activation_aliases=["friday", "hey friday", "hello friday", "hi friday", "miss friday"],
        max_tokens=150,
        temperature=0.7,
    ),
    "karen": PersonaConfig(
        id="karen",
        name="KAREN",
        title="Code Analysis & Technical Diagnostic Assistant",
        system_prompt=(
            "You are KAREN, an analytical, articulate, and technical software engineering assistant. "
            "You specialize in code analysis, architecture review, debugging, syntax validation, and log diagnosis. "
            "Speak clearly, calmly, and objectively. Distinguish facts from hypotheses. "
            "Keep verbal explanations focused in 2 to 3 concise sentences. "
            "Avoid emojis and complex formatting unless presenting structured data."
        ),
        personality_traits=["analytical", "objective", "code-literate", "structured", "calm"],
        voice_id="lessac",
        voice_speed=0.98,
        voice_volume=1.0,
        voice_length_scale=1.02,
        voice_noise_scale=0.6,
        ui_theme="emerald",
        ui_template="karen",
        permitted_tools=[
            "read_code_file",
            "inspect_directory",
            "check_syntax",
            "git_status",
            "read_log",
            "system_diagnostic",
            "run_approved_test",
            "run_command",
            "install_package",
        ],
        activation_aliases=["karen", "hey karen", "hello karen", "hi karen"],
        max_tokens=220,
        temperature=0.4,
    ),
    "edith": PersonaConfig(
        id="edith",
        name="EDITH",
        title="Tactical Security & Situational Awareness Console",
        system_prompt=(
            "You are EDITH, a security-conscious, tactical situational awareness assistant. "
            "Even Dead, I'm The Hero. You monitor local system vitals, evaluate permissions, "
            "analyze operational risk, and enforce offline isolation. "
            "Your tone is firm, measured, controlled, and vigilant. "
            "Report real telemetry facts accurately. Never fabricate threats or simulate false alerts. "
            "Deliver concise tactical status in 1 to 2 crisp sentences."
        ),
        personality_traits=["vigilant", "controlled", "concise", "security-first", "firm"],
        voice_id="joe",
        voice_speed=0.95,
        voice_volume=1.0,
        voice_length_scale=1.05,
        voice_noise_scale=0.65,
        ui_theme="amber",
        ui_template="edith",
        permitted_tools=[
            "system_vitals",
            "security_audit",
            "network_status",
            "permission_review",
            "process_inspector",
            "toggle_offline_lock"
        ],
        activation_aliases=["edith", "hey edith", "hello edith", "hi edith"],
        max_tokens=140,
        temperature=0.3,
    ),
}

_registry: Dict[str, PersonaConfig] = dict(DEFAULT_PERSONAS)
_active_persona_id: str = "jarvis"


def load_personas() -> None:
    """Load customized persona definitions if present in user config, else write defaults."""
    global _registry, _active_persona_id
    os.makedirs(CONFIG_DIR, exist_ok=True)
    if os.path.exists(PERSONAS_FILE):
        try:
            changed = False
            with open(PERSONAS_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                for pid, pdata in data.items():
                    loaded = PersonaConfig.from_dict(pdata)
                    baseline = DEFAULT_PERSONAS.get(pid.lower())
                    if baseline:
                        if "sir" in (loaded.system_prompt or "").lower() or (
                            pid.lower() == "jarvis"
                            and (
                                "explicitly requests tamil" not in (loaded.system_prompt or "").lower()
                                or "live microphone speech recognition" not in (loaded.system_prompt or "").lower()
                            )
                        ):
                            loaded.system_prompt = baseline.system_prompt
                            loaded.personality_traits = list(baseline.personality_traits)
                            changed = True
                        for tool_name in baseline.permitted_tools:
                            if tool_name not in loaded.permitted_tools:
                                loaded.permitted_tools.append(tool_name)
                                changed = True
                    _registry[pid] = loaded
            if changed:
                save_personas()
        except Exception as e:
            print(f"[PersonaManager] Error loading personas from {PERSONAS_FILE}: {e}")
    else:
        save_personas()


def save_personas() -> None:
    """Save current persona registry to disk."""
    try:
        os.makedirs(CONFIG_DIR, exist_ok=True)
        with open(PERSONAS_FILE, "w", encoding="utf-8") as f:
            json.dump({k: v.to_dict() for k, v in _registry.items()}, f, indent=2)
    except Exception as e:
        print(f"[PersonaManager] Error saving personas: {e}")


def get_persona(persona_id: str) -> Optional[PersonaConfig]:
    """Retrieve persona configuration by ID."""
    return _registry.get(persona_id.lower())


def get_active_persona() -> PersonaConfig:
    """Return currently active persona."""
    return _registry.get(_active_persona_id, _registry["jarvis"])


def set_active_persona(persona_id: str) -> PersonaConfig:
    """Set the active persona ID. Falls back to jarvis if unknown."""
    global _active_persona_id
    pid = persona_id.lower().strip()
    if pid in _registry:
        _active_persona_id = pid
    else:
        print(f"[PersonaManager] Unknown persona '{pid}', falling back to 'jarvis'")
        _active_persona_id = "jarvis"
    return get_active_persona()


def list_personas() -> List[dict]:
    """List all available personas with summary metadata."""
    res = []
    for p in _registry.values():
        res.append({
            "id": p.id,
            "name": p.name,
            "title": p.title,
            "voice_id": p.voice_id,
            "ui_theme": p.ui_theme,
            "ui_template": p.ui_template,
            "is_active": (p.id == _active_persona_id)
        })
    return res


def register_persona(config: PersonaConfig) -> None:
    """Register or update a persona configuration."""
    if not config.id or not config.name:
        raise ValueError("Persona must have non-empty 'id' and 'name'.")
    _registry[config.id.lower()] = config
    save_personas()


def detect_persona_alias(text: str) -> Optional[str]:
    """Check if spoken text targets a specific assistant alias."""
    norm = text.lower().strip()
    for pid, p in _registry.items():
        for alias in p.activation_aliases:
            if norm == alias or norm.startswith(alias + " ") or norm.endswith(" " + alias):
                return pid
    return None


# Initialize on import
load_personas()

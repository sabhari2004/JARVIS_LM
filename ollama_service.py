"""
ollama_service.py
Shared Local Ollama Inference Engine for JARVIS Multi-Persona Platform.
Provides isolated multi-turn chat generation over one shared local Ollama model (llama3.2:3b).
"""

import os
import gc
import re
import json
import datetime
import subprocess
import psutil
import requests
from typing import Dict, Any, List, Optional, Callable, Tuple

import persona_manager
import memory_manager
import network_permission
import tool_registry
import security_redaction

OLLAMA_BASE_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
OLLAMA_CHAT_URL = f"{OLLAMA_BASE_URL}/api/chat"
OLLAMA_TAGS_URL = f"{OLLAMA_BASE_URL}/api/tags"
DEFAULT_MODEL = os.environ.get("JARVIS_LLM", "llama3.2:3b")
DEFAULT_NUM_CTX = int(os.environ.get("JARVIS_NUM_CTX", "2048"))

CLOUD_ROUTER_URL = os.environ.get("JARVIS_CLOUD_URL", "").strip()
CLOUD_ROUTER_MODEL = os.environ.get("JARVIS_CLOUD_MODEL", "").strip()
CLOUD_ROUTER_API_KEY = os.environ.get("JARVIS_CLOUD_API_KEY", os.environ.get("NVIDIA_API_KEY", os.environ.get("OPENROUTER_API_KEY", ""))).strip()


def try_cloud_chat_completion(
    messages: List[Dict[str, str]],
    *,
    max_tokens: int = 200,
    temperature: float = 0.6,
    timeout: int = 12,
) -> Optional[str]:
    """OpenUltron-style optional free cloud brain router (NVIDIA Nemotron / OpenRouter / OmniRoute)
    with mandatory PII/secret redaction and strict offline-lock + local Ollama fallback."""
    cloud_url = os.environ.get("JARVIS_CLOUD_URL", CLOUD_ROUTER_URL).strip()
    cloud_model = os.environ.get("JARVIS_CLOUD_MODEL", CLOUD_ROUTER_MODEL).strip()
    cloud_key = os.environ.get(
        "JARVIS_CLOUD_API_KEY",
        os.environ.get("NVIDIA_API_KEY", os.environ.get("OPENROUTER_API_KEY", CLOUD_ROUTER_API_KEY)),
    ).strip()
    if not cloud_url or not cloud_model:
        return None
    if network_permission.is_offline_mode() and not network_permission.is_local_url(cloud_url):
        return None
    endpoint = cloud_url.rstrip("/")
    if not endpoint.endswith("/chat/completions"):
        endpoint = f"{endpoint}/chat/completions" if endpoint.endswith("/v1") else f"{endpoint}/v1/chat/completions"

    safe_msgs = [
        {"role": m.get("role", "user"), "content": security_redaction.redact(m.get("content", ""))}
        for m in messages
    ]
    headers = {"Content-Type": "application/json"}
    if cloud_key:
        headers["Authorization"] = f"Bearer {cloud_key}"
    try:
        r = requests.post(
            endpoint,
            headers=headers,
            json={
                "model": cloud_model,
                "messages": safe_msgs,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "stream": False,
            },
            timeout=timeout,
        )
        if r.status_code == 200:
            choices = r.json().get("choices") or []
            if choices:
                txt = ((choices[0].get("message") or {}).get("content") or "").strip()
                if txt:
                    return txt
    except Exception:
        pass
    return None


def _ensure_offline_safe_url() -> Optional[str]:
    """Ensure Ollama endpoint is loopback-only when strict offline mode is active."""
    if network_permission.is_offline_mode() and not network_permission.is_local_url(OLLAMA_BASE_URL):
        return f"Blocked non-local Ollama URL '{OLLAMA_BASE_URL}' while offline lock is active."
    return None


def get_resource_snapshot() -> Dict[str, Any]:
    """Read real RAM (psutil) and NVIDIA VRAM (nvidia-smi) metrics for Victus 15 guardrails."""
    mem = psutil.virtual_memory()
    snap: Dict[str, Any] = {
        "ram_total_gb": round(mem.total / (1024**3), 2),
        "ram_available_gb": round(mem.available / (1024**3), 2),
        "ram_percent": float(mem.percent),
        "vram_total_mb": None,
        "vram_free_mb": None,
        "vram_used_mb": None,
    }
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.total,memory.free,memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=2,
            stderr=subprocess.DEVNULL,
        ).strip()
        first_line = out.splitlines()[0] if out else ""
        parts = [p.strip() for p in first_line.split(",")]
        if len(parts) >= 3:
            snap["vram_total_mb"] = float(parts[0])
            snap["vram_free_mb"] = float(parts[1])
            snap["vram_used_mb"] = float(parts[2])
    except Exception:
        pass
    return snap


def compute_resource_guardrails(snapshot: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    Compute memory/VRAM guardrails tailored to 4 GB VRAM + 8 GB RAM (HP Victus 15).
    Adjusts Ollama num_ctx, keep_alive, max_tokens, and Whisper device recommendation.
    """
    snap = snapshot if snapshot is not None else get_resource_snapshot()
    ram_pct = float(snap.get("ram_percent", 0.0))
    ram_avail = float(snap.get("ram_available_gb", 8.0))
    vram_free = snap.get("vram_free_mb")

    if ram_pct >= 90.0 or ram_avail < 1.0 or (vram_free is not None and vram_free < 900.0):
        gc.collect()
        return {
            "pressure": "critical",
            "num_ctx": min(DEFAULT_NUM_CTX, 512),
            "keep_alive": "1m",
            "max_predict": 100,
            "allow_gpu_whisper": False,
            "whisper_profile": {"model": "base.en", "device": "cpu", "compute_type": "int8", "cpu_threads": 4},
            "snapshot": snap,
        }

    if ram_pct >= 80.0 or ram_avail < 1.8 or (vram_free is not None and vram_free < 1600.0):
        # Whisper GPU int8_float16 uses <250MB VRAM and runs 25x faster than CPU, freeing CPU/RAM.
        allow_gpu = vram_free is not None and vram_free >= 1700.0
        return {
            "pressure": "elevated",
            "num_ctx": min(DEFAULT_NUM_CTX, 1024),
            "keep_alive": "5m",
            "max_predict": 360,
            "allow_gpu_whisper": allow_gpu,
            "whisper_profile": {"model": "base.en", "device": "cuda" if allow_gpu else "cpu", "compute_type": "int8_float16" if allow_gpu else "int8", "cpu_threads": 4},
            "snapshot": snap,
        }

    return {
        "pressure": "normal",
        "num_ctx": DEFAULT_NUM_CTX,
        "keep_alive": "15m",
        "max_predict": 450,
        "allow_gpu_whisper": vram_free is None or vram_free >= 1800.0,
        "whisper_profile": {"model": "base.en", "device": "cpu", "compute_type": "int8", "cpu_threads": 6},
        "snapshot": snap,
    }


def check_ollama_status(model_name: str = DEFAULT_MODEL) -> Dict[str, Any]:
    """Check connectivity to local Ollama daemon and verify model availability."""
    try:
        r = requests.get(OLLAMA_TAGS_URL, timeout=3)
        if r.status_code == 200:
            data = r.json()
            models = [m.get("name", "") for m in data.get("models", [])]
            has_model = any(
                m == model_name or m.startswith(f"{model_name}:") or model_name.startswith(f"{m}:")
                for m in models
            )
            return {
                "running": True,
                "installed_models": models,
                "target_model": model_name,
                "model_available": has_model,
                "error": None if has_model else f"Model '{model_name}' is not loaded. Run: ollama run {model_name}",
            }
        return {
            "running": False,
            "installed_models": [],
            "target_model": model_name,
            "model_available": False,
            "error": f"Ollama returned HTTP status {r.status_code}",
        }
    except Exception:
        return {
            "running": False,
            "installed_models": [],
            "target_model": model_name,
            "model_available": False,
            "error": "Local Ollama server is offline. Please start it with: ollama serve",
        }


def select_runtime_llm_model(
    preferred_model: Optional[str] = None,
    guard: Optional[Dict[str, Any]] = None,
    *,
    fast_call: bool = False,
) -> str:
    """Pick the best local Ollama model for the laptop's live VRAM/RAM headroom.
    Keeps llama3.2:3b when free VRAM >= 1.65 GB; uses llama3.2:1b (~108 tok/s GPU) when
    fast_call=True or free VRAM < 1.65 GB so 4GB laptops never stall in SSD swap."""
    base_model = preferred_model or DEFAULT_MODEL
    if "JARVIS_LLM" in os.environ and not fast_call:
        return base_model
    g = guard if guard is not None else compute_resource_guardrails()
    snap = g.get("snapshot") or {}
    vram_free = snap.get("vram_free_mb")
    ram_avail = float(snap.get("ram_available_gb", 8.0))
    critical_tight = (vram_free is not None and vram_free < 1650.0) or (g.get("pressure") == "critical" and ram_avail < 1.2)
    if base_model == "llama3.2:3b" and (fast_call or critical_tight):
        st = check_ollama_status("llama3.2:1b")
        if st.get("running") and any(m.startswith("llama3.2:1b") for m in st.get("installed_models", [])):
            return "llama3.2:1b"
    return base_model


def _gpu_ollama_options(guard: Dict[str, Any], base_opts: Dict[str, Any]) -> Dict[str, Any]:
    opts = dict(base_opts)
    vram_free = (guard.get("snapshot") or {}).get("vram_free_mb")
    if vram_free is None or vram_free >= 900.0:
        opts["num_gpu"] = 99
    return opts


def get_current_datetime_context() -> str:
    """Return real system date/year/time and local model stack guidance for Ollama context."""
    now = datetime.datetime.now()
    return (
        f"Real system date/time: {now:%A, %d %B %Y %H:%M} (current year {now.year}). "
        f"Active local runtime: Ollama LLM '{DEFAULT_MODEL}'. "
        f"Always use {now.year} as the current year and never invent or guess unverified current movie releases, news, or live {now.year} events."
    )


def build_messages(persona_id: str, current_prompt: str, max_history: int = 12) -> List[Dict[str, str]]:
    """
    Construct model context with strict persona isolation:
    1. Persona system prompt + current real date/year grounding.
    2. Private facts belonging exclusively to this persona.
    3. Shared user facts (if permitted).
    4. Relevant recent turns from this persona's isolated conversation history.
    5. Current user input.
    """
    p = persona_manager.get_persona(persona_id)
    if not p:
        p = persona_manager.get_persona("jarvis")

    system_content = f"{p.system_prompt}\n\n{get_current_datetime_context()}"

    # Inject persona's private facts
    facts = memory_manager.get_facts(p.id)
    if facts:
        recent_facts = facts[-5:]
        system_content += "\n\nPrivate persona memory / user preferences:\n- " + "\n- ".join(recent_facts)

    # Inject shared facts
    shared = memory_manager.get_shared_facts()
    if shared:
        shared_summary = [f"{s.get('key')}: {s.get('value')}" for s in shared[-5:]]
        system_content += "\n\nShared user facts:\n- " + "\n- ".join(shared_summary)

    messages = [{"role": "system", "content": system_content}]

    # Isolated conversation history for this persona ONLY
    history = memory_manager.get_recent_turns(p.id, limit=max_history)
    for turn in history:
        messages.append({"role": turn["role"], "content": turn["content"]})

    # Current message
    messages.append({"role": "user", "content": current_prompt})
    return messages


def generate_chat(
    persona_id: str,
    prompt: str,
    stream_chunk_cb: Optional[Callable[[str], None]] = None,
    timeout: int = 45,
    model_override: Optional[str] = None
) -> str:
    """
    Generate an offline LLM response for the designated persona.
    Ensures context isolation and streams tokens if callback provided.
    """
    url_err = _ensure_offline_safe_url()
    if url_err:
        return url_err

    guard = compute_resource_guardrails()
    model = select_runtime_llm_model(model_override or DEFAULT_MODEL, guard)
    p = persona_manager.get_persona(persona_id)
    raw_predict = p.max_tokens if p else 180
    num_predict = min(raw_predict, guard["max_predict"])
    temperature = p.temperature if p else 0.6

    messages = build_messages(persona_id, prompt)

    if stream_chunk_cb is None:
        cloud_reply = try_cloud_chat_completion(
            messages, max_tokens=num_predict, temperature=temperature, timeout=min(12, timeout)
        )
        if cloud_reply:
            memory_manager.add_turn(persona_id, "user", prompt)
            memory_manager.add_turn(persona_id, "assistant", cloud_reply)
            return cloud_reply

    payload = {
        "model": model,
        "messages": messages,
        "stream": stream_chunk_cb is not None,
        "keep_alive": guard["keep_alive"],
        "options": _gpu_ollama_options(guard, {
            "num_predict": num_predict,
            "temperature": temperature,
            "num_ctx": guard["num_ctx"],
        }),
    }

    try:
        if stream_chunk_cb is not None:
            full_response = ""
            with requests.post(OLLAMA_CHAT_URL, json=payload, stream=True, timeout=timeout) as resp:
                if resp.status_code != 200:
                    raise RuntimeError(f"Ollama returned HTTP {resp.status_code}: {resp.text}")
                for line in resp.iter_lines():
                    if not line:
                        continue
                    data = json.loads(line)
                    if "error" in data:
                        raise RuntimeError(data["error"])
                    chunk = data.get("message", {}).get("content", "")
                    if chunk:
                        full_response += chunk
                        stream_chunk_cb(chunk)
                    if data.get("done"):
                        break
            # Record turn in persona's private memory
            memory_manager.add_turn(persona_id, "user", prompt)
            memory_manager.add_turn(persona_id, "assistant", full_response.strip())
            return full_response.strip()
        else:
            resp = requests.post(OLLAMA_CHAT_URL, json=payload, timeout=timeout)
            if resp.status_code != 200:
                raise RuntimeError(f"Ollama returned HTTP {resp.status_code}: {resp.text}")
            data = resp.json()
            reply = data.get("message", {}).get("content", "").strip()
            # Record turn in persona's private memory
            memory_manager.add_turn(persona_id, "user", prompt)
            memory_manager.add_turn(persona_id, "assistant", reply)
            return reply

    except requests.exceptions.ConnectionError:
        error_msg = f"I'm unable to reach Ollama at {OLLAMA_BASE_URL}. Please start Ollama using 'ollama serve'."
        return error_msg
    except Exception as e:
        error_msg = f"Inference error: {e}"
        return error_msg


def _extract_json_object(raw_text: str) -> Optional[Dict[str, Any]]:
    """Parse JSON object from model output, tolerating accidental markdown code fences."""
    text = (raw_text or "").strip()
    if not text:
        return None
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text).strip()
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        m = re.search(r"\{.*\}", text, re.S)
        if m:
            try:
                parsed = json.loads(m.group(0))
                return parsed if isinstance(parsed, dict) else None
            except Exception:
                return None
    return None


def _format_tool_catalog(specs: Dict[str, Dict[str, Any]]) -> str:
    if not specs:
        return "No tools are currently enabled; always choose mode 'chat'."
    lines = []
    for name, spec in specs.items():
        arg_parts = []
        for aname, arules in spec.get("args", {}).items():
            req = "required" if arules.get("required") else "optional"
            enum_vals = arules.get("enum")
            t_str = "/".join(enum_vals) if enum_vals else arules.get("type", "str")
            arg_parts.append(f"{aname}: {t_str} ({req})")
        args_desc = ", ".join(arg_parts) if arg_parts else "none"
        lines.append(f"- {name}: {spec.get('description', '')} Args: [{args_desc}]")
    return "\n".join(lines)


_INSTALL_INTENT_RE = re.compile(
    r"\b(install|setup|set\s+up|add|pip|apt|apt-get|pkexec|package|upgrade|uninstall|remove)\b",
    re.I,
)
_NON_PACKAGE_WORDS = {
    "none", "null", "package", "packages", "software", "tool", "tools",
    "update", "upgrade", "jarvis", "learning", "learn", "speed", "faster",
    "improve", "improvement", "memory", "ai", "assistant", "voice", "whisper",
}


_EXPLICIT_TAMIL_RE = re.compile(
    r"(?:\b(?:speak|reply|talk|respond|answer|write|chat|converse)\s+(?:to\s+me\s+)?in\s+tamil\b|"
    r"\btamil\s+(?:la|lo|il)\s+(?:pesu|pesunga|sollu|sollunga|reply)\b|"
    r"\bswitch\s+(?:language\s+)?to\s+tamil\b)",
    re.I,
)
_NON_EN_SCRIPT_RE = re.compile(r"[\u0900-\u097F\u0B80-\u0BFF\u0C00-\u0D7F\u0600-\u06FF]")


def is_explicit_tamil_request(text: str) -> bool:
    """Return True when the user explicitly asks to speak/reply in Tamil or writes Tamil script
    (never when merely mentioning topics like 'Tamil films')."""
    return bool(_EXPLICIT_TAMIL_RE.search(text or ""))


def decide_action(
    persona_id: str,
    prompt: str,
    max_history: int = 8,
    timeout: int = 30,
    model_override: Optional[str] = None,
    extra_system_context: str = "",
) -> Dict[str, Any]:
    """
    Ask local Ollama to choose structurally between natural companion chat,
    a permitted tool call, or a short clarification question.
    Always fails safely back to chat mode on malformed output or errors.
    """
    url_err = _ensure_offline_safe_url()
    if url_err:
        return {"mode": "chat", "tool": None, "args": {}, "reply": url_err, "fallback": True}

    pid = (persona_id or "jarvis").lower().strip()
    p = persona_manager.get_persona(pid) or persona_manager.get_persona("jarvis")
    specs = tool_registry.get_tool_specs(p.id)
    catalog_text = _format_tool_catalog(specs)

    wants_tamil = is_explicit_tamil_request(prompt) or any("\u0B80" <= ch <= "\u0BFF" for ch in (prompt or ""))
    has_other_script = bool(_NON_EN_SCRIPT_RE.search(prompt or "")) and not wants_tamil
    if wants_tamil:
        lang_rule = "The user explicitly asked you to respond in Tamil. Write 'reply' naturally in Tamil."
    elif has_other_script:
        lang_rule = (
            "CRITICAL LANGUAGE RULE: Respond fluently in the exact language and script the user wrote in (e.g., Hindi, Malayalam, Telugu, etc.). "
            "Do NOT reply in Tamil script even if the topic mentions Tamil films or songs."
        )
    else:
        lang_rule = (
            "CRITICAL LANGUAGE RULE: Match the user's language naturally (Hindi/Hinglish/Spanish/French/German/Tanglish when spoken or requested, or natural English when asked in English). "
            "Do NOT reply in Tamil script even if the topic mentions Tamil films or songs unless explicitly asked to speak in Tamil."
        )

    now = datetime.datetime.now()
    decision_instructions = (
        "\n\nYou must output ONLY a single valid JSON object matching this schema:\n"
        '{"mode": "chat" | "tool_call" | "clarify", "tool": string | null, "args": object, "reply": string}\n'
        "Rules:\n"
        f"1. Use mode 'chat' for normal conversation, brainstorming, translations, explanations, or questions about improving JARVIS, speed, learning, or coding help. {lang_rule} Speak like cinematic JARVIS—warm, calm, composed companion: 1 to 3 crisp, complete sentences at natural conversational pace (plain text, no markdown, no rambling or repeating past messages, and no formal titles).\n"
        f"2. Use mode 'tool_call' ONLY when the user explicitly requests an action (check system vitals, web search when internet/FULL access is enabled, capture/read the desktop screen via screen_vision, create/write a text file via write_file, read/check a file, git status, manage tasks/notes, run a command, or install a specifically named package). For current/today releases, theatre movies right now, or live {now.year} info (including Tanglish like 'ippo enna padam release aayirukku'), choose tool 'web_search_permission' instead of guessing.\n"
        "3. STRICT RULE for 'install_package': ONLY choose 'install_package' when the user explicitly names a concrete software or package name to install (for example 'install htop', 'install node', 'pip install requests'). General talk about improving JARVIS, learning, or speed MUST use mode 'chat' (or 'clarify' if they asked to install something without naming what).\n"
        "4. Use mode 'clarify' if the user wants an install/command/file action but a package name, path, or intent is missing or ambiguous. Ask one brief plain-text question in 'reply'.\n"
        "5. Never invent tool names or arguments (never set cwd to '/' or pass GUI app phrases like 'new terminal' to run_command). For tools with no arguments (like system_vitals), pass args: {}.\n"
        "6. NEVER claim you created, wrote, saved, executed, or searched anything unless you emit a real tool_call for it.\n"
        f"Permitted tools for {p.name}:\n{catalog_text}"
    )
    if extra_system_context:
        decision_instructions += f"\n\nContext:\n{extra_system_context.strip()}"

    messages = build_messages(p.id, prompt, max_history=max_history)
    messages[0]["content"] += decision_instructions

    guard = compute_resource_guardrails()
    model = select_runtime_llm_model(model_override or DEFAULT_MODEL, guard)
    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "format": "json",
        "keep_alive": guard["keep_alive"],
        "options": _gpu_ollama_options(guard, {
            "num_predict": min(140, guard["max_predict"]),
            "temperature": min(p.temperature, 0.2),
            "num_ctx": guard["num_ctx"],
        }),
    }

    try:
        resp = requests.post(OLLAMA_CHAT_URL, json=payload, timeout=timeout)
        if resp.status_code != 200:
            raise RuntimeError(f"Ollama returned HTTP {resp.status_code}")
        raw = resp.json().get("message", {}).get("content", "")
        parsed = _extract_json_object(raw)
        if not parsed:
            return {"mode": "chat", "tool": None, "args": {}, "reply": "", "fallback": True}

        mode = str(parsed.get("mode", "chat")).strip().lower()
        reply = str(parsed.get("reply") or "").strip()
        tool_name = parsed.get("tool")
        args = parsed.get("args") if isinstance(parsed.get("args"), dict) else {}

        if mode == "tool_call":
            if isinstance(tool_name, str) and tool_name in specs:
                if tool_name == "install_package":
                    pkg = str(args.get("package") or "").strip().lower()
                    if (not pkg or pkg in _NON_PACKAGE_WORDS or not _INSTALL_INTENT_RE.search(prompt or "")):
                        return {"mode": "chat", "tool": None, "args": {}, "reply": reply, "fallback": True}
                return {
                    "mode": "tool_call",
                    "tool": tool_name,
                    "args": args,
                    "reply": reply,
                    "fallback": False,
                }
            # Model picked an unknown or unpermitted tool -> fail safely to chat
            return {"mode": "chat", "tool": None, "args": {}, "reply": reply, "fallback": True}

        if mode == "clarify":
            return {
                "mode": "clarify",
                "tool": None,
                "args": {},
                "reply": reply or "Could you repeat what you'd like me to run or install?",
                "fallback": False,
            }

        return {"mode": "chat", "tool": None, "args": {}, "reply": reply, "fallback": False}

    except requests.exceptions.ConnectionError:
        return {
            "mode": "chat",
            "tool": None,
            "args": {},
            "reply": f"I'm unable to reach Ollama at {OLLAMA_BASE_URL}. Please start Ollama using 'ollama serve'.",
            "fallback": True,
        }
    except Exception:
        return {"mode": "chat", "tool": None, "args": {}, "reply": "", "fallback": True}


def summarize_tool_result(
    persona_id: str,
    user_prompt: str,
    tool_name: str,
    tool_result: Dict[str, Any],
    timeout: int = 25,
    model_override: Optional[str] = None,
) -> str:
    """Turn a structured tool result into a concise plain-text companion response."""
    fallback_msg = str(tool_result.get("message") or "").strip()
    if not fallback_msg:
        fallback_msg = "Done." if tool_result.get("status") == "success" else "That didn't go through."

    if _ensure_offline_safe_url():
        return fallback_msg

    pid = (persona_id or "jarvis").lower().strip()
    p = persona_manager.get_persona(pid) or persona_manager.get_persona("jarvis")
    compact_res = security_redaction.redact(json.dumps(tool_result, ensure_ascii=False))[:1400]
    wants_tamil = is_explicit_tamil_request(user_prompt)
    lang_note = (
        "The user explicitly requested Tamil; respond naturally in Tamil."
        if wants_tamil
        else "Respond in natural English (or Latin-script Tanglish only if the user wrote in Tanglish); never output Tamil script."
    )
    messages = [
        {
            "role": "system",
            "content": (
                f"{p.system_prompt}\n"
                "Summarize the tool result below naturally in 1 to 2 plain-text sentences to be read aloud. "
                f"{lang_note} "
                "Report only facts present in the tool output; never invent success if status is error."
            ),
        },
        {
            "role": "user",
            "content": f"User asked: {user_prompt}\nTool '{tool_name}' returned: {compact_res}",
        },
    ]

    guard = compute_resource_guardrails()
    model = select_runtime_llm_model(model_override or DEFAULT_MODEL, guard, fast_call=True)
    try:
        resp = requests.post(
            OLLAMA_CHAT_URL,
            json={
                "model": model,
                "messages": messages,
                "stream": False,
                "keep_alive": guard["keep_alive"],
                "options": _gpu_ollama_options(guard, {"num_predict": min(95, guard["max_predict"]), "temperature": 0.4, "num_ctx": guard["num_ctx"]}),
            },
            timeout=timeout,
        )
        if resp.status_code == 200:
            text = resp.json().get("message", {}).get("content", "").strip()
            if text:
                return text
    except Exception:
        pass
    return fallback_msg


def respond_with_tools(
    persona_id: str,
    prompt: str,
    confirm_cb: Optional[Callable[[str, str, Dict[str, Any]], bool]] = None,
    model_override: Optional[str] = None,
) -> Dict[str, Any]:
    """Full Stage 1 turn handler: decide chat vs. tool_call, execute safely, and record isolated memory."""
    pid = (persona_id or "jarvis").lower().strip()
    decision = decide_action(pid, prompt, model_override=model_override)

    if decision["mode"] == "tool_call" and decision["tool"]:
        tool_res = tool_registry.execute_tool(pid, decision["tool"], decision["args"], confirm_cb=confirm_cb)
        reply = summarize_tool_result(pid, prompt, decision["tool"], tool_res, model_override=model_override)
        memory_manager.add_turn(pid, "user", prompt)
        memory_manager.add_turn(pid, "assistant", reply)
        return {
            "mode": "tool_call",
            "tool": decision["tool"],
            "args": decision["args"],
            "tool_result": tool_res,
            "reply": reply,
        }

    reply = decision.get("reply") or ""
    if decision.get("fallback") and not reply:
        reply = generate_chat(pid, prompt, model_override=model_override)
        return {"mode": "chat", "tool": None, "args": {}, "tool_result": None, "reply": reply}

    memory_manager.add_turn(pid, "user", prompt)
    memory_manager.add_turn(pid, "assistant", reply)
    return {"mode": decision["mode"], "tool": None, "args": {}, "tool_result": None, "reply": reply}

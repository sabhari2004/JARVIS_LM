"""
ollama_service.py
Shared Local Ollama Inference Engine for JARVIS Multi-Persona Platform.
Provides isolated multi-turn chat generation over one shared local Ollama model (llama3.2:3b).
"""

import os
import json
import requests
from typing import Dict, Any, List, Optional, Callable

import persona_manager
import memory_manager

OLLAMA_BASE_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
OLLAMA_CHAT_URL = f"{OLLAMA_BASE_URL}/api/chat"
OLLAMA_TAGS_URL = f"{OLLAMA_BASE_URL}/api/tags"
DEFAULT_MODEL = os.environ.get("JARVIS_LLM", "llama3.2:3b")


def check_ollama_status(model_name: str = DEFAULT_MODEL) -> Dict[str, Any]:
    """Check connectivity to local Ollama daemon and verify model availability."""
    try:
        r = requests.get(OLLAMA_TAGS_URL, timeout=3)
        if r.status_code == 200:
            data = r.json()
            models = [m.get("name", "") for m in data.get("models", [])]
            # Match either exact tag or base name
            has_model = any(
                m == model_name or m.startswith(f"{model_name}:") or model_name.startswith(f"{m}:")
                for m in models
            )
            return {
                "running": True,
                "installed_models": models,
                "target_model": model_name,
                "model_available": has_model,
                "error": None if has_model else f"Model '{model_name}' is not loaded. Run: ollama run {model_name}"
            }
        return {
            "running": False,
            "installed_models": [],
            "target_model": model_name,
            "model_available": False,
            "error": f"Ollama returned HTTP status {r.status_code}"
        }
    except Exception as e:
        return {
            "running": False,
            "installed_models": [],
            "target_model": model_name,
            "model_available": False,
            "error": "Local Ollama server is offline. Please start it with: ollama serve"
        }


def build_messages(persona_id: str, current_prompt: str, max_history: int = 12) -> List[Dict[str, str]]:
    """
    Construct model context with strict persona isolation:
    1. Persona system prompt with specific personality instructions.
    2. Private facts belonging exclusively to this persona.
    3. Shared user facts (if permitted).
    4. Relevant recent turns from this persona's isolated conversation history.
    5. Current user input.
    """
    p = persona_manager.get_persona(persona_id)
    if not p:
        p = persona_manager.get_persona("jarvis")

    system_content = p.system_prompt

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
    model = model_override or DEFAULT_MODEL
    p = persona_manager.get_persona(persona_id)
    num_predict = p.max_tokens if p else 180
    temperature = p.temperature if p else 0.6

    messages = build_messages(persona_id, prompt)

    payload = {
        "model": model,
        "messages": messages,
        "stream": stream_chunk_cb is not None,
        "keep_alive": "30m",
        "options": {
            "num_predict": num_predict,
            "temperature": temperature
        }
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

"""
network_permission.py
Offline-First Internet Permission Manager for JARVIS Multi-Persona Platform.
Enforces default-offline posture. Any external network operation requires explicit,
action-specific user authorization.
"""

import os
import time
import uuid
import threading
from urllib.parse import urlparse
from typing import Dict, Any, Optional, Callable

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
AUDIT_LOG = os.path.join(CONFIG_DIR, "audit.log")

_offline_lock = True  # Strict offline by default
_pending_requests: Dict[str, Dict[str, Any]] = {}
_session_approvals: set = set()
_lock = threading.RLock()


def _session_scope_key(action: str, destination: str) -> tuple:
    act = (action or "").strip().upper()
    dest = (destination or "").strip()
    try:
        parsed = urlparse(dest)
        if parsed.scheme in ("http", "https") and parsed.hostname:
            return (act, parsed.hostname.lower())
    except Exception:
        pass
    return (act, dest.lower())


def is_session_approved(action: str, destination: str) -> bool:
    """Return True if this action + destination host/scope was approved for the current session."""
    key = _session_scope_key(action, destination)
    with _lock:
        return key in _session_approvals


def grant_session_approval(action: str, destination: str) -> None:
    """Remember approval for this action + destination host/scope for the current session."""
    key = _session_scope_key(action, destination)
    with _lock:
        _session_approvals.add(key)
    _log_audit("NETWORK_PERM_SESSION_GRANTED", f"Action={key[0]} Scope={key[1]}")


def clear_session_approvals() -> None:
    """Clear all remembered network approvals for the current session."""
    with _lock:
        _session_approvals.clear()
    _log_audit("NETWORK_PERM_SESSION_CLEARED", "Cleared all session network approvals")


def get_session_approvals() -> list:
    """Return sorted list of active session-approved (action, scope) pairs."""
    with _lock:
        return [{"action": k[0], "scope": k[1]} for k in sorted(_session_approvals)]


def is_offline_mode() -> bool:
    """Return whether platform is operating in strict offline mode."""
    return _offline_lock


def is_local_url(url: str) -> bool:
    """Return True if URL targets only local loopback addresses."""
    try:
        parsed = urlparse((url or "").strip())
        if parsed.scheme not in ("http", "https"):
            return False
        host = (parsed.hostname or "").lower()
        return host in ("localhost", "127.0.0.1", "::1")
    except Exception:
        return False


def set_offline_lock(enabled: bool) -> None:
    """Toggle manual offline lock state."""
    global _offline_lock
    with _lock:
        _offline_lock = enabled
        _log_audit("OFFLINE_LOCK_TOGGLE", f"Offline lock set to {enabled}")


def request_network_access(
    action: str,
    destination: str,
    data_summary: str,
    window: Any = None,
    timeout_sec: float = 30.0
) -> bool:
    """
    Request explicit user permission for a single outbound network action,
    or return True immediately if approved for the current session.
    Blocks until approved/denied or times out.
    """
    if is_session_approved(action, destination):
        scope = _session_scope_key(action, destination)
        _log_audit("NETWORK_PERM_SESSION_HIT", f"Action={scope[0]} Scope={scope[1]} Dest={destination}")
        return True

    req_id = str(uuid.uuid4())[:8]
    event = threading.Event()
    req_data = {
        "id": req_id,
        "action": action,
        "destination": destination,
        "data_summary": data_summary,
        "timestamp": time.time(),
        "allowed": False,
        "remember_session": False,
        "event": event
    }

    with _lock:
        _pending_requests[req_id] = req_data

    _log_audit("NETWORK_PERM_REQUESTED", f"ID={req_id} Action={action} Dest={destination} Data={data_summary}")

    # Prompt user through UI if window object available
    if window is not None:
        try:
            title = f"APPROVE INTERNET ACCESS? [{action.upper()}]"
            detail = (
                f"Destination: {destination}\n"
                f"Data to transmit: {data_summary}\n\n"
                "Click Allow for this request, or Allow for Session to remember this host."
            )
            # Support both existing showPermission and custom persona permission modals
            eval_js = (
                f"if (typeof showPermission === 'function') {{ showPermission('{req_id}', {repr(title)}, {repr(detail)}, null, true); }}"
                f"else if (typeof window.showEdithPermission === 'function') {{ window.showEdithPermission('{req_id}', {repr(action)}, {repr(destination)}, {repr(detail)}); }}"
            )
            window.evaluate_js(eval_js)
        except Exception as e:
            print(f"[NetworkPermission] UI prompt error: {e}")

    # Wait for explicit user decision
    finished = event.wait(timeout=timeout_sec)

    with _lock:
        res = _pending_requests.pop(req_id, None)

    if not finished:
        _log_audit("NETWORK_PERM_TIMEOUT", f"ID={req_id} Action={action} (denied by timeout)")
        if window is not None:
            try:
                window.evaluate_js("if (typeof hidePermission === 'function') hidePermission();")
            except Exception:
                pass
        return False

    allowed = bool(res.get("allowed", False)) if res else False
    if allowed and res and res.get("remember_session"):
        grant_session_approval(action, destination)
    _log_audit("NETWORK_PERM_DECISION", f"ID={req_id} Action={action} Allowed={allowed}")
    return allowed


def resolve_permission_request(req_id: str, allowed: bool, remember_session: bool = False) -> bool:
    """Called by UI pywebview bridge when user clicks Allow, Allow for Session, or Deny."""
    with _lock:
        req = _pending_requests.get(req_id)
        if req:
            req["allowed"] = bool(allowed)
            req["remember_session"] = bool(allowed and remember_session)
            req["event"].set()
            return True
    return False


def get_pending_requests() -> list:
    """Return list of active pending permission requests for EDITH security dashboard."""
    with _lock:
        return [
            {
                "id": r["id"],
                "action": r["action"],
                "destination": r["destination"],
                "data_summary": r["data_summary"],
                "timestamp": r["timestamp"]
            }
            for r in _pending_requests.values()
        ]


def _log_audit(event_type: str, details: str) -> None:
    """Append structured entry to local audit log."""
    try:
        os.makedirs(CONFIG_DIR, exist_ok=True)
        t_str = time.strftime("%Y-%m-%d %H:%M:%S")
        entry = f"[{t_str}] [{event_type}] {details}\n"
        with open(AUDIT_LOG, "a", encoding="utf-8") as f:
            f.write(entry)
    except Exception as e:
        print(f"[NetworkPermission] Audit logging failed: {e}")

"""
tool_registry.py
Controlled Role-Based Tool Registry for JARVIS Multi-Persona Platform.
Enforces strict persona-level permissions, input validation, and real system telemetry.
"""

import os
import re
import sys
import html as _html
import json
import time
import shlex
import shutil
import difflib
import subprocess
import urllib.parse
import psutil
import requests
from typing import Dict, Any, List, Optional, Callable, Tuple

import persona_manager
import memory_manager
import network_permission
import security_redaction

CONFIG_DIR = persona_manager.get_config_dir()
TASKS_FILE = os.path.join(CONFIG_DIR, "tasks.json")
NOTES_DIR = os.path.join(CONFIG_DIR, "notes")
REPO_DIR = os.path.dirname(os.path.abspath(__file__))


# ---------------------------------------------------------------- Productivity Tools (FRIDAY) ----
def tool_task_manager(action: str, text: str = "", task_id: int = -1) -> Dict[str, Any]:
    """Manage tasks and to-dos for FRIDAY productivity deck."""
    os.makedirs(CONFIG_DIR, exist_ok=True)
    tasks = []
    if os.path.exists(TASKS_FILE):
        try:
            with open(TASKS_FILE, "r", encoding="utf-8") as f:
                tasks = json.load(f)
        except Exception:
            tasks = []

    if action == "add" and text:
        item = {
            "id": int(time.time() * 1000) % 100000,
            "text": text.strip(),
            "completed": False,
            "created_at": time.strftime("%Y-%m-%d %H:%M")
        }
        tasks.append(item)
        with open(TASKS_FILE, "w", encoding="utf-8") as f:
            json.dump(tasks, f, indent=2)
        return {"status": "success", "message": f"Task added: {text}", "task": item, "tasks": tasks}

    elif action == "complete" and task_id >= 0:
        found = False
        for t in tasks:
            if t.get("id") == task_id:
                t["completed"] = True
                found = True
                break
        if found:
            with open(TASKS_FILE, "w", encoding="utf-8") as f:
                json.dump(tasks, f, indent=2)
            return {"status": "success", "message": f"Task #{task_id} completed.", "tasks": tasks}
        return {"status": "error", "message": f"Task #{task_id} not found.", "tasks": tasks}

    elif action == "list":
        return {"status": "success", "tasks": tasks}

    return {"status": "error", "message": f"Unknown action '{action}'", "tasks": tasks}


def _safe_note_path(title: str) -> Optional[str]:
    safe_name = "".join(c for c in title if c.isalnum() or c in (" ", "_", "-")).strip().replace(" ", "_")
    if not safe_name:
        return None
    return os.path.join(NOTES_DIR, f"{safe_name}.txt")


def tool_note_taker(action: str, title: str = "", content: str = "") -> Dict[str, Any]:
    """Store and retrieve local notes for FRIDAY."""
    os.makedirs(NOTES_DIR, exist_ok=True)
    if action == "save" and title:
        path = _safe_note_path(title)
        if not path:
            return {"status": "error", "message": "Note title must include letters or numbers."}
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
        return {"status": "success", "message": f"Note '{title}' saved."}

    elif action == "list":
        notes = []
        for fname in os.listdir(NOTES_DIR):
            if fname.endswith(".txt"):
                notes.append(fname[:-4].replace("_", " "))
        return {"status": "success", "notes": notes}

    elif action == "read" and title:
        path = _safe_note_path(title)
        if not path:
            return {"status": "error", "message": "Note title must include letters or numbers."}
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                text = f.read()
            return {"status": "success", "title": title, "content": text}
        return {"status": "error", "message": f"Note '{title}' not found."}

    return {"status": "error", "message": f"Unknown note action '{action}'"}


_WRITE_BLOCKED_PREFIXES = (
    "/dev/", "/proc/", "/sys/", "/etc/", "/boot/", "/usr/", "/bin/", "/sbin/", "/lib/", "/var/", "/root/",
)


def _default_document_path(base_dir: str, stem: str = "jarvis_document", ext: str = ".txt") -> str:
    os.makedirs(base_dir, exist_ok=True)
    cand = os.path.join(base_dir, f"{stem}{ext}")
    if not os.path.exists(cand):
        return cand
    idx = 2
    while os.path.exists(os.path.join(base_dir, f"{stem}_{idx}{ext}")):
        idx += 1
    return os.path.join(base_dir, f"{stem}_{idx}{ext}")


def _is_protected_write_path(real_path: str) -> bool:
    if any(real_path == p.rstrip("/") or real_path.startswith(p) for p in _WRITE_BLOCKED_PREFIXES):
        return True
    home = os.path.realpath(os.path.expanduser("~"))
    if real_path == home or real_path.startswith(home + os.sep):
        rel = os.path.relpath(real_path, home)
        if any(part.startswith(".") and part != "." for part in rel.split(os.sep)):
            return True
    return False


def tool_write_file(
    filepath: str = "",
    content: str = "",
    filename: str = "",
    mode: str = "overwrite",
) -> Dict[str, Any]:
    """Create or write a UTF-8 text file/document on disk at a safe user or workspace path."""
    docs_dir = os.path.expanduser("~/Documents")
    if not os.path.isdir(docs_dir):
        docs_dir = REPO_DIR

    raw_target = (filepath or "").strip() or (filename or "").strip()
    if not raw_target:
        target_path = os.path.realpath(_default_document_path(docs_dir))
    else:
        expanded = os.path.expanduser(raw_target)
        if os.path.isabs(expanded):
            target_path = os.path.realpath(expanded)
        elif "/" in raw_target or "\\" in raw_target:
            target_path = os.path.realpath(os.path.join(os.path.expanduser("~"), raw_target.lstrip("/\\")))
        else:
            clean_name = "".join(c for c in raw_target if c.isalnum() or c in (" ", "_", "-", ".")).strip().replace(" ", "_")
            if not clean_name:
                return {"status": "error", "error_code": "INVALID_ARGS", "message": "Filename must contain letters or numbers."}
            if "." not in clean_name:
                clean_name += ".txt"
            target_path = os.path.realpath(os.path.join(docs_dir, clean_name))

    if _is_protected_write_path(target_path):
        return {
            "status": "error",
            "error_code": "PROTECTED_PATH",
            "message": f"Refusing to write to protected or hidden system path '{target_path}'.",
        }

    home = os.path.realpath(os.path.expanduser("~"))
    if not (target_path.startswith(home + os.sep) or target_path.startswith("/tmp/")):
        return {
            "status": "error",
            "error_code": "PROTECTED_PATH",
            "message": f"Refusing to write outside home/tmp directories: '{target_path}'.",
        }

    text = "" if content is None else str(content)
    open_mode = "a" if (mode or "overwrite").lower() == "append" else "w"
    try:
        os.makedirs(os.path.dirname(target_path), exist_ok=True)
        with open(target_path, open_mode, encoding="utf-8") as f:
            if open_mode == "a" and os.path.getsize(target_path) > 0 and text and not text.startswith("\n"):
                f.write("\n")
            f.write(text)
        return {
            "status": "success",
            "filepath": target_path,
            "filename": os.path.basename(target_path),
            "bytes_written": len(text.encode("utf-8")),
            "message": f"Created and wrote file at {target_path}.",
        }
    except Exception as e:
        return {
            "status": "error",
            "error_code": "WRITE_FAILED",
            "message": f"Could not write file '{target_path}': {e}",
        }


# ---------------------------------------------------------------- Developer Tools (KAREN) ----
def tool_read_code_file(filepath: str, max_lines: int = 120) -> Dict[str, Any]:
    """Read a local source code file for inspection in KAREN's workbench."""
    p = os.path.realpath(os.path.expanduser(filepath))
    if p.startswith(("/dev/", "/proc/", "/sys/")):
        return {"status": "error", "message": f"Refusing to read system pseudo-file '{filepath}'."}
    if not os.path.exists(p) or not os.path.isfile(p):
        return {"status": "error", "message": f"File '{filepath}' does not exist or is not a regular file."}

    try:
        lines: List[str] = []
        total_lines = 0
        with open(p, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                total_lines += 1
                if len(lines) < max_lines:
                    lines.append(line)
        return {
            "status": "success",
            "filepath": p,
            "filename": os.path.basename(p),
            "lines": lines,
            "total_lines": total_lines,
            "truncated": total_lines > max_lines
        }
    except Exception as e:
        return {"status": "error", "message": f"Could not read file: {e}"}


def tool_check_syntax(filepath: str) -> Dict[str, Any]:
    """Run real Python syntax compilation check (py_compile) for KAREN."""
    p = os.path.expanduser(filepath)
    if not os.path.exists(p):
        return {"status": "error", "message": f"File '{filepath}' not found."}
    if not p.endswith(".py"):
        return {"status": "error", "message": "Syntax check currently supports Python (.py) files."}

    try:
        res = subprocess.run(
            [sys.executable, "-m", "py_compile", p],
            capture_output=True,
            text=True,
            timeout=10
        )
        if res.returncode == 0:
            return {
                "status": "success",
                "valid": True,
                "message": f"Syntax OK: {os.path.basename(p)} compiles with zero errors.",
                "filepath": p
            }
        else:
            return {
                "status": "success",
                "valid": False,
                "error": res.stderr.strip() or res.stdout.strip(),
                "message": f"Syntax Error detected in {os.path.basename(p)}",
                "filepath": p
            }
    except Exception as e:
        return {"status": "error", "message": f"Syntax verification failed: {e}"}


def tool_git_status(repo_dir: str = "/home/sabhari/JARVIS") -> Dict[str, Any]:
    """Return real git branch and diff status for KAREN."""
    try:
        branch = subprocess.check_output(
            ["git", "-C", repo_dir, "rev-parse", "--abbrev-ref", "HEAD"],
            text=True, timeout=5
        ).strip()
        status_out = subprocess.check_output(
            ["git", "-C", repo_dir, "status", "--short"],
            text=True, timeout=5
        ).strip()
        last_commit = subprocess.check_output(
            ["git", "-C", repo_dir, "log", "-n", "1", "--oneline"],
            text=True, timeout=5
        ).strip()
        return {
            "status": "success",
            "branch": branch,
            "last_commit": last_commit,
            "changes": status_out.splitlines() if status_out else [],
            "clean": len(status_out) == 0
        }
    except Exception as e:
        return {"status": "error", "message": f"Git inspection failed: {e}"}


def tool_inspect_directory(dirpath: str = "/home/sabhari/JARVIS", max_entries: int = 40) -> Dict[str, Any]:
    """Safely list files and subdirectories inside an allowed local workspace folder for KAREN."""
    target = os.path.realpath(os.path.expanduser(dirpath or REPO_DIR))
    if not os.path.isdir(target):
        return {"status": "error", "error_code": "NOT_FOUND", "message": f"Directory not found: {dirpath}"}
    limit = max(1, min(int(max_entries or 40), 200))
    items = []
    for entry in sorted(os.listdir(target))[:limit]:
        full = os.path.join(target, entry)
        items.append({"name": entry, "type": "dir" if os.path.isdir(full) else "file"})
    return {
        "status": "success",
        "directory": target,
        "count": len(items),
        "entries": items,
        "message": f"Listed {len(items)} items in {os.path.basename(target) or target}.",
    }


def tool_read_log(log_path: str = "", max_lines: int = 30) -> Dict[str, Any]:
    """Read tail lines of a local audit/application log file safely."""
    target = os.path.realpath(os.path.expanduser(log_path)) if (log_path or "").strip() else network_permission.AUDIT_LOG
    if not os.path.exists(target) or not os.path.isfile(target):
        return {"status": "success", "path": target, "lines": [], "message": "Log file is empty or not created yet."}
    limit = max(1, min(int(max_lines or 30), 200))
    with open(target, "r", encoding="utf-8", errors="replace") as f:
        lines = [line.rstrip("\n") for line in f.readlines()[-limit:]]
    return {"status": "success", "path": target, "lines": lines, "message": f"Read {len(lines)} lines from {os.path.basename(target)}."}


def tool_system_diagnostic() -> Dict[str, Any]:
    """Run a non-destructive Python/Ollama/voice diagnostic check for KAREN."""
    vitals = tool_system_vitals()
    git_res = tool_git_status(REPO_DIR)
    piper_found = bool(shutil.which("piper") or os.path.exists("/home/sabhari/JARVIS/venv/bin/piper"))
    return {
        "status": "success",
        "python": sys.version.split()[0],
        "git_branch": git_res.get("branch", "unknown"),
        "git_clean": git_res.get("clean"),
        "ram_percent": vitals.get("ram_percent"),
        "cpu_percent": vitals.get("cpu_percent"),
        "piper_available": piper_found,
        "offline_lock": network_permission.is_offline_mode(),
        "message": (
            f"Diagnostics OK: Python {sys.version.split()[0]}, RAM {vitals.get('ram_percent')}%, "
            f"CPU {vitals.get('cpu_percent')}%, branch {git_res.get('branch', 'unknown')}, "
            f"Piper {'ready' if piper_found else 'missing'}."
        ),
    }


def tool_network_status() -> Dict[str, Any]:
    """Report current offline-lock posture and remembered session approvals for EDITH."""
    offline = network_permission.is_offline_mode()
    approvals = network_permission.get_session_approvals()
    return {
        "status": "success",
        "offline_lock": offline,
        "session_approvals": approvals,
        "message": f"Network lock is {'ENABLED (strict offline)' if offline else 'UNLOCKED'}; {len(approvals)} session approvals active.",
    }


def tool_permission_review() -> Dict[str, Any]:
    """Summarize recent permission audit events and active session approvals for EDITH."""
    audit = tool_security_audit(max_lines=15)
    approvals = network_permission.get_session_approvals()
    return {
        "status": "success",
        "offline_lock": network_permission.is_offline_mode(),
        "session_approvals": approvals,
        "recent_events": audit.get("entries", []),
        "message": f"Reviewed {len(audit.get('entries', []))} audit events and {len(approvals)} session approvals.",
    }


# ---------------------------------------------------------------- Security & Systems (EDITH) ----
def tool_system_vitals() -> Dict[str, Any]:
    """Return genuine, accurate Linux hardware and system vitals for EDITH."""
    cpu_pct = psutil.cpu_percent(interval=None)
    cpu_count = psutil.cpu_count(logical=True)
    mem = psutil.virtual_memory()
    disk = psutil.disk_usage("/")

    # Battery if laptop
    batt_pct = None
    power_plugged = None
    try:
        b = psutil.sensors_battery()
        if b:
            batt_pct = round(b.percent, 1)
            power_plugged = b.power_plugged
    except Exception:
        pass

    # GPU check via nvidia-smi if available
    gpu_info = None
    vram_free_mb = None
    try:
        smi = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.used,utilization.gpu,memory.free", "--format=csv,noheader,nounits"],
            text=True, timeout=3
        ).strip()
        parts = [p.strip() for p in smi.splitlines()[0].split(",")]
        if len(parts) >= 4:
            gpu_info = {
                "name": parts[0],
                "mem_total_mb": float(parts[1]),
                "mem_used_mb": float(parts[2]),
                "util_pct": float(parts[3])
            }
            if len(parts) >= 5:
                vram_free_mb = float(parts[4])
                gpu_info["mem_free_mb"] = vram_free_mb
    except Exception:
        pass

    ram_avail_gb = round(mem.available / (1024**3), 2)
    pressure = "normal"
    if mem.percent >= 90.0 or ram_avail_gb < 1.0 or (vram_free_mb is not None and vram_free_mb < 900.0):
        pressure = "critical"
    elif mem.percent >= 80.0 or ram_avail_gb < 1.8 or (vram_free_mb is not None and vram_free_mb < 1600.0):
        pressure = "elevated"

    return {
        "status": "success",
        "cpu_percent": cpu_pct,
        "cpu_count": cpu_count,
        "ram_total_gb": round(mem.total / (1024**3), 2),
        "ram_used_gb": round(mem.used / (1024**3), 2),
        "ram_available_gb": ram_avail_gb,
        "ram_percent": mem.percent,
        "disk_total_gb": round(disk.total / (1024**3), 2),
        "disk_used_gb": round(disk.used / (1024**3), 2),
        "disk_percent": disk.percent,
        "battery_percent": batt_pct,
        "power_plugged": power_plugged,
        "gpu": gpu_info,
        "pressure_level": pressure,
        "offline_mode": network_permission.is_offline_mode(),
        "timestamp": time.strftime("%H:%M:%S")
    }


def tool_security_audit(max_lines: int = 25) -> Dict[str, Any]:
    """Read the real tamper-evident local audit log for EDITH."""
    audit_file = network_permission.AUDIT_LOG
    if not os.path.exists(audit_file):
        return {"status": "success", "events": []}
    try:
        with open(audit_file, "r", encoding="utf-8") as f:
            lines = f.readlines()
        recent = [line.strip() for line in lines[-max_lines:] if line.strip()]
        return {"status": "success", "events": recent, "total_events": len(lines)}
    except Exception as e:
        return {"status": "error", "message": f"Could not read audit log: {e}"}


# ---------------------------------------------------------------- Command & Package Execution ----
_BLOCKED_CMD_PATTERNS = [
    r"\bsudo\b",
    r"\bsu\s",
    r"\bmkfs",
    r"\bdd\s+if=",
    r":\(\)\s*\{",
    r"\b(shutdown|reboot|poweroff|halt)\b",
    r">\s*/dev/sd",
    r"chmod\s+-R\s+7?77\s+/",
    r"curl[^|]*\|\s*(ba)?sh",
    r"wget[^|]*\|\s*(ba)?sh",
    r"/etc/(passwd|shadow|sudoers)",
    r"\brm\s+(-\w*\s+)*-\w*[rf]\w*\s+(-\w+\s+)*(/|~|\$HOME|\*|/etc|/usr|/bin|/boot|/lib|/var)(\s|$)",
]

_SYSTEM_RISKY_RE = re.compile(
    r"\b(apt|apt-get|dpkg|flatpak|snap|systemctl|service|pkexec|ufw|iptables|"
    r"chmod|chown|rm|rmdir|mv|kill|pkill|killall|pip3?|npm|yarn|pnpm)\b",
    re.I,
)
_SHELL_META_RE = re.compile(r"[;&|`$<>]")
_READ_ONLY_SINGLE_CMDS = {
    "ls", "pwd", "whoami", "id", "uname", "date", "uptime", "free", "df",
    "du", "which", "whereis", "cat", "head", "tail", "wc", "ps", "pgrep",
    "lsblk", "lscpu", "nvidia-smi",
}
_READ_ONLY_PREFIXES = (
    "git status", "git log", "git diff", "git branch",
    "pip list", "pip show", "pip3 list", "pip3 show",
    "apt list", "apt-cache search", "apt-cache show", "dpkg -l",
    "python --version", "python3 --version", "node --version",
    "ollama list", "ollama ps",
)
_PACKAGE_NAME_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._+\-\[\]=<>~!,]*$")

_PIP_PACKAGE_ALIASES = {
    "pytorch": "torch",
    "cv2": "opencv-python",
    "opencv": "opencv-python",
    "sklearn": "scikit-learn",
    "scikit-learn": "scikit-learn",
    "pil": "pillow",
    "yaml": "pyyaml",
    "bs4": "beautifulsoup4",
    "dotenv": "python-dotenv",
}

_APT_PACKAGE_ALIASES = {
    "node": "nodejs",
    "python": "python3",
    "pip": "python3-pip",
    "docker": "docker.io",
}

_STDLIB_MODULES = {
    "os", "sys", "json", "re", "time", "math", "random", "datetime",
    "pathlib", "subprocess", "threading", "sqlite3", "unittest", "typing",
    "urllib", "http", "shutil", "glob", "collections", "itertools", "functools",
}

_BLOCKED_DUMMY_PACKAGES = {
    "none", "null", "package", "packages", "software", "tool", "tools",
    "dummy", "test", "example", "foo", "bar", "jarvis", "ai", "assistant",
    "learning", "speed", "faster", "improve", "update", "upgrade",
}


def classify_command_risk(command: str) -> Dict[str, Any]:
    """Classify a shell command into blocked, read_only, user_mutating, or system_risky."""
    cmd = (command or "").strip()
    if not cmd:
        return {
            "tier": "blocked",
            "requires_confirmation": False,
            "requires_privilege": False,
            "reason": "Empty command.",
        }

    for pat in _BLOCKED_CMD_PATTERNS:
        if re.search(pat, cmd, re.I):
            return {
                "tier": "blocked",
                "requires_confirmation": False,
                "requires_privilege": False,
                "reason": "Blocked dangerous or raw-sudo command pattern.",
            }

    if not _SHELL_META_RE.search(cmd):
        try:
            tokens = shlex.split(cmd)
        except ValueError:
            tokens = cmd.split()
        norm_cmd = " ".join(tokens).lower()
        base = os.path.basename(tokens[0]).lower() if tokens else ""
        has_mutating_flag = any(t in ("-exec", "-delete", "--in-place", "-i") for t in tokens[1:])
        if not has_mutating_flag and (
            base in _READ_ONLY_SINGLE_CMDS
            or any(norm_cmd == p or norm_cmd.startswith(p + " ") for p in _READ_ONLY_PREFIXES)
        ):
            return {
                "tier": "read_only",
                "requires_confirmation": False,
                "requires_privilege": False,
                "reason": "Safe read-only inspection command.",
            }

    if _SYSTEM_RISKY_RE.search(cmd) or _SHELL_META_RE.search(cmd):
        # Project-local pip install is user_mutating rather than system-wide, still requires confirmation.
        if re.match(r"^(?:[\S]*/)?pip3?\s+install\b", cmd, re.I) and not _SHELL_META_RE.search(cmd):
            return {
                "tier": "user_mutating",
                "requires_confirmation": True,
                "requires_privilege": False,
                "reason": "Installs Python package(s) in user/venv environment.",
            }
        return {
            "tier": "system_risky",
            "requires_confirmation": True,
            "requires_privilege": bool(re.search(r"\bpkexec\b", cmd, re.I)),
            "reason": "Modifies system packages, services, files, or uses shell operators.",
        }

    return {
        "tier": "user_mutating",
        "requires_confirmation": True,
        "requires_privilege": False,
        "reason": "May modify local files or user workspace state.",
    }


def _resolve_venv_python() -> str:
    venv_py = os.path.join(REPO_DIR, "venv", "bin", "python")
    if os.path.exists(venv_py) and os.access(venv_py, os.X_OK):
        return venv_py
    return sys.executable


def _invoke_confirm(
    confirm_cb: Callable[[str, str, Dict[str, Any]], Any],
    title: str,
    detail: str,
    risk: Dict[str, Any],
) -> tuple[bool, Optional[str]]:
    """Invoke confirmation callback supporting bool, (bool, edited_str), or dict responses."""
    res = confirm_cb(title, detail, risk)
    if isinstance(res, dict):
        return bool(res.get("allowed", False)), res.get("edited")
    if isinstance(res, tuple):
        allowed = bool(res[0]) if len(res) >= 1 else False
        edited = res[1] if len(res) >= 2 else None
        return allowed, edited
    return bool(res), None


def _resolve_package_spec(package: str, manager: str) -> tuple[Optional[str], Optional[str], Optional[Dict[str, Any]]]:
    """Validate and alias-map package name for pip/apt. Returns (pkg, alias_note, error_dict)."""
    raw_pkg = (package or "").strip()
    mgr = (manager or "pip").strip().lower()
    if not raw_pkg or not _PACKAGE_NAME_RE.match(raw_pkg):
        return None, None, {
            "status": "error",
            "error_code": "INVALID_ARGS",
            "message": f"Invalid package specification '{package}'.",
        }
    if mgr not in ("pip", "apt"):
        return None, None, {
            "status": "error",
            "error_code": "INVALID_ARGS",
            "message": f"Unsupported package manager '{manager}'. Use 'pip' or 'apt'.",
        }
    pkg_key = raw_pkg.lower()
    if pkg_key in _BLOCKED_DUMMY_PACKAGES:
        return None, None, {
            "status": "error",
            "error_code": "INVALID_ARGS",
            "message": f"'{raw_pkg}' is not a valid installable package name.",
        }
    if mgr == "pip" and pkg_key in _STDLIB_MODULES:
        return None, None, {
            "status": "error",
            "error_code": "INVALID_ARGS",
            "message": f"'{raw_pkg}' is a built-in Python standard library module and does not need pip installation.",
        }

    alias_note = None
    pkg = raw_pkg
    if mgr == "pip" and pkg_key in _PIP_PACKAGE_ALIASES:
        mapped = _PIP_PACKAGE_ALIASES[pkg_key]
        if mapped != raw_pkg:
            pkg = mapped
            alias_note = f"Mapped alias '{raw_pkg}' to '{pkg}'."
    elif mgr == "apt" and pkg_key in _APT_PACKAGE_ALIASES:
        mapped = _APT_PACKAGE_ALIASES[pkg_key]
        if mapped != raw_pkg:
            pkg = mapped
            alias_note = f"Mapped alias '{raw_pkg}' to '{pkg}'."
    return pkg, alias_note, None


def _build_install_argv(pkg: str, mgr: str) -> tuple[List[str], Dict[str, Any], str]:
    if mgr == "apt":
        argv = ["pkexec", "apt-get", "install", "-y", pkg]
        risk = {
            "tier": "system_risky",
            "requires_confirmation": True,
            "requires_privilege": True,
            "reason": "System-wide Linux Mint package install via pkexec apt-get (downloads from APT).",
        }
        return argv, risk, "CONFIRM SYSTEM PACKAGE INSTALL?"

    py_bin = _resolve_venv_python()
    if py_bin != sys.executable or os.environ.get("VIRTUAL_ENV"):
        argv = [py_bin, "-m", "pip", "install", pkg]
    else:
        argv = [py_bin, "-m", "pip", "install", "--user", pkg]
    risk = {
        "tier": "user_mutating",
        "requires_confirmation": True,
        "requires_privilege": False,
        "reason": "Installs Python package into project/user environment (downloads from PyPI).",
    }
    return argv, risk, "CONFIRM PYTHON PACKAGE INSTALL?"


def tool_run_command(
    command: str,
    cwd: str = REPO_DIR,
    _confirm_cb: Optional[Callable[[str, str, Dict[str, Any]], Any]] = None,
) -> Dict[str, Any]:
    """Execute a user-requested Linux command with tiered risk gating and editable confirmation."""
    cmd = (command or "").strip()
    if cmd.lower() in ("new terminal", "open terminal", "open new terminal", "open browser"):
        return {
            "status": "error",
            "error_code": "INVALID_ARGS",
            "command": cmd,
            "message": f"'{cmd}' is a desktop app action, not a shell binary.",
        }
    risk = classify_command_risk(cmd)
    if risk["tier"] == "blocked":
        return {
            "status": "error",
            "error_code": "BLOCKED_COMMAND",
            "risk": risk,
            "message": f"Command blocked for system safety: {risk['reason']}",
        }

    if risk["requires_confirmation"]:
        if _confirm_cb is None:
            return {
                "status": "error",
                "error_code": "CONFIRMATION_REQUIRED",
                "risk": risk,
                "command": cmd,
                "message": "Explicit user click confirmation is required before running this command.",
            }
        risk_for_ui = dict(risk)
        risk_for_ui["editable_command"] = cmd
        title = "CONFIRM SYSTEM COMMAND?" if risk["tier"] == "system_risky" else "CONFIRM COMMAND?"
        detail = (
            f"Risk Tier: {risk['tier'].upper()} ({risk['reason']})\n"
            f"Working Dir: {cwd}\n\n"
            "Adjust the command below if speech was misheard, then click Allow."
        )
        allowed, edited = _invoke_confirm(_confirm_cb, title, detail, risk_for_ui)
        if not allowed:
            return {
                "status": "error",
                "error_code": "USER_DENIED",
                "risk": risk,
                "command": cmd,
                "message": "Command cancelled by user.",
            }
        if isinstance(edited, str) and edited.strip() and edited.strip() != cmd:
            cmd = edited.strip()
            risk = classify_command_risk(cmd)
            if risk["tier"] == "blocked":
                return {
                    "status": "error",
                    "error_code": "BLOCKED_COMMAND",
                    "risk": risk,
                    "command": cmd,
                    "message": f"Edited command blocked for system safety: {risk['reason']}",
                }

    work_dir = os.path.expanduser(cwd or REPO_DIR)
    if not os.path.isdir(work_dir):
        work_dir = os.path.expanduser("~")

    try:
        res = subprocess.run(
            cmd,
            shell=True,
            cwd=work_dir,
            capture_output=True,
            text=True,
            timeout=60,
            executable="/bin/bash",
        )
        output = ((res.stdout or "") + (res.stderr or "")).strip()
        return {
            "status": "success" if res.returncode == 0 else "error",
            "error_code": None if res.returncode == 0 else "COMMAND_FAILED",
            "command": cmd,
            "returncode": res.returncode,
            "risk": risk,
            "output": output[:2500],
            "message": "Command completed." if res.returncode == 0 else f"Command exited with code {res.returncode}.",
        }
    except subprocess.TimeoutExpired:
        return {
            "status": "error",
            "error_code": "TIMEOUT",
            "command": cmd,
            "risk": risk,
            "message": "Command timed out after 60 seconds.",
        }
    except Exception as e:
        return {
            "status": "error",
            "error_code": "EXECUTION_ERROR",
            "command": cmd,
            "risk": risk,
            "message": f"Command execution failed: {e}",
        }


def tool_install_package(
    package: str,
    manager: str = "pip",
    _confirm_cb: Optional[Callable[[str, str, Dict[str, Any]], Any]] = None,
) -> Dict[str, Any]:
    """Install a Python (pip) or Linux Mint system (apt via pkexec) package with editable confirmation."""
    raw_pkg = (package or "").strip()
    mgr = (manager or "pip").strip().lower()
    pkg, alias_note, err = _resolve_package_spec(raw_pkg, mgr)
    if err or pkg is None:
        return err or {"status": "error", "error_code": "INVALID_ARGS", "message": "Invalid package."}

    argv, risk, title = _build_install_argv(pkg, mgr)
    cmd_preview = " ".join(shlex.quote(a) for a in argv)
    if _confirm_cb is None:
        return {
            "status": "error",
            "error_code": "CONFIRMATION_REQUIRED",
            "risk": risk,
            "command": cmd_preview,
            "alias_note": alias_note,
            "message": "Explicit user click confirmation is required before installing packages.",
        }

    risk_for_ui = dict(risk)
    risk_for_ui["editable_command"] = cmd_preview
    alias_line = f"Note: {alias_note}\n" if alias_note else ""
    detail = (
        f"Package: {pkg} ({mgr})\n"
        f"{alias_line}"
        f"Risk Tier: {risk['tier'].upper()}\n"
        f"Effect: {risk['reason']}\n\n"
        "You can fix a misheard package name or adjust the command below before clicking Allow."
    )
    allowed, edited = _invoke_confirm(_confirm_cb, title, detail, risk_for_ui)
    if not allowed:
        return {
            "status": "error",
            "error_code": "USER_DENIED",
            "risk": risk,
            "command": cmd_preview,
            "alias_note": alias_note,
            "message": f"Installation of '{pkg}' cancelled by user.",
        }

    if isinstance(edited, str) and edited.strip() and edited.strip() != cmd_preview:
        edited_str = edited.strip()
        if " " not in edited_str and _PACKAGE_NAME_RE.match(edited_str):
            # User typed just the corrected package name into the editable preview
            pkg2, alias_note2, err2 = _resolve_package_spec(edited_str, mgr)
            if err2 or pkg2 is None:
                return err2 or {"status": "error", "error_code": "INVALID_ARGS", "message": "Invalid edited package."}
            pkg = pkg2
            alias_note = alias_note2
            argv, risk, _ = _build_install_argv(pkg, mgr)
            cmd_preview = " ".join(shlex.quote(a) for a in argv)
        else:
            edit_risk = classify_command_risk(edited_str)
            if edit_risk["tier"] == "blocked":
                return {
                    "status": "error",
                    "error_code": "BLOCKED_COMMAND",
                    "risk": edit_risk,
                    "command": edited_str,
                    "message": f"Edited command blocked for system safety: {edit_risk['reason']}",
                }
            try:
                parsed_argv = shlex.split(edited_str)
            except ValueError as e:
                return {
                    "status": "error",
                    "error_code": "INVALID_ARGS",
                    "command": edited_str,
                    "message": f"Invalid edited command syntax: {e}",
                }
            if not parsed_argv:
                return {"status": "error", "error_code": "INVALID_ARGS", "message": "Empty edited command."}
            argv = parsed_argv
            pkg = argv[-1]
            cmd_preview = edited_str

    try:
        res = subprocess.run(argv, capture_output=True, text=True, timeout=180)
        output = ((res.stdout or "") + (res.stderr or "")).strip()
        if res.returncode == 0:
            ok_msg = f"Installed '{pkg}' via {mgr}."
            if alias_note:
                ok_msg = f"{ok_msg} ({alias_note})"
        else:
            last_line = output.splitlines()[-1].strip() if output else ""
            ok_msg = f"Failed to install '{pkg}' via {mgr} (exit {res.returncode})."
            if last_line:
                ok_msg += f" {last_line[:160]}"
        return {
            "status": "success" if res.returncode == 0 else "error",
            "error_code": None if res.returncode == 0 else "INSTALL_FAILED",
            "package": pkg,
            "requested_package": raw_pkg,
            "alias_note": alias_note,
            "manager": mgr,
            "command": cmd_preview,
            "returncode": res.returncode,
            "output": output[:2500],
            "message": ok_msg,
        }
    except subprocess.TimeoutExpired:
        return {
            "status": "error",
            "error_code": "TIMEOUT",
            "package": pkg,
            "manager": mgr,
            "command": cmd_preview,
            "message": f"Package installation of '{pkg}' timed out.",
        }
    except Exception as e:
        return {
            "status": "error",
            "error_code": "EXECUTION_ERROR",
            "package": pkg,
            "manager": mgr,
            "command": cmd_preview,
            "message": f"Package installation failed: {e}",
        }


SITE_ALIASES: Dict[str, str] = {
    "chatgpt": "https://chatgpt.com",
    "chat gpt": "https://chatgpt.com",
    "chatgbt": "https://chatgpt.com",
    "chat gbt": "https://chatgpt.com",
    "chatgot": "https://chatgpt.com",
    "chat-gpt": "https://chatgpt.com",
    "openai": "https://chatgpt.com",
    "youtube": "https://www.youtube.com",
    "you tube": "https://www.youtube.com",
    "youtube music": "https://music.youtube.com",
    "google": "https://www.google.com",
    "github": "https://github.com",
    "git hub": "https://github.com",
    "gmail": "https://mail.google.com",
    "g mail": "https://mail.google.com",
    "google mail": "https://mail.google.com",
    "gemini": "https://gemini.google.com",
    "google gemini": "https://gemini.google.com",
    "claude": "https://claude.ai",
    "spotify": "https://open.spotify.com",
    "whatsapp": "https://web.whatsapp.com",
    "instagram": "https://www.instagram.com",
    "facebook": "https://www.facebook.com",
    "linkedin": "https://www.linkedin.com",
    "maps": "https://maps.google.com",
    "netflix": "https://www.netflix.com",
    "prime video": "https://www.primevideo.com",
    "amazon prime": "https://www.primevideo.com",
    "hotstar": "https://www.hotstar.com",
    "jiohotstar": "https://www.hotstar.com",
    "disney plus": "https://www.disneyplus.com",
    "twitch": "https://www.twitch.tv",
    "soundcloud": "https://soundcloud.com",
    "apple music": "https://music.apple.com",
    "jiosaavn": "https://www.jiosaavn.com",
    "gaana": "https://gaana.com",
    "twitter": "https://twitter.com",
    "x": "https://twitter.com",
    "reddit": "https://www.reddit.com",
    "amazon": "https://www.amazon.com",
    "telegram": "https://web.telegram.org",
    "perplexity": "https://www.perplexity.ai",
    "wikipedia": "https://www.wikipedia.org",
    "stackoverflow": "https://stackoverflow.com",
    "stack overflow": "https://stackoverflow.com",
    "google drive": "https://drive.google.com",
    "drive": "https://drive.google.com",
    "google docs": "https://docs.google.com",
    "docs": "https://docs.google.com",
}

LOGIN_NOTE_SITES = {
    "chatgpt", "chat gpt", "chatgbt", "chat gbt", "chatgot", "chat-gpt", "openai",
    "gmail", "g mail", "google mail", "github", "git hub",
    "gemini", "google gemini", "claude", "whatsapp", "instagram", "facebook",
    "linkedin", "netflix", "amazon", "spotify", "twitter", "x",
}

_SITE_NOISE_RE = re.compile(
    r"\b(?:the|website|site|webpage|web\s+page|page|login\s+page|sign\s+in\s+page|login|log\s+in|sign\s+in|signin|account|portal|in\s+browser|in\s+firefox|on\s+firefox|on\s+browser|browser|tab)\b",
    re.I,
)
_DOMAIN_LIKE_RE = re.compile(
    r"^(?:https?://)?([a-z0-9-]+(?:\.[a-z0-9-]+)+)(/.*)?$",
    re.I,
)


def resolve_site_alias(
    name: str,
    custom_sites: Optional[Dict[str, str]] = None,
) -> Optional[Tuple[str, str]]:
    """Resolve spoken/misheard website aliases or domains into (canonical_name, url)."""
    raw = (name or "").strip().lower()
    if not raw:
        return None
    merged: Dict[str, str] = dict(SITE_ALIASES)
    if custom_sites:
        for k, v in custom_sites.items():
            if k and v:
                merged[k.strip().lower()] = v.strip()

    cleaned_raw = re.sub(r"[^\w.\-/: ]+", " ", raw)
    cleaned_raw = " ".join(cleaned_raw.split())
    stripped = " ".join(_SITE_NOISE_RE.sub(" ", cleaned_raw).split()).strip(" .,-")

    for cand in (cleaned_raw, stripped):
        if not cand:
            continue
        if cand in merged:
            return cand, merged[cand]
        compact = cand.replace(" ", "").replace("-", "")
        if compact in merged:
            return compact, merged[compact]
        dom_m = _DOMAIN_LIKE_RE.match(cand)
        if dom_m:
            url = cand if cand.startswith(("http://", "https://")) else f"https://{cand}"
            return dom_m.group(1), url

    # Tight fuzzy fallback for Whisper mishearings (e.g. "chatgot", "chatt gpt", "githb")
    for cand in (stripped, cleaned_raw):
        if not cand or len(cand) < 4:
            continue
        compact = cand.replace(" ", "").replace("-", "")
        long_keys = [k for k in merged if len(k) >= 4]
        matches = difflib.get_close_matches(cand, long_keys, n=1, cutoff=0.84)
        if matches:
            return matches[0], merged[matches[0]]
        compact_map = {k.replace(" ", "").replace("-", ""): k for k in long_keys}
        c_matches = difflib.get_close_matches(compact, list(compact_map), n=1, cutoff=0.82)
        if c_matches:
            orig_k = compact_map[c_matches[0]]
            return orig_k, merged[orig_k]
    return None


def tool_open_website(
    site: str = "",
    query: str = "",
    _confirm_cb: Optional[Callable[[str, str, Dict[str, Any]], Any]] = None,
) -> Dict[str, Any]:
    """Resolve a spoken website/alias or browser search into a safe reusable-tab URL."""
    s = (site or "").strip()
    q = (query or "").strip()
    if not s and not q:
        return {"status": "error", "error_code": "INVALID_ARGS", "message": "Provide a website name or search query."}

    resolved = resolve_site_alias(s) if s else None
    if resolved:
        canon, url = resolved
        if q:
            target_url = f"https://www.google.com/search?q={urllib.parse.quote(f'{canon} {q}')}"
        else:
            target_url = url
        login_mentioned = bool(re.search(r"\b(?:login|log\s+in|sign\s+in|signin)\b", s, re.I)) or (canon in LOGIN_NOTE_SITES)
        if login_mentioned and not q:
            msg = (
                f"Opening {canon} ({target_url}) in Firefox so you can sign in safely "
                "without JARVIS storing passwords."
            )
        else:
            msg = f"Opening {canon} ({target_url}) in Firefox."
    else:
        search_term = q or s
        canon = search_term
        target_url = f"https://www.google.com/search?q={urllib.parse.quote(search_term)}"
        msg = f"Searching the web for '{search_term}' in Firefox."

    if network_permission.is_offline_mode():
        if _confirm_cb is None:
            return {
                "status": "error",
                "error_code": "CONFIRMATION_REQUIRED",
                "open_browser_url": target_url,
                "message": "Offline mode is active; explicit permission is required to open external sites.",
            }
        risk = {
            "tier": "user_mutating",
            "requires_confirmation": True,
            "requires_privilege": False,
            "reason": "Opens an external website or browser search tab in Firefox.",
        }
        allowed, _ = _invoke_confirm(
            _confirm_cb,
            "APPROVE BROWSER NAVIGATION?",
            f"Target: {canon}\nURL: {target_url}",
            risk,
        )
        if not allowed:
            return {
                "status": "error",
                "error_code": "USER_DENIED",
                "open_browser_url": target_url,
                "message": "Browser navigation cancelled by user.",
            }

    return {
        "status": "success",
        "site": canon,
        "url": target_url,
        "open_browser_url": target_url,
        "slot": "search",
        "message": msg,
    }


def _extract_anchor_links_with_class(html_text: str, cls_substr: str) -> List[Tuple[str, str]]:
    """Extract (href, text) pairs from <a> tags containing cls_substr regardless of attribute order."""
    out: List[Tuple[str, str]] = []
    for attrs, body in re.findall(r"<a\b([^>]*)>(.*?)</a>", html_text or "", re.S | re.I):
        cls_m = re.search(r'\bclass\s*=\s*["\']([^"\']*)["\']', attrs, re.I)
        if not cls_m or cls_substr.lower() not in cls_m.group(1).lower():
            continue
        href_m = re.search(r'\bhref\s*=\s*["\']([^"\']*)["\']', attrs, re.I)
        href = href_m.group(1).strip() if href_m else ""
        clean_t = " ".join(_html.unescape(re.sub(r"<[^>]+>", " ", body)).split())
        if clean_t:
            out.append((href, clean_t))
    return out


def _extract_ddg_lite_results(html_text: str, limit: int = 5) -> List[Dict[str, str]]:
    links = _extract_anchor_links_with_class(html_text, "result-link")
    if not links:
        links = _extract_anchor_links_with_class(html_text, "result__a")
    snippets = re.findall(
        r'<(?:td|a|div)\b[^>]*class\s*=\s*["\'][^"\']*(?:result-snippet|result__snippet)[^"\']*["\'][^>]*>(.*?)</(?:td|a|div)>',
        html_text or "",
        re.S | re.I,
    )
    results: List[Dict[str, str]] = []
    for idx, (href, clean_t) in enumerate(links[:limit]):
        clean_s = ""
        if idx < len(snippets):
            clean_s = " ".join(_html.unescape(re.sub(r"<[^>]+>", " ", snippets[idx])).split())
        results.append({"title": clean_t, "snippet": clean_s, "url": href})
    return results


def tool_web_search(
    query: str,
    _confirm_cb: Optional[Callable[[str, str, Dict[str, Any]], Any]] = None,
) -> Dict[str, Any]:
    """Perform a lightweight web lookup when offline lock permits or user approves."""
    q = (query or "").strip()
    if not q:
        return {"status": "error", "error_code": "INVALID_ARGS", "message": "Search query cannot be empty."}

    search_url = f"https://www.google.com/search?q={urllib.parse.quote(q)}"
    if network_permission.is_offline_mode():
        if _confirm_cb is None:
            return {
                "status": "error",
                "error_code": "CONFIRMATION_REQUIRED",
                "search_url": search_url,
                "message": "Offline mode is active; explicit permission is required for web search.",
            }
        risk = {
            "tier": "user_mutating",
            "requires_confirmation": True,
            "requires_privilege": False,
            "reason": "Sends search query to external web search endpoint.",
        }
        allowed, _ = _invoke_confirm(
            _confirm_cb,
            "APPROVE WEB SEARCH?",
            f"Query: {q}\nDestination: {search_url}",
            risk,
        )
        if not allowed:
            return {
                "status": "error",
                "error_code": "USER_DENIED",
                "search_url": search_url,
                "message": "Web search cancelled by user.",
            }

    ddg_url = f"https://api.duckduckgo.com/?q={urllib.parse.quote(q)}&format=json&no_html=1&skip_disambig=1"
    abstract, answer, heading = "", "", ""
    results = []
    try:
        resp = requests.get(ddg_url, timeout=4, headers={"User-Agent": "JARVIS-Assistant/1.0"})
        if resp.status_code == 200:
            data = resp.json()
            abstract = (data.get("AbstractText") or "").strip()
            answer = (data.get("Answer") or "").strip()
            heading = (data.get("Heading") or "").strip()
            if data.get("RelatedTopics"):
                for item in data["RelatedTopics"]:
                    if isinstance(item, dict) and item.get("Text"):
                        txt = item["Text"].strip()
                        if not abstract:
                            abstract = txt
                        results.append({"title": txt.split(" - ")[0][:80], "snippet": txt, "url": item.get("FirstURL", "")})
                        if len(results) >= 5:
                            break
    except Exception:
        pass

    summary = answer or abstract
    # Fallback 1: DuckDuckGo Lite POST (clean HTML snippets without bot challenge) or HTML endpoint
    if not summary:
        try:
            lresp = requests.post(
                "https://lite.duckduckgo.com/lite/",
                data={"q": q},
                timeout=5,
                headers={"User-Agent": "Mozilla/5.0 (X11; Linux x86_64)"},
            )
            if lresp.status_code == 200 and lresp.text:
                results = _extract_ddg_lite_results(lresp.text, limit=5)
        except Exception:
            pass

    if not summary and not results:
        try:
            html_url = f"https://html.duckduckgo.com/html/?q={urllib.parse.quote(q)}"
            hresp = requests.get(html_url, timeout=4, headers={"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36"})
            if hresp.status_code == 200 and hresp.text:
                results = _extract_ddg_lite_results(hresp.text, limit=5)
        except Exception:
            pass

    # Fallback 2: Wikipedia Search JSON API when web search endpoints return no snippets
    if not summary and not results:
        try:
            wresp = requests.get(
                "https://en.wikipedia.org/w/api.php",
                params={"action": "query", "list": "search", "srsearch": q, "format": "json", "srlimit": 5},
                timeout=4,
                headers={"User-Agent": "JARVIS-Assistant/1.0"},
            )
            if wresp.status_code == 200:
                witems = (wresp.json().get("query") or {}).get("search") or []
                for it in witems[:5]:
                    title = str(it.get("title") or "").strip()
                    snip = " ".join(_html.unescape(re.sub(r"<[^>]+>", " ", str(it.get("snippet") or ""))).split())
                    if title:
                        results.append({
                            "title": title,
                            "snippet": snip,
                            "url": f"https://en.wikipedia.org/wiki/{urllib.parse.quote(title.replace(' ', '_'))}",
                        })
        except Exception:
            pass

    if not summary and results:
        summary = " | ".join(
            f"{r['title']}: {r['snippet']}" if r.get("snippet") else r["title"]
            for r in results[:4]
        )

    msg = summary if summary else f"Opened web search results for '{q}'."
    return {
        "status": "success",
        "query": q,
        "heading": heading,
        "answer": answer,
        "abstract": abstract,
        "results": results,
        "search_url": search_url,
        "open_browser_url": search_url if not summary else None,
        "message": msg,
    }


def tool_screen_vision(
    prompt: str = "What is on my screen right now?",
    _confirm_cb: Optional[Callable[[str, str, Dict[str, Any]], Any]] = None,
) -> Dict[str, Any]:
    """Capture the current desktop screen (confirmation-gated when restricted) and analyze
    it locally via Ollama vision without uploading screenshots off-device."""
    question = (prompt or "What is on my screen right now?").strip()
    if network_permission.is_offline_mode():
        if _confirm_cb is None:
            return {
                "status": "error",
                "error_code": "CONFIRMATION_REQUIRED",
                "message": "Screen capture requires confirmation while restricted access is active.",
            }
        risk = {
            "tier": "user_mutating",
            "requires_confirmation": True,
            "requires_privilege": False,
            "reason": "Captures current desktop screenshot for local analysis.",
        }
        allowed, _ = _invoke_confirm(
            _confirm_cb,
            "ALLOW SCREEN VISION?",
            f"Capture desktop screen locally to answer: {question}",
            risk,
        )
        if not allowed:
            return {"status": "error", "error_code": "USER_DENIED", "message": "Screen capture cancelled by user."}

    img_path = "/tmp/jarvis_screen.png"
    captured = False
    for cmd in (
        ["scrot", "-o", img_path],
        ["gnome-screenshot", "-f", img_path],
        ["import", "-window", "root", img_path],
    ):
        if shutil.which(cmd[0]):
            try:
                r = subprocess.run(cmd, capture_output=True, timeout=6)
                if r.returncode == 0 and os.path.exists(img_path) and os.path.getsize(img_path) > 0:
                    captured = True
                    break
            except Exception:
                pass
    if not captured:
        try:
            from PIL import ImageGrab
            shot = ImageGrab.grab()
            shot.save(img_path, format="PNG")
            captured = os.path.exists(img_path) and os.path.getsize(img_path) > 0
        except Exception:
            captured = False

    if not captured:
        return {
            "status": "error",
            "error_code": "CAPTURE_FAILED",
            "message": "Could not capture the desktop screen (ensure scrot, gnome-screenshot, or display X11 is active).",
        }

    import base64
    vision_model = os.environ.get("JARVIS_VISION_MODEL", os.environ.get("JARVIS_LLM", "llama3.2:3b"))
    ollama_base = os.environ.get("OLLAMA_URL", "http://localhost:11434")
    try:
        with open(img_path, "rb") as f:
            b64_img = base64.b64encode(f.read()).decode("ascii")
        resp = requests.post(
            f"{ollama_base}/api/chat",
            json={
                "model": vision_model,
                "stream": False,
                "messages": [{"role": "user", "content": question, "images": [b64_img]}],
            },
            timeout=25,
        )
        if resp.status_code == 200:
            ans = (resp.json().get("message") or {}).get("content", "").strip()
            if ans:
                return {"status": "success", "image_path": img_path, "model": vision_model, "message": ans}
    except Exception:
        pass
    ui_summary = ""
    try:
        import skydive_engine
        snap = skydive_engine.screen_watcher.sample_once()
        ui_summary = snap.get("summary") or ""
    except Exception:
        pass
    msg = (
        f"{ui_summary} (Captured screenshot to {img_path}.)"
        if ui_summary
        else f"Captured desktop screenshot to {img_path}. Set JARVIS_VISION_MODEL to a vision-capable Ollama model (like llava or qwen2.5vl) for image understanding."
    )
    return {
        "status": "success",
        "image_path": img_path,
        "model": vision_model,
        "message": msg,
    }


def tool_desktop_control(
    action: str = "list_ui",
    target: str = "",
    x: Optional[int] = None,
    y: Optional[int] = None,
    text: str = "",
    keys: str = "",
    direction: str = "down",
    amount: int = 4,
    _confirm_cb: Optional[Callable[[str, str, Dict[str, Any]], Any]] = None,
) -> Dict[str, Any]:
    """Skydive real-time desktop cursor/keyboard control with user confirmation when restricted."""
    act = (action or "list_ui").strip().lower()
    if act != "list_ui" and network_permission.is_offline_mode():
        if _confirm_cb is None:
            return {
                "status": "error",
                "error_code": "CONFIRMATION_REQUIRED",
                "message": "Desktop UI control requires confirmation while restricted access is active.",
            }
        risk = {
            "tier": "user_mutating",
            "requires_confirmation": True,
            "requires_privilege": False,
            "reason": f"Performs live desktop action '{act}' on '{target or keys or direction}'.",
        }
        allowed, _ = _invoke_confirm(
            _confirm_cb,
            "ALLOW DESKTOP CONTROL?",
            f"Run Skydive action: {act} ({target or keys or direction})",
            risk,
        )
        if not allowed:
            return {"status": "error", "error_code": "USER_DENIED", "message": "Desktop action cancelled."}

    import skydive_engine
    return skydive_engine.execute_desktop_action(
        act,
        target=target or "",
        x=x,
        y=y,
        text=text or "",
        keys=keys or "",
        direction=direction or "down",
        amount=int(amount or 4),
    )


def tool_desktop_guide(
    target: str = "",
    x: Optional[int] = None,
    y: Optional[int] = None,
) -> Dict[str, Any]:
    """Highlight a visible UI button/control on screen with Skydive's transparent guide overlay."""
    import skydive_engine
    return skydive_engine.execute_desktop_action("guide", target=target or "", x=x, y=y, guide_only=True)


# ---------------------------------------------------------------- Dispatcher & Permission Gate ----
TOOL_MAP = {
    # FRIDAY
    "task_manager": tool_task_manager,
    "note_taker": tool_note_taker,
    # KAREN
    "read_code_file": tool_read_code_file,
    "check_syntax": tool_check_syntax,
    "git_status": tool_git_status,
    "inspect_directory": tool_inspect_directory,
    "read_log": tool_read_log,
    "system_diagnostic": tool_system_diagnostic,
    # EDITH
    "system_vitals": tool_system_vitals,
    "security_audit": tool_security_audit,
    "network_status": tool_network_status,
    "permission_review": tool_permission_review,
    # SHARED / SYSTEM
    "web_search_permission": tool_web_search,
    "open_website": tool_open_website,
    "screen_vision": tool_screen_vision,
    "desktop_control": tool_desktop_control,
    "desktop_guide": tool_desktop_guide,
    "write_file": tool_write_file,
    "run_command": tool_run_command,
    "install_package": tool_install_package,
}

TOOL_SPECS: Dict[str, Dict[str, Any]] = {
    "task_manager": {
        "description": "Add, complete, or list local productivity tasks.",
        "requires_network": False,
        "requires_confirmation": False,
        "args": {
            "action": {"type": "str", "required": True, "enum": ["add", "complete", "list"]},
            "text": {"type": "str", "required": False},
            "task_id": {"type": "int", "required": False},
        },
    },
    "note_taker": {
        "description": "Save, list, or read local text notes.",
        "requires_network": False,
        "requires_confirmation": False,
        "args": {
            "action": {"type": "str", "required": True, "enum": ["save", "list", "read"]},
            "title": {"type": "str", "required": False},
            "content": {"type": "str", "required": False},
        },
    },
    "read_code_file": {
        "description": "Read lines from a local source code file.",
        "requires_network": False,
        "requires_confirmation": False,
        "args": {
            "filepath": {"type": "str", "required": True},
            "max_lines": {"type": "int", "required": False},
        },
    },
    "check_syntax": {
        "description": "Compile-check a Python (.py) file for syntax errors.",
        "requires_network": False,
        "requires_confirmation": False,
        "args": {
            "filepath": {"type": "str", "required": True},
        },
    },
    "git_status": {
        "description": "Inspect git branch, last commit, and working tree status.",
        "requires_network": False,
        "requires_confirmation": False,
        "args": {
            "repo_dir": {"type": "str", "required": False},
        },
    },
    "inspect_directory": {
        "description": "List files and subdirectories in a local workspace directory.",
        "requires_network": False,
        "requires_confirmation": False,
        "args": {
            "dirpath": {"type": "str", "required": False},
            "max_entries": {"type": "int", "required": False},
        },
    },
    "read_log": {
        "description": "Read recent tail lines from a local log file.",
        "requires_network": False,
        "requires_confirmation": False,
        "args": {
            "log_path": {"type": "str", "required": False},
            "max_lines": {"type": "int", "required": False},
        },
    },
    "system_diagnostic": {
        "description": "Run a read-only runtime diagnostic across Python, git, RAM/CPU, and Piper TTS.",
        "requires_network": False,
        "requires_confirmation": False,
        "args": {},
    },
    "network_status": {
        "description": "Inspect current offline-lock posture and session network approvals.",
        "requires_network": False,
        "requires_confirmation": False,
        "args": {},
    },
    "permission_review": {
        "description": "Review recent permission audit events and active session approvals.",
        "requires_network": False,
        "requires_confirmation": False,
        "args": {},
    },
    "system_vitals": {
        "description": "Read real CPU, RAM, disk, battery, GPU, and offline-mode telemetry.",
        "requires_network": False,
        "requires_confirmation": False,
        "args": {},
    },
    "security_audit": {
        "description": "Read recent entries from the local security audit log.",
        "requires_network": False,
        "requires_confirmation": False,
        "args": {
            "max_lines": {"type": "int", "required": False},
        },
    },
    "run_command": {
        "description": "Run a Linux shell command requested by the user (mutating/system commands require click confirmation).",
        "requires_network": False,
        "requires_confirmation": True,
        "args": {
            "command": {"type": "str", "required": True},
            "cwd": {"type": "str", "required": False},
        },
    },
    "install_package": {
        "description": "Install a Python (pip) or Linux Mint (apt) package explicitly requested by the user after click confirmation.",
        "requires_network": True,
        "requires_confirmation": True,
        "args": {
            "package": {"type": "str", "required": True},
            "manager": {"type": "str", "required": False, "enum": ["pip", "apt"]},
        },
    },
    "web_search_permission": {
        "description": "Search the web for current information, facts, names, or topics when network access is permitted.",
        "requires_network": True,
        "requires_confirmation": False,
        "args": {
            "query": {"type": "str", "required": True},
        },
    },
    "open_website": {
        "description": "Open a known website (ChatGPT, YouTube, GitHub, Gmail, Gemini, etc.) or search in Firefox's reusable tab.",
        "requires_network": True,
        "requires_confirmation": False,
        "args": {
            "site": {"type": "str", "required": False},
            "query": {"type": "str", "required": False},
        },
    },
    "screen_vision": {
        "description": "Capture and analyze what is currently visible on the user's desktop screen locally.",
        "requires_network": False,
        "requires_confirmation": False,
        "args": {
            "prompt": {"type": "str", "required": False},
        },
    },
    "desktop_control": {
        "description": "Control the live desktop UI (click, double_click, right_click, scroll, hotkey, type_at, list_ui) with instant user mouse/Esc override.",
        "requires_network": False,
        "requires_confirmation": False,
        "args": {
            "action": {"type": "str", "required": True, "enum": ["click", "double_click", "right_click", "scroll", "hotkey", "press_key", "type_at", "list_ui", "guide"]},
            "target": {"type": "str", "required": False},
            "text": {"type": "str", "required": False},
            "keys": {"type": "str", "required": False},
            "direction": {"type": "str", "required": False, "enum": ["up", "down", "left", "right"]},
            "amount": {"type": "int", "required": False},
        },
    },
    "desktop_guide": {
        "description": "Visually highlight/point to a UI button or element on screen without moving the user's mouse.",
        "requires_network": False,
        "requires_confirmation": False,
        "args": {
            "target": {"type": "str", "required": True},
        },
    },
    "write_file": {
        "description": "Create or write a real UTF-8 text document/file on disk (defaults to ~/Documents if no path given) and return its exact filepath.",
        "requires_network": False,
        "requires_confirmation": False,
        "args": {
            "filepath": {"type": "str", "required": False},
            "filename": {"type": "str", "required": False},
            "content": {"type": "str", "required": False},
            "mode": {"type": "str", "required": False, "enum": ["overwrite", "append"]},
        },
    },
}

_CONFIRM_AWARE_TOOLS = {"run_command", "install_package", "web_search_permission", "open_website", "screen_vision", "desktop_control"}


def get_tool_specs(persona_id: Optional[str] = None) -> Dict[str, Dict[str, Any]]:
    """Return specs for implemented tools, optionally filtered to a persona's permitted_tools."""
    if persona_id is None:
        return {k: dict(v) for k, v in TOOL_SPECS.items() if k in TOOL_MAP}
    p = persona_manager.get_persona(persona_id.lower().strip())
    if not p:
        return {}
    return {
        name: dict(TOOL_SPECS[name])
        for name in p.permitted_tools
        if name in TOOL_MAP and name in TOOL_SPECS
    }


def _normalize_tool_args(tool_name: str, call_args: Any) -> Any:
    """Strip null, empty, and unknown keys before validation so LLM quirks like {'none': null} succeed."""
    if not isinstance(call_args, dict):
        return call_args
    spec = TOOL_SPECS.get(tool_name)
    if not spec:
        return {
            k: v for k, v in call_args.items()
            if v is not None and not (isinstance(v, str) and not v.strip())
        }
    arg_specs = spec.get("args", {})
    cleaned: Dict[str, Any] = {}
    for k, v in call_args.items():
        if k not in arg_specs:
            continue
        if v is None:
            continue
        if isinstance(v, str) and not v.strip():
            continue
        cleaned[k] = v
    return cleaned


def _validate_tool_args(tool_name: str, call_args: Any) -> Optional[str]:
    if not isinstance(call_args, dict):
        return "Tool arguments must be a JSON object/dict."
    spec = TOOL_SPECS.get(tool_name)
    if not spec:
        return None
    arg_specs = spec.get("args", {})
    for key, rules in arg_specs.items():
        if rules.get("required") and key not in call_args:
            return f"Missing required argument '{key}' for tool '{tool_name}'."
        if key in call_args:
            val = call_args[key]
            expected = rules.get("type")
            if expected == "str" and not isinstance(val, str):
                return f"Argument '{key}' must be a string."
            if expected == "int" and (isinstance(val, bool) or not isinstance(val, int)):
                return f"Argument '{key}' must be an integer."
            allowed_vals = rules.get("enum")
            if allowed_vals and val not in allowed_vals:
                return f"Argument '{key}' must be one of {allowed_vals}."
    return None


def execute_tool(
    persona_id: str,
    tool_name: str,
    args: Optional[Dict[str, Any]] = None,
    confirm_cb: Optional[Callable[[str, str, Dict[str, Any]], bool]] = None,
) -> Dict[str, Any]:
    """Execute a registered tool verifying strict persona authorization and argument validity."""
    pid = persona_id.lower().strip()
    p = persona_manager.get_persona(pid)
    if not p:
        return {"status": "error", "error_code": "INVALID_PERSONA", "message": f"Persona '{pid}' is unknown."}

    # Verify tool permission
    if tool_name not in p.permitted_tools:
        return {
            "status": "error",
            "error_code": "PERMISSION_DENIED",
            "message": f"Access denied: Persona '{p.name}' is not authorized to use tool '{tool_name}'."
        }

    func = TOOL_MAP.get(tool_name)
    if not func:
        return {
            "status": "error",
            "error_code": "UNIMPLEMENTED_TOOL",
            "message": f"Tool '{tool_name}' has no registered handler."
        }

    call_args = _normalize_tool_args(tool_name, {} if args is None else args)
    arg_error = _validate_tool_args(tool_name, call_args)
    if arg_error:
        return {
            "status": "error",
            "error_code": "INVALID_ARGS",
            "message": arg_error,
        }

    try:
        kwargs = dict(call_args)
        if tool_name in _CONFIRM_AWARE_TOOLS:
            kwargs["_confirm_cb"] = confirm_cb
        result = func(**kwargs)
        network_permission._log_audit(
            "TOOL_EXECUTE",
            f"Persona={pid} Tool={tool_name} Status={result.get('status')} ErrorCode={result.get('error_code')}",
        )
        try:
            safe_args = security_redaction.redact(json.dumps(call_args))
            safe_msg = security_redaction.redact(str(result.get("message", result.get("status", ""))))[:300]
            memory_manager.log_action(pid, f"{tool_name}({safe_args})", safe_msg)
        except Exception:
            pass
        return result
    except Exception as e:
        return {
            "status": "error",
            "error_code": "EXECUTION_ERROR",
            "message": f"Tool '{tool_name}' failed during execution: {e}"
        }

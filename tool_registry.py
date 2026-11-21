"""
tool_registry.py
Controlled Role-Based Tool Registry for JARVIS Multi-Persona Platform.
Enforces strict persona-level permissions, input validation, and real system telemetry.
"""

import os
import sys
import json
import time
import subprocess
import psutil
from typing import Dict, Any, List, Optional

import persona_manager
import network_permission

CONFIG_DIR = persona_manager.get_config_dir()
TASKS_FILE = os.path.join(CONFIG_DIR, "tasks.json")
NOTES_DIR = os.path.join(CONFIG_DIR, "notes")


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


def tool_note_taker(action: str, title: str = "", content: str = "") -> Dict[str, Any]:
    """Store and retrieve local notes for FRIDAY."""
    os.makedirs(NOTES_DIR, exist_ok=True)
    if action == "save" and title:
        safe_name = "".join(c for c in title if c.isalnum() or c in (" ", "_", "-")).strip().replace(" ", "_")
        path = os.path.join(NOTES_DIR, f"{safe_name}.txt")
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
        safe_name = "".join(c for c in title if c.isalnum() or c in (" ", "_", "-")).strip().replace(" ", "_")
        path = os.path.join(NOTES_DIR, f"{safe_name}.txt")
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                text = f.read()
            return {"status": "success", "title": title, "content": text}
        return {"status": "error", "message": f"Note '{title}' not found."}

    return {"status": "error", "message": f"Unknown note action '{action}'"}


# ---------------------------------------------------------------- Developer Tools (KAREN) ----
def tool_read_code_file(filepath: str, max_lines: int = 120) -> Dict[str, Any]:
    """Read a local source code file for inspection in KAREN's workbench."""
    p = os.path.expanduser(filepath)
    if not os.path.exists(p) or not os.path.isfile(p):
        return {"status": "error", "message": f"File '{filepath}' does not exist or is not a regular file."}

    try:
        with open(p, "r", encoding="utf-8", errors="replace") as f:
            lines = [f.readline() for _ in range(max_lines)]
        total_lines = sum(1 for _ in open(p, "r", encoding="utf-8", errors="replace"))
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
    try:
        smi = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
            text=True, timeout=3
        ).strip()
        parts = [p.strip() for p in smi.split(",")]
        if len(parts) >= 4:
            gpu_info = {
                "name": parts[0],
                "mem_total_mb": float(parts[1]),
                "mem_used_mb": float(parts[2]),
                "util_pct": float(parts[3])
            }
    except Exception:
        pass

    return {
        "status": "success",
        "cpu_percent": cpu_pct,
        "cpu_count": cpu_count,
        "ram_total_gb": round(mem.total / (1024**3), 2),
        "ram_used_gb": round(mem.used / (1024**3), 2),
        "ram_percent": mem.percent,
        "disk_total_gb": round(disk.total / (1024**3), 2),
        "disk_used_gb": round(disk.used / (1024**3), 2),
        "disk_percent": disk.percent,
        "battery_percent": batt_pct,
        "power_plugged": power_plugged,
        "gpu": gpu_info,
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


# ---------------------------------------------------------------- Dispatcher & Permission Gate ----
TOOL_MAP = {
    # FRIDAY
    "task_manager": tool_task_manager,
    "note_taker": tool_note_taker,
    # KAREN
    "read_code_file": tool_read_code_file,
    "check_syntax": tool_check_syntax,
    "git_status": tool_git_status,
    # EDITH
    "system_vitals": tool_system_vitals,
    "security_audit": tool_security_audit,
}


def execute_tool(persona_id: str, tool_name: str, args: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Execute a registered tool verifying strict persona authorization."""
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

    try:
        call_args = args or {}
        return func(**call_args)
    except Exception as e:
        return {
            "status": "error",
            "error_code": "EXECUTION_ERROR",
            "message": f"Tool '{tool_name}' failed during execution: {e}"
        }

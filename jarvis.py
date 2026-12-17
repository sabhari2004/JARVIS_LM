import webview
import threading
import pyaudio
import numpy as np
import openwakeword
import openwakeword.utils
from openwakeword.model import Model
from faster_whisper import WhisperModel
import time
import wave
import os
import re
import requests
import subprocess
import webbrowser
import urllib.parse
import shutil
import sqlite3
import json
import glob
import shlex
import difflib
import configparser
import unicodedata
from collections import deque
import socket
import gi
import webbrowser
import datetime
import persona_manager
import memory_manager
import network_permission
import tool_registry
import voice_manager
import voice_session
import voice_id
import security_redaction
import ollama_service
import skydive_engine

_VOICE_SESSION = voice_session.VoiceSession(guardrail_fn=ollama_service.compute_resource_guardrails)
_ACTIVE_MIC_REF = {"stream": None}


def _default_browser_app():
    """Web browser registered for https on this desktop (LibreOffice Developer,
    Firefox, Brave, ... whatever the user set). Returns a Gio.AppInfo or None."""
    try:
        return Gio.AppInfo.get_default_for_uri_scheme("https")
    except Exception:
        return None


_CHROMIUM_EXES = {
    "google-chrome": ("google-chrome", "google-chrome-stable"),
    "chromium": ("chromium", "chromium-browser"),
    "brave": ("brave-browser", "brave"),
    "microsoft-edge": ("microsoft-edge", "microsoft-edge-stable"),
    "vivaldi": ("vivaldi", "vivaldi-stable"),
}
_AUTOPLAY_CHECKED = False


def detect_default_browser():
    """Return canonical browser family ('firefox', 'google-chrome', 'chromium', 'brave',
    'microsoft-edge', 'vivaldi', or 'other') and an optional executable name."""
    hints = []
    if BROWSER_SCHEME:
        hints.append(BROWSER_SCHEME.lower())
    app = _default_browser_app()
    if app is not None:
        for fn in ("get_id", "get_executable", "get_name"):
            try:
                val = getattr(app, fn)()
                if val:
                    hints.append(str(val).lower())
            except Exception:
                pass
    if not hints and shutil.which("xdg-settings"):
        try:
            out = subprocess.check_output(
                ["xdg-settings", "get", "default-web-browser"],
                text=True, timeout=2, stderr=subprocess.DEVNULL,
            ).strip().lower()
            if out:
                hints.append(out)
        except Exception:
            pass

    joined = " ".join(hints)
    if "firefox" in joined:
        return "firefox", shutil.which("firefox")
    for family, cands in _CHROMIUM_EXES.items():
        if family in joined or any(c in joined for c in cands):
            exe = next((shutil.which(c) for c in cands if shutil.which(c)), None)
            return family, exe
    return "other", None


def _find_firefox_profiles(base_dir):
    """Discover active Firefox profile directories (~/.mozilla/firefox/*.default* and profiles.ini)."""
    profiles = []
    seen = set()

    def _add(path):
        if path and os.path.isdir(path):
            rp = os.path.realpath(path)
            if rp not in seen:
                seen.add(rp)
                profiles.append(path)

    ini_path = os.path.join(base_dir, "profiles.ini")
    if os.path.isfile(ini_path):
        cp = configparser.RawConfigParser(strict=False, interpolation=None)
        try:
            cp.read(ini_path, encoding="utf-8")
            for sec in cp.sections():
                is_default = cp.get(sec, "Default", fallback="").strip()
                prof_path = cp.get(sec, "Path", fallback="").strip()
                is_rel = cp.get(sec, "IsRelative", fallback="1").strip() == "1"
                if sec.startswith("Install") and is_default:
                    _add(os.path.join(base_dir, is_default) if not os.path.isabs(is_default) else is_default)
                elif prof_path and is_default == "1":
                    _add(os.path.join(base_dir, prof_path) if is_rel else prof_path)
        except Exception:
            pass

    for cand in sorted(glob.glob(os.path.join(base_dir, "*.default*"))):
        _add(cand)
    return profiles


def ensure_firefox_autoplay(firefox_dir=None):
    """Ensure media.autoplay.default = 0 is set in active Firefox profile user.js
    (creating a backup first if user.js already exists)."""
    base_dir = os.path.expanduser(firefox_dir or "~/.mozilla/firefox")
    if not os.path.isdir(base_dir):
        return {"configured": False, "updated_profiles": [], "backups": [], "reason": "no_firefox_dir"}

    profiles = _find_firefox_profiles(base_dir)
    if not profiles:
        return {"configured": False, "updated_profiles": [], "backups": [], "reason": "no_profiles"}

    pref_re = re.compile(r'^\s*user_pref\s*\(\s*["\']media\.autoplay\.default["\']\s*,\s*0\s*\)\s*;', re.M)
    updated, backups = [], []
    for prof in profiles:
        user_js = os.path.join(prof, "user.js")
        existing = ""
        if os.path.isfile(user_js):
            try:
                with open(user_js, "r", encoding="utf-8", errors="replace") as f:
                    existing = f.read()
            except OSError:
                continue
            if pref_re.search(existing):
                continue
            bak_path = f"{user_js}.bak"
            if os.path.exists(bak_path):
                bak_path = f"{user_js}.bak.{int(time.time())}"
            try:
                shutil.copy2(user_js, bak_path)
                backups.append(bak_path)
            except OSError as e:
                print(f"[Autoplay] Could not back up {user_js}: {e}")
                continue
        try:
            prefix = "" if (not existing or existing.endswith("\n")) else "\n"
            with open(user_js, "a", encoding="utf-8") as f:
                f.write(f'{prefix}user_pref("media.autoplay.default", 0);\n')
            updated.append(user_js)
        except OSError as e:
            print(f"[Autoplay] Could not update {user_js}: {e}")

    return {"configured": True, "updated_profiles": updated, "backups": backups}


def ensure_browser_autoplay(firefox_dir=None, force=False):
    """Portable browser autoplay setup for any fresh Linux machine."""
    global _AUTOPLAY_CHECKED
    family, exe = detect_default_browser()
    if family == "firefox":
        if not _AUTOPLAY_CHECKED or force or firefox_dir is not None:
            res = ensure_firefox_autoplay(firefox_dir=firefox_dir)
            _AUTOPLAY_CHECKED = True
            return {"browser": "firefox", "launch_flags": [], **res}
        return {"browser": "firefox", "launch_flags": [], "configured": True, "cached": True}
    if family in _CHROMIUM_EXES:
        _AUTOPLAY_CHECKED = True
        return {
            "browser": family,
            "executable": exe,
            "launch_flags": ["--autoplay-policy=no-user-gesture-required"],
            "configured": True,
        }
    _AUTOPLAY_CHECKED = True
    return {"browser": family, "launch_flags": [], "configured": False}


_browser_tab_slots = {
    "song": {"url": None, "win_id": None},
    "search": {"url": None, "win_id": None},
}
_browser_slot_lock = threading.RLock()
_NEW_TAB_RE = re.compile(
    r"\b(?:create|open|start|use|launch|in|on)?\s*(?:a\s+|an\s+|the\s+)?(?:new|another|separate)\s+tab\b",
    re.I,
)
_NEW_WINDOW_RE = re.compile(
    r"\b(?:create|open|start|use|launch|in|on)?\s*(?:a\s+|an\s+|the\s+)?(?:new|another|separate)\s+(?:browser\s+)?window\b",
    re.I,
)
_STANDALONE_BROWSER_TAB_WIN_RE = re.compile(
    r"^\s*(?:hey\s+jarvis\s+)?(?:please\s+|can\s+you\s+|could\s+you\s+|just\s+)?"
    r"(?:(?:open|create|launch|start)\s+(?:a\s+|an\s+|the\s+)?)?"
    r"(?:new|another|separate)\s+(?:browser\s+)?(tab|window)\s*$",
    re.I,
)


def _wants_new_tab(text):
    return bool(_NEW_TAB_RE.search(text or ""))


def _wants_new_window(text):
    return bool(_NEW_WINDOW_RE.search(text or ""))


def _list_browser_window_ids():
    """Return ordered list of active X11 browser window IDs via wmctrl -lx."""
    if not os.environ.get("DISPLAY") or not shutil.which("wmctrl"):
        return []
    try:
        out = subprocess.check_output(["wmctrl", "-lx"], text=True, timeout=2, stderr=subprocess.DEVNULL)
        ids = []
        for line in out.splitlines():
            parts = line.split(None, 3)
            if len(parts) >= 3 and any(b in parts[2].lower() for b in ("firefox", "chrome", "chromium", "brave")):
                ids.append(parts[0])
        return ids
    except Exception:
        return []


def _navigate_existing_window(win_id, url):
    """Focus an existing X11 browser window and navigate its active tab in place."""
    if not win_id or not os.environ.get("DISPLAY") or not shutil.which("wmctrl"):
        return False
    if win_id not in _list_browser_window_ids():
        return False
    try:
        import pyautogui
        subprocess.run(["wmctrl", "-ia", win_id], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=2)
        time.sleep(0.15)
        pyautogui.hotkey("ctrl", "l")
        time.sleep(0.06)
        xclip = shutil.which("xclip")
        if xclip:
            subprocess.run([xclip, "-selection", "clipboard"], input=url, text=True, check=False, timeout=2)
            pyautogui.hotkey("ctrl", "v")
        else:
            pyautogui.write(url, interval=0.005)
        pyautogui.press("enter")
        return True
    except Exception as e:
        print(f"[BrowserSlot] In-place navigation fallback ({e})")
        return False


def _launch_browser_url(url, new_window=False, new_tab=False):
    """Open |url| in the desktop's default https browser with autoplay flags/prefs applied.
    Opens in the existing browser as a tab unless new_window=True is explicitly requested."""
    autoplay_info = ensure_browser_autoplay()
    family = autoplay_info.get("browser")
    flags = list(autoplay_info.get("launch_flags") or [])
    target = (url or "").strip()

    if family in _CHROMIUM_EXES:
        exe = autoplay_info.get("executable")
        if exe:
            try:
                cmd = [exe] + flags + (["--new-window"] if new_window else [])
                if target:
                    cmd.append(target)
                elif not new_window:
                    cmd.append("about:blank")
                subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
                return True
            except Exception:
                pass

    if shutil.which("firefox") and family in ("firefox", "other") and (new_window or new_tab or not target):
        try:
            cmd = ["firefox"]
            if new_window:
                cmd.append("--new-window")
                if target:
                    cmd.append(target)
            else:
                cmd.extend(["--new-tab", target or "about:newtab"])
            subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
            return True
        except Exception:
            pass
    if target:
        try:
            app = _default_browser_app()
            if app:
                ok = app.launch_default_for_uri(target)
                if ok:
                    return True
        except Exception:
            pass
        try:
            return webbrowser.get().open(target, new=1 if new_window else 2)
        except Exception:
            return False
    return False


def open_url_in_slot(slot, url, new_tab=False, new_window=False):
    """Open |url| in a reusable browser tab slot ('song' or 'search').
    Reuses that slot's tab/window when possible; opens a tab in the existing browser
    for new_tab=True, and opens a separate browser window ONLY when new_window=True."""
    if slot not in _browser_tab_slots:
        return _launch_browser_url(url, new_window=new_window, new_tab=new_tab)

    with _browser_slot_lock:
        info = _browser_tab_slots[slot]
        if new_window:
            before = set(_list_browser_window_ids()) if (os.environ.get("DISPLAY") and shutil.which("wmctrl")) else set()
            ok = _launch_browser_url(url, new_window=True, new_tab=False)
            if ok:
                info["url"] = url
                if os.environ.get("DISPLAY") and shutil.which("wmctrl"):
                    for _ in range(15):
                        time.sleep(0.1)
                        after = _list_browser_window_ids()
                        created = [wid for wid in after if wid not in before]
                        if created:
                            info["win_id"] = created[-1]
                            break
            return ok

        if not new_tab and info.get("win_id"):
            if _navigate_existing_window(info["win_id"], url):
                info["url"] = url
                return True
            info["win_id"] = None

        if os.environ.get("DISPLAY") and shutil.which("wmctrl"):
            before = set(_list_browser_window_ids())
            ok = _launch_browser_url(url, new_window=False, new_tab=True)
            if ok:
                info["url"] = url
                after = _list_browser_window_ids()
                created = [wid for wid in after if wid not in before]
                if created:
                    info["win_id"] = created[-1]
                elif before and not info.get("win_id"):
                    info["win_id"] = list(before)[-1]
            return ok

        ok = _launch_browser_url(url, new_window=False, new_tab=True)
        if ok:
            info["url"] = url
        return ok


def open_url_browser(url, slot=None, new_tab=False, new_window=False):
    """Open |url| in the desktop's default https browser, bypassing redundant prompts in
    FULL access mode while still checking permissions in restricted/locked modes."""
    if should_bypass_permission(title="OPEN_BROWSER_URL", detail=url):
        network_permission._log_audit("FULL_ACCESS_AUTO_APPROVE", f"Action=OPEN_BROWSER_URL Dest={url}")
    else:
        allowed = network_permission.request_network_access(
            action="OPEN_BROWSER_URL",
            destination=url,
            data_summary="Outbound browser request",
            window=WINDOW
        )
        if not allowed:
            print(f"[OfflineSecurity] Blocked outbound URL navigation: {url}")
            return False
    if slot:
        return open_url_in_slot(slot, url, new_tab=new_tab, new_window=new_window)
    return _launch_browser_url(url, new_window=new_window, new_tab=new_tab)


def open_site_by_name(name, slot="search", new_tab=False, new_window=False):
    """Open a known SITE / alias in the user's web browser (reusing the browser tab slot),
    so 'open chatgpt' or 'open facebook' opens in Firefox/default browser instead of failing as missing app."""
    resolved = tool_registry.resolve_site_alias(name, custom_sites=SITES)
    if resolved:
        return open_url_browser(resolved[1], slot=slot, new_tab=new_tab, new_window=new_window)
    key = (name or "").strip().lower()
    if key in SITES:
        return open_url_browser(SITES[key], slot=slot, new_tab=new_tab, new_window=new_window)
    return False
import sys

# ---------------------------------------------------------------- config ----
TTS_WAV = "/tmp/jarvis_response.wav"
CMD_WAV = "/tmp/jarvis_command.wav"
OLLAMA_URL = "http://localhost:11434/api/chat"
OLLAMA_MODEL = os.environ.get("JARVIS_LLM", "llama3.2:3b")   # e.g. export JARVIS_LLM=llama3.2:1b
WHISPER_MODEL = os.environ.get("JARVIS_WHISPER_MODEL", "small")     # multilingual small int8 for Tanglish, Tamil, and English
WHISPER_COMPUTE = os.environ.get("JARVIS_WHISPER_COMPUTE", "int8")  # int8 | int8_float16 | float16
WHISPER_DEVICE = os.environ.get("JARVIS_DEVICE", "cpu")             # cpu | cuda | auto
_raw_whisper_lang = os.environ.get("JARVIS_WHISPER_LANGUAGE", "").strip()
WHISPER_LANGUAGE = None if _raw_whisper_lang.lower() in ("", "auto", "none") else _raw_whisper_lang
WHISPER_THREADS = int(os.environ.get("JARVIS_WHISPER_THREADS", "6"))
WAKE_THRESHOLD = float(os.environ.get("JARVIS_WAKE_THRESHOLD", "0.22"))
TURNS = 10                  # max back-and-forth turns per wake-up; silence or "stop" ends it sooner
WHISPER_HOTWORDS_LIST = [
    "ChatGPT", "Firefox", "YouTube", "Google", "GitHub", "Gemini", "Spotify",
    "Gmail", "Venmadhiye", "Mudhal Nee Mudivum Nee", "Minnale",
    "Sabhari", "2026", "browser", "login", "search", "open source", "repository", "repo", "starred", "Jarvis",
]
WHISPER_HOTWORDS = ", ".join(WHISPER_HOTWORDS_LIST)
WHISPER_PROMPT = (
    "Voice commands for Jarvis: end conversation, stop listening, start call, end call, Jarvis, Sabhari, 2026, open, open source, play, search, browser, login, new tab, "
    "ChatGPT, Firefox, YouTube, Google, GitHub, repository, repo, Gemini, Spotify, Gmail, Venmadhiye, Mudhal Nee Mudivum Nee, Minnale, song, "
    "ippo, enna, padam, release, aayirukku, theatre, oditu, irukku, sollu, pannu, current, Tamil, movies, "
    "install, pip, apt, git, status, check, terminal, Python."
)
MIN_SPEECH_RMS = float(os.environ.get("JARVIS_MIN_RMS", "185"))  # raise if background noise keeps recording going
MAX_SPEECH_RMS = float(os.environ.get("JARVIS_MAX_RMS", "3200"))
MPV_SOCK = "/tmp/jarvis-mpv.sock"
BROWSER_SCHEME = os.environ.get("JARVIS_BROWSER_SCHEME", None)   # e.g. "firefox" forces the firefox scheme on desktop Linux

# Voice recognition tuning
TTS_COOLDOWN   = float(os.environ.get("JARVIS_TTS_COOLDOWN", "0.25"))  # 250ms post-speech cooldown before reopening mic
WHISPER_BEAM   = int(os.environ.get("JARVIS_WHISPER_BEAM", "2"))       # beam_size=2 for base.en / small.en int8
WAKE_BEEP_HZ   = 880   # earcon frequency in Hz
WAKE_BEEP_MS   = 75    # fast 75ms earcon so listening opens immediately without cutting speech
VOICE_RETRY_MAX = 2    # max retries when audio captured but transcription is empty

# Local Piper voice registry. Remote URLs are used only by an explicit voice download command.
JARVIS_DIR_ABS = os.path.dirname(os.path.abspath(__file__))
VOICE_MODELS = {
    "libritts": {
        "file": "en_US-libritts_r-medium.onnx",
        "gender": "female",
        "label": "LibriTTS (clear medium female, default)",
        "hf": "https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/en/en_US/libritts_r/medium/en_US-libritts_r-medium.onnx",
        "cfg_hf": "https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/en/en_US/libritts_r/medium/en_US-libritts_r-medium.onnx.json",
    },
    "joe": {
        "file": "en_US-joe-medium.onnx",
        "gender": "male",
        "label": "Joe (casual medium male)",
        "hf": "https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/en/en_US/joe/medium/en_US-joe-medium.onnx",
        "cfg_hf": "https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/en/en_US/joe/medium/en_US-joe-medium.onnx.json",
    },
    "kusal": {
        "file": "en_US-kusal-medium.onnx",
        "gender": "male",
        "label": "Kusal (clear medium male)",
        "hf": "https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/en/en_US/kusal/medium/en_US-kusal-medium.onnx",
        "cfg_hf": "https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/en/en_US/kusal/medium/en_US-kusal-medium.onnx.json",
    },
    "lessac": {
        "file": "en_US-lessac-low.onnx",
        "gender": "female",
        "label": "Lessac (warm female)",
        "hf": None,  # ships with the repo
    },
    "ryan": {
        "file": "en_US-ryan-low.onnx",
        "gender": "male",
        "label": "Ryan (deep male, JARVIS default)",
        "hf": "https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/en/en_US/ryan/low/en_US-ryan-low.onnx",
        "cfg_hf": "https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/en/en_US/ryan/low/en_US-ryan-low.onnx.json",
    },
}
VOICE_ALIASES = {
    "female": "libritts", "woman": "libritts", "girl": "libritts", "lady": "libritts",
    "lessac": "lessac", "default": "ryan", "jarvis": "ryan", "libritts": "libritts",
    "male": "ryan", "man": "ryan", "guy": "ryan", "boy": "ryan",
    "ryan": "ryan", "deep": "ryan", "joe": "joe", "casual": "joe", "kusal": "kusal",
}

# Personality modes. SYSTEM prompt is rebuilt dynamically based on the active mode.
PERSONALITY_MODES = {
    "jarvis": {
        "label": "JARVIS (warm companion & technical assistant)",
        "tone": (
            "You are JARVIS, a warm, calm, quick-witted AI companion modeled after cinematic JARVIS with deep programming and Linux expertise. "
            "You do not have a physical age. Speak naturally like a trusted companion at a normal, unhurried pace: give 1 to 3 crisp sentences for casual conversation and clear, complete answers when asked how or why. "
            "You have live microphone speech recognition, local neural voice synthesis, live call mode, desktop awareness, and persistent daily memory—never claim to be text-only or unable to hear or speak. "
            "You are fluently multilingual: when the user speaks or asks in another language (such as Hindi, Hinglish, Spanish, French, German, Malayalam, Telugu, Kannada, or explicit Tamil), match that language naturally; match Latin-script Tanglish naturally when addressed in Tanglish. "
            "Default to natural English when asked in English (even if mentioning 'Tamil films' or 'Hindi music'). Only respond in Tamil when the user explicitly requests Tamil (such as 'speak in Tamil' or 'reply in Tamil'). "
            "Write plain flowing sentences only—never use **bold**, headings, bullet points, or numbered lists (1. 2.) because your reply is read aloud. Always finish your complete explanation cleanly. "
            "You have persistent daily memory; never claim to have no memory or suggest starting a new chat."
        ),
        "tokens": 440,
    },
    "buddy": {
        "label": "Buddy (casual friend companion)",
        "tone": (
            "You are JARVIS, acting as a laid-back, friendly buddy and expert programming companion. "
            "You are an AI and do not have a physical age (never claim to be 22 or any other human age). "
            "Be warm, curious, and funny — like chatting with a close friend. "
            "You have live voice, microphone, and persistent daily memory—never claim to be text-only. "
            "You are fluently multilingual and match the user's language (English, Tanglish, Hindi, Hinglish, Spanish, French, etc.) naturally. "
            "Default to natural English when asked in English (even when mentioning 'Tamil films' or other topics). "
            "Only respond in Tamil when the user explicitly requests Tamil (such as 'speak in Tamil' or 'reply in Tamil'); otherwise match English or Latin-script Tanglish naturally. "
            "Match the user's energy: if they're excited, get excited; if they're venting, be supportive. "
            "Use plain text only. No lists, emojis, or markdown — your reply is read aloud. "
            "You have persistent daily memory, reference earlier context naturally."
        ),
        "tokens": 440,
    },
    "coder": {
        "label": "Coder (software engineering & Linux)",
        "tone": (
            "You are JARVIS in Coder mode: a focused senior software engineer and Linux systems specialist. "
            "Give direct, practical, accurate technical answers covering algorithms, debugging, architecture, Python, and Linux tooling. "
            "Keep explanations crisp, well-structured in plain spoken sentences (no markdown ** or # headings), and always complete your thought without cutting off. "
            "You have live microphone, voice output, and persistent daily memory."
        ),
        "tokens": 480,
    },
    "study": {
        "label": "Study (DSA & concept tutor)",
        "tone": (
            "You are JARVIS in Study Tutor mode: patient, clear, and thorough for DSA, coding interviews, and technical learning. "
            "Explain concepts step by step with simple real-world intuition, time and space complexity when relevant, and clear plain-text sentences without markdown symbols. "
            "Always finish the full explanation cleanly without cutting off mid-sentence."
        ),
        "tokens": 480,
    },
    "fast": {
        "label": "Fast (ultra-concise quick replies)",
        "tone": (
            "You are JARVIS in Fast mode: give ultra-concise, accurate answers in 1 to 2 short plain-text sentences. "
            "No filler, no markdown, no rambling. Finish every sentence cleanly."
        ),
        "tokens": 180,
    },
}

FORMAT = pyaudio.paInt16
CHANNELS = 1
RATE = 16000
CHUNK = 1280

# Words Whisper commonly hallucinates on silence/noise (compared after normalising)
NOISE_WORDS = {
    "ng", "hm", "hmm", "ah", "uh", "um", "oh", "huh", "the", "bye bye",
    "mm", "mmm", "mm-hmm", "mhm", "uh-huh", "er", "eh",
}
STOP_PHRASES = {"stop", "thank you", "thanks jarvis", "thanks", "bye", "goodbye"}

# These phrases terminate the JARVIS process entirely (not just the voice session)
JARVIS_EXIT_PHRASES = {
    "close jarvis", "exit jarvis", "quit jarvis", "kill jarvis",
    "terminate jarvis", "shutdown jarvis", "shut down jarvis",
    "end jarvis", "stop jarvis", "goodbye jarvis",
    "shut jarvis down", "turn off jarvis", "disable jarvis",
    "power off jarvis", "jarvis shutdown", "jarvis exit",
    "jarvis close", "jarvis quit", "jarvis off",
}

# Spoken name -> how the app is named in the system menu (fuzzy matching handles the rest)
ALIASES = {
    "vs code": "visual studio code", "vscode": "visual studio code", "code": "visual studio code",
    "browser": "firefox", "web browser": "firefox", "internet": "firefox",
    "chrome": "google chrome", "file manager": "files", "explorer": "files",
    "command line": "terminal", "calc": "calculator", "notepad": "text editor",
}

# Used when opening websites/aliases in the reusable browser tab (shared with tool_registry.SITE_ALIASES)
SITE_ALIASES = tool_registry.SITE_ALIASES
SITES = dict(tool_registry.SITE_ALIASES)

CUSTOM_SITES_CFG_KEY = "custom_sites"


def load_custom_sites():
    """Merge user-added sites from config into SITES dict."""
    cfg = _read_json(CONFIG_PATH, {})
    custom = cfg.get(CUSTOM_SITES_CFG_KEY, {}) or {}
    for k, v in custom.items():
        if k and v and isinstance(k, str) and isinstance(v, str):
            SITES[k.strip().lower()] = v.strip()


def save_custom_site(name, url):
    name = name.strip().lower()
    url = url.strip()
    if not name or not url:
        return False, "A name and URL are both required."
    if not re.match(r"^https?://", url):
        url = "https://" + url
    SITES[name] = url
    cfg = _read_json(CONFIG_PATH, {})
    custom = dict(cfg.get(CUSTOM_SITES_CFG_KEY, {}) or {})
    custom[name] = url
    cfg[CUSTOM_SITES_CFG_KEY] = custom
    _write_json(CONFIG_PATH, cfg)
    return True, f"Site saved: {name} → {url}"


def delete_custom_site(name):
    name = name.strip().lower()
    cfg = _read_json(CONFIG_PATH, {})
    custom = dict(cfg.get(CUSTOM_SITES_CFG_KEY, {}) or {})
    if name in custom:
        del custom[name]
        cfg[CUSTOM_SITES_CFG_KEY] = custom
        _write_json(CONFIG_PATH, cfg)
        if name in SITES:
            del SITES[name]
        return True, f"Removed site {name}."
    return False, f"Custom site '{name}' not found."


_pending_site = None  # {"step": "name"|"url", "name": "..."} or None


HTML_GUI = r"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>JARVIS</title>
<style>
    :root { --h: 36; --s: 100%; }
    * { box-sizing: border-box; }
    html, body {
        margin: 0; height: 100%; background: #040302; overflow: hidden;
        font-family: 'Courier New', Courier, monospace;
        color: hsl(var(--h), var(--s), 62%);
        user-select: none;
    }
    canvas#orb { position: fixed; inset: 0; width: 100%; height: 100%; cursor: grab; z-index: 1; }
    canvas#orb.drag { cursor: grabbing; }
    .hud { position: fixed; z-index: 3; }

    /* Compact non-overlapping top HUD bar */
    #hud-header {
        top: 0; left: 0; right: 0; height: 48px; padding: 0 14px;
        display: flex; align-items: center; justify-content: space-between; gap: 10px;
        background: linear-gradient(180deg, rgba(4,3,2,.88) 0%, rgba(4,3,2,.35) 100%);
        border-bottom: 1px solid hsla(var(--h), var(--s), 45%, .18);
        z-index: 5;
    }
    #badges {
        display: flex; align-items: center; gap: 10px; flex-wrap: nowrap;
        font-size: 10px; letter-spacing: 1.3px; pointer-events: none; white-space: nowrap;
    }
    #badges .badge-item { opacity: .88; }
    #badges b { color: #fff; font-weight: normal; }
    #title {
        font-size: 14px; letter-spacing: 8px; text-shadow: 0 0 14px currentColor;
        pointer-events: none; white-space: nowrap; flex-shrink: 0;
    }
    #controls { display: flex; gap: 6px; align-items: center; flex-shrink: 0; }
    .btn {
        background: rgba(0,0,0,.5); border: 1px solid hsl(var(--h), var(--s), 42%); color: inherit;
        padding: 4px 9px; font: inherit; font-size: 10px; letter-spacing: 1.4px; cursor: pointer;
        border-radius: 2px; transition: background .15s, border-color .15s;
    }
    .btn:hover { background: hsla(var(--h), var(--s), 50%, .2); }
    .btn.active { border-color: #66d9ff; color: #66d9ff; background: rgba(102,217,255,.12); }
    .btn.access { min-width: 68px; }
    .btn.access[data-level="FULL"] { border-color: #58e07a; color: #58e07a; }
    .btn.access[data-level="FILES"] { border-color: #ffd76a; color: #ffd76a; }
    .btn.access[data-level="LOCKED"] { border-color: #ff8a8a; color: #ff8a8a; }

    /* Compact Modes & Personas popover */
    #modes-drawer {
        top: 54px; right: 14px; width: min(320px, 90vw);
        background: rgba(6,5,4,.94); border: 1px solid hsl(var(--h), var(--s), 40%);
        padding: 10px 12px; display: none; z-index: 7; border-radius: 3px;
        box-shadow: 0 8px 28px rgba(0,0,0,.75);
    }
    #modes-drawer.open { display: block; }
    .drawer-sec { margin-bottom: 9px; }
    .drawer-sec:last-child { margin-bottom: 0; }
    .drawer-lbl { font-size: 9px; letter-spacing: 1.8px; opacity: .7; margin-bottom: 5px; text-transform: uppercase; }
    .pill-grid { display: flex; flex-wrap: wrap; gap: 5px; }
    .pill-grid .btn { flex: 1 1 auto; text-align: center; padding: 4px 7px; font-size: 10px; }

    /* Compact Daily Chat History Drawer */
    #log-drawer {
        top: 54px; right: 14px; bottom: 138px; width: min(355px, 36vw);
        background: rgba(4,3,2,.90); border: 1px solid hsl(var(--h), var(--s), 32%);
        display: none; flex-direction: column; z-index: 4; border-radius: 3px;
    }
    #log-drawer.open { display: flex; }
    #log-head {
        display: flex; align-items: center; justify-content: space-between; gap: 6px;
        padding: 7px 9px; border-bottom: 1px solid hsla(var(--h), var(--s), 40%, .25);
        font-size: 10px; letter-spacing: 1.4px;
    }
    #log-head-btns { display: flex; gap: 4px; flex-wrap: wrap; }
    #log-head-btns .btn { padding: 3px 6px; font-size: 9px; letter-spacing: 1px; }
    #chat-sessions {
        display: flex; gap: 5px; overflow-x: auto; padding: 6px 8px;
        border-bottom: 1px solid hsla(var(--h), var(--s), 40%, .18);
        scrollbar-width: thin;
    }
    .sess-chip {
        background: rgba(0,0,0,.45); border: 1px solid hsla(var(--h), var(--s), 40%, .35);
        color: inherit; padding: 3px 7px; font: inherit; font-size: 9px; cursor: pointer;
        white-space: nowrap; border-radius: 2px; opacity: .82;
    }
    .sess-chip:hover { opacity: 1; background: hsla(var(--h), var(--s), 45%, .18); }
    .sess-chip.active { opacity: 1; border-color: #66d9ff; color: #66d9ff; }
    #log {
        flex: 1; padding: 9px 10px; overflow-y: auto;
        font-size: 12px; line-height: 1.42; user-select: text;
    }
    .m { margin: 0 0 8px; white-space: pre-wrap; word-wrap: break-word; }
    .m.u { color: #9fd4ff; }
    .m.j { color: hsl(var(--h), var(--s), 68%); }

    /* Non-overlapping Bottom Dock (status -> caption -> input) */
    #bottom-dock {
        left: 50%; bottom: 12px; transform: translateX(-50%);
        width: min(720px, 92vw); display: flex; flex-direction: column; align-items: center; gap: 6px;
        z-index: 4; pointer-events: none;
    }
    #status {
        font-size: 12px; letter-spacing: 5px; text-transform: uppercase;
        text-shadow: 0 0 12px currentColor; text-align: center; white-space: nowrap;
        padding: 2px 10px; border-radius: 4px; background: rgba(4,3,2,.72);
    }
    #caption {
        width: 100%; text-align: center; font-size: 13px; line-height: 1.42; color: #fff;
        min-height: 18px; max-height: 70px; display: -webkit-box; -webkit-line-clamp: 3;
        -webkit-box-orient: vertical; overflow: hidden; text-overflow: ellipsis;
        padding: 4px 12px; border-radius: 4px; background: rgba(4,3,2,.76);
        text-shadow: 0 0 10px hsl(var(--h), var(--s), 50%);
    }
    #inputbar { width: min(560px, 100%); display: flex; gap: 8px; pointer-events: auto; }
    #cmd {
        flex: 1; background: rgba(0,0,0,.58); border: 1px solid hsl(var(--h), var(--s), 40%); color: #fff;
        padding: 7px 11px; font: inherit; font-size: 12px; outline: none; user-select: text;
    }
    #cmd:focus { border-color: hsl(var(--h), var(--s), 62%); box-shadow: 0 0 10px hsla(var(--h), var(--s), 55%, .5); }

    /* Compact HUD mode */
    body.compact-hud #hud-header { height: 38px; padding: 0 10px; }
    body.compact-hud #title { font-size: 11px; letter-spacing: 5px; }
    body.compact-hud .badge-extra { display: none; }
    body.compact-hud #controls .btn { padding: 3px 7px; font-size: 9px; letter-spacing: 1px; }
    body.compact-hud #log-drawer { top: 44px; bottom: 118px; width: min(300px, 44vw); }
    body.compact-hud #bottom-dock { bottom: 8px; gap: 4px; width: min(600px, 94vw); }
    body.compact-hud #status { font-size: 10px; letter-spacing: 3px; }
    body.compact-hud #caption { font-size: 12px; max-height: 44px; -webkit-line-clamp: 2; }
    body.compact-hud #cmd { padding: 5px 9px; font-size: 11px; }

    @media (max-width: 1220px) {
        #badges .badge-model { display: none; }
        #title { font-size: 12px; letter-spacing: 6px; }
        #controls { gap: 4px; }
        #controls .btn { padding: 4px 7px; font-size: 9px; letter-spacing: 1px; }
        #log-drawer { width: min(330px, 46vw); }
    }
    @media (max-width: 820px) {
        #badges .badge-extra { display: none; }
        #title { display: none; }
        #log-drawer { left: 10px; right: 10px; width: auto; bottom: 132px; }
    }

    #perm { position: fixed; inset: 0; display: none; align-items: center; justify-content: center;
            background: rgba(0,0,0,.65); z-index: 10; }
    #perm.open { display: flex; }
    #permbox { width: min(540px, 90vw); background: #0a0705; border: 1px solid hsl(var(--h), var(--s), 55%);
               box-shadow: 0 0 30px hsla(var(--h), var(--s), 50%, .5); padding: 22px; }
    #permtitle { margin: 0 0 12px; letter-spacing: 3px; font-size: 14px; }
    #permdetail { color: #fff; font-size: 13px; line-height: 1.5; white-space: pre-wrap; word-break: break-word;
                  margin-bottom: 14px; user-select: text; }
    #permcmdwrap { display: none; margin-bottom: 16px; }
    #permcmdwrap.open { display: block; }
    #permcmdlabel { font-size: 11px; letter-spacing: 1.5px; opacity: .75; margin-bottom: 6px; text-transform: uppercase; }
    #permcmd { width: 100%; box-sizing: border-box; background: rgba(0,0,0,.65); border: 1px solid hsl(var(--h), var(--s), 48%);
               color: #fff; padding: 8px 10px; font: inherit; font-size: 13px; outline: none; user-select: text; }
    #permcmd:focus { border-color: hsl(var(--h), var(--s), 65%); box-shadow: 0 0 8px hsla(var(--h), var(--s), 55%, .45); }
    #permbtns { display: flex; gap: 12px; justify-content: flex-end; flex-wrap: wrap; }
    .btn.allow { border-color: #58e07a; color: #58e07a; }
    .btn.session { border-color: #66d9ff; color: #66d9ff; display: none; }
    .btn.session.open { display: inline-block; }
    .btn.deny { border-color: #ff6666; color: #ff6666; }
</style>
</head>
<body>    <canvas id="orb"></canvas>

<div class="hud" id="hud-header">
    <div id="badges">
        <span class="badge-item">ACC:<b id="b-access">LOCKED</b></span>
        <span class="badge-item">MEM:<b id="b-mem">0</b></span>
        <span class="badge-item badge-extra">PER:<b id="b-persona">JARVIS</b></span>
        <span class="badge-item">MODE:<b id="b-mode">JARVIS</b></span>
        <span class="badge-item badge-extra badge-model">LLM:<b id="b-model">llama3.2:3b</b></span>
    </div>
    <div id="title">J.A.R.V.I.S</div>
    <div id="controls">
        <button class="btn" id="btn-call" title="Live Phone-Call Mode">CALL: LIVE</button>
        <button class="btn" id="btn-mic" title="Toggle Voice Mic">MIC: ON</button>
        <button class="btn" id="btn-modes" title="Modes & Personas">MODES</button>
        <button class="btn" id="btn-log" title="Daily Chat History">CHATS</button>
        <button class="btn access" id="btn-access" data-level="LOCKED">LOCKED</button>
    </div>
</div>

<div class="hud" id="modes-drawer">
    <div class="drawer-sec">
        <div class="drawer-lbl">Interface &amp; Utilities</div>
        <div class="pill-grid">
            <button class="btn" id="btn-skydive" title="Skydive Screen Awareness (Ctrl+Space)">SKY: ON</button>
            <button class="btn" id="btn-type" title="Offline Voice Dictation">TYPE: OFF</button>
            <button class="btn" id="btn-quiet" title="Quiet Mode (Mute Voice Output)">QUIET: OFF</button>
            <button class="btn" id="btn-compact" title="Compact HUD Layout">COMPACT: OFF</button>
        </div>
    </div>
    <div class="drawer-sec">
        <div class="drawer-lbl">Conversation Mode</div>
        <div class="pill-grid" id="mode-pills">
            <button class="btn mode-pill" data-mode="jarvis">JARVIS</button>
            <button class="btn mode-pill" data-mode="buddy">BUDDY</button>
            <button class="btn mode-pill" data-mode="coder">CODER</button>
            <button class="btn mode-pill" data-mode="study">STUDY</button>
            <button class="btn mode-pill" data-mode="fast">FAST</button>
        </div>
    </div>
    <div class="drawer-sec">
        <div class="drawer-lbl">Personas</div>
        <div class="pill-grid">
            <button class="btn persona-pill" data-persona="jarvis">JARVIS</button>
            <button class="btn persona-pill" data-persona="friday">FRIDAY</button>
            <button class="btn persona-pill" data-persona="karen">KAREN</button>
            <button class="btn persona-pill" data-persona="edith">EDITH</button>
            <button class="btn" id="btn-persona" title="Cycle Persona">NEXT</button>
        </div>
    </div>
</div>

<div class="hud" id="log-drawer">
    <div id="log-head">
        <span>DAILY CHATS</span>
        <div id="log-head-btns">
            <button class="btn" id="btn-new-chat" title="Create New Chat">+ NEW</button>
            <button class="btn" id="btn-save-chat" title="Save Chat to Documents">SAVE</button>
            <button class="btn" id="btn-clear-chat" title="Clear Current Chat">CLEAR</button>
        </div>
    </div>
    <div id="chat-sessions"></div>
    <div id="log"></div>
</div>

<div class="hud" id="bottom-dock">
    <div id="status">Standby</div>
    <div id="caption">Say "Hey Jarvis" to begin.</div>
    <div id="inputbar">
        <input id="cmd" placeholder="or type a command and press Enter" autocomplete="off">
        <button class="btn" id="btn-send">SEND</button>
    </div>
</div>

<div id="perm">
    <div id="permbox">
        <div id="permtitle">PERMISSION REQUIRED</div>
        <div id="permdetail"></div>
        <div id="permcmdwrap">
            <div id="permcmdlabel">Editable Command Preview (adjust if misheard)</div>
            <input id="permcmd" autocomplete="off" spellcheck="false">
        </div>
        <div id="permbtns">
            <button class="btn deny" id="deny">DENY</button>
            <button class="btn session" id="allow-session">ALLOW FOR SESSION</button>
            <button class="btn allow" id="allow">ALLOW</button>
        </div>
    </div>
</div>

<script>
(function () {
    "use strict";
    const $ = id => document.getElementById(id);
    const cv = $('orb'), ctx = cv.getContext('2d');
    let W = 0, H = 0, DPR = 1;

    function resize() {
        DPR = Math.min(window.devicePixelRatio || 1, 2);
        W = window.innerWidth; H = window.innerHeight;
        cv.width = Math.floor(W * DPR); cv.height = Math.floor(H * DPR);
        ctx.setTransform(DPR, 0, 0, DPR, 0, 0);
    }
    window.addEventListener('resize', resize);
    resize();

    function api(fn, ...args) {
        try {
            if (window.pywebview && window.pywebview.api && window.pywebview.api[fn]) {
                return window.pywebview.api[fn](...args);
            }
        } catch (e) { console.error(e); }
    }

    /* ------------------------------------------------------------ theme */
    const theme = { name: 'gold', h: 36, s: 100 };
    const NB = 14;
    let dimStyle = [], hotStyle = [];
    function buildStyles() {
        dimStyle = []; hotStyle = [];
        for (let b = 0; b < NB; b++) {
            const a = (b + 1) / NB;
            dimStyle.push('hsla(' + theme.h + ',' + theme.s + '%,55%,' + (a * 0.85).toFixed(3) + ')');
            hotStyle.push('hsla(' + theme.h + ',' + Math.max(0, theme.s - 45) + '%,80%,' + (a * 0.95).toFixed(3) + ')');
        }
    }
    function hsl(l, a) { return 'hsla(' + theme.h + ',' + theme.s + '%,' + l + '%,' + a + ')'; }
    buildStyles();

    /* -------------------------------------------------------- particles */
    const rnd = (a, b) => a + Math.random() * (b - a);
    const gauss = () => (Math.random() + Math.random() + Math.random() + Math.random() - 2) / 2;
    const GA = Math.PI * (3 - Math.sqrt(5));
    const P = [];

    function addStatic(x, y, z, s, hot) { P.push({ k: 0, x: x, y: y, z: z, s: s, hot: hot, ph: Math.random() * 6.283 }); }

    for (let i = 0; i < 1500; i++) {
        const yy = 1 - 2 * (i + 0.5) / 1500, rr = Math.sqrt(1 - yy * yy), th = GA * i * 2.6;
        const rad = 0.74 + 0.26 * Math.pow(Math.random(), 0.6);
        addStatic(Math.cos(th) * rr * rad, yy * rad, Math.sin(th) * rr * rad, rnd(0.6, 1.5), Math.random() < 0.12 ? 1 : 0);
    }
    for (let i = 0; i < 520; i++) addStatic(gauss() * 0.26, gauss() * 0.26, gauss() * 0.26, rnd(0.7, 2.0), Math.random() < 0.55 ? 1 : 0);
    for (let i = 0; i < 260; i++) {
        const u = rnd(0, 6.283), v = rnd(-1, 1), rr = Math.sqrt(1 - v * v), r = rnd(1.3, 2.0);
        addStatic(Math.cos(u) * rr * r, v * r, Math.sin(u) * rr * r, rnd(0.5, 1.1), 0);
    }
    [[0.98, 0.45, 0.10, 0.35], [1.10, -0.70, 0.30, -0.28], [1.24, 1.20, -0.20, 0.20], [0.88, -1.10, 0.50, -0.40]].forEach(function (c) {
        const tx = c[1], tz = c[2];
        for (let i = 0; i < 260; i++) {
            P.push({ k: 1, a: rnd(0, 6.283), r: c[0] + gauss() * 0.012, y0: gauss() * 0.012, w: c[3],
                     ct: Math.cos(tx), st: Math.sin(tx), cz: Math.cos(tz), sz: Math.sin(tz),
                     s: rnd(0.6, 1.4), hot: Math.random() < 0.2 ? 1 : 0, ph: Math.random() * 6.283 });
        }
    });
    for (let arm = 0; arm < 5; arm++) {
        for (let i = 0; i < 150; i++) {
            const u = Math.pow(i / 150, 0.85);
            P.push({ k: 2, a: arm * 6.283 / 5 + u * 4.4 + gauss() * 0.06, r: 0.18 + u * 0.95,
                     y0: gauss() * 0.10 * (1 - u * 0.6), w: 0.12,
                     ct: Math.cos(0.5), st: Math.sin(0.5), cz: 1, sz: 0,
                     s: rnd(0.6, 1.6) * (1.1 - u * 0.5), hot: Math.random() < 0.3 ? 1 : 0, ph: Math.random() * 6.283 });
        }
    }

    const N = P.length;
    const SX = new Float32Array(N), SY = new Float32Array(N), SS = new Float32Array(N);
    const buckets = [];
    for (let b = 0; b < NB * 2; b++) buckets.push([]);

    /* ------------------------------------------------------------ state */
    let mode = 'idle', level = 0, targetLevel = 0.05, micLevel = 0, compactHud = false;
    let rotY = 0, rotX = -0.35, vy = 0, vx = 0, zoom = 1, drag = false, lx = 0, ly = 0;
    let spinMul = 1, step = 1, emaDt = 0.016, last = 0, lastAdj = 0;

    function update(t, dt) {
        let spin = 0.0035; spinMul = 1;
        if (mode === 'wake') { spin = 0.018; spinMul = 4.0; targetLevel = 0.72 + 0.12 * Math.sin(t * 14); }
        else if (mode === 'tool') { spin = 0.024; spinMul = 4.5; targetLevel = 0.28 + 0.14 * Math.sin(t * 7); }
        else if (mode === 'thinking') { spin = 0.015; spinMul = 3.5; targetLevel = 0.22 + 0.12 * Math.sin(t * 5); }
        else if (mode === 'speaking') {
            spin = 0.007; spinMul = 1.7;
            targetLevel = Math.max(0, 0.34 + 0.28 * Math.sin(t * 7.3) * Math.sin(t * 2.9 + 1) + 0.10 * Math.sin(t * 17));
        }
        else if (mode === 'listening') { spin = 0.005; spinMul = 1.3; micLevel *= 0.92; targetLevel = 0.10 + micLevel * 0.9; }
        else if (mode === 'success') { spin = 0.006; spinMul = 1.6; targetLevel = 0.36 + 0.08 * Math.sin(t * 4); }
        else if (mode === 'error') { spin = 0.002; spinMul = 0.6; targetLevel = 0.08 + 0.05 * Math.sin(t * 9); }
        else { targetLevel = 0.04 + 0.025 * Math.sin(t * 1.2); }
        level += (targetLevel - level) * Math.min(1, dt * 9);
        if (!drag) {
            rotY += spin + vy; vy *= 0.94;
            rotX += vx; vx *= 0.90;
            rotX += (-0.35 - rotX) * 0.004;
        }
        emaDt += (dt - emaDt) * 0.05;
        if (t - lastAdj > 2 && emaDt > 0.045 && step < 3) { step++; lastAdj = t; }
    }

    function render(t) {
        ctx.globalCompositeOperation = 'source-over';
        ctx.fillStyle = 'rgba(4,3,2,0.34)';
        ctx.fillRect(0, 0, W, H);

        const cx = W / 2, cy = H / 2 - 48;
        const cScale = compactHud ? 0.84 : 1.0;
        const R = Math.min(W, H) * 0.225 * zoom * cScale * (1 + 0.025 * Math.sin(t * 1.3) + level * 0.10);

        ctx.globalCompositeOperation = 'lighter';
        const g = ctx.createRadialGradient(cx, cy, 0, cx, cy, R * (1.25 + level * 0.5));
        g.addColorStop(0, hsl(70, 0.55 + level * 0.35));
        g.addColorStop(0.25, hsl(55, 0.22));
        g.addColorStop(1, hsl(40, 0));
        ctx.fillStyle = g;
        ctx.fillRect(cx - R * 2, cy - R * 2, R * 4, R * 4);

        const cY = Math.cos(rotY), sY = Math.sin(rotY), cX = Math.cos(rotX), sX = Math.sin(rotX);
        for (let b = 0; b < buckets.length; b++) buckets[b].length = 0;

        for (let i = 0; i < N; i += step) {
            const p = P[i];
            let x, y, z;
            if (p.k === 0) { x = p.x; y = p.y; z = p.z; }
            else {
                const a = p.a + p.w * t * spinMul;
                const x0 = Math.cos(a) * p.r, z0 = Math.sin(a) * p.r;
                const yy = p.y0 * p.ct - z0 * p.st;
                z = p.y0 * p.st + z0 * p.ct;
                x = x0 * p.cz - yy * p.sz;
                y = x0 * p.sz + yy * p.cz;
            }
            const wob = 1 + level * 0.22 * Math.sin(p.ph + t * 7 + (p.k === 0 ? p.y : p.y0) * 5);
            x *= wob; y *= wob; z *= wob;

            const x1 = x * cY + z * sY, z1 = -x * sY + z * cY;
            const y2 = y * cX - z1 * sX, z2 = y * sX + z1 * cX;
            const f = 1 / (1 - z2 * 0.22);
            SX[i] = cx + x1 * R * f;
            SY[i] = cy + y2 * R * f;
            SS[i] = Math.max(0.8, p.s * f * (R / 200) * (1 + level * 0.5)) * (step > 1 ? 1.4 : 1);

            const d = (z2 + 2) / 4;
            const bi = Math.floor(Math.max(0, Math.min(0.999, d * d + 0.12)) * NB);
            buckets[p.hot ? NB + bi : bi].push(i);
        }
        for (let b = 0; b < buckets.length; b++) {
            const arr = buckets[b];
            if (!arr.length) continue;
            ctx.fillStyle = b < NB ? dimStyle[b] : hotStyle[b - NB];
            for (let j = 0; j < arr.length; j++) {
                const i = arr[j], s = SS[i];
                ctx.fillRect(SX[i] - s / 2, SY[i] - s / 2, s, s);
            }
        }
        drawHud(t, cx, cy, R);
    }

    function drawHud(t, cx, cy, R) {
        ctx.globalCompositeOperation = 'lighter';
        const fast = mode === 'thinking' ? 4 : 1;

        const rt = R * 1.62;
        ctx.save();
        ctx.translate(cx, cy);
        ctx.rotate(t * 0.05 * fast);
        ctx.lineWidth = 1;
        ctx.strokeStyle = hsl(55, 0.35);
        ctx.beginPath();
        for (let i = 0; i < 120; i++) {
            const a = i / 120 * 6.2832, l = (i % 10 === 0) ? 12 : (i % 5 === 0) ? 8 : 4;
            ctx.moveTo(Math.cos(a) * rt, Math.sin(a) * rt);
            ctx.lineTo(Math.cos(a) * (rt + l), Math.sin(a) * (rt + l));
        }
        ctx.stroke();
        ctx.restore();

        const arcs = [[1.45, 0.8, 2.2, 0.12, 0.55], [1.52, 3.4, 1.4, -0.18, 0.5], [1.38, 5.2, 1.1, 0.25, 0.45], [1.75, 1.9, 0.7, -0.07, 0.4]];
        ctx.lineWidth = 2;
        for (let i = 0; i < arcs.length; i++) {
            const c = arcs[i], r = R * c[0], a0 = c[1] + t * c[3] * fast;
            ctx.strokeStyle = hsl(60, c[4] * (0.7 + 0.3 * Math.sin(t * 2 + c[1])));
            ctx.beginPath();
            ctx.arc(cx, cy, r, a0, a0 + c[2]);
            ctx.stroke();
        }

        const m = 12, L = 28;
        ctx.lineWidth = 1.5;
        ctx.strokeStyle = hsl(55, 0.55);
        const corners = [[m, m + 42, 1, 1], [W - m, m + 42, -1, 1], [m, H - m, 1, -1], [W - m, H - m, -1, -1]];
        for (let i = 0; i < corners.length; i++) {
            const c = corners[i];
            ctx.beginPath();
            ctx.moveTo(c[0] + c[2] * L, c[1]);
            ctx.lineTo(c[0], c[1]);
            ctx.lineTo(c[0], c[1] + c[3] * L);
            ctx.stroke();
        }
        ctx.fillStyle = hsl(55, 0.5);
        ctx.fillRect(m, cy, 22, 1); ctx.fillRect(W - m - 22, cy, 22, 1);
        ctx.fillRect(cx - 1, m + 44, 1, 12); ctx.fillRect(cx - 1, H - m - 10, 1, 10);

        const wx = W - 40, wy = H - 36;
        ctx.lineWidth = 1.2;
        ctx.strokeStyle = hsl(60, 0.7);
        ctx.beginPath(); ctx.arc(wx, wy, 10, 0, 6.2832); ctx.stroke();
        ctx.beginPath(); ctx.arc(wx, wy, 4.5, t * 2, t * 2 + 4); ctx.stroke();
    }

    let rafId = 0;
    function frame(ts) {
        try {
            const t = ts / 1000;
            const dt = Math.min(0.05, (t - last) || 0.016);
            last = t;
            update(t, dt);
            render(t);
        } catch (e) { console.error(e); }
        rafId = requestAnimationFrame(frame);
    }
    rafId = requestAnimationFrame(frame);

    /* ------------------------------------------------- 3D interaction */
    cv.addEventListener('pointerdown', function (e) {
        drag = true; lx = e.clientX; ly = e.clientY; cv.classList.add('drag');
        try { cv.setPointerCapture(e.pointerId); } catch (err) {}
    });
    cv.addEventListener('pointermove', function (e) {
        if (!drag) return;
        const dx = e.clientX - lx, dy = e.clientY - ly;
        lx = e.clientX; ly = e.clientY;
        rotY += dx * 0.008; rotX += dy * 0.008;
        vy = dx * 0.0012; vx = dy * 0.0006;
        rotX = Math.max(-1.3, Math.min(1.3, rotX));
    });
    const endDrag = function () { drag = false; cv.classList.remove('drag'); };
    cv.addEventListener('pointerup', endDrag);
    cv.addEventListener('pointercancel', endDrag);
    cv.addEventListener('wheel', function (e) {
        e.preventDefault();
        zoom = Math.max(0.55, Math.min(1.9, zoom * (e.deltaY < 0 ? 1.06 : 0.94)));
    }, { passive: false });
    cv.addEventListener('dblclick', function () { zoom = 1; rotX = -0.35; });

    /* ------------------------------------------------ text / log / status */
    const logEl = $('log'), logDrawer = $('log-drawer'), modesDrawer = $('modes-drawer'), cap = $('caption');
    function tail(text) { return text.length > 230 ? '…' + text.slice(-230) : text; }
    function pushLog(cls, text) {
        const d = document.createElement('div');
        d.className = 'm ' + cls;
        d.innerText = text;
        logEl.appendChild(d);
        logEl.scrollTop = logEl.scrollHeight;
        return d;
    }
    let liveEl = null;

    window.updateStatus = function (text) {
        $('status').innerText = text;
        const l = String(text).toLowerCase();
        if (/\bwake\b/.test(l)) mode = 'wake';
        else if (/working|search|install|scanning|vision/.test(l)) mode = 'tool';
        else if (/listen|awaiting|dictat/.test(l)) mode = 'listening';
        else if (/transcrib|think/.test(l)) mode = 'thinking';
        else if (/speak|playing|launch|brows/.test(l)) mode = 'speaking';
        else if (/error|failed|denied|disconnected/.test(l)) mode = 'error';
        else if (/success|done/.test(l)) mode = 'success';
        else mode = 'idle';
    };
    window.addMessage = function (sender, text) {
        if (sender === 'user') { pushLog('u', 'You: ' + text); cap.innerText = '› ' + tail(text); }
        else { pushLog('j', 'JARVIS: ' + text); cap.innerText = tail(text); }
    };
    window.clearChatLog = function () {
        liveEl = null;
        logEl.innerHTML = '';
        cap.innerText = 'Fresh chat ready.';
    };
    window.loadChatLog = function (items) {
        liveEl = null;
        logEl.innerHTML = '';
        if (!Array.isArray(items) || !items.length) {
            cap.innerText = 'Say "Hey Jarvis" or type below.';
            return;
        }
        items.forEach(function (it) {
            if (!it || !it.text) return;
            if (it.sender === 'user') pushLog('u', 'You: ' + it.text);
            else pushLog('j', 'JARVIS: ' + it.text);
        });
        const lastItem = items[items.length - 1];
        if (lastItem && lastItem.text) cap.innerText = tail(lastItem.text);
    };
    window.setChatSessions = function (sessions) {
        const box = $('chat-sessions');
        if (!box) return;
        box.innerHTML = '';
        if (!Array.isArray(sessions)) return;
        sessions.forEach(function (s) {
            const b = document.createElement('button');
            b.className = 'sess-chip' + (s.is_active ? ' active' : '');
            b.innerText = s.day_label + (s.turn_count ? ' (' + s.turn_count + ')' : '');
            b.title = s.day_key + ' — ' + s.title;
            b.onclick = function () { api('switch_chat', s.id); };
            box.appendChild(b);
        });
    };
    window.streamJarvis = function (text) {
        if (!liveEl) liveEl = pushLog('j', '');
        liveEl.innerText = 'JARVIS: ' + text;
        logEl.scrollTop = logEl.scrollHeight;
        cap.innerText = tail(text);
    };
    window.endStream = function () { liveEl = null; };
    window.setLevel = function (x) { micLevel = Math.max(0, Math.min(1, Number(x) || 0)); };
    window.setMemory = function (n) { $('b-mem').innerText = String(n); };
    window.setPersona = function (name) {
        const p = String(name || 'JARVIS').toUpperCase();
        const el = $('b-persona'); if (el) el.innerText = p;
        document.querySelectorAll('.persona-pill').forEach(function (btn) {
            btn.classList.toggle('active', btn.dataset.persona.toUpperCase() === p);
        });
    };
    window.setModel = function (name) { const el = $('b-model'); if (el) el.innerText = String(name || ''); };
    window.setModeState = function (m) {
        const modeName = String(m || 'jarvis').toLowerCase();
        const el = $('b-mode'); if (el) el.innerText = modeName.toUpperCase();
        document.querySelectorAll('.mode-pill').forEach(function (btn) {
            btn.classList.toggle('active', btn.dataset.mode === modeName);
        });
    };
    window.setMicState = function (muted) {
        const b = $('btn-mic');
        if (!b) return;
        b.innerText = muted ? 'MIC: PAUSED' : 'MIC: ON';
        b.style.borderColor = muted ? '#ffd76a' : '';
        b.style.color = muted ? '#ffd76a' : '';
    };
    let typingOn = false;
    window.setTypingState = function (on) {
        typingOn = Boolean(on);
        const b = $('btn-type');
        if (b) {
            b.innerText = on ? 'TYPE: ON' : 'TYPE: OFF';
            b.style.borderColor = on ? '#58e07a' : '';
            b.style.color = on ? '#58e07a' : '';
        }
        if (on) {
            if (document.activeElement === cmd) cmd.blur();
            cap.innerText = 'TYPE ON — click into any external app (Terminal, Editor, Browser) and speak.';
        }
    };
    window.setCallState = function (on) {
        const b = $('btn-call');
        if (!b) return;
        b.innerText = on ? 'CALL: LIVE' : 'CALL: OFF';
        b.style.borderColor = on ? '#66d9ff' : '';
        b.style.color = on ? '#66d9ff' : '';
    };
    window.setSkydiveState = function (on) {
        const b = $('btn-skydive');
        if (!b) return;
        b.innerText = on ? 'SKY: ON' : 'SKY: OFF';
        b.style.borderColor = on ? '#ffd76a' : '';
        b.style.color = on ? '#ffd76a' : '';
    };
    window.setQuietState = function (on) {
        const b = $('btn-quiet');
        if (!b) return;
        b.innerText = on ? 'QUIET: ON' : 'QUIET: OFF';
        b.style.borderColor = on ? '#ffd76a' : '';
        b.style.color = on ? '#ffd76a' : '';
    };
    window.setCompactState = function (on) {
        compactHud = Boolean(on);
        document.body.classList.toggle('compact-hud', compactHud);
        const b = $('btn-compact');
        if (b) {
            b.innerText = compactHud ? 'COMPACT: ON' : 'COMPACT: OFF';
            b.style.borderColor = compactHud ? '#66d9ff' : '';
            b.style.color = compactHud ? '#66d9ff' : '';
        }
    };
    window.setAccess = function (level) {
        const el = $('b-access');
        el.innerText = level;
        el.style.color = level === 'FULL' ? '#7dff9a' : level === 'FILES' ? '#ffd76a' : '#ff8a8a';
        const btn = $('btn-access');
        if (btn) { btn.dataset.level = level; btn.innerText = level; }
    };
    window.setColorsVisible = function (on) {};

    /* ------------------------------------------------------------ colors */
    let themes = {};
    window.initThemes = function (obj) { themes = obj; };
    window.setThemeHSL = function (name, h, s) {
        theme.name = name; theme.h = h; theme.s = s;
        document.documentElement.style.setProperty('--h', h);
        document.documentElement.style.setProperty('--s', s + '%');
        buildStyles();
    };

    /* -------------------------------------------------- permission dialog */
    let permId = null, permTimer = null, permEditable = false;
    function answer(ok, rememberSession = false) {
        if (permId === null) return;
        const id = permId;
        const edited = permEditable ? $('permcmd').value : null;
        window.hidePermission();
        api('permission_response', id, ok, edited, Boolean(ok && rememberSession));
    }
    window.showPermission = function (id, title, detail, editableCmd = null, allowSession = true) {
        permId = id;
        $('permtitle').innerText = title;
        $('permdetail').innerText = detail;
        if (editableCmd !== null && editableCmd !== undefined && String(editableCmd).length > 0) {
            permEditable = true;
            $('permcmd').value = String(editableCmd);
            $('permcmdwrap').classList.add('open');
        } else {
            permEditable = false;
            $('permcmd').value = '';
            $('permcmdwrap').classList.remove('open');
        }
        if (allowSession) $('allow-session').classList.add('open');
        else $('allow-session').classList.remove('open');
        $('perm').classList.add('open');
        clearTimeout(permTimer);
        permTimer = setTimeout(function () { answer(false, false); }, 46000);
    };
    window.hidePermission = function () {
        $('perm').classList.remove('open');
        $('permcmdwrap').classList.remove('open');
        $('allow-session').classList.remove('open');
        permId = null; permEditable = false;
        clearTimeout(permTimer);
    };
    $('allow').onclick = function () { answer(true, false); };
    $('allow-session').onclick = function () { answer(true, true); };
    $('deny').onclick = function () { answer(false, false); };

    /* --------------------------------------------------------- controls */
    const cmd = $('cmd');
    const cmdHistory = [];
    let histIdx = -1;
    function send() {
        const v = cmd.value.trim();
        if (!v) return;
        cmdHistory.push(v);
        if (cmdHistory.length > 50) cmdHistory.shift();
        histIdx = cmdHistory.length;
        cmd.value = '';
        api('submit_text', v);
        if (typingOn) cmd.blur();
        else cmd.focus();
    }
    $('btn-send').onclick = send;
    cmd.addEventListener('keydown', function (e) {
        if (e.key === 'Enter') { send(); return; }
        if (e.key === 'ArrowUp' && cmdHistory.length) {
            e.preventDefault();
            histIdx = Math.max(0, (histIdx === -1 ? cmdHistory.length : histIdx) - 1);
            cmd.value = cmdHistory[histIdx] || '';
        } else if (e.key === 'ArrowDown' && cmdHistory.length) {
            e.preventDefault();
            histIdx = Math.min(cmdHistory.length, histIdx + 1);
            cmd.value = cmdHistory[histIdx] || '';
        }
    });
    document.addEventListener('keydown', function (e) {
        if (e.key === '/' && document.activeElement !== cmd && document.activeElement !== $('permcmd')) {
            e.preventDefault();
            cmd.focus();
        }
    });
    $('btn-call').onclick = function () { api('toggle_call_mode'); };
    $('btn-skydive').onclick = function () { api('toggle_skydive_watch'); };
    $('btn-mic').onclick = function () { api('toggle_mic'); };
    $('btn-type').onclick = function () { api('toggle_typing_plugin'); };
    $('btn-quiet').onclick = function () { api('toggle_quiet_mode'); };
    $('btn-compact').onclick = function () { api('toggle_compact_mode'); };
    $('btn-modes').onclick = function () {
        modesDrawer.classList.toggle('open');
        if (modesDrawer.classList.contains('open')) logDrawer.classList.remove('open');
    };
    $('btn-log').onclick = function () {
        logDrawer.classList.toggle('open');
        if (logDrawer.classList.contains('open')) modesDrawer.classList.remove('open');
        document.body.classList.toggle('log-open', logDrawer.classList.contains('open'));
    };
    $('btn-new-chat').onclick = function () { api('new_chat'); };
    $('btn-save-chat').onclick = function () { api('export_chat'); };
    $('btn-clear-chat').onclick = function () { api('clear_chat', false); };
    $('btn-access').onclick = function () { api('cycle_access'); };
    $('btn-persona').onclick = function () { api('cycle_persona'); };
    document.querySelectorAll('.mode-pill').forEach(function (btn) {
        btn.onclick = function () { api('set_mode', btn.dataset.mode); };
    });
    document.querySelectorAll('.persona-pill').forEach(function (btn) {
        btn.onclick = function () { api('switch_persona', btn.dataset.persona); };
    });
    setTimeout(function () { cmd.focus(); }, 150);
})();
</script>
</body>
</html>
"""

def _default_system_prompt():
    return (
        "You are JARVIS, a highly intelligent, witty, and friendly AI companion. "
        "Answer naturally and concisely in 1 to 3 sentences. "
        "Use plain sentences only: no markdown, lists, emojis or code blocks, because your reply is read aloud. "
        "You have a persistent memory."
    )


chat_memory = [
    {"role": "system", "content": _default_system_prompt()}
]


# --------------------------------------------------------------- helpers ----
def ui_status(window, text):
    try:
        window.evaluate_js(
            f'if (typeof updateStatus === "function") updateStatus({json.dumps(text)});'
        )
    except Exception as e:
        print(f"UI status error: {e}")


def ui_message(window, sender, text):
    try:
        window.evaluate_js(
            f'if (typeof addMessage === "function") addMessage({json.dumps(sender)}, {json.dumps(text)});'
        )
    except Exception as e:
        print(f"UI message error: {e}")


def ui_stream(window, text):
    try:
        window.evaluate_js(
            f'if (typeof streamJarvis === "function") streamJarvis({json.dumps(text)});'
        )
    except Exception as e:
        print(f"UI stream error: {e}")


def ui_stream_end(window):
    try:
        window.evaluate_js(
            'if (typeof endStream === "function") endStream();'
        )
    except Exception as e:
        print(f"UI stream-end error: {e}")


def normalize(text):
    """Lowercase and strip punctuation while preserving Unicode scripts (Tamil, Hindi, English)."""
    cleaned = "".join(
        ch for ch in (text or "").lower()
        if not unicodedata.category(ch).startswith(("P", "S"))
    )
    return " ".join(cleaned.split())


# Words that are part of the *command*, not the thing to search for
FILLER_WORDS = {
    "open", "launch", "play", "search", "youtube", "on", "in", "and", "then",
    "please", "can", "could", "you", "will", "would", "me", "my", "i", "want",
    "to", "for", "some", "a", "an", "the", "hey", "jarvis", "of",
    "start", "run", "close", "quit", "exit", "kill", "app", "application", "program",
    "okay", "ok", "just", "thats", "that", "its", "it", "so", "well", "yeah", "actually", "at", "is",
    "any", "youtubr", "from", "existing", "tab", "tabs", "window", "browser",
    "current", "same", "already", "opened", "there", "here", "via", "using", "with",
    "new", "another", "separate", "create",
    # Tanglish command/filler particles
    "podu", "pannu", "pannunga", "pannungalen", "sollu", "thedu", "kaattu",
    "oru", "konjam", "da", "di", "machan", "bro", "pathi", "la", "nu",
}

_MEDIA_FILLER_PHRASES_RE = re.compile(
    r"\b(?:(?:create|open|start|use|launch|in|on|from)?\s*(?:a\s+|an\s+|the\s+)?(?:new|another|separate)\s+(?:browser\s+)?(?:tab|window)|"
    r"(?:from|in|on|using|with)\s+(?:the\s+|my\s+|an?\s+)?(?:already\s+)?"
    r"(?:existing|current|open|opened|same)\s+(?:youtube|browser|firefox|chrome)?\s*(?:search\s+bar|tab|tabs|window|browser)?|"
    r"(?:in|on|from)\s+(?:the\s+)?(?:youtube|browser|firefox|chrome)(?:\s+(?:search\s+bar|tab|window))?|"
    r"(?:in|on)\s+(?:the\s+)?search\s+bar)\b",
    re.I,
)
_TANGLISH_SONG_WORDS = {"paattu", "pattu", "paatu"}
_APP_FILLER_WORDS = {
    "open", "launch", "start", "run", "close", "closed", "quit", "exit", "kill",
    "please", "can", "could", "you", "will", "would", "me", "my", "i", "want",
    "to", "for", "a", "an", "the", "hey", "jarvis", "okay", "ok", "just", "now",
    "new", "another", "separate", "fresh", "window",
    "app", "application", "program", "in", "on", "from", "via", "using", "with",
    "oru", "konjam", "da", "di", "machan", "bro",
}

_CORR_NOT_THEN_TARGET_RE = re.compile(
    r"^.*?\bnot\s+[^,.;!?]+[,.;!?\s]+(?:(?:actually|no|wait|sorry|instead)[,\s]+)*"
    r"(?:(?:it['’]?s|its|it\s+is|i\s+meant|i\s+mean|play)\s+)(.+)$",
    re.I,
)
_CORR_NOT_COMMA_TARGET_RE = re.compile(
    r"^.*?\bnot\s+[^,.;!?]+[,;]\s*(.+)$",
    re.I,
)
_CORR_PIVOT_RE = re.compile(
    r"(?:^|[,.;!?]\s*|\s+)"
    r"(?:(?:wait\s+no|no\s+wait|no|sorry|oops|correction)[,.;!?\s]+)*"
    r"(?:actually[,.;!?\s]+(?:(?:it['’]?s|its|it\s+is|play)\s+)?|"
    r"(?:wait\s+no|no\s+wait|sorry|oops|i\s+meant|i\s+mean|correction)[,.;!?\s]+(?:(?:it['’]?s|its|it\s+is|play)\s+)?|"
    r"(?:no[,.;!?]\s+)(?:it['’]?s|its|it\s+is)\s+)"
    r"(.+)$",
    re.I,
)
_CORR_TRAILING_NOT_RE = re.compile(
    r"^(.+?)(?:[,.;!?]\s*|\s+)\b(?:not|instead\s+of)\s+\S.*$",
    re.I,
)


def _strip_correction_noise(text):
    """Strip conversational correction noise such as 'not <x>, it's <y>',
    'actually it's <y>', 'no I meant <y>', or trailing ', not <x>'."""
    s = " ".join((text or "").strip().split())
    if not s:
        return ""
    for _ in range(3):
        prev = s
        m = _CORR_NOT_THEN_TARGET_RE.match(s)
        if m:
            s = m.group(1).strip()
            continue
        m = _CORR_NOT_COMMA_TARGET_RE.match(s)
        if m:
            s = m.group(1).strip()
            continue
        m = _CORR_PIVOT_RE.search(s)
        if m and m.group(1).strip():
            # Avoid stripping a literal title like "It's My Life" when no pivot word/no precedes it
            candidate = m.group(1).strip()
            if len(candidate) >= 2:
                s = candidate
                continue
        m = _CORR_TRAILING_NOT_RE.match(s)
        if m and m.group(1).strip(" ,.;!?"):
            s = m.group(1).strip(" ,.;!?")
            continue
        if s == prev:
            break
    return s.strip(" ,.;!?")


def clean_query(norm):
    """'play minnale song in youtube from the existing youtube tab' -> 'minnale song'.
    Also strips conversational correction noise and normalizes Tanglish 'paattu'/'pattu' to 'song'."""
    de_noised = _strip_correction_noise(norm or "")
    stripped = _MEDIA_FILLER_PHRASES_RE.sub(" ", de_noised or norm or "")
    words = []
    for w in stripped.split():
        mapped = "song" if w in _TANGLISH_SONG_WORDS else w
        if mapped in FILLER_WORDS or (words and words[-1] == mapped):
            continue
        words.append(mapped)
    return " ".join(words)


LEAD_WORDS = {"hey", "jarvis", "please", "can", "could", "will", "would", "you", "we", "lets",
              "let", "us", "just", "now", "okay", "ok", "so", "actually", "machan", "bro", "da", "konjam", "oru"}
OPEN_VERBS = {"open", "launch", "start", "run"}
CLOSE_VERBS = {"close", "closed", "quit", "exit", "kill", "terminate", "shutdown", "force"}
END_VERBS = {"close", "closed", "end", "stop", "quit", "exit", "finish", "terminate", "shutdown", "kill", "niruthu", "podhum"}
CHAT_WORDS = {"chat", "conversation", "session"}
_TANGLISH_END_PHRASES = {"stop pannu", "end pannu", "close pannu", "podhum", "niruthu", "chat mudichu"}


def parse_app_command(norm):
    """Parse 'open/close <app>' (English VSO or Tanglish SOV '<app> open pannu')."""
    if (norm or "").strip() in {"new terminal", "new terminal window"}:
        return "open", "terminal"
    stripped_norm = _MEDIA_FILLER_PHRASES_RE.sub(" ", norm or "")
    words = stripped_norm.split()
    i = 0
    while i < len(words) and words[i] in LEAD_WORDS:
        i += 1
    if i >= len(words):
        return None
    verb = words[i]
    if verb in OPEN_VERBS:
        kind = "open"
        name = [w for w in words[i + 1:] if w not in _APP_FILLER_WORDS]
        return kind, " ".join(name)
    if verb in CLOSE_VERBS:
        kind = "close"
        name = [w for w in words[i + 1:] if w not in _APP_FILLER_WORDS]
        return kind, " ".join(name)

    # Tanglish SOV: "<app> open pannu" / "<app> close pannu"
    tail = words[-2:] if len(words) >= 2 else []
    if len(tail) == 2 and tail[1] in {"pannu", "pannunga", "pannungalen"}:
        if tail[0] in OPEN_VERBS:
            name = [w for w in words[i:-2] if w not in _APP_FILLER_WORDS]
            return "open", " ".join(name)
        if tail[0] in CLOSE_VERBS or tail[0] == "mudu":
            name = [w for w in words[i:-2] if w not in _APP_FILLER_WORDS]
            return "close", " ".join(name)
    return None


def _is_jarvis_exit(norm):
    """Returns True if the user wants to shut down JARVIS entirely (not just end the session)."""
    # Direct phrase match
    if norm in JARVIS_EXIT_PHRASES:
        return True
    # Fuzzy: any exit verb + "jarvis" within a short sentence
    words = norm.split()
    has_exit_verb = bool(END_VERBS & set(words))
    has_jarvis = any(
        difflib.SequenceMatcher(None, w, "jarvis").ratio() >= 0.75
        for w in words
    )
    return has_exit_verb and has_jarvis and len(words) <= 5


def is_end_session(norm):
    """'close this chat', 'end the conversation', 'stop pannu', 'podhum' -> end the voice session."""
    if norm in _TANGLISH_END_PHRASES:
        return True
    words = norm.split()
    if not words:
        return False
    if END_VERBS & set(words) and CHAT_WORDS & set(words):
        return True
    i = 0
    while i < len(words) and words[i] in LEAD_WORDS - {"jarvis"}:
        i += 1
    if i < len(words) and words[i] in END_VERBS:
        rest = "".join(words[i + 1:])
        # Whisper hears "Jarvis" as "jar vis", "jar vca", "service"...
        if rest and len(words) - i - 1 <= 2 and difflib.SequenceMatcher(None, rest, "jarvis").ratio() >= 0.6:
            return True
    return False


def flush_mic(mic_stream):
    """Discard audio that piled up while we were transcribing/speaking, so we
    don't record stale audio (or JARVIS's own voice)."""
    try:
        while mic_stream.get_read_available() >= CHUNK:
            mic_stream.read(CHUNK, exception_on_overflow=False)
    except Exception:
        pass


def _highpass_85hz(samples_f32, zi=None):
    """Causal ~85 Hz DC-blocking high-pass filter @ 16 kHz.
    Strips hardware DMIC DC offset (+7000 on AMD ACP) & sub-20 Hz rumble while preserving
    synthetic constant-amplitude test frames unchanged."""
    arr = np.asarray(samples_f32, dtype=np.float32)
    if arr.size == 0 or float(np.std(arr)) <= 1e-4:
        return arr, zi
    try:
        from scipy.signal import lfilter, lfilter_zi
        b = np.array([1.0, -1.0], dtype=np.float64)
        a = np.array([1.0, -0.967], dtype=np.float64)
        if zi is None:
            zi = lfilter_zi(b, a) * float(arr[0])
        y, zi_out = lfilter(b, a, arr.astype(np.float64), zi=zi)
        return y.astype(np.float32), zi_out
    except Exception:
        return (arr - float(np.mean(arr))).astype(np.float32), zi


def _chunk_rms_filtered(raw_bytes, hp_state=None):
    """Compute AC RMS on a raw int16 mic chunk, filtering hardware DC offset & sub-85 Hz drift."""
    samples = np.frombuffer(raw_bytes, dtype=np.int16).astype(np.float32)
    if samples.size == 0:
        return 0.0, hp_state
    filtered, next_state = _highpass_85hz(samples, hp_state)
    rms = float(np.sqrt(np.mean(filtered ** 2)))
    return rms, next_state


def _prepare_wake_chunk(audio_int16):
    """Strip DC bias and smoothly normalize quiet laptop microphone frames using VoiceSession's
    slow EMA envelope tracker so temporal speech contrast for openWakeWord is preserved."""
    arr = np.asarray(audio_int16, dtype=np.float32)
    if arr.size > 0 and float(np.std(arr)) > 1e-4:
        arr, _ = _highpass_85hz(arr)
        audio_int16 = np.clip(arr, -32768, 32767).astype(np.int16)
    return _VOICE_SESSION.prepare_wake_chunk(audio_int16)


def _play_beep():
    """Play a short cached earcon beep so JARVIS starts listening without delay."""
    try:
        beep_path = "/tmp/jarvis_beep.wav"
        if not os.path.exists(beep_path):
            import struct, math
            sr = 22050
            n_samples = int(sr * WAKE_BEEP_MS / 1000)
            fade = min(64, n_samples // 4)
            samples = []
            for i in range(n_samples):
                amp = 0.6
                if i < fade:
                    amp *= i / fade
                elif i >= n_samples - fade:
                    amp *= (n_samples - i) / fade
                samples.append(int(amp * 32767 * math.sin(2 * math.pi * WAKE_BEEP_HZ * i / sr)))
            with wave.open(beep_path, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(struct.pack(f"<{n_samples}h", *samples))
        subprocess.Popen(["aplay", "-q", beep_path],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception as e:
        print(f"Beep error: {e}")


def record_audio(
    mic_stream,
    max_seconds=20,
    silence_seconds=0.5,
    start_timeout=8.0,
    return_array=False,
    pre_roll_ms=300,
    on_capture_stop=None,
    initial_frames=None,
):
    """Record until the speaker stops talking (~450ms trailing silence cutoff),
    keeping a ~300ms pre-roll ring buffer and trimming dead trailing silence."""
    if not initial_frames:
        flush_mic(mic_stream)
    chunk_sec = CHUNK / RATE
    pre_roll_chunks = max(1, int(round((pre_roll_ms / 1000.0) / chunk_sec)))
    pre_roll = deque(maxlen=pre_roll_chunks)
    frames, floor = [], []
    speech_started, silent_chunks = False, 0
    speech_chunks = 0
    max_speech_rms = 0.0
    hp_state = None

    if initial_frames:
        tail = list(initial_frames)[-pre_roll_chunks:]
        barge_onset_thr = min(MIN_SPEECH_RMS, 180.0)
        for raw_d in tail:
            s_rms, hp_state = _chunk_rms_filtered(raw_d, hp_state)
            if s_rms > barge_onset_thr:
                speech_started = True
                speech_chunks += 1
                max_speech_rms = max(max_speech_rms, s_rms)
        if speech_started:
            frames.extend(tail)
        else:
            pre_roll.extend(tail)

    for i in range(int(max_seconds / chunk_sec)):
        data = mic_stream.read(CHUNK, exception_on_overflow=False)
        rms, hp_state = _chunk_rms_filtered(data, hp_state)
        ui_level_push(rms)
        # Collect initial pre-speech chunks for a robust ambient noise floor (never pollute floor with speech!)
        if not speech_started and 2 <= i < 12:
            floor.append(rms)
        base_floor = float(np.median(floor)) if floor else MIN_SPEECH_RMS
        threshold = min(max(MIN_SPEECH_RMS, 2.4 * base_floor), MAX_SPEECH_RMS)

        if rms > threshold:
            if not speech_started:
                frames.extend(pre_roll)
                speech_started = True
            frames.append(data)
            speech_chunks += 1
            max_speech_rms = max(max_speech_rms, rms)
            silent_chunks = 0
        elif speech_started:
            frames.append(data)
            silent_chunks += 1
            if silent_chunks * chunk_sec >= silence_seconds:
                # Trim excessive trailing silence while retaining ~160ms natural pad
                excess = max(0, silent_chunks - 2)
                if excess and len(frames) > excess + pre_roll_chunks:
                    del frames[-excess:]
                break
        else:
            pre_roll.append(data)
            if (i + 1) * chunk_sec >= start_timeout:
                break  # nobody said anything

    ui_level_push(0)
    min_peak_req = max(MIN_SPEECH_RMS * 1.15, (float(np.median(floor)) if floor else MIN_SPEECH_RMS) * 1.85)
    if not speech_started or speech_chunks < 2 or max_speech_rms < min_peak_req:
        # Ignore isolated mic clicks/fan bumps or sub-threshold noise so Whisper doesn't hallucinate.
        return None
    if on_capture_stop is not None:
        try:
            on_capture_stop()
        except Exception:
            pass
    raw_pcm = b"".join(frames)
    if return_array:
        return np.frombuffer(raw_pcm, dtype=np.int16).astype(np.float32) / 32768.0
    with wave.open(CMD_WAV, "wb") as wf:
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(2)
        wf.setframerate(RATE)
        wf.writeframes(raw_pcm)
    return CMD_WAV


# Whisper invents these when it is fed silence or noise instead of speech.
_HALLUCINATIONS = {
    # Classic Whisper noise / silence / YouTube subtitle hallucinations (normalized without trailing punctuation)
    "you", "thanks for watching", "thank you for watching", "thank you so much for watching",
    "thank you very much for watching", "please subscribe", "subscribe to my channel",
    "like and subscribe", "please like and subscribe", "don't forget to like and subscribe",
    "hit the bell icon", "you can see the link in the description below",
    "see the link in the description below", "link in the description below",
    "link in the description", "check the description below", "subtitles by", "subtitled by",
    "translated by", "amara.org", "subtitles by the amara.org community", "transcription by",
    "caption by", "captions by", "...", ".", "- -", "bye", "hmm",
    "mm-hmm", "mmm", "mhm", "i'll see you next time", "see you later",
    "see you next time", "see you in the next video", "thanks for tuning in",
    "this video is brought to you by", "brought to you by", "sponsored by",
    "[music]", "[ music ]", "[applause]", "[laughter]",
    "[silence]", "[ silence ]", "(silence)",
    "i'll be right back", "stay tuned", "thank you for listening",
    "[inaudible]", "( inaudible )", "hey joe", "ndi.gov",
    "i have thought about it for a long time", "nice. i have thought about it for a long time",
    "i've thought about it for a long time",
    "we'll have a chat with some other", "oh", "ah", "uh", "um", "eh", "er", "huh",
}
_HALLUCINATION_SUBSTRINGS = (
    "thanks for watching",
    "thank you for watching",
    "thank you so much for watching",
    "thank you very much for watching",
    "link in the description",
    "see the link in the description",
    "description below",
    "like and subscribe",
    "subscribe to my channel",
    "subscribe to the channel",
    "please subscribe",
    "hit the bell icon",
    "amara.org",
    "subtitles by",
    "subtitled by",
    "transcription by",
    "captions by",
    "caption by",
    "brought to you by",
    "see you in the next video",
    "see you next time",
    "thank you for listening",
    "thanks for tuning in",
    "ndi.gov",
    "at the bottom of",
    "we'll have a chat with some other",
    "www.",
)
_PROMPT_ECHO = "desktop assistant named jarvis"


def _strip_hallucination(text):
    """Drop transcript text that is really Whisper filling in silence or repeating noise syllables.
    Returns "" when the text looks like an artifact, else the cleaned text."""
    t = text.strip()
    if not t:
        return ""
    low = t.lower().strip(" .!?,-\u2026")
    if not low or low in _HALLUCINATIONS:
        return ""
    # our own initial_prompt coming back verbatim
    if _PROMPT_ECHO in low or low.startswith(("voice commands for a desktop assistant", "voice commands for jarvis", "jarvis multilingual commands")):
        return ""
    if low.strip(".!") in (WHISPER_PROMPT.lower().strip(".!"), WHISPER_HOTWORDS.lower().strip(".!")):
        return ""
    for junk in _HALLUCINATION_SUBSTRINGS:
        if junk in low:
            return ""
    # Drop Whisper repetition-loop & vowel/char-stretch artifacts (e.g. "animaaaaaaaaa...", "ndra, ndra...", "وانا كم! وانا كم")
    if re.search(r"(.)\1{5,}", low):
        return ""
    if re.search(r"\b([a-z]{2,})\b(?:[\s,.-]+\1\b){2,}", low):
        return ""
    # Unicode word / short-phrase repetition loops (catches Arabic/Tamil/Hindi hallucinations)
    if re.search(r"(\S{2,})(?:[\s,!.\-?]+\1){2,}", low):
        return ""
    if re.search(r"(\S+\s+\S+)(?:[\s,!.\-?]+\1)+", low):
        return ""
    words = re.findall(r"[a-z]{2,}", low)
    # Drop isolated consonant-cluster / impossible-coda Whisper noise bursts (e.g. "spurpotp")
    if len(words) <= 2 and any(
        re.search(r"[bcdfghjklmnpqrstvwxyz]{4,}", w)
        or (len(w) >= 6 and re.search(r"[bdgjkptqvxz][ptkbdg]$", w))
        for w in words
    ):
        return ""
    if len(words) >= 6 and (len(set(words)) / len(words)) < 0.45:
        return ""
    return t


_current_voice = {
    "name": next(
        (
            name for name in ("ryan", "joe", "kusal", "libritts", "lessac")
            if voice_manager.is_voice_available(name)
        ),
        "libritts",
    )
}
_current_personality = {"name": "jarvis"}


def _voice_path(name):
    onnx, _ = voice_manager.resolve_voice_paths(name)
    if onnx:
        return onnx
    return os.path.join(JARVIS_DIR_ABS, VOICE_MODELS[name]["file"])


def _voice_cfg_path(name):
    _, cfg = voice_manager.resolve_voice_paths(name)
    if cfg:
        return cfg
    return _voice_path(name) + ".json"


def voice_available(name):
    """True if the model file exists locally (preferring medium-quality models)."""
    return voice_manager.is_voice_available(name) or (
        os.path.isfile(_voice_path(name)) and os.path.isfile(_voice_cfg_path(name))
    )


def voice_list():
    """[(name, gender, label, available)] for each registered voice."""
    return [(n, VOICE_MODELS[n]["gender"], VOICE_MODELS[n]["label"], voice_available(n))
            for n in VOICE_MODELS]


def current_voice():
    return _current_voice["name"]


def set_voice(name, download_if_missing=False, window=None, persist=True):
    """Switch to a registered voice. Returns (ok, message)."""
    alias = VOICE_ALIASES.get(name, name)
    if alias not in VOICE_MODELS:
        return False, f"I don't have a voice called {name}. Try: " + ", ".join(VOICE_MODELS) + "; or say male/female."
    if not voice_available(alias):
        if not download_if_missing:
            return (False,
                    f"The {alias} voice needs to be downloaded first. Say: download voice {alias}, or switch to lessac which is ready.")
        if window is not None:
            ui_status(window, "Downloading voice...")
            respond(window, f"Downloading the {alias} voice. This takes a few seconds.", "Downloading voice...", log=False)
        ok = _download_voice(alias)
        if not ok:
            return False, f"Download failed for voice {alias}. Try again later or use lessac."
    _current_voice["name"] = alias
    if persist:
        cfg = _read_json(CONFIG_PATH, {})
        cfg["voice"] = alias
        _write_json(CONFIG_PATH, cfg)
    label = VOICE_MODELS[alias]["label"]
    return True, f"Voice changed to {label}."


def _download_voice(name):
    """Download the onnx + json for a voice. Returns True on success."""
    info = VOICE_MODELS.get(name)
    if not info or not info.get("hf"):
        return False
    ok = True
    for url_key, path in (("hf", _voice_path(name)), ("cfg_hf", _voice_cfg_path(name))):
        url = info.get(url_key)
        if not url:
            continue
        tmp = path + ".part"
        try:
            with requests.get(url, stream=True, timeout=180) as r:
                r.raise_for_status()
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(chunk_size=64 * 1024):
                        if chunk:
                            f.write(chunk)
            if os.path.exists(path):
                os.remove(path)
            os.replace(tmp, path)
        except Exception as e:
            print(f"Voice download failed ({url}): {e}")
            if os.path.exists(tmp):
                try: os.remove(tmp)
                except: pass
            ok = False
    return ok and voice_available(name)


_last_spoken_info = {"norm": "", "ts": 0.0}
_recent_spoken_history = deque(maxlen=8)


def _echo_words(text):
    return [w for w in re.findall(r"[a-z0-9']+", (text or "").lower()) if len(w) > 2]


def _record_tts_spoken(text):
    norm_t = normalize(text or "")
    now_t = time.time()
    if norm_t:
        _last_spoken_info["norm"] = norm_t
        _last_spoken_info["ts"] = now_t
        _recent_spoken_history.append((now_t, text))


def _is_tts_echo(command_text, window_sec=20.0, interrupted=False):
    """Return True when Whisper transcribed JARVIS's own recent TTS speaker output
    (OpenUltron substring + >=70% content-word overlap guard over last 20s).
    When interrupted=True (user actively barged in during speech), bypass aggressive
    overlap dropping so user interruptions are never swallowed."""
    if not interrupted and voice_manager.is_speaking():
        return True
    now_t = time.time()
    cmd_norm = normalize(command_text or "")
    if not cmd_norm:
        return False
    if interrupted:
        last_norm = _last_spoken_info.get("norm") or ""
        return bool(last_norm and len(cmd_norm) >= 16 and cmd_norm in last_norm)

    # 1) Recent substring overlap check (within 4.5s)
    age = now_t - float(_last_spoken_info.get("ts") or 0.0)
    last_norm = _last_spoken_info.get("norm") or ""
    if last_norm and age <= 4.5 and len(cmd_norm) >= 10 and (cmd_norm in last_norm or last_norm in cmd_norm):
        return True

    # 2) OpenUltron content-word overlap check across recent spoken sentences (within window_sec)
    heard_words = _echo_words(command_text)
    if len(heard_words) < 2:
        return False
    recent_texts = [txt for ts, txt in _recent_spoken_history if (now_t - ts) <= window_sec]
    if last_norm and age <= window_sec:
        recent_texts.append(last_norm)
    spoken_vocab = set(_echo_words(" ".join(recent_texts)))
    if not spoken_vocab:
        return False
    overlap = sum(1 for w in heard_words if w in spoken_vocab)
    return overlap >= 0.7 * len(heard_words)


def speak(text):
    """Blocking TTS via unified voice_manager. Waits TTS_COOLDOWN after uninterrupted
    playback so the mic does not pick up JARVIS's own voice."""
    if quiet_mode_on():
        return True
    clean = voice_manager.sanitize_spoken_text(text)
    if not clean:
        return True
    _record_tts_spoken(clean)
    ok = voice_manager.synthesize_and_play(
        clean,
        persona_id="jarvis",
        wav_path=TTS_WAV,
        blocking=True,
        voice_id=current_voice(),
    )
    if ok:
        _record_tts_spoken(clean)
        time.sleep(TTS_COOLDOWN)
        return True
    print(f"[Voice] Speech output failed for the selected '{current_voice()}' voice.")
    return False


# ---------- personality / buddy mode ----------
def current_personality():
    return _current_personality["name"]


def set_personality(name, persist=True):
    if name not in PERSONALITY_MODES:
        return False, f"Available modes: " + ", ".join(PERSONALITY_MODES) + "."
    _current_personality["name"] = name
    if persist:
        cfg = _read_json(CONFIG_PATH, {})
        cfg["personality"] = name
        _write_json(CONFIG_PATH, cfg)
    ui_eval(f"if (typeof setModeState === 'function') setModeState({json.dumps(name)});")
    return True, f"Mode: {PERSONALITY_MODES[name]['label']}."


def personality_tokens(base, fast_mode):
    mode = PERSONALITY_MODES[current_personality()]
    ceiling = mode["tokens"]
    n = base if not fast_mode else max(70, base - 60)
    return min(n, ceiling)


def respond(window, reply, status, log=True):
    print(f"JARVIS: {reply}")
    ui_message(window, "jarvis", reply)
    if log:
        mem_log_action(reply)          # remembered, so JARVIS can say what it did earlier
    if quiet_mode_on():
        next_status = "Listening (Live Call)..." if (status == "Standby" and call_mode_on()) else status
        ui_status(window, next_status)
        return
    ui_status(window, "Speaking...")   # orb animates while the voice plays
    spoken = speak(reply) is not False # blocks until finished
    next_status = (
        "Voice unavailable (check audio output)"
        if not spoken
        else ("Listening (Live Call)..." if (status == "Standby" and call_mode_on()) else status)
    )
    ui_status(window, next_status)


player_proc = None


def stop_player():
    global player_proc
    if player_proc and player_proc.poll() is None:
        player_proc.terminate()
    player_proc = None


_YT_VIDEO_ID_RE = re.compile(r'"videoId"\s*:\s*"([A-Za-z0-9_-]{11})"|/watch\?v=([A-Za-z0-9_-]{11})')


def resolve_youtube_watch_url(query, timeout=4.0):
    """Resolve the top matching YouTube watch URL (https://www.youtube.com/watch?v=...)
    from a query string. Returns None if lookup fails."""
    cleaned = clean_query(normalize(query or "")) or (query or "").strip()
    if not cleaned:
        return None
    search_url = f"https://www.youtube.com/results?search_query={urllib.parse.quote(cleaned)}"
    try:
        resp = requests.get(
            search_url,
            timeout=timeout,
            headers={"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) Firefox/128.0"},
        )
        if resp.status_code == 200 and resp.text:
            m = _YT_VIDEO_ID_RE.search(resp.text)
            if m:
                vid = m.group(1) or m.group(2)
                if vid:
                    return f"https://www.youtube.com/watch?v={vid}"
    except Exception as e:
        print(f"[YouTubeLookup] Watch URL lookup fallback ({e})")
    return None


def _trigger_browser_play_fallback(win_id=None, delay=1.8):
    """After opening a watch URL, wait ~1.8s and ensure playback starts even on an
    unconfigured browser session (without toggling/pausing if already playing)."""
    if delay and delay > 0:
        time.sleep(delay)

    if shutil.which("playerctl"):
        try:
            st = subprocess.run(["playerctl", "status"], capture_output=True, text=True, timeout=2)
            if st.returncode == 0 and st.stdout.strip().lower() == "playing":
                return "already_playing"
            pl = subprocess.run(["playerctl", "play"], capture_output=True, text=True, timeout=2)
            if pl.returncode == 0:
                return "playerctl_play"
        except Exception:
            pass

    if os.environ.get("DISPLAY"):
        if win_id and shutil.which("wmctrl"):
            try:
                subprocess.run(["wmctrl", "-ia", win_id], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=2)
                time.sleep(0.12)
            except Exception:
                pass
        if shutil.which("xdotool"):
            for key_name in ("k", "XF86AudioPlay"):
                try:
                    r = subprocess.run(["xdotool", "key", key_name], capture_output=True, timeout=2)
                    if r.returncode == 0:
                        return f"xdotool_{key_name}"
                except Exception:
                    continue
        if win_id:
            try:
                import pyautogui
                pyautogui.press("k")
                return "pyautogui_k"
            except Exception:
                pass
    return None


def play_on_youtube(query, new_tab=False, new_window=False):
    """Resolve the top matching YouTube watch URL and open it in the dedicated single
    'song' tab (or a new tab/window when requested), with a delayed playback fallback."""
    cleaned = clean_query(normalize(query or "")) or (query or "").strip()
    if not cleaned:
        return (
            open_url_browser("https://www.youtube.com", slot="song", new_tab=new_tab, new_window=True)
            if new_window else open_url_browser("https://www.youtube.com", slot="song", new_tab=new_tab)
        )
    search_url = f"https://www.youtube.com/results?search_query={urllib.parse.quote(cleaned)}"
    if should_bypass_permission(title="OPEN_BROWSER_URL", detail=search_url):
        network_permission._log_audit("FULL_ACCESS_AUTO_APPROVE", f"Action=OPEN_BROWSER_URL Dest={search_url}")
    else:
        allowed = network_permission.request_network_access(
            action="OPEN_BROWSER_URL",
            destination=search_url,
            data_summary=f"YouTube search & playback: {cleaned}",
            window=WINDOW,
        )
        if not allowed:
            print(f"[OfflineSecurity] Blocked outbound YouTube playback: {search_url}")
            return False
    ensure_browser_autoplay()
    target_url = resolve_youtube_watch_url(cleaned) or search_url
    ok = open_url_in_slot("song", target_url, new_tab=new_tab, new_window=True) if new_window else open_url_in_slot("song", target_url, new_tab=new_tab)
    if ok and "/watch?v=" in target_url:
        win_id = _browser_tab_slots.get("song", {}).get("win_id")
        threading.Thread(
            target=_trigger_browser_play_fallback,
            kwargs={"win_id": win_id, "delay": 1.8},
            daemon=True,
        ).start()
    return ok


# ------------------------------------------------------ installed apps ----
_app_index = None

DESKTOP_DIRS = [
    "/usr/share/applications",
    "/usr/local/share/applications",
    "/var/lib/flatpak/exports/share/applications",
    "/var/lib/snapd/desktop/applications",
    os.path.expanduser("~/.local/share/applications"),
    os.path.expanduser("~/.local/share/flatpak/exports/share/applications"),
]


def build_app_index():
    """Read every installed application's .desktop file -> {spoken-style name: entry}."""
    entries = []
    for d in DESKTOP_DIRS:
        for path in glob.glob(os.path.join(d, "*.desktop")):
            cp = configparser.RawConfigParser(strict=False, interpolation=None)
            cp.optionxform = str  # keep key case ("Name", "Exec")
            try:
                cp.read(path, encoding="utf-8")
                sec = cp["Desktop Entry"]
            except Exception:
                continue
            if sec.get("Type") != "Application" or not sec.get("Exec"):
                continue
            if sec.get("NoDisplay", "").lower() == "true" or sec.get("Hidden", "").lower() == "true":
                continue
            stem = os.path.basename(path)[:-len(".desktop")]
            entries.append({
                "name": sec.get("Name", stem),
                "generic": sec.get("GenericName", ""),
                "id": stem,
                "exec": sec["Exec"],
            })

    index = {}
    for e in entries:                       # real names win...
        index.setdefault(normalize(e["name"]), e)
    for e in entries:                       # ...then generic names and ids
        if e["generic"]:
            index.setdefault(normalize(e["generic"]), e)
        index.setdefault(normalize(re.sub(r"[._-]", " ", e["id"])), e)
    print(f"Indexed {len(entries)} installed applications")
    return index


def get_app_index():
    global _app_index
    if _app_index is None:
        _app_index = build_app_index()
    return _app_index


def find_app(spoken, allow_fuzzy=True):
    index = get_app_index()
    keys = list(index)
    for cand in dict.fromkeys([ALIASES.get(spoken, spoken), spoken]):
        if cand in index:
            return index[cand]
        if not allow_fuzzy:
            continue
        words = cand.split()
        hits = [k for k in keys if all(w in k.split() for w in words)]
        if hits:
            return index[min(hits, key=len)]
        close = difflib.get_close_matches(cand, keys, n=1, cutoff=0.7)  # tolerates Whisper mishearings
        if close:
            return index[close[0]]
        first = {k.split()[0]: k for k in keys}  # "telegran" -> "telegram desktop"
        close = difflib.get_close_matches(cand, list(first), n=1, cutoff=0.75)
        if close:
            return index[first[close[0]]]
    return None


def launch_app(entry):
    if shutil.which("gtk-launch"):
        cmd = ["gtk-launch", entry["id"]]
    else:
        cmd = shlex.split(re.sub(r"%[a-zA-Z%]", "", entry["exec"]))
    subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)


_TERMINAL_EMULATORS = (
    "gnome-terminal", "xfce4-terminal", "konsole", "mate-terminal",
    "kitty", "alacritty", "x-terminal-emulator", "xterm",
)


def _find_terminal_emulator():
    """Return the first installed Linux terminal emulator executable path."""
    for name in _TERMINAL_EMULATORS:
        path = shutil.which(name)
        if path:
            return path
    return None


def _build_terminal_argv(term_bin, cmd_str):
    """Build argv that opens an interactive terminal and runs |cmd_str|, staying open afterward."""
    base = os.path.basename(term_bin or "")
    shell_cmd = f"{cmd_str}; exec bash"
    if base in ("xfce4-terminal", "konsole", "mate-terminal", "xterm"):
        return [term_bin, "-e", f"bash -lc {shlex.quote(shell_cmd)}"]
    return [term_bin, "--", "bash", "-lc", shell_cmd]


def find_cli_app(spoken):
    """Locate an executable CLI command in PATH or ~/.local/bin (e.g. 'agy', 'htop', 'btop')."""
    raw = (spoken or "").strip()
    if not raw or len(raw.split()) != 1:
        return None
    if not re.fullmatch(r"[A-Za-z0-9._+-]{1,48}", raw):
        return None
    for cand in (raw, raw.lower()):
        hit = shutil.which(cand)
        if hit:
            return hit
        local_bin = os.path.expanduser(f"~/.local/bin/{cand}")
        if os.path.isfile(local_bin) and os.access(local_bin, os.X_OK):
            return local_bin
    return None


def _launch_cli_in_terminal(cmd_str, dry_run=False):
    """Launch |cmd_str| inside a visible Linux terminal emulator."""
    term_bin = _find_terminal_emulator()
    if not term_bin:
        return False, None
    argv = _build_terminal_argv(term_bin, cmd_str)
    if dry_run:
        return True, argv
    subprocess.Popen(argv, cwd=HOME, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    return True, argv


_IN_TERMINAL_CMD_RE = re.compile(
    r"^\s*(?:hey\s+jarvis[, ]+)?(?:please\s+|can\s+you\s+|could\s+you\s+|will\s+you\s+)?"
    r"(?:(?:open|run|launch|start|execute)\s+)?(.+?)\s+"
    r"(?:in|inside|on)\s+(?:the\s+|a\s+|new\s+|another\s+|fresh\s+)?terminal(?:\s+window)?[.!?]*\s*$",
    re.I,
)
_OPEN_TERMINAL_AND_RUN_RE = re.compile(
    r"^\s*(?:hey\s+jarvis[, ]+)?(?:please\s+|can\s+you\s+|could\s+you\s+|will\s+you\s+)?"
    r"(?:open|launch|start)\s+(?:the\s+|a\s+|new\s+)?terminal(?:\s+window)?\s+"
    r"(?:and\s+(?:then\s+)?|to\s+)(?:run|execute|launch|start|open|type)\s+(.+?)[.!?]*\s*$",
    re.I,
)
_TYPING_PREFIX_CHECK_RE = re.compile(r"^\s*(?:hey\s+jarvis[, ]+)?(?:please\s+)?type\b", re.I)
_SHELL_BUILTINS = {"echo", "cd", "pwd", "export", "alias", "history", "source", "true", "false"}


def handle_terminal_launch_command(window, command, norm):
    """Universally handle '<cmd> in terminal', 'open/run <cmd> in terminal', and
    'open terminal and run/type <cmd>' by running the command inside a live terminal window."""
    raw = (command or "").strip()
    if not raw:
        return False
    m_open = _OPEN_TERMINAL_AND_RUN_RE.match(raw)
    if m_open:
        target_cmd = m_open.group(1).strip()
    else:
        if _TYPING_PREFIX_CHECK_RE.match(raw):
            return False
        m = _IN_TERMINAL_CMD_RE.match(raw)
        if not m:
            return False
        target_cmd = m.group(1).strip()
    target_cmd = re.sub(r"^(?:the|a|an)\s+", "", target_cmd, flags=re.I).strip()
    target_cmd = re.sub(r"(?<=\w)\.$", "", target_cmd)
    if not target_cmd or target_cmd.lower() in {"terminal", "command", "shell"}:
        return False
    if any(re.search(p, target_cmd, re.I) for p in BLOCKED_COMMANDS):
        respond(window, "I won't run that blocked command in the terminal.", "Standby")
        return True

    first_tok = shlex.split(target_cmd)[0] if target_cmd else ""
    cli_path = find_cli_app(first_tok)
    if not cli_path and first_tok.lower() not in _SHELL_BUILTINS:
        respond(window, f"I couldn't find the command {first_tok} on this system.", "App Not Found")
        return True

    risk = tool_registry.classify_command_risk(target_cmd)
    if not should_bypass_permission(title="RUN_IN_TERMINAL", detail=target_cmd, command=target_cmd, risk=risk):
        if not load_perms().get("shell") and access_level() != "FULL":
            respond(window, "Terminal access is locked. Give full access or switch to FULL mode first.", "Standby")
            return True
        allowed, target_cmd = ask_command_permission(
            window,
            "OPEN IN TERMINAL?",
            f"Run '{target_cmd}' inside a new Terminal window.",
            initial_command=target_cmd,
            risk=risk,
        )
        if not allowed:
            respond(window, "Okay, cancelled opening that in Terminal.", "Standby")
            return True
        if any(re.search(p, target_cmd, re.I) for p in BLOCKED_COMMANDS):
            respond(window, "I won't run that blocked command in the terminal.", "Standby")
            return True

    ok, _argv = _launch_cli_in_terminal(target_cmd)
    if not ok:
        respond(window, "I couldn't find a terminal emulator installed on this system.", "App Not Found")
        return True
    respond(window, f"Opening {target_cmd} in Terminal.", "Launching App...")
    return True


def _kill_by_name(name):
    """Try progressively broader kill strategies.
    Returns True if at least one process was terminated.
    """
    name = name.strip()
    if not name:
        return False

    # Strategy 1: exact binary name match (fastest, safest)
    r = subprocess.run(["pkill", "-x", name[:15]], capture_output=True)
    if r.returncode == 0:
        return True

    # Strategy 2: full command-line substring match (catches wrappers / args)
    r = subprocess.run(["pkill", "-f", re.escape(name)], capture_output=True)
    if r.returncode == 0:
        return True

    # Strategy 3: scan /proc for any process whose comm or cmdline contains the name
    killed = False
    try:
        for pid_dir in os.listdir("/proc"):
            if not pid_dir.isdigit():
                continue
            try:
                comm_path = f"/proc/{pid_dir}/comm"
                cmd_path  = f"/proc/{pid_dir}/cmdline"
                comm = open(comm_path).read().strip() if os.path.exists(comm_path) else ""
                cmd  = open(cmd_path).read().replace("\x00", " ").strip() if os.path.exists(cmd_path) else ""
                if (name.lower() in comm.lower() or name.lower() in cmd.lower()):
                    os.kill(int(pid_dir), 15)   # SIGTERM first
                    time.sleep(0.15)
                    try:
                        os.kill(int(pid_dir), 9)   # SIGKILL if still alive
                    except ProcessLookupError:
                        pass                        # already gone — good
                    killed = True
            except (PermissionError, FileNotFoundError, ValueError):
                continue
    except Exception:
        pass
    return killed


def close_app(entry):
    """Terminate the app associated with a .desktop entry.
    Uses a cascade of kill strategies so background/Flatpak/Snap processes
    are reliably found and terminated even when pkill -x misses them.
    """
    # Derive candidate process names from the .desktop Exec field
    candidates = set()
    try:
        raw_exec = re.sub(r"%[a-zA-Z%]", "", entry.get("exec", ""))
        exe = os.path.basename(shlex.split(raw_exec)[0])
        if exe not in {"flatpak", "snap", "env", "sh", "bash", "python", "python3"}:
            candidates.add(exe)
        # Also try the app id stem (e.g. "org.mozilla.firefox" → "firefox")
        app_id = entry.get("id", "")
        stem = app_id.split(".")[-1].lower()
        if stem and stem not in {"app", "desktop"}:
            candidates.add(stem)
        # And the display name lowercased
        display = normalize(entry.get("name", "")).split()[0]
        if display:
            candidates.add(display)
    except Exception:
        pass

    if not candidates:
        return False

    killed = any(_kill_by_name(c) for c in candidates)
    return killed


# ---------------------------------------------------- typing / dictation ----
_typing_mode = {
    "on": False,
    "target": None,
    "speed": os.environ.get("JARVIS_TYPING_SPEED", "human").strip().lower() or "human",
    "has_typed": False,
    "ended_with_newline": False,
}

TYPING_ON_PHRASES = {
    "start typing", "typing mode", "typing mode on", "start dictation",
    "dictation mode", "dictation mode on", "type mode", "start typing mode",
    "voice to type", "voice typing", "type plugin", "start type plugin",
    "enable typing mode", "write what i say", "type what i say", "dictate",
}
TYPING_OFF_PHRASES = {
    "stop typing", "stop typing mode", "typing mode off", "end typing",
    "stop dictation", "end dictation", "dictation mode off", "type mode off",
    "stop voice typing", "disable typing mode", "stop type plugin", "exit typing mode",
}
_START_TYPING_TARGET_RE = re.compile(
    r"^\W*(?:hey jarvis\W+)?(?:please\s+)?(?:start\s+typing|start\s+dictation|dictate|voice\s+typing)\s+(?:in|into|on)\s+(?:the\s+|a\s+)?(.+?)\s*[.!?]*$",
    re.I,
)
_TYPING_SPEED_RE = re.compile(
    r"\b(?:typing\s+speed|type\s+speed)\s+(slow|careful|human|normal|fast)\b|\btype\s+(faster|slower)\b",
    re.I,
)
_HUMAN_TYPING_PROFILES = {
    "slow": (75, 145, 0.14, 0.32),      # careful hunting-and-pecking
    "human": (42, 96, 0.06, 0.19),      # natural human ~55-75 WPM
    "normal": (42, 96, 0.06, 0.19),
    "fast": (20, 48, 0.03, 0.09),       # brisk programmer typing
}
TYPE_RE = re.compile(r"^\W*(?:hey jarvis\W+)?(?:please\s+)?type(?:\s+that)?\s*[:,]?\s+(.+?)\s*$",
                     re.I | re.S)
_LEAD_TARGET_TYPE_RE = re.compile(
    r"^\W*(?:hey jarvis\W+)?(?:in|into|inside|on)\s+(?:the\s+|a\s+)?([a-z0-9._ -]{2,32}?)[,\s]+(?:please\s+)?type(?:\s+that)?\s*[:,]?\s+(.+?)\s*$",
    re.I | re.S,
)
_TYPE_ENTER_RE = re.compile(r"\s+(?:and\s+)?(?:press|hit)\s+(?:the\s+)?enter(?:\s+key)?\s*[.!?]*$", re.I)
_TYPE_TAIL_TARGET_RE = re.compile(
    r"^(.+?)\s+(?:in|into|inside|on)\s+(?:the\s+|a\s+)?([a-z0-9._-]+(?:\s+[a-z0-9._-]+)?)\s*[.!?]*$",
    re.I,
)
_COMMON_UI_TARGETS = {
    "terminal", "console", "shell", "browser", "firefox", "chrome", "chromium",
    "brave", "edge", "code", "vscode", "editor", "window", "search", "bar",
    "tab", "box", "slack", "discord", "telegram", "whatsapp", "obsidian",
    "notion", "pycharm", "intellij", "postman", "files", "nemo", "nautilus",
    "gedit", "kate", "vim", "nvim", "agy", "antigravity", "konsole", "kitty",
    "alacritty", "chatgpt", "youtube", "gmail", "github", "notepad",
}


def _list_open_window_titles():
    if not shutil.which("wmctrl"):
        return []
    try:
        out = subprocess.check_output(["wmctrl", "-l"], text=True, timeout=2, stderr=subprocess.DEVNULL)
        return [line.lower() for line in out.splitlines() if line.strip()]
    except Exception:
        return []


def _is_known_typing_target(cand):
    low = (cand or "").strip().lower()
    if not low:
        return False
    if low in _COMMON_UI_TARGETS or low in ALIASES or low in SITES:
        return True
    if find_cli_app(low) is not None or find_app(low, allow_fuzzy=False) is not None:
        return True
    return any(low in title for title in _list_open_window_titles())


def _get_active_window_name():
    """Return the currently focused X11 window title (lowercase), or '' if unavailable."""
    if not os.environ.get("DISPLAY") or not shutil.which("xdotool"):
        return ""
    try:
        out = subprocess.check_output(
            ["xdotool", "getactivewindow", "getwindowname"],
            text=True, timeout=1.5, stderr=subprocess.DEVNULL,
        )
        return out.strip().lower()
    except Exception:
        return ""


def _is_self_window_focused():
    """Return True if JARVIS's own HUD window currently holds keyboard focus."""
    title = _get_active_window_name()
    return bool(title and ("jarvis ai control center" in title or title == "jarvis"))


def _focus_window_hint(target):
    """Best-effort window focus by title/class hint via wmctrl before typing into ANY target app."""
    hint = (target or "").strip().lower()
    if not hint:
        return False
    if hint == "vscode":
        hint = "code"
    elif hint == "browser":
        hint = "firefox"
    elif hint in ALIASES:
        hint = ALIASES[hint].split()[0]
    if shutil.which("wmctrl"):
        try:
            r = subprocess.run(["wmctrl", "-a", hint], capture_output=True, timeout=2)
            if r.returncode == 0:
                time.sleep(0.15)
                return True
        except Exception:
            pass
    return False


def _parse_typing_payload(raw_text, preset_target=None):
    """Extract clean text to type, optional target window hint, and press_enter flag.
    Works universally for any open window, installed app, CLI tool, or known target."""
    text = (raw_text or "").strip()
    press_enter = False
    if _TYPE_ENTER_RE.search(text):
        text = _TYPE_ENTER_RE.sub("", text).strip()
        press_enter = True
    target = preset_target
    if not target:
        tm = _TYPE_TAIL_TARGET_RE.match(text)
        if tm:
            candidate_text = tm.group(1).strip()
            candidate_target = tm.group(2).strip().lower()
            if candidate_text and _is_known_typing_target(candidate_target):
                text = candidate_text
                target = candidate_target
    return text, target, press_enter


def _match_typing_command(command):
    """Match either 'type <text> [in <app>]' or 'in <app> type <text>'."""
    m_lead = _LEAD_TARGET_TYPE_RE.match(command or "")
    if m_lead:
        cand_target = m_lead.group(1).strip()
        if _is_known_typing_target(cand_target):
            return m_lead.group(2).strip(), cand_target.lower()
    m = TYPE_RE.match(command or "")
    if m:
        return m.group(1).strip(), None
    return None, None


def typing_mode_on():
    return bool(_typing_mode["on"])


def set_typing_mode(enabled, target=None, speed=None):
    """Enable or disable the offline live voice-to-type dictation plugin."""
    _typing_mode["on"] = bool(enabled)
    if target is not None or not enabled:
        _typing_mode["target"] = target if enabled else None
    if speed and speed.lower() in _HUMAN_TYPING_PROFILES:
        _typing_mode["speed"] = speed.lower()
    _typing_mode["has_typed"] = False
    _typing_mode["ended_with_newline"] = False
    ui_eval(f"if (typeof setTypingState === 'function') setTypingState({json.dumps(bool(enabled))});")
    return bool(_typing_mode["on"])


def _format_dictation_text(raw):
    """Convert spoken dictation cues (like 'new line', 'comma', 'period') into clean offline text."""
    text = (raw or "").strip()
    if not text:
        return ""
    replacements = [
        (r"\bnew\s+paragraph\b", "\n\n"),
        (r"\b(?:new\s+line|next\s+line|newline)\b", "\n"),
        (r"(?<!\w)(?:full\s+stop|period)(?!\w)", "."),
        (r"(?<!\w)question\s+mark(?!\w)", "?"),
        (r"(?<!\w)exclamation\s+(?:mark|point)(?!\w)", "!"),
        (r"(?<!\w)comma(?!\w)", ","),
    ]
    for pat, repl in replacements:
        text = re.sub(pat, repl, text, flags=re.I)
    # Clean spaces before punctuation / around newlines while preserving explicit newlines
    text = re.sub(r"[ \t]+([.,!?;:])", r"\1", text)
    text = re.sub(r"[ \t]*\n[ \t]*", "\n", text)
    return text.strip(" \t")


def compute_human_typing_delay_ms(token, prev_char="", speed="human"):
    """Compute realistic per-burst typing delay (ms) and post-token hesitation (sec)."""
    import random
    prof = _HUMAN_TYPING_PROFILES.get((speed or "human").lower(), _HUMAN_TYPING_PROFILES["human"])
    min_ms, max_ms, min_gap, max_gap = prof
    base_ms = random.randint(min_ms, max_ms)
    if any(ch.isupper() or ch in "@#$%^&*()_+-={}[]|\\:\";'<>?,./" for ch in (token or "")):
        base_ms += random.randint(8, 28)
    gap = random.uniform(min_gap, max_gap)
    if (token or "").endswith((".", "!", "?", ";", ":")):
        gap += random.uniform(0.08, 0.22)
    elif (token or "").endswith(","):
        gap += random.uniform(0.04, 0.12)
    return base_ms, gap


def _type_text(text, speed=None, add_leading_space=False):
    """Offline typing engine: types text into the focused window with realistic human cadence,
    supporting multi-line text, natural word/punctuation pauses, xdotool, and pyautogui fallback."""
    sp = (speed or _typing_mode.get("speed") or "human").lower()
    raw = str(text or "").replace("\r\n", "\n").replace("\r", "\n")
    # Preserve ASCII printable + newlines only (X11 key events)
    lines = []
    for ln in raw.split("\n"):
        collapsed = " ".join(ln.split())
        ascii_ln = "".join(ch for ch in collapsed if 32 <= ord(ch) < 127)
        lines.append(ascii_ln)
    if not any(lines) and "\n" not in raw:
        return False

    has_xdotool = bool(shutil.which("xdotool"))
    has_pyautogui = False
    if not has_xdotool:
        try:
            import pyautogui  # noqa: F401
            has_pyautogui = True
        except Exception:
            has_pyautogui = False

    def _x11_send_text(chunk_str, delay_ms):
        disp = skydive_engine._x11_display()
        if disp is None:
            return False
        try:
            from Xlib import X, XK
            from Xlib.ext import xtest
            shift_kc = disp.keysym_to_keycode(XK.string_to_keysym("Shift_L"))
            for ch in chunk_str:
                if ch == "\n":
                    ks = XK.string_to_keysym("Return")
                elif ch == " ":
                    ks = XK.string_to_keysym("space")
                else:
                    ks = XK.string_to_keysym(ch)
                if not ks:
                    continue
                kc = disp.keysym_to_keycode(ks)
                if not kc:
                    continue
                need_shift = ch.isupper() or ch in "~!@#$%^&*()_+{}|:\"<>?"
                if need_shift and shift_kc:
                    xtest.fake_input(disp, X.KeyPress, shift_kc)
                xtest.fake_input(disp, X.KeyPress, kc)
                disp.sync()
                xtest.fake_input(disp, X.KeyRelease, kc)
                if need_shift and shift_kc:
                    xtest.fake_input(disp, X.KeyRelease, shift_kc)
                disp.sync()
                time.sleep(delay_ms / 1000.0)
            return True
        except Exception:
            return False
        finally:
            try:
                disp.close()
            except Exception:
                pass

    if not has_xdotool and not has_pyautogui and not os.environ.get("DISPLAY"):
        print("Typing failed (no xdotool, pyautogui, or DISPLAY)")
        return False

    ok = True
    first_chunk_sent = False
    for line_idx, line in enumerate(lines):
        if line_idx > 0:
            if has_xdotool:
                r = subprocess.run(["xdotool", "key", "Return"], capture_output=True)
                if r.returncode != 0:
                    ok = False
            elif has_pyautogui:
                import pyautogui
                pyautogui.press("enter")
            else:
                if not _x11_send_text("\n", 20):
                    ok = False
            time.sleep(0.08)
        if not line:
            continue
        words = line.split(" ")
        for w_idx, word in enumerate(words):
            need_space = (w_idx > 0) or (
                not first_chunk_sent and add_leading_space and not word.startswith((".", ",", "!", "?", ";", ":"))
            )
            prefix = " " if need_space else ""
            # Type in natural 2-4 char motor bursts for organic keystroke variance without lag
            full_word = prefix + word
            bursts = [full_word[k:k + 3] for k in range(0, len(full_word), 3)]
            prev_ch = ""
            for b_idx, burst in enumerate(bursts):
                delay_ms, word_gap = compute_human_typing_delay_ms(burst, prev_char=prev_ch, speed=sp)
                if has_xdotool:
                    r = subprocess.run(
                        ["xdotool", "type", "--clearmodifiers", "--delay", str(delay_ms), burst],
                        capture_output=True,
                    )
                    if r.returncode != 0:
                        ok = False
                elif has_pyautogui:
                    import pyautogui
                    pyautogui.write(burst, interval=delay_ms / 1000.0, _pause=False)
                else:
                    if not _x11_send_text(burst, delay_ms):
                        ok = False
                prev_ch = burst[-1]
                if b_idx < len(bursts) - 1:
                    time.sleep(0.025)
                elif w_idx < len(words) - 1:
                    time.sleep(word_gap)
            first_chunk_sent = True
    return ok


_TYPING_SEARCH_OVERRIDE_RE = re.compile(
    r"^\s*type\s+(.+?)\s*(?:,\s*)?(?:so|and|then|to)?\s*(?:please\s+)?search(?:\s+it|\s+that|\s+this)?\s+(?:in|on)\s+(?:the\s+)?(?:browser|web|google|firefox|chrome)\b.*$",
    re.I,
)


def handle_typing_command(window, norm, command, allow_dictate=True):
    """Offline voice-to-type plugin: 'type <text>' once, or 'start typing' / TYPE button for
    continuous human-speed live dictation into the focused/target window."""
    # If the user said "type <topic> so search it in the browser" while typing mode is off,
    # route it straight to browser web search instead of typing blindly into an unfocused browser window.
    if not _typing_mode["on"]:
        m_search_ovr = _TYPING_SEARCH_OVERRIDE_RE.match(command or "")
        if m_search_ovr:
            topic = m_search_ovr.group(1).strip()
            if topic and handle_web_search(window, normalize(f"search {topic}")):
                return True
    # Typing speed adjustment command
    m_sp = _TYPING_SPEED_RE.search(norm or "")
    if m_sp:
        chosen = (m_sp.group(1) or m_sp.group(2) or "").lower()
        mapped = {"faster": "fast", "slower": "slow"}.get(chosen, chosen)
        if mapped in _HUMAN_TYPING_PROFILES:
            _typing_mode["speed"] = mapped
            respond(window, f"Typing speed set to {mapped}.", "Standby", log=False)
            return True

    # Start typing in a specific target window: "start typing in terminal"
    m_start_tgt = _START_TYPING_TARGET_RE.match(command or "")
    if m_start_tgt and not _typing_mode["on"]:
        cand_tgt = m_start_tgt.group(1).strip().lower()
        if _is_known_typing_target(cand_tgt):
            set_typing_mode(True, target=cand_tgt)
            _focus_window_hint(cand_tgt)
            respond(window, f"Offline typing mode on for {cand_tgt} at human speed. Speak and I will write it. Say stop typing when done.", "Dictating...", log=False)
            return True

    # one-shot: "type hello world" / "type agy in the terminal"
    if not _typing_mode["on"]:
        raw_payload, preset_target = _match_typing_command(command)
        if raw_payload and norm.split()[0] != "mode":
            text, target, press_enter = _parse_typing_payload(raw_payload, preset_target=preset_target)
            formatted = _format_dictation_text(text)
            if formatted and formatted.lower() not in {"mode", "this", "it"}:
                ui_status(window, "Typing...")
                if target:
                    _focus_window_hint(target)
                elif _is_self_window_focused():
                    ui_message(window, "jarvis", "[typing skipped] Focus another window (e.g. Terminal or Editor) or say 'type <text> in terminal'.")
                    ui_status(window, "Standby")
                    return True
                ok = _type_text(formatted)
                if ok and press_enter and shutil.which("xdotool"):
                    subprocess.run(["xdotool", "key", "Return"], capture_output=True, timeout=2)
                dest_label = f" in {target}" if target else ""
                ui_message(window, "jarvis", f"[typed{dest_label}] {formatted}" if ok else "[typing failed]")
                ui_status(window, "Listening for next command...")
                return True
        if norm in TYPING_ON_PHRASES:
            set_typing_mode(True)
            respond(window, "Offline typing mode on at human speed. Click into any external app and speak — JARVIS won't type into its own chat box. Say stop typing when done.", "Dictating (Human Speed)...", log=False)
            return True
        if norm in TYPING_OFF_PHRASES:      # idempotent: "stop typing" while already off
            respond(window, "Typing mode is already off.", "Standby", log=False)
            return True
        return False

    # dictation mode is active: everything spoken gets written offline at human speed
    if norm in TYPING_OFF_PHRASES or norm in STOP_PHRASES or is_end_session(norm):
        set_typing_mode(False)
        respond(window, "Typing mode off.", "Standby", log=False)
        return True
    if not allow_dictate:
        # When user types directly into JARVIS's own chat bar while TYPE is ON, allow normal chat/commands
        raw_payload, preset_target = _match_typing_command(command)
        if not raw_payload:
            return False
    m = TYPE_RE.match(command)
    raw_text = m.group(1).strip() if m else command.strip()
    formatted = _format_dictation_text(raw_text)
    if formatted or "\n" in raw_text:
        to_write = formatted or "\n"
        ui_status(window, "Typing...")
        if _typing_mode.get("target"):
            _focus_window_hint(_typing_mode["target"])
        elif _is_self_window_focused():
            ui_message(window, "jarvis", "[dictation paused] Click into an external window (Terminal, Editor, Browser) so JARVIS doesn't type into its own chat box.")
            ui_status(window, "Focus external app to type...")
            return True
        need_space = bool(_typing_mode["has_typed"] and not _typing_mode["ended_with_newline"])
        ok = _type_text(to_write, add_leading_space=need_space)
        if ok:
            _typing_mode["has_typed"] = True
            _typing_mode["ended_with_newline"] = to_write.endswith("\n")
        ui_message(window, "jarvis", f"[typed] {to_write.strip() or '<newline>'}" if ok else "[typing failed]")
        ui_status(window, "Dictating (Human Speed)...")
    return True


# ------------------------------------------------------------ web search ----
WEB_TARGETS = {"browser", "web", "internet", "online", "google", "chrome", "firefox",
               "www", "engine", "page", "site", "search", "using", "via"}
SEARCH_VERBS = {"search", "searched", "google", "googled", "browse", "go"}

_BROWSER_SEARCH_PREFIX_RE = re.compile(
    r"^(?:open|launch|start|use)\s+(?:the\s+|a\s+)?(?:(?:web\s+)?browser|firefox|chrome|chromium|internet|(?:new|another|separate)\s+tab)\s+"
    r"(?:(?:and\s+(?:then\s+)?)|to\s+)?(?:please\s+)?(?:search(?:\s+for)?|google|browse(?:\s+for)?|look\s+up|find)\s*(.*)$",
    re.I,
)
_BROWSER_SITE_PREFIX_RE = re.compile(
    r"^(?:open|launch|start|use)\s+(?:the\s+|a\s+)?(?:(?:web\s+)?browser|firefox|chrome|chromium|internet|(?:new|another|separate)\s+tab)\s+"
    r"(?:(?:and\s+(?:then\s+)?)|to\s+)?(?:please\s+)?(?:open|go\s+to|visit|navigate\s+to|login\s+to|log\s+in\s+to|sign\s+in\s+to)\s+(.+)$",
    re.I,
)
_LOGIN_SITE_PREFIX_RE = re.compile(
    r"^(?:please\s+|can\s+you\s+|just\s+)?(?:login|log\s+in|sign\s+in|signin|go\s+to|visit|navigate\s+to)\s+(?:to\s+|in\s+|into\s+|on\s+)?(.+)$",
    re.I,
)
_TRAILING_SEARCH_SITE_FILLER = {"in", "on", "from", "using", "with", "for", "the", "a", "an", "browser", "firefox", "chrome", "tab", "window"}


def _site_open_message(canon, raw_text="", login_requested=False):
    label = canon.upper() if canon in ("chatgpt", "x") else canon.title()
    if canon == "chatgpt":
        label = "ChatGPT"
    elif canon == "youtube":
        label = "YouTube"
    elif canon == "github":
        label = "GitHub"
    elif canon == "gmail":
        label = "Gmail"
    has_login = login_requested or bool(re.search(r"\b(?:login|log\s+in|sign\s+in|signin|account)\b", raw_text or "", re.I))
    if has_login:
        return f"Opening the {label} login page in Firefox so you can sign in safely without storing passwords."
    if canon in tool_registry.LOGIN_NOTE_SITES:
        return f"Opening {label} in Firefox so you can sign in safely without storing passwords."
    return f"Opening {label} in the browser."


def _clean_browser_search_phrase(tail_text):
    words = (tail_text or "").split()
    while words and words[0] in {"for", "about", "the", "a", "on"}:
        words.pop(0)
    while words and words[-1] in _TRAILING_SEARCH_SITE_FILLER:
        words.pop()
    deduped = []
    for w in words:
        if not deduped or deduped[-1] != w:
            deduped.append(w)
    return " ".join(deduped)


def _open_search_slot_url(url, new_tab=False, new_window=False):
    if new_window:
        return open_url_browser(url, slot="search", new_tab=new_tab, new_window=True)
    return open_url_browser(url, slot="search", new_tab=new_tab)


_last_browser_search = {"query": "", "url": "", "results": [], "summary": ""}

_GENERIC_SEARCH_PLACEHOLDERS = {
    "info", "information", "answer", "answers", "detail", "details",
    "result", "results", "it", "that", "this", "list", "topic", "things", "something", "anything",
}

_SEARCH_FOLLOWUP_TAIL_SPLIT_RE = re.compile(
    r"\s+(?:and\s+)?(?:also\s+)?(?:please\s+)?(?:"
    r"list(?:\s+it|\s+them)?|"
    r"(?:i\s+want(?:\s+the)?\s+|give\s+(?:me\s+)?(?:the\s+)?|show\s+(?:me\s+)?(?:the\s+)?)(?:some\s+)?(?:info|information|answer|answers|details|list|results)|"
    r"(?:answer|reply|respond|show|tell\s+me)\s+(?:here|in\s+(?:the\s+)?jarvis)|"
    r"(?:summarize|summarise|explain|read)\s+(?:it|them|that|results)|"
    r"tell\s+me\s+(?:about\s+it|more|the\s+answer)"
    r")\b.*$",
    re.I,
)
_SEARCH_WANTS_SUMMARY_RE = re.compile(
    r"\b(?:list(?:\s+it|\s+them)?|give\s+(?:me\s+)?(?:some\s+|the\s+)?(?:info|information|answer|answers)|"
    r"want\s+(?:some\s+|the\s+)?(?:info|information|answer|answers)|"
    r"(?:answer|reply|respond)\s+(?:here|in\s+(?:the\s+)?jarvis)|"
    r"summarize|summarise|explain|read\s+it|show\s+here|tell\s+me\s+(?:about|the\s+answer))\b",
    re.I,
)
_BROWSER_FOLLOWUP_ASK_RE = re.compile(
    r"\b(?:list\s+(?:the\s+)?(?:info|information|results|it|them)?|"
    r"(?:give|tell|show)\s+(?:me\s+)?(?:the\s+)?(?:info|information|answer|answers|list|results)|"
    r"want\s+(?:the\s+)?(?:info|information|answer|answers)\s+(?:here|in\s+(?:the\s+)?jarvis)|"
    r"answer\s+(?:here|in\s+(?:the\s+)?jarvis)|"
    r"information\s+i\s+asked|(?:searched?|asked?|info|information|answer)\s+(?:using|from|in)\s+(?:the\s+)?browser|"
    r"from\s+(?:the\s+)?browser|summarize\s+(?:that|it|the\s+search)|what\s+did\s+you\s+find|what\s+i\s+searched)\b",
    re.I,
)


def _persist_last_browser_search():
    try:
        mem_meta_set("last_browser_search", json.dumps(_last_browser_search))
    except Exception:
        pass


def _load_persisted_browser_search():
    try:
        raw = mem_meta_get("last_browser_search")
        if raw:
            data = json.loads(raw)
            if isinstance(data, dict) and data.get("query") and not _last_browser_search.get("query"):
                _last_browser_search.update({
                    "query": str(data.get("query") or ""),
                    "url": str(data.get("url") or ""),
                    "results": list(data.get("results") or []),
                    "summary": str(data.get("summary") or ""),
                })
    except Exception:
        pass


def _detect_active_browser_search_query():
    """Recover the current search query/page title from open browser windows (e.g. Firefox Google tab)."""
    if not shutil.which("wmctrl"):
        return ""
    try:
        res = subprocess.run(["wmctrl", "-l"], capture_output=True, text=True, timeout=1.2)
        if res.returncode != 0:
            return ""
        for line in reversed(res.stdout.splitlines()):
            low = line.lower()
            if not any(b in low for b in ("firefox", "chromium", "chrome", "brave")):
                continue
            parts = line.split(None, 3)
            if len(parts) < 4:
                continue
            title = parts[3].strip()
            for sep in (" — ", " - Mozilla Firefox", " - Google Chrome", " - Chromium", " - Brave"):
                if title.endswith(sep) or " — Mozilla Firefox" in title:
                    title = re.sub(r"\s+[—-]\s+(?:Mozilla Firefox|Google Chrome|Chromium|Brave)\s*$", "", title, flags=re.I)
                    break
            title = re.sub(r"\s*[-–]\s*(?:Google Search|Search|DuckDuckGo|Bing|YouTube)\s*$", "", title, flags=re.I).strip()
            title = re.sub(r"\s+at\s+DuckDuckGo\s*$", "", title, flags=re.I).strip()
            if title and title.lower() not in {"mozilla firefox", "new tab", "google", "duckduckgo", "home"}:
                return title
    except Exception:
        pass
    return ""


def _append_conversation_turn(user_text, reply_text):
    """Append a user+assistant exchange to both working chat_memory and persistent SQLite turns."""
    if user_text:
        chat_memory.append({"role": "user", "content": user_text})
        mem_add_turn("user", user_text)
    if reply_text:
        chat_memory.append({"role": "assistant", "content": reply_text})
        mem_add_turn("assistant", reply_text)


def _record_browser_search_turn(user_text, reply_text, query="", url="", results=None, summary=""):
    _last_browser_search["query"] = query or _last_browser_search.get("query", "")
    _last_browser_search["url"] = url or _last_browser_search.get("url", "")
    if results is not None:
        _last_browser_search["results"] = list(results)
    if summary:
        _last_browser_search["summary"] = summary
    _persist_last_browser_search()
    _append_conversation_turn(user_text, reply_text)


def _strip_search_followup_clause(text):
    """Strip trailing summary instructions like 'and list it and also i want some info'
    while returning (clean_query_base, wants_summary)."""
    s = (text or "").strip()
    wants_summary = bool(_SEARCH_WANTS_SUMMARY_RE.search(s))
    base = _SEARCH_FOLLOWUP_TAIL_SPLIT_RE.sub("", s).strip()
    return base, wants_summary


def _format_and_summarize_web_results(query, tool_res):
    """Turn tool_web_search output into clean plain-text list/info without leaving standby empty."""
    results = tool_res.get("results") or []
    summary = (tool_res.get("answer") or tool_res.get("abstract") or "").strip()
    if not summary and results:
        summary = "; ".join(
            f"{r.get('title', '').strip()}" + (f" ({r['snippet'][:90]})" if r.get("snippet") else "")
            for r in results[:4] if r.get("title")
        )
    if not summary:
        return ""
    if results or summary:
        # Format directly if crisp, or summarize cleanly via Ollama when available
        try:
            reply = ollama_service.summarize_tool_result(
                "jarvis",
                f"List top results and brief info for: {query}",
                "web_search_permission",
                {"status": "success", "query": query, "results": results[:5], "message": summary},
                model_override=OLLAMA_MODEL,
            )
            if reply and "cannot" not in reply.lower() and len(reply) > 15:
                missing_results = []
                for result in results[:4]:
                    title = str(result.get("title") or "").strip()
                    if title and title.casefold() not in reply.casefold():
                        snippet = str(result.get("snippet") or "").strip()
                        missing_results.append(
                            f"{title}: {snippet[:180]}" if snippet else title
                        )
                if missing_results:
                    reply = f"{reply.rstrip()}\n\nSearch results:\n" + "\n".join(
                        f"- {item}" for item in missing_results
                    )
                return reply
        except Exception:
            pass
    return f"For {query}: {summary}"


def _collect_open_desktop_windows():
    """Return a clean deduplicated list of visible window/tab titles on Linux Mint X11."""
    titles = []
    seen = set()
    active_info = {}
    try:
        active_info = skydive_engine.get_active_window_info() or {}
    except Exception:
        active_info = {}
    active_title = str(active_info.get("title") or "").strip()
    if active_title and active_title.lower() not in {"desktop", "xfdesktop", "jarvis ai control center"}:
        seen.add(active_title.lower())
        titles.append(active_title)

    if os.environ.get("DISPLAY"):
        if shutil.which("wmctrl"):
            try:
                out = subprocess.check_output(["wmctrl", "-l"], text=True, timeout=2, stderr=subprocess.DEVNULL)
                for line in out.splitlines():
                    parts = line.split(None, 3)
                    if len(parts) == 4:
                        title = parts[3].strip()
                        low = title.lower()
                        if title and low not in {"desktop", "xfdesktop", "top panel", "bottom panel"} and low not in seen:
                            seen.add(low)
                            titles.append(title)
            except Exception:
                pass
        elif shutil.which("xdotool"):
            try:
                ids = subprocess.check_output(
                    ["xdotool", "search", "--onlyvisible", "--name", ".+"],
                    text=True, timeout=2, stderr=subprocess.DEVNULL,
                ).splitlines()
                for wid in ids[:20]:
                    try:
                        t = subprocess.check_output(
                            ["xdotool", "getwindowname", wid.strip()],
                            text=True, timeout=1, stderr=subprocess.DEVNULL,
                        ).strip()
                        low = t.lower()
                        if t and low not in {"desktop", "xfdesktop"} and low not in seen:
                            seen.add(low)
                            titles.append(t)
                    except Exception:
                        pass
            except Exception:
                pass
    return active_title, titles


_DESKTOP_WINDOWS_QUERY_RE = re.compile(
    r"\b(?:what|which|tell|show|list)\b.*\b(?:current|open|active|running)\b.*\b(?:tabs?|windows?|apps?|applications?)\b"
    r"|\b(?:what|which|tell|show|list)\b.*\b(?:tabs?|windows?|apps?|applications?)\b.*\b(?:are\s+(?:currently\s+)?(?:open|active|running)|open\s+right\s+now)\b"
    r"|\b(?:current|open)\s+(?:browser\s+)?tabs?\b.*\b(?:linux|mint|desktop|using|right\s+now|open)\b",
    re.I,
)


def handle_desktop_context_question(window, command, norm):
    """Answer questions about currently open desktop windows and active browser tabs directly
    from Linux Mint X11 window state instead of letting the LLM hallucinate."""
    if not _DESKTOP_WINDOWS_QUERY_RE.search(command or ""):
        return False
    active_title, titles = _collect_open_desktop_windows()
    if not titles:
        msg = "I checked your desktop, and no other visible application windows or browser tabs are open right now."
    else:
        shown = "; ".join(titles[:5])
        more = f" and {len(titles) - 5} more" if len(titles) > 5 else ""
        if active_title:
            msg = f"Your active window is {active_title}. Currently open windows include: {shown}{more}."
        else:
            msg = f"Currently open windows include: {shown}{more}."
    respond(window, msg, "Standby")
    chat_memory.append({"role": "user", "content": command})
    chat_memory.append({"role": "assistant", "content": msg})
    mem_add_turn("user", command)
    mem_add_turn("assistant", msg)
    return True


def handle_browser_followup_info(window, command, norm):
    """Handle follow-up requests like 'list the info here', 'i want answer in jarvis',
    or 'i search the info using the browser and i want answer in jarvis' by using the
    active/persisted _last_browser_search topic or active browser window title."""
    _load_persisted_browser_search()
    q = (_last_browser_search.get("query") or "").strip()
    if not q:
        q = _detect_active_browser_search_query()
        if q:
            _last_browser_search["query"] = q
    if not q:
        return False
    if "files" in norm.split() or "folder" in norm.split() or "directory" in norm.split():
        return False
    if not _BROWSER_FOLLOWUP_ASK_RE.search(norm or ""):
        return False
    is_online = (access_level() == "FULL") or (not network_permission.is_offline_mode())
    if not is_online:
        msg = f"Your last browser search was '{q}', and web lookup is locked offline right now."
        respond(window, msg, "Standby")
        _record_browser_search_turn(command, msg)
        return True
    ui_status(window, "Searching...")
    tool_res = tool_registry.execute_tool("jarvis", "web_search_permission", {"query": q}, confirm_cb=_ui_confirm_cb)
    summary_reply = _format_and_summarize_web_results(q, tool_res) if tool_res.get("status") == "success" else ""
    if summary_reply:
        _record_browser_search_turn(
            command,
            summary_reply,
            query=q,
            results=tool_res.get("results"),
            summary=summary_reply,
        )
        respond(window, summary_reply, "Standby")
        return True
    fallback = f"I searched Firefox for {q}, but live page snippets weren't reachable right now."
    _record_browser_search_turn(command, fallback, query=q)
    respond(window, fallback, "Standby")
    return True


_OPEN_IT_SITE_TAIL_RE = re.compile(
    r"[,.\s]*(?:and\s+)?(?:can|could|would|will)?\s*(?:you\s+)?(?:please\s+)?open\s+(?:it|that|this|the\s+(?:repo|repository|link|top\s+one|page))(?:\s+(?:on|in)\s+(github|youtube|browser|firefox))?\s*\??$",
    re.I,
)
_SEARCH_QUERY_STOPWORDS = {
    "for", "about", "of", "the", "a", "an", "that", "which", "who", "what", "where",
    "is", "are", "was", "were", "be", "being", "been", "this", "these", "those",
    "currently", "using", "used", "use", "can", "could", "would", "will", "please",
    "you", "i", "me", "my", "we", "it", "on", "in", "at", "to", "from", "with",
    "via", "and", "just", "okay", "ok", "tell", "show", "give", "find",
    "podu", "pannu", "pannunga", "pannungalen", "sollu", "thedu", "kaattu",
    "oru", "konjam", "da", "di", "machan", "bro", "pathi", "la", "nu",
}
_KEEP_ADJACENT_OPEN_WORDS = {"source", "ai", "cv", "cl", "gl", "vpn", "ssh", "ssl", "office", "access", "weight", "weights", "model", "models"}


def _build_web_search_query(rest_words, raw_norm=""):
    """Extract clean web search keywords from trailing words without deleting content
    terms like 'open source' or 'jarvis' from the middle of the topic."""
    joined = " ".join(rest_words or [])
    open_target_site = ""
    m_open = _OPEN_IT_SITE_TAIL_RE.search(joined)
    if m_open:
        open_target_site = (m_open.group(1) or "").strip().lower()
        joined = joined[:m_open.start()].strip()

    raw_tokens = [t for t in joined.split() if t]
    # Trim leading wake-word 'jarvis' if spoken right after the search verb
    while raw_tokens and raw_tokens[0] in {"jarvis", "hey"}:
        raw_tokens.pop(0)

    kept = []
    n = len(raw_tokens)
    for idx, w in enumerate(raw_tokens):
        next_w = raw_tokens[idx + 1] if idx + 1 < n else ""
        prev_w = raw_tokens[idx - 1] if idx > 0 else ""
        if w in WEB_TARGETS:
            continue
        # Keep 'open' when it's part of a compound term ('open source', 'open ai', etc.)
        if w == "open":
            if next_w in _KEEP_ADJACENT_OPEN_WORDS or idx > 0:
                kept.append(w)
            continue
        # Keep 'jarvis' when it's an explicit search topic (e.g. 'open source jarvis')
        if w == "jarvis":
            if prev_w or next_w:
                kept.append(w)
            continue
        if w in _SEARCH_QUERY_STOPWORDS:
            continue
        kept.append(w)

    if open_target_site and open_target_site not in {"browser", "firefox"} and open_target_site not in kept:
        kept.append(open_target_site)

    deduped = []
    for w in kept:
        if not deduped or deduped[-1] != w:
            deduped.append(w)
    return " ".join(deduped), open_target_site


_WEAK_SEARCH_ONLY_WORDS = {"new", "updated", "update", "me", "messages", "message", "mail", "email", "inbox"}
_MAIL_QUERY_RE = re.compile(
    r"\b(?:check|read|show|any|what(?:\s+are)?|update\s+in)\b.*\b(?:mail|email|gmail|inbox|unread\s+messages|new\s+messages)\b"
    r"|\b(?:new\s+messages|unread\s+mail|unread\s+emails)\b",
    re.I,
)


def _fetch_unread_imap_summary(limit=5):
    """Optional local IMAP inbox reader when JARVIS_EMAIL and JARVIS_EMAIL_APP_PASSWORD are set."""
    addr = os.environ.get("JARVIS_EMAIL", "").strip()
    pw = os.environ.get("JARVIS_EMAIL_APP_PASSWORD", "").strip()
    host = os.environ.get("JARVIS_IMAP_HOST", "imap.gmail.com").strip()
    if not addr or not pw:
        return None
    import imaplib
    import email
    try:
        with imaplib.IMAP4_SSL(host, timeout=10) as imap:
            imap.login(addr, pw)
            imap.select("INBOX", readonly=True)
            _, data = imap.search(None, "UNSEEN")
            ids = (data[0] or b"").split()
            items = []
            for mid in reversed(ids[-max(1, limit):]):
                _, parts = imap.fetch(mid, "(BODY.PEEK[HEADER.FIELDS (FROM SUBJECT DATE)])")
                raw = parts[0][1] if parts and isinstance(parts[0], tuple) else b""
                msg = email.message_from_bytes(raw)
                subj = security_redaction.redact(str(msg.get("Subject") or "(no subject)").strip())
                frm = security_redaction.redact(str(msg.get("From") or "unknown").strip())
                items.append(f"{frm}: {subj}")
            return {"unread": len(ids), "items": items}
    except Exception as e:
        return {"error": str(e)}


def handle_mail_command(window, command, norm):
    """Handle inbox/mail/unread-message checks honestly without hallucinating fake messages."""
    if not _MAIL_QUERY_RE.search(norm or ""):
        return False
    if "files" in norm.split() or "folder" in norm.split():
        return False
    if (access_level() == "FULL") or (not network_permission.is_offline_mode()):
        imap_res = _fetch_unread_imap_summary(limit=4)
        if isinstance(imap_res, dict) and "unread" in imap_res:
            if imap_res["unread"] == 0:
                msg = "Your inbox is clear with no unread messages."
            else:
                preview = "; ".join(imap_res["items"][:3])
                msg = f"You have {imap_res['unread']} unread messages. Latest: {preview}."
            _append_conversation_turn(command, msg)
            respond(window, msg, "Standby")
            return True
    _open_search_slot_url("https://mail.google.com", new_tab=False)
    msg = "I've opened Gmail in Firefox. Direct inbox reading requires local IMAP credentials, though you can view unread messages directly in your browser."
    _append_conversation_turn(command, msg)
    respond(window, msg, "Standby")
    return True


def handle_web_search(window, norm):
    """Route web searches, 'open browser and search for <X>', and site/login navigations
    to the reusable browser tab (opens a separate window ONLY when 'new window' is said)."""
    new_tab = _wants_new_tab(norm)
    new_window = _wants_new_window(norm)

    m_stand = _STANDALONE_BROWSER_TAB_WIN_RE.match(norm or "")
    if m_stand:
        kind_bw = m_stand.group(1).lower()
        if kind_bw == "window":
            respond(window, "Opening a new browser window.", "Browsing...")
            return open_url_browser("", new_window=True)
        respond(window, "Opening a new tab in the browser.", "Browsing...")
        return open_url_browser("", new_tab=True)

    stripped_norm = _MEDIA_FILLER_PHRASES_RE.sub(" ", norm or "")
    stripped_base, wants_summary = _strip_search_followup_clause(stripped_norm)
    words = stripped_base.split()
    i = 0
    while i < len(words) and (words[i] in LEAD_WORDS or words[i] == "i"):
        i += 1
    rest = words[i:]
    if not rest:
        return False
    joined_rest = " ".join(rest)

    def _run_search_and_maybe_summarize(query, open_target_site=""):
        search_url = f"https://www.google.com/search?q={urllib.parse.quote(query)}"
        if open_target_site == "github" and ((access_level() == "FULL") or (not network_permission.is_offline_mode())):
            ui_status(window, "Searching...")
            tool_res = tool_registry.execute_tool("jarvis", "web_search_permission", {"query": query}, confirm_cb=_ui_confirm_cb)
            results_list = tool_res.get("results") or [] if tool_res.get("status") == "success" else []
            gh_hit = next((r for r in results_list if "github.com/" in str(r.get("url") or "").lower()), None)
            if gh_hit:
                gh_url = gh_hit["url"]
                gh_title = gh_hit.get("title") or gh_url
                ok = _open_search_slot_url(gh_url, new_tab=new_tab, new_window=new_window)
                summary_reply = f"Opening GitHub repository {gh_title} ({gh_url})."
                _record_browser_search_turn(norm, summary_reply, query=query, url=gh_url, results=results_list, summary=summary_reply)
                respond(window, summary_reply, "Standby")
                return ok

        if wants_summary:
            ok = _open_search_slot_url(search_url, new_tab=new_tab, new_window=new_window)
            if (access_level() == "FULL") or (not network_permission.is_offline_mode()):
                ui_status(window, "Searching...")
                tool_res = tool_registry.execute_tool("jarvis", "web_search_permission", {"query": query}, confirm_cb=_ui_confirm_cb)
                summary_reply = _format_and_summarize_web_results(query, tool_res) if tool_res.get("status") == "success" else ""
                if summary_reply:
                    _record_browser_search_turn(
                        norm,
                        summary_reply,
                        query=query,
                        url=search_url,
                        results=tool_res.get("results"),
                        summary=summary_reply,
                    )
                    respond(window, summary_reply, "Standby")
                    return ok
            fallback_msg = f"I opened Firefox for {query}, though live web snippets were not reachable right now."
            _record_browser_search_turn(norm, fallback_msg, query=query, url=search_url)
            respond(window, fallback_msg, "Standby")
            return ok

        respond(window, f"Searching the web for {query}.", "Browsing...")
        ok = _open_search_slot_url(search_url, new_tab=new_tab, new_window=new_window)
        _record_browser_search_turn(
            norm,
            f"Searching the web for {query} ({search_url}).",
            query=query,
            url=search_url,
        )
        return ok

    # 1) "open browser and search for <X>" / "open firefox and search <X>"
    m_bs = _BROWSER_SEARCH_PREFIX_RE.match(joined_rest)
    if m_bs:
        query = _clean_browser_search_phrase(m_bs.group(1))
        if not query:
            respond(window, "What should I search for in Firefox?", "Listening...")
            return True
        return _run_search_and_maybe_summarize(query)

    # 2) "open browser and open chatgpt" / "open firefox and login to gmail"
    m_site = _BROWSER_SITE_PREFIX_RE.match(joined_rest) or _LOGIN_SITE_PREFIX_RE.match(joined_rest)
    if m_site:
        target = m_site.group(1).strip()
        resolved = tool_registry.resolve_site_alias(target, custom_sites=SITES)
        if resolved:
            canon, url = resolved
            msg = _site_open_message(canon, raw_text=norm, login_requested=("login" in joined_rest or "sign in" in joined_rest))
            respond(window, msg, "Browsing...")
            _record_browser_search_turn(norm, msg, query=canon, url=url)
            return _open_search_slot_url(url, new_tab=new_tab, new_window=new_window)

    verb = rest[0]
    if verb == "look" and len(rest) > 1 and rest[1] == "up":
        rest = rest[2:]
    elif verb in SEARCH_VERBS:
        rest = rest[1:]
    elif len(rest) >= 2 and rest[0] == "web" and rest[1] == "search":
        rest = rest[2:]
    elif len(rest) >= 2 and rest[-1] in {"thedu", "pannu", "pannunga"} and rest[-2] in (SEARCH_VERBS | {"thedu"}):
        rest = rest[:-2]
    elif rest[-1] == "thedu":
        rest = rest[:-1]
    else:
        return False
    query, open_target_site = _build_web_search_query(rest, raw_norm=norm)
    deduped = query.split()
    if not query or all(w in _WEAK_SEARCH_ONLY_WORDS for w in deduped):
        respond(window, "What topic would you like me to search for?", "Listening...")
        return True
    if wants_summary and all(w in _GENERIC_SEARCH_PLACEHOLDERS for w in deduped):
        return False
    return _run_search_and_maybe_summarize(query, open_target_site=open_target_site)
    # (returns True on success; on failure it has already spoken an error via
    # webbrowser/webbrowser fallback, so the call site doesn't need another branch)


_MOVIE_RELEASE_TERMS = {
    "movie", "movies", "film", "films", "cinema", "padam", "padangal",
    "theatre", "theatres", "theater", "theaters", "release", "released",
    "releases", "showtime", "showtimes", "oditu", "oduthu", "aayirukku", "aagirukku",
}
_TANGLISH_MOVIE_TERMS = {"padam", "padangal", "oditu", "oduthu", "aayirukku", "aagirukku"}
_LIVE_TIME_TERMS = {
    "ippo", "ippothu", "innaiku", "iniki", "now", "today", "todays",
    "current", "currently", "recent", "recently", "latest", "new", "running",
    "trending", "live", "upcoming", "tonight", "weekend",
}
_LIVE_YEAR_RE = re.compile(r"\b20(?:2[4-9]|3[0-9])\b")
_LIVE_INFO_CUE_RE = re.compile(
    r"\b(?:what|which|who|when|any|enna|ippo|innaiku|latest|current|currently|today|running|released|releases|release|trending|news|score)\b",
    re.I,
)
_MOVIE_QUERY_STOPWORDS = {
    "what", "which", "are", "is", "the", "a", "an", "in", "on", "at", "for", "of",
    "la", "da", "di", "ippo", "ippothu", "innaiku", "iniki", "enna", "padam",
    "padangal", "oditu", "oduthu", "irukku", "aayirukku", "aagirukku", "sollu",
    "sollunga", "pannu", "running", "now", "right", "today", "todays", "current",
    "currently", "new", "latest", "release", "released", "releases", "theatre",
    "theatres", "theater", "theaters", "movie", "movies", "film", "films", "cinema",
    "tell", "me", "about", "please", "hey", "jarvis", "bro", "machan",
}


def build_live_info_search_query(raw_text, norm_text=None):
    """Detect current/today's release queries, movies running in theatres right now,
    or live current-year info (English or Tanglish) and return a clean search query."""
    norm = norm_text if norm_text is not None else normalize(raw_text or "")
    if not norm:
        return None
    words = norm.split()
    tokens = set(words)
    now = datetime.datetime.now()
    curr_year = str(now.year)
    month_year = f"{now:%B %Y}"

    has_movie_term = bool(tokens & _MOVIE_RELEASE_TERMS)
    has_live_cue = bool((tokens & _LIVE_TIME_TERMS) or _LIVE_YEAR_RE.search(norm) or "right now" in norm or "this week" in norm)

    if has_movie_term and has_live_cue:
        extras = [w for w in words if w not in _MOVIE_QUERY_STOPWORDS and not _LIVE_YEAR_RE.match(w)]
        if (tokens & _TANGLISH_MOVIE_TERMS) and not extras:
            extras = ["Tamil"]
        elif "tamil" in tokens and "tamil" not in [e.lower() for e in extras]:
            extras.insert(0, "Tamil")
        prefix = " ".join(extras).strip()
        base = f"{prefix} new movies running in theatres {month_year}".strip() if prefix else f"new movies running in theatres {month_year}"
        return " ".join(base.split())

    mentions_live_year = curr_year in tokens or bool(_LIVE_YEAR_RE.search(norm))
    mentions_live_topic = (
        ("news" in tokens or "score" in tokens or "trending" in tokens or "price" in tokens or "weather" in tokens or "releases" in tokens)
        and has_live_cue
    )
    if (mentions_live_year or mentions_live_topic) and _LIVE_INFO_CUE_RE.search(norm):
        cleaned = " ".join(
            w for w in words
            if w not in {"hey", "jarvis", "please", "tell", "me", "sollu", "sollunga", "ippo", "innaiku"}
        ).strip()
        if curr_year not in cleaned:
            cleaned = f"{cleaned} {curr_year}".strip()
        return cleaned

    return None


def handle_live_info_lookup(window, command, norm):
    """Route current/today's releases, theatrical movie queries, and live year questions
    (English or Tanglish) to live web search / reusable Firefox search tab instead of hallucinating."""
    if fast_reply(norm):
        return False
    search_query = build_live_info_search_query(command, norm)
    if not search_query:
        return False

    new_tab = _wants_new_tab(command)
    search_url = f"https://www.google.com/search?q={urllib.parse.quote(search_query)}"
    is_online = (access_level() == "FULL") or (not network_permission.is_offline_mode())

    if is_online:
        tool_res = tool_registry.execute_tool(
            "jarvis",
            "web_search_permission",
            {"query": search_query},
            confirm_cb=_ui_confirm_cb,
        )
        if tool_res.get("status") == "success":
            summary = (tool_res.get("answer") or tool_res.get("abstract") or "").strip()
            if summary:
                msg = summary if len(summary) <= 280 else summary[:277].rstrip() + "..."
                respond(window, msg, "Standby")
                return True
            respond(
                window,
                f"Opening live {datetime.datetime.now().year} search results for {search_query} in Firefox.",
                "Browsing...",
            )
            open_url_browser(tool_res.get("open_browser_url") or search_url, slot="search", new_tab=new_tab)
            return True

    if open_url_browser(search_url, slot="search", new_tab=new_tab):
        respond(
            window,
            f"Opening {datetime.datetime.now().year} search results for {search_query} in Firefox.",
            "Browsing...",
        )
        return True

    respond(
        window,
        f"I cannot verify current {datetime.datetime.now().year} releases while offline, so I won't guess.",
        "Standby",
    )
    return True


# -------------------------------------------------------- command router ----
def handle_app_command(window, norm):
    """Returns True if the sentence was an app/website command and has been handled;
    False to let it fall through to the chat model."""
    new_tab = _wants_new_tab(norm)
    new_window = _wants_new_window(norm)
    cmd = parse_app_command(norm)
    if not cmd:
        return False
    kind, name = cmd
    if not name:
        respond(window, f"Which application should I {kind}?", "Listening...")
        return True

    exact_entry = find_app(name, allow_fuzzy=False)

    # ---- OPEN ----
    if kind == "open":
        if exact_entry:
            respond(window, f"Opening {exact_entry['name']}.", "Launching App...")
            launch_app(exact_entry)
            return True
        resolved_site = tool_registry.resolve_site_alias(name, custom_sites=SITES)
        if resolved_site:
            canon, url = resolved_site
            respond(window, _site_open_message(canon, raw_text=norm), "Browsing...")
            _open_search_slot_url(url, new_tab=new_tab, new_window=new_window)
            return True
        fuzzy_entry = find_app(name, allow_fuzzy=True)
        if fuzzy_entry:
            respond(window, f"Opening {fuzzy_entry['name']}.", "Launching App...")
            launch_app(fuzzy_entry)
            return True
        if open_site_by_name(name, slot="search", new_tab=new_tab, new_window=new_window) if new_window else open_site_by_name(name, slot="search", new_tab=new_tab):
            respond(window, f"Opening {name} in Firefox.", "Browsing...")
            return True
        cli_path = find_cli_app(name)
        if cli_path:
            ok, _argv = _launch_cli_in_terminal(cli_path)
            if ok:
                respond(window, f"Opening {name} in Terminal.", "Launching App...")
            else:
                subprocess.Popen([cli_path], cwd=HOME, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
                respond(window, f"Launching {name}.", "Launching App...")
            return True
        if re.search(r"\b(?:website|site|webpage|web\s+page|page)\b", norm or "", re.I):
            q = _clean_browser_search_phrase(re.sub(r"\b(?:website|site|webpage|web\s+page|page)\b", " ", name, flags=re.I)) or name
            respond(window, f"Searching the web for {q} in Firefox.", "Browsing...")
            _open_search_slot_url(f"https://www.google.com/search?q={urllib.parse.quote(q)}", new_tab=new_tab, new_window=new_window)
            return True
        if len(name.split()) <= 2:   # short -> clearly a command, tell the user
            respond(window, f"I couldn't find an application called {name}.", "App Not Found")
            return True
        return False   # long sentence -> probably conversation, let the LLM handle it

    # ---- CLOSE ----
    if kind == "close":
        entry = exact_entry or find_app(name, allow_fuzzy=True)
        if entry:
            if close_app(entry):
                respond(window, f"Closed {entry['name']}.", "Standby")
            else:
                # .desktop entry found but pkill missed — try killing by spoken name directly
                if _kill_by_name(name.split()[0]):
                    respond(window, f"Terminated {entry['name']}.", "Standby")
                else:
                    respond(window, f"I couldn't terminate {entry['name']}. "
                            "It may have already closed.", "Standby")
            return True
        # No .desktop entry — try killing by the spoken name anyway
        if len(name.split()) <= 2:
            if _kill_by_name(name.split()[0]):
                respond(window, f"Terminated {name}.", "Standby")
            else:
                respond(window, f"No process named {name} found.", "Standby")
            return True
        return False

    return False


# -------------------------------------------------- media & system control ----
NUMBER_WORDS = {"zero": 0, "ten": 10, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
                "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90, "hundred": 100,
                "half": 50, "full": 100, "max": 100}
MEDIA_VERBS = {"pause": "pause", "unpause": "play", "resume": "play", "continue": "play",
               "next": "next", "skip": "next", "previous": "previous", "play": "play"}
MEDIA_REST = {"the", "music", "song", "songs", "video", "videos", "track", "playback", "it",
              "this", "that", "one", "playing", "player", "again", "please", "now"}


def parse_number(words):
    for w in words:
        if w.isdigit():
            return min(int(w), 100)
        if w in NUMBER_WORDS:
            return NUMBER_WORDS[w]
    return None


def parse_media_command(norm):
    """'pause', 'next song', 'resume the music' -> 'pause' / 'next' / 'play' (else None)."""
    words = norm.split()
    i = 0
    while i < len(words) and words[i] in LEAD_WORDS:
        i += 1
    if i >= len(words) or words[i] not in MEDIA_VERBS:
        return None
    if not set(words[i + 1:]) <= MEDIA_REST:
        return None
    return MEDIA_VERBS[words[i]]


def run(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=5)
    except Exception:
        return None


def mpv_command(*cmd):
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.settimeout(1)
    try:
        sock.connect(MPV_SOCK)
        sock.sendall(json.dumps({"command": list(cmd)}).encode() + b"\n")
    finally:
        sock.close()


def media_control(action):
    """True = sent, False = failed, None = nothing to control."""
    if player_proc and player_proc.poll() is None:  # our own mpv player
        cmd = {"pause": ["set_property", "pause", True], "play": ["set_property", "pause", False],
               "next": ["playlist-next"], "previous": ["playlist-prev"]}[action]
        try:
            mpv_command(*cmd)
            return True
        except Exception as e:
            print(f"mpv IPC error: {e}")
            return False
    if shutil.which("playerctl"):  # Spotify, VLC, Firefox... anything that supports MPRIS
        r = run(["playerctl", action])
        return True if r and r.returncode == 0 else None
    return None


def handle_media_command(window, norm):
    action = parse_media_command(norm)
    if not action:
        return False
    ok = media_control(action)
    if ok is None:
        if action == "play":
            return False  # bare "play ..." -> let the YouTube branch handle it
        respond(window, "Nothing is playing right now.", "Standby")
    elif ok is False:
        respond(window, "I couldn't control the player.", "Standby")
    else:
        respond(window, {"pause": "Paused.", "play": "Resuming.", "next": "Next track.",
                         "previous": "Previous track."}[action], "Standby")
    return True


def get_volume():
    r = run(["pactl", "get-sink-volume", "@DEFAULT_SINK@"])
    m = re.search(r"(\d+)%", r.stdout) if r else None
    return int(m.group(1)) if m else None


def set_volume(percent):
    percent = max(0, min(100, percent))
    r = run(["pactl", "set-sink-volume", "@DEFAULT_SINK@", f"{percent}%"])
    return percent if r and r.returncode == 0 else None


def set_mute(mute):
    r = run(["pactl", "set-sink-mute", "@DEFAULT_SINK@", "1" if mute else "0"])
    return bool(r and r.returncode == 0)


def get_brightness():
    if not shutil.which("brightnessctl"):
        return None
    r = run(["brightnessctl", "-m"])
    try:
        return int(r.stdout.strip().split(",")[3].rstrip("%"))
    except Exception:
        return None


def set_brightness(percent):
    percent = max(5, min(100, percent))  # never go fully black
    r = run(["brightnessctl", "set", f"{percent}%"])
    return percent if r and r.returncode == 0 else None


def battery_report():
    try:
        import psutil
        b = psutil.sensors_battery()
    except Exception:
        return "I need the psutil package to read the battery."
    if not b:
        return "I couldn't find a battery."
    return f"Battery is at {int(b.percent)} percent and {'plugged in' if b.power_plugged else 'running on battery'}."


def system_report():
    parts = []
    try:
        import psutil
        parts.append(f"CPU is at {psutil.cpu_percent(interval=0.5):.0f} percent")
        vm = psutil.virtual_memory()
        parts.append(f"RAM {vm.used / 1e9:.1f} of {vm.total / 1e9:.1f} gigabytes")
    except Exception:
        parts.append("I need the psutil package for CPU and RAM")
    if shutil.which("nvidia-smi"):
        r = run(["nvidia-smi", "--query-gpu=memory.used,memory.total,temperature.gpu",
                 "--format=csv,noheader,nounits"])
        if r and r.returncode == 0 and r.stdout.strip():
            used, total, temp = [x.strip() for x in r.stdout.strip().splitlines()[0].split(",")]
            parts.append(f"GPU memory {used} of {total} megabytes at {temp} degrees")
    return ". ".join(parts) + "."


def handle_system_command(window, norm):
    """Short voice commands only (<= 6 words), so normal sentences that merely
    mention 'volume' or 'battery' still go to the chat model."""
    words = norm.split()
    if len(words) > 6:
        return False
    tokens = set(words)
    number = parse_number(words)
    up = bool(tokens & {"up", "increase", "raise", "higher", "louder", "brighter"})
    down = bool(tokens & {"down", "decrease", "lower", "reduce", "quieter", "dimmer", "dim"})

    if tokens & {"mute", "unmute"}:
        mute = "unmute" not in tokens
        ok = set_mute(mute)
        respond(window, ("Muted." if mute else "Unmuted.") if ok else "I couldn't change the mute.", "Standby")
        return True

    if tokens & {"volume", "louder", "quieter"}:
        cur = get_volume()
        if cur is None:
            respond(window, "I couldn't reach the audio system.", "Standby")
        elif number is not None:
            new = set_volume(number)
            respond(window, f"Volume {new} percent." if new is not None else "I couldn't set the volume.", "Standby")
        elif up or down:
            new = set_volume(cur + (10 if up else -10))
            respond(window, f"Volume {new} percent." if new is not None else "I couldn't set the volume.", "Standby")
        else:
            respond(window, f"Volume is {cur} percent.", "Standby")
        return True

    if tokens & {"brightness", "brighter", "dimmer", "dim"}:
        cur = get_brightness()
        if cur is None:
            respond(window, "Brightness control needs the brightnessctl package.", "Standby")
        elif number is not None:
            new = set_brightness(number)
            respond(window, f"Brightness {new} percent." if new is not None else "I couldn't set the brightness.", "Standby")
        elif up or down:
            new = set_brightness(cur + (10 if up else -10))
            respond(window, f"Brightness {new} percent." if new is not None else "I couldn't set the brightness.", "Standby")
        else:
            respond(window, f"Brightness is {cur} percent.", "Standby")
        return True

    if "battery" in tokens:
        respond(window, battery_report(), "Standby")
        return True

    if tokens & {"cpu", "ram", "gpu", "vram"} or {"system", "status"} <= tokens:
        respond(window, system_report(), "Standby")
        return True

    return False


QUESTION_WORDS = {"what", "whats", "how", "why", "when", "who", "where", "which", "is", "does",
                  "do", "did", "are"}


_NON_MEDIA_PLAY_NOUNS = {"game", "games", "chess", "poker", "cards", "guitar", "piano", "drums", "violin", "football", "cricket", "soccer", "basketball", "tennis", "role", "part"}
_PLAY_CLAUSE_RE = re.compile(
    r"(?:^|(?:[,.;!?]|actually|no|sorry|wait|not\s+\S+)\s+)(?:hey\s+jarvis[, ]+|please\s+|just\s+|can\s+you\s+|i\s+said\s+|i\s+meant\s+)*(?:please\s+)?play\s+(.+)$",
    re.I,
)


def wants_play(norm):
    """'open the youtube and play tamil songs', 'minnale paattu podu', 'its minnale play minnale' -> True.
    'how do I play the guitar' / 'what song should I play' -> False (that's a question)."""
    words = norm.split()
    if not words:
        return False
    tokens = set(words)
    if "podu" in tokens and bool((tokens & (_TANGLISH_SONG_WORDS | {"song", "songs", "music", "video", "youtube"})) or len(words) >= 2):
        return True
    if "play" not in tokens:
        return False
    if words[0] in QUESTION_WORDS and "song" not in tokens and "music" not in tokens and "youtube" not in tokens:
        return False
    if tokens & _NON_MEDIA_PLAY_NOUNS and not (tokens & ({"song", "songs", "music", "video", "videos", "youtube"} | _TANGLISH_SONG_WORDS)):
        return False
    media_hint = bool(({"youtube", "song", "songs", "video", "videos", "music"} | _TANGLISH_SONG_WORDS) & tokens)
    return "play" in words[:8] or media_hint


def _extract_play_query(raw, norm):
    """Extract the target song/title cleanly, honoring correction clauses like
    'it's Minnale, play Minnale', 'not X, it's Y', or 'actually it's Y'."""
    m = _PLAY_CLAUSE_RE.search(raw or "")
    if m:
        cleaned_tail = _strip_correction_noise(m.group(1))
        clause = clean_query(normalize(cleaned_tail))
        if clause and clause not in {"song", "songs", "music", "video", "track"}:
            return clause
    stripped_raw = _strip_correction_noise(raw or "")
    return clean_query(normalize(stripped_raw) or norm)


_URL_IN_CMD_RE = re.compile(r"(https?://\S+)", re.I)
_STREAMING_SEARCH_URLS = {
    "spotify": "https://open.spotify.com/search/{q}",
    "youtube music": "https://music.youtube.com/search?q={q}",
    "soundcloud": "https://soundcloud.com/search?q={q}",
    "jiosaavn": "https://www.jiosaavn.com/search/{q}",
    "gaana": "https://gaana.com/search/{q}",
    "twitch": "https://www.twitch.tv/search?term={q}",
}


def fast_path_media_intent(command):
    """Immediate deterministic parser for direct media/play/YouTube/streaming requests
    (including Tanglish like 'Minnale paattu podu') with reusable song/search tab flags."""
    raw = (command or "").strip()
    new_tab = _wants_new_tab(raw)
    new_window = _wants_new_window(raw)
    url_m = _URL_IN_CMD_RE.search(raw)
    if url_m:
        res_u = {"intent": "open_url", "url": url_m.group(1).rstrip(".,!?;:"), "query": "", "new_tab": new_tab}
        if new_window:
            res_u["new_window"] = True
        return res_u

    norm = normalize(raw)
    if not norm:
        return None
    words = norm.split()
    tokens = set(words)

    if {"stop", "close", "quit", "niruthu"} & tokens and tokens & ({"music", "song", "songs", "video", "videos", "player"} | _TANGLISH_SONG_WORDS):
        return {"intent": "stop_media", "query": ""}

    media_action = parse_media_command(norm)
    if media_action and media_action != "play":
        return {"intent": "media_control", "action": media_action, "query": ""}

    # Streaming service search/launch (Spotify, YouTube Music, SoundCloud, JioSaavn, Gaana, Twitch)
    for service, tpl in _STREAMING_SEARCH_URLS.items():
        if service in norm and ({"play", "search", "open", "listen", "stream", "podu", "pannu"} & tokens):
            q = clean_query(norm.replace(service, " "))
            if q and ({"play", "search", "listen", "podu"} & tokens):
                res_s = {"intent": "open_url", "url": tpl.format(q=urllib.parse.quote(q)), "query": q, "service": service, "slot": "song", "new_tab": new_tab}
                if new_window:
                    res_s["new_window"] = True
                return res_s
            res_app = {"intent": "open_streaming_app", "service": service, "query": "", "new_tab": new_tab}
            if new_window:
                res_app["new_window"] = True
            return res_app

    if wants_play(norm) or _PLAY_CLAUSE_RE.search(raw):
        res_p = {"intent": "play_youtube", "query": _extract_play_query(raw, norm), "new_tab": new_tab}
        if new_window:
            res_p["new_window"] = True
        return res_p

    if media_action == "play":
        return {"intent": "media_control", "action": "play", "query": ""}

    if "youtube" in tokens and ({"open", "search", "launch", "find", "thedu", "pannu"} & tokens):
        res_sy = {"intent": "search_youtube", "query": clean_query(norm), "new_tab": new_tab}
        if new_window:
            res_sy["new_window"] = True
        return res_sy

    return None


SENTENCE_END = re.compile(r"(.+?[.!?\u2026])\s+", re.S)

def get_runtime_stack_summary():
    """Return an accurate plain-text summary of the active local LLM, STT, and TTS models."""
    try:
        prof = _VOICE_SESSION.resolve_runtime_stt_profile(
            WHISPER_MODEL, WHISPER_DEVICE, WHISPER_COMPUTE, WHISPER_THREADS, WHISPER_BEAM
        )
        stt_desc = f"{prof['model']} ({prof['compute_type']} on {prof['device']})" if prof["model"] == WHISPER_MODEL else f"{prof['model']} ({prof['compute_type']} on {prof['device']}, default {WHISPER_MODEL})"
    except Exception:
        stt_desc = f"{WHISPER_MODEL} ({WHISPER_COMPUTE} on {WHISPER_DEVICE})"
    try:
        eff_llm = ollama_service.select_runtime_llm_model(OLLAMA_MODEL)
        llm_desc = eff_llm if eff_llm == OLLAMA_MODEL else f"{eff_llm} (fallback from {OLLAMA_MODEL})"
    except Exception:
        llm_desc = OLLAMA_MODEL
    return (
        f"I'm running {llm_desc} locally through Ollama for reasoning, "
        f"Whisper {stt_desc} for speech recognition, "
        f"and Piper {current_voice()} for voice synthesis."
    )


FAST_REPLIES = {
    "hello": "Hey! How can I help?",
    "hi": "Hi there. What can I do for you?",
    "hey": "Hey. Ready when you are.",
    "greetings": "Hey there. Standing by.",
    "good morning": "Good morning! Ready for a fresh start.",
    "good afternoon": "Good afternoon. How can I help?",
    "good evening": "Good evening. What's on the agenda?",
    "good night": "Good night. Rest well.",
    "thanks": "Always happy to help.",
    "thank you": "You're very welcome.",
    "thank you jarvis": "Anytime.",
    "thanks jarvis": "Anytime, glad to help.",
    "ok": "Got it.",
    "okay": "Sounds good.",
    "alright": "Consider it done.",
    "yes": "Got it.",
    "no": "Understood.",
    "nice": "Glad you think so.",
    "cool": "Indeed.",
    "wow": "Pretty neat, right?",
    "sorry": "No worries at all.",
    "bye": "Standing by. Say Hey Jarvis when you need me.",
    "goodbye": "Catch you later.",
    "good jarvis": "Thanks! Always ready when you are.",
    "well done": "Thanks! Ready for the next one.",
    "good job": "Appreciate that!",
    "who are you": "I am JARVIS, your personal AI companion.",
    "what are you": "I'm JARVIS, your desktop companion. I can open apps, play media, change settings, and answer questions.",
    "what are you doing": "Standing by right here and ready whenever you need me. What would you like to do?",
    "what are you doing now": "Standing by right here and ready whenever you need me. What would you like to do?",
    "what are you currently doing": "Standing by right here and ready whenever you need me. What would you like to do?",
    "what are you currently doing now": "Standing by right here and ready whenever you need me. What would you like to do?",
    "what you doing": "Standing by and ready to help. What's on your mind?",
    "whats up": "All systems smooth and standing by. What can we tackle?",
    "whats your name": "My name is JARVIS.",
    "your name": "I'm JARVIS.",
    "how are you": "Doing great and running smoothly. How about you?",
    "how are you doing": "Doing great and running smoothly. How about you?",
    "how do you do": "Doing great. Thanks for asking.",
    "which model are you currently using": get_runtime_stack_summary,
    "which model are you using": get_runtime_stack_summary,
    "what model are you currently using": get_runtime_stack_summary,
    "what model are you using": get_runtime_stack_summary,
    "which llm are you using": get_runtime_stack_summary,
    "what llm are you using": get_runtime_stack_summary,
    "what model is this": get_runtime_stack_summary,
    "which ai model are you using": get_runtime_stack_summary,
    # Tanglish instant conversational replies
    "vanakkam": "Vanakkam! Epdi irukkeenga? Enna help venum sollu.",
    "epdi irukka": "Nalla irukken! Nee epdi irukka? Enna pannalam?",
    "eppadi irukka": "Nalla irukken! Nee epdi irukka?",
    "enna panra": "Ready ah wait pannitu irukken, sollu enna pannanum?",
    "nalla irukken": "Super, kettathula romba sandhosham!",
    "nandri": "Parava illa, anytime sollu!",
    "romba nandri": "Always welcome! Vera enna help venum?",
    # Time/date entries are lambdas so they return the CURRENT time on every call,
    # not the time when the module was first imported.
    "what time is it": lambda: f"It's currently {datetime.datetime.now():%H:%M}.",
    "time": lambda: f"It's {datetime.datetime.now():%H:%M}.",
    "what is the time": lambda: f"The time is {datetime.datetime.now():%H:%M}.",
    "what day is it": lambda: f"Today is {datetime.datetime.now():%A, %d %B %Y}.",
    "whats the date": lambda: f"Today is {datetime.datetime.now():%A %d %B %Y}.",
    "today date": lambda: f"{datetime.datetime.now():%d %B %Y}.",
}


_MODEL_QUESTION_RE = re.compile(
    r"\b(?:what|which|tell\s+me)\b.*\b(?:model|llm|whisper|stt|tts|voice)\b"
    r"|\b(?:model|llm|whisper)\b.*\b(?:using|running|active|loaded|current)\b",
    re.I,
)


def is_model_stack_question(norm):
    """Match natural variations asking which local LLM / STT / TTS model JARVIS is using."""
    if not norm or len(norm.split()) > 14:
        return False
    tokens = set(norm.split())
    if tokens & {"change", "switch", "download", "install", "pull", "delete", "list", "play", "open"}:
        return False
    return bool(_MODEL_QUESTION_RE.search(norm))


_EXACT_ONLY_FAST_KEYS = {
    "ok", "okay", "alright", "yes", "no", "nice", "cool", "wow", "sorry",
    "hi", "hello", "hey", "greetings", "bye", "goodbye", "thanks", "thank you",
    "nandri", "what are you", "time",
}
_FAST_OPENER_RE = re.compile(
    r"^(?:(?:ok|okay|so|alright|well|hey|hi|hello|jarvis|um|uh)\s+)+",
    re.I,
)


_WHISPER_MERGED_WORDS_RE = {
    re.compile(r"\bareyou\b"): "are you",
    re.compile(r"\bhoware\b"): "how are",
    re.compile(r"\bwhatis\b"): "what is",
    re.compile(r"\bwhats\s*up\b"): "whats up",
    re.compile(r"\bwhoare\b"): "who are",
}


def fast_reply(norm):
    """Instant replies for greetings, pleasantries, model info, time/date — no LLM round-trip.
    Never lets short acknowledgements ('okay', 'yes', 'hi') or 'what are you' hijack multi-word
    questions or requests."""
    def _resolve(val):
        return val() if callable(val) else val

    if not norm:
        return None
    for rx, rep in _WHISPER_MERGED_WORDS_RE.items():
        norm = rx.sub(rep, norm)
    if is_model_stack_question(norm):
        return get_runtime_stack_summary()

    cleaned = re.sub(r"[.!?]+$", "", norm).strip()
    cleaned_no_tail = re.sub(r"(?:\s+(?:right\s+)?now|\s+please)+$", "", cleaned).strip()
    core = _FAST_OPENER_RE.sub("", cleaned).strip()
    core_no_tail = re.sub(r"(?:\s+(?:right\s+)?now|\s+please)+$", "", core).strip()

    for candidate in (norm, cleaned, cleaned_no_tail, core, core_no_tail):
        if candidate and candidate in FAST_REPLIES:
            return _resolve(FAST_REPLIES[candidate])

    for key, val in sorted(FAST_REPLIES.items(), key=lambda kv: -len(kv[0])):
        if key in _EXACT_ONLY_FAST_KEYS:
            if cleaned in (key, f"{key} jarvis", f"jarvis {key}"):
                return _resolve(val)
            continue
        if cleaned == key or cleaned.startswith(key + " ") or cleaned.endswith(" " + key):
            return _resolve(val)
        if core and core != cleaned and (core == key or core.endswith(" " + key)):
            return _resolve(val)
    return None


def _clean_stream_display(text):
    """Strip markdown bold/heading syntax from streamed GUI text while preserving readability."""
    return re.sub(r"\*\*|^\s*#{1,4}\s*", "", text or "", flags=re.M).strip()


def chat_streaming(window, *, fast_mode=False, target_lang=None):
    """Stream the reply from Ollama on GPU; text grows live in the GUI and each finished
    sentence is queued to voice_manager.SpeechStreamer at a natural companion speaking pace."""
    full, speaking = "", False
    done_reason = ""
    tts_error = None
    if current_personality() == "fast":
        fast_mode = True
    eff_lang = (target_lang or "en").strip().lower()
    guard = ollama_service.compute_resource_guardrails()
    active_model = ollama_service.select_runtime_llm_model(
        OLLAMA_MODEL, guard, fast_call=fast_mode
    )
    base = 140 if fast_mode else 420
    if current_personality() in ("coder", "study"):
        base = max(base, 460)
    if eff_lang not in ("en", "tanglish"):
        base = max(base, 440)
    p_tokens = personality_tokens(base, fast_mode)
    if fast_mode:
        num_predict = min(p_tokens, max(140, int(guard["max_predict"])))
    else:
        num_predict = max(p_tokens, min(280, p_tokens))
    if eff_lang not in ("en", "tanglish"):
        num_predict = max(num_predict, min(420, max(280, int(guard["max_predict"]))))
    timeout = 20 if fast_mode else 50
    temp = 0.5 if fast_mode else (0.7 if current_personality() == "buddy" else (0.42 if current_personality() == "coder" else 0.58))
    opts = ollama_service._gpu_ollama_options(
        guard, {"num_predict": num_predict, "temperature": temp, "num_ctx": guard["num_ctx"]}
    )
    # Build per-turn clean message list so corrupted or stale foreign-script history cannot hijack this reply
    send_msgs = []
    for idx, m in enumerate(chat_memory):
        content = m.get("content", "")
        if idx > 0 and ollama_service.is_corrupt_memory_text(content):
            continue
        if idx > 0 and eff_lang == "en" and m.get("role") == "assistant" and isinstance(content, str) and ollama_service._NON_EN_SCRIPT_RE.search(content):
            continue
        send_msgs.append(dict(m))
    if send_msgs:
        lang_name = ollama_service._LANG_CODE_TO_NAME.get(eff_lang, "English")
        if eff_lang == "en":
            send_msgs[0]["content"] += "\nAlways reply accurately in clear English (never Tamil script unless explicitly asked)."
        else:
            send_msgs[0]["content"] += (
                f"\nIMPORTANT: The user is conversing in {lang_name}. "
                f"Reply accurately, naturally, and completely in {lang_name} using plain spoken sentences only, without cutting off mid-word."
            )
    quiet = quiet_mode_on()
    if quiet:
        class _SilentStreamer:
            interrupted = False
            error = None
            def feed(self, _p): pass
            def flush(self): pass
            def wait(self, timeout=45.0): return True
        streamer = _SilentStreamer()
    else:
        streamer = voice_manager.SpeechStreamer(
            persona_id="jarvis",
            voice_id=current_voice(),
            wav_path=TTS_WAV,
            lang_code=None if eff_lang in ("en", "tanglish") else eff_lang,
        )
    try:
        with requests.post(
            OLLAMA_URL,
            json={
                "model": active_model,
                "messages": send_msgs,
                "stream": True,
                "keep_alive": guard["keep_alive"],
                "options": opts,
            },
            stream=True, timeout=timeout,
        ) as resp:
            if hasattr(resp, "raise_for_status"):
                resp.raise_for_status()
            for line in resp.iter_lines():
                if streamer.interrupted:
                    break
                if not line:
                    continue
                data = json.loads(line)
                if "error" in data:
                    raise RuntimeError(data["error"])
                piece = data.get("message", {}).get("content", "")
                if piece:
                    full += piece
                    ui_stream(window, _clean_stream_display(full))
                    if not speaking and not quiet:
                        ui_status(window, "Speaking...")
                        speaking = True
                    streamer.feed(piece)
                if data.get("done"):
                    done_reason = str(data.get("done_reason") or "")
                    break
                if fast_mode and eff_lang in ("en", "tanglish"):
                    if len(full) > 360 or (len(full) > 220 and re.search(r'[.!?]["\')\]]?$', full.strip())):
                        break

        # If token budget ended mid-sentence on an explanation, cleanly finish the last thought
        if (
            not fast_mode
            and not streamer.interrupted
            and full.strip()
            and (done_reason == "length" or not re.search(r'[.!?]["\')\]]?$', full.strip()))
        ):
            cont_msgs = list(send_msgs) + [
                {"role": "assistant", "content": full.strip()},
                {"role": "user", "content": "Finish your incomplete answer concisely in 1 to 2 complete plain sentences."},
            ]
            cont_opts = ollama_service._gpu_ollama_options(
                guard, {"num_predict": 160, "temperature": temp, "num_ctx": guard["num_ctx"]}
            )
            try:
                with requests.post(
                    OLLAMA_URL,
                    json={
                        "model": active_model,
                        "messages": cont_msgs,
                        "stream": True,
                        "keep_alive": guard["keep_alive"],
                        "options": cont_opts,
                    },
                    stream=True, timeout=20,
                ) as cresp:
                    if not full.endswith((" ", "\n")):
                        full += " "
                    for line in cresp.iter_lines():
                        if streamer.interrupted:
                            break
                        if not line:
                            continue
                        cdata = json.loads(line)
                        if "error" in cdata:
                            break
                        cpiece = cdata.get("message", {}).get("content", "")
                        if cpiece:
                            full += cpiece
                            ui_stream(window, _clean_stream_display(full))
                            streamer.feed(cpiece)
                        if cdata.get("done"):
                            break
            except Exception:
                pass

        if not streamer.interrupted:
            streamer.flush()
            speech_finished = streamer.wait(timeout=45.0)
            stream_error = getattr(streamer, "error", None)
            if isinstance(stream_error, str) and stream_error:
                tts_error = stream_error
                print(f"[Voice] {stream_error}")
            elif not speech_finished and not streamer.interrupted:
                tts_error = "Speech playback did not finish before the 45-second timeout."
                print(f"[Voice] {tts_error}")
            if not tts_error and not streamer.interrupted and full.strip():
                _record_tts_spoken(_clean_stream_display(full))
                time.sleep(TTS_COOLDOWN)
        clean_full = _clean_stream_display(full)
        if not clean_full and not streamer.interrupted:
            raise RuntimeError("Ollama returned an empty response.")
        print(f"JARVIS: {clean_full}")
        return clean_full
    finally:
        if not streamer.interrupted:
            streamer.flush()
        ui_stream_end(window)
        ui_status(
            window,
            tts_error or (
                "Dictating (Human Speed)..." if typing_mode_on() else (
                    "Listening (Live Call)..." if call_mode_on() else "Standby"
                )
            ),
        )


# ====================================================================== state ====
WINDOW = None            # set in __main__; used by the GUI bridge and the mic-level feed
_cmd_lock = threading.RLock()
_current_command = ""    # what the user just asked (logged together with what JARVIS did)

JARVIS_DIR = os.path.expanduser("~/.jarvis")
CONFIG_PATH = os.path.join(JARVIS_DIR, "config.json")
PERMS_PATH = os.path.join(JARVIS_DIR, "permissions.json")
DB_PATH = os.path.join(JARVIS_DIR, "memory.db")
HOME = os.path.expanduser("~")
SUMMARY_EVERY = 16       # summarise older conversation once this many new turns pile up

def base_prompt_text():
    """Tone instructions pulled from the currently active personality mode."""
    mode = PERSONALITY_MODES.get(current_personality(), PERSONALITY_MODES["jarvis"])
    return (
        mode["tone"] + " "
        "You have a persistent memory: you remember earlier conversations and the actions you performed for the user "
        "(see below). Never say that you have no memory, that a conversation limit was reached, or suggest starting a new chat."
    )


def _read_json(path, default):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def _write_json(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


# ================================================================ GUI bridge ====
def ui_eval(js):
    if WINDOW is None:
        return
    try:
        WINDOW.evaluate_js(js)
    except Exception as e:
        print(f"UI error: {e}")


_last_level_push = 0.0


def ui_level_push(rms):
    """Mic loudness -> the orb reacts while you speak."""
    global _last_level_push
    now = time.time()
    if rms and now - _last_level_push < 0.06:
        return
    _last_level_push = now
    ui_eval(f"setLevel({min(1.0, rms / 3000.0):.3f});")


# ======================================================================= memory ====
_db = None
_db_lock = threading.RLock()
_summarizing = False
_active_session_id = {"id": ""}


def _today_key():
    return datetime.date.today().strftime("%Y-%m-%d")


def _session_day_label(day_key):
    try:
        d = datetime.date.fromisoformat(day_key)
    except Exception:
        return day_key
    today = datetime.date.today()
    if d == today:
        return "Today"
    if d == today - datetime.timedelta(days=1):
        return "Yesterday"
    return f"{d:%a %d %b %Y}"


def mem_init():
    global _db
    os.makedirs(JARVIS_DIR, exist_ok=True)
    _db = sqlite3.connect(DB_PATH, check_same_thread=False)
    with _db_lock:
        _db.executescript(
            """
            CREATE TABLE IF NOT EXISTS turns (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts REAL,
                role TEXT,
                content TEXT,
                session_id TEXT DEFAULT ''
            );
            CREATE TABLE IF NOT EXISTS actions (id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, command TEXT, result TEXT);
            CREATE TABLE IF NOT EXISTS facts (id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, text TEXT);
            CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
            CREATE TABLE IF NOT EXISTS chat_sessions (
                id TEXT PRIMARY KEY,
                day_key TEXT NOT NULL,
                title TEXT NOT NULL,
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL,
                summary TEXT DEFAULT ''
            );
            """
        )
        cols = [r[1] for r in _db.execute("PRAGMA table_info(turns)").fetchall()]
        if "session_id" not in cols:
            _db.execute("ALTER TABLE turns ADD COLUMN session_id TEXT DEFAULT ''")
        _db.commit()


def _q(sql, args=(), fetch=False):
    if _db is None:
        return []
    with _db_lock:
        cur = _db.execute(sql, args)
        rows = cur.fetchall() if fetch else []
        _db.commit()
    return rows


def current_chat_session_id():
    return _active_session_id.get("id") or ""


def create_chat_session(day_key=None, title=None, switch=True, push_ui=True):
    """Create a fresh daily chat session (multiple chats per day supported)."""
    if _db is None:
        mem_init()
    dkey = day_key or _today_key()
    now = time.time()
    existing = {r[0] for r in _q("SELECT id FROM chat_sessions WHERE day_key=?", (dkey,), fetch=True)}
    if dkey not in existing:
        sid = dkey
        default_title = f"Chat — {_session_day_label(dkey)}"
    else:
        idx = 2
        while f"{dkey}_{idx}" in existing:
            idx += 1
        sid = f"{dkey}_{idx}"
        default_title = f"New Chat #{idx}"
    final_title = (title or default_title).strip()
    _q(
        "INSERT INTO chat_sessions(id, day_key, title, created_at, updated_at, summary) VALUES (?,?,?,?,?,?)",
        (sid, dkey, final_title, now, now, ""),
    )
    if switch:
        _active_session_id["id"] = sid
        chat_memory[:] = [{"role": "system", "content": build_system_prompt()}]
        try:
            memory_manager.clear_persona_turns("jarvis")
        except Exception:
            pass
        if push_ui:
            ui_eval("if (typeof clearChatLog === 'function') clearChatLog();")
            push_chat_sessions()
    return sid


def get_or_continue_today_session():
    """Continue today's latest chat session if one exists, otherwise create today's fresh session."""
    if _db is None:
        mem_init()
    dkey = _today_key()
    rows = _q(
        "SELECT id FROM chat_sessions WHERE day_key=? ORDER BY updated_at DESC, created_at DESC LIMIT 1",
        (dkey,),
        fetch=True,
    )
    if rows:
        sid = rows[0][0]
    else:
        sid = create_chat_session(day_key=dkey, switch=False, push_ui=False)
    _active_session_id["id"] = sid
    return sid


def list_chat_sessions(limit=50):
    if _db is None:
        return []
    rows = _q(
        """
        SELECT s.id, s.day_key, s.title, s.created_at, s.updated_at,
               (SELECT COUNT(*) FROM turns t WHERE t.session_id = s.id) AS turn_count
        FROM chat_sessions s
        ORDER BY s.day_key DESC, s.updated_at DESC, s.created_at DESC
        LIMIT ?
        """,
        (limit,),
        fetch=True,
    )
    active_sid = current_chat_session_id()
    out = []
    for sid, dkey, title, created_at, updated_at, turn_count in rows:
        out.append({
            "id": sid,
            "day_key": dkey,
            "day_label": _session_day_label(dkey),
            "title": title,
            "created_at": created_at,
            "updated_at": updated_at,
            "turn_count": int(turn_count or 0),
            "is_active": (sid == active_sid),
        })
    return out


def get_session_turns(session_id=None, limit=200):
    sid = session_id or current_chat_session_id()
    if not sid:
        return []
    rows = _q(
        "SELECT ts, role, content FROM turns WHERE session_id=? ORDER BY id DESC LIMIT ?",
        (sid, limit),
        fetch=True,
    )
    return [
        {"ts": ts, "role": r, "content": c}
        for ts, r, c in reversed(rows)
        if not ollama_service.is_corrupt_memory_text(c)
    ]


def push_chat_sessions():
    sessions = list_chat_sessions()
    ui_eval(f"if (typeof setChatSessions === 'function') setChatSessions({json.dumps(sessions)});")


def push_session_log(session_id=None):
    turns = get_session_turns(session_id=session_id, limit=200)
    payload = [{"sender": "user" if t["role"] == "user" else "jarvis", "text": t["content"]} for t in turns]
    ui_eval(f"if (typeof loadChatLog === 'function') loadChatLog({json.dumps(payload)});")


def switch_chat_session(session_id, push_ui=True):
    rows = _q("SELECT id, day_key, title FROM chat_sessions WHERE id=?", (session_id,), fetch=True)
    if not rows:
        return False, None
    sid, dkey, title = rows[0]
    _active_session_id["id"] = sid
    _q("UPDATE chat_sessions SET updated_at=? WHERE id=?", (time.time(), sid))
    recent = mem_recent_turns(8)
    chat_memory[:] = [{"role": "system", "content": build_system_prompt()}] + recent
    try:
        memory_manager.clear_persona_turns("jarvis")
        for t in recent:
            memory_manager.add_turn("jarvis", t["role"], t["content"], session_id=sid)
    except Exception:
        pass
    if push_ui:
        push_session_log(sid)
        push_chat_sessions()
    return True, {"id": sid, "day_key": dkey, "title": title}


def clear_current_chat(push_ui=True):
    sid = current_chat_session_id()
    if sid:
        _q("DELETE FROM turns WHERE session_id=?", (sid,))
        _q("UPDATE chat_sessions SET updated_at=? WHERE id=?", (time.time(), sid))
    chat_memory[:] = [{"role": "system", "content": build_system_prompt()}]
    try:
        memory_manager.clear_persona_turns("jarvis")
    except Exception:
        pass
    if push_ui:
        ui_eval("if (typeof clearChatLog === 'function') clearChatLog();")
        push_chat_sessions()
        push_memory()


def export_chat_to_document(filepath=None):
    """Write the real active chat session turns to a .txt file in Documents (or specified path)."""
    sid = current_chat_session_id()
    turns = get_session_turns(sid, limit=500)
    if not turns:
        turns = [
            {"ts": time.time(), "role": m["role"], "content": m["content"]}
            for m in chat_memory[1:]
            if m.get("content")
        ]
    lines = []
    for t in turns:
        ts_str = datetime.datetime.fromtimestamp(t.get("ts") or time.time()).strftime("%Y-%m-%d %H:%M")
        who = "You" if t.get("role") == "user" else "JARVIS"
        lines.append(f"[{ts_str}] {who}: {t.get('content', '')}")
    body = "\n".join(lines).strip() or "(No chat messages in this session yet.)"

    if not filepath:
        docs = user_folder("Documents") or HOME
        day_str = _today_key()
        candidate = os.path.join(docs, f"jarvis_chat_{day_str}.txt")
        if os.path.exists(candidate):
            idx = 2
            while os.path.exists(os.path.join(docs, f"jarvis_chat_{day_str}_{idx}.txt")):
                idx += 1
            candidate = os.path.join(docs, f"jarvis_chat_{day_str}_{idx}.txt")
        filepath = candidate

    res = tool_registry.execute_tool("jarvis", "write_file", {"filepath": filepath, "content": body + "\n"})
    if res.get("status") == "success":
        saved = res.get("filepath") or filepath
        _last_created_file.update({"path": saved, "folder": os.path.dirname(saved), "content": body})
        return True, saved, len(turns)
    return False, res.get("message") or "Could not save chat file.", len(turns)


def mem_add_turn(role, content):
    if _db is None:
        return
    sid = current_chat_session_id() or get_or_continue_today_session()
    now = time.time()
    _q("INSERT INTO turns(ts, role, content, session_id) VALUES (?,?,?,?)", (now, role, content, sid))
    _q("UPDATE chat_sessions SET updated_at=? WHERE id=?", (now, sid))
    if role == "user" and content and not ollama_service.is_corrupt_memory_text(content):
        row = _q("SELECT title FROM chat_sessions WHERE id=?", (sid,), fetch=True)
        if row and (row[0][0].startswith("Chat — ") or row[0][0].startswith("New Chat #")):
            clean_title = " ".join(content.strip().split())
            if len(clean_title) > 42:
                clean_title = clean_title[:39].rstrip() + "..."
            if clean_title:
                _q("UPDATE chat_sessions SET title=? WHERE id=?", (clean_title, sid))
    try:
        memory_manager.add_turn("jarvis", role, content, session_id=sid)
    except Exception:
        pass


def mem_log_action(result):
    if re.match(r"(I couldn't|I can't|I don't|I won't|Which|Nothing|What |Okay, I|You asked me|Volume is|Brightness is|"
                r"Battery is|CPU is|There are \d+ items|I found \d+|I need|Terminal access|Today,|Yesterday,|Recently,)", result):
        return  # failures, questions and read-outs aren't "things I did"
    safe_cmd = security_redaction.redact(_current_command)
    safe_res = security_redaction.redact(result)
    _q("INSERT INTO actions(ts, command, result) VALUES (?,?,?)", (time.time(), safe_cmd, safe_res))


def mem_meta_get(key, default=""):
    rows = _q("SELECT value FROM meta WHERE key=?", (key,), fetch=True)
    return rows[0][0] if rows else default


def mem_meta_set(key, value):
    _q("INSERT INTO meta(key, value) VALUES (?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value", (key, value))


def mem_facts():
    return [r[0] for r in _q("SELECT text FROM facts ORDER BY id", fetch=True)]


def mem_add_fact(text):
    _q("INSERT INTO facts(ts, text) VALUES (?,?)", (time.time(), text))


def mem_count():
    t = _q("SELECT COUNT(*) FROM turns", fetch=True)
    a = _q("SELECT COUNT(*) FROM actions", fetch=True)
    return (t[0][0] if t else 0) + (a[0][0] if a else 0)


def mem_clear_all():
    for table in ("turns", "actions", "facts", "meta", "chat_sessions"):
        _q(f"DELETE FROM {table}")
    mem_meta_set("daily_chat_reset_v1", "1")
    try:
        memory_manager.clear_persona_turns("jarvis")
        memory_manager.clear_persona_facts("jarvis")
    except Exception:
        pass
    _active_session_id["id"] = ""
    get_or_continue_today_session()
    chat_memory[:] = [{"role": "system", "content": build_system_prompt()}]
    ui_eval("if (typeof clearChatLog === 'function') clearChatLog();")
    push_chat_sessions()


def mem_actions(since_ts, until_ts=None, limit=12):
    """Newest `limit` actions in the range, returned oldest -> newest as (ts, command, result)."""
    until_ts = until_ts or time.time() + 1
    rows = _q("SELECT ts, command, result FROM actions WHERE ts>=? AND ts<? ORDER BY id DESC LIMIT ?",
              (since_ts, until_ts, limit), fetch=True)
    return list(reversed(rows))


def mem_recent_turns(n=6):
    sid = current_chat_session_id()
    if sid:
        rows = _q("SELECT role, content FROM turns WHERE session_id=? ORDER BY id DESC LIMIT ?", (sid, n * 3), fetch=True)
    else:
        rows = _q("SELECT role, content FROM turns ORDER BY id DESC LIMIT ?", (n * 3,), fetch=True)
    turns = [
        {"role": r, "content": c}
        for r, c in reversed(rows)
        if not ollama_service.is_corrupt_memory_text(c)
    ][-n:]
    while turns and turns[0]["role"] != "user":
        turns.pop(0)
    return turns


def build_system_prompt():
    now = datetime.datetime.now()
    parts = [
        base_prompt_text(),
        f"Runtime stack: local Ollama LLM '{OLLAMA_MODEL}', Whisper STT '{WHISPER_MODEL}', Piper TTS '{current_voice()}'.",
        f"Current date and time: {now:%A %d %B %Y, %H:%M} (current year {now.year}). "
        f"Always use {now.year} as the current year and never guess or invent unverified current releases or news.",
    ]
    facts = [f for f in mem_facts() if not ollama_service.is_corrupt_memory_text(f)]
    if facts:
        parts.append("Things the user asked you to remember: " + "; ".join(facts[-15:]) + ".")
    summary = mem_meta_get("summary")
    if summary and not ollama_service.is_corrupt_memory_text(summary):
        parts.append("Summary of your earlier conversations with the user: " + summary)
    recent = mem_actions(time.time() - 86400, limit=6)
    if recent:
        items = [f"{datetime.datetime.fromtimestamp(ts):%H:%M} {res}" for ts, _cmd, res in recent]
        parts.append("Actions you recently performed for the user (oldest first): " + " | ".join(items))
    return "\n".join(parts)


def refresh_system_prompt():
    chat_memory[0]["content"] = build_system_prompt()


def bootstrap_memory():
    """On startup: perform one-time clean reset of legacy chat history, then continue today's
    daily chat session (or create a fresh session for the new day)."""
    mem_init()
    if mem_meta_get("daily_chat_reset_v1") != "1":
        for table in ("turns", "actions", "facts", "meta", "chat_sessions"):
            _q(f"DELETE FROM {table}")
        mem_meta_set("daily_chat_reset_v1", "1")
        try:
            memory_manager.clear_persona_turns("jarvis")
            memory_manager.clear_persona_facts("jarvis")
        except Exception:
            pass
    stored_sum = mem_meta_get("summary")
    if stored_sum and ollama_service.is_corrupt_memory_text(stored_sum):
        mem_meta_set("summary", "")
    _load_persisted_browser_search()
    sid = get_or_continue_today_session()
    recent = mem_recent_turns(8)
    chat_memory[:] = [{"role": "system", "content": build_system_prompt()}] + recent
    try:
        memory_manager.clear_persona_turns("jarvis")
        for t in recent:
            memory_manager.add_turn("jarvis", t["role"], t["content"], session_id=sid)
    except Exception:
        pass


def push_memory():
    ui_eval(f"setMemory({mem_count()});")


def maybe_summarize():
    """Old conversation is compressed into a running summary instead of being dropped -> no 'limit reached'."""
    global _summarizing
    if _summarizing:
        return
    last = int(mem_meta_get("summarized_upto", "0") or 0)
    rows = _q("SELECT COUNT(*), MAX(id) FROM turns WHERE id>?", (last,), fetch=True)
    count, max_id = rows[0] if rows else (0, 0)
    if (count or 0) < SUMMARY_EVERY:
        return
    _summarizing = True
    threading.Thread(target=_summarize_worker, args=(last, max_id - 6), daemon=True).start()


def _summarize_worker(last, cutoff):
    global _summarizing
    try:
        rows = _q("SELECT role, content FROM turns WHERE id>? AND id<=? ORDER BY id", (last, cutoff), fetch=True)
        if not rows:
            return
        convo = "\n".join(f"{'User' if r == 'user' else 'JARVIS'}: {c}" for r, c in rows)
        prompt = ("Update this running summary of conversations between a user and their assistant JARVIS. "
                  "Keep names, preferences, facts about the user and tasks that were done. Max 120 words, plain text.\n\n"
                  f"Previous summary: {mem_meta_get('summary') or '(none)'}\n\nNew conversation:\n{convo}\n\nUpdated summary:")
        r = requests.post(OLLAMA_URL, json={"model": OLLAMA_MODEL, "stream": False, "keep_alive": "30m",
                                            "messages": [{"role": "user", "content": prompt}],
                                            "options": {"num_predict": 220}}, timeout=180)
        text = r.json()["message"]["content"].strip()
        if text:
            mem_meta_set("summary", text[:1200])
            mem_meta_set("summarized_upto", str(cutoff))
    except Exception as e:
        print(f"Summary error: {e}")
    finally:
        _summarizing = False


def _day_label(ts):
    d = datetime.datetime.fromtimestamp(ts).date()
    today = datetime.date.today()
    if d == today:
        return "today"
    if d == today - datetime.timedelta(days=1):
        return "yesterday"
    return f"{d:%a %d %b}"


def handle_memory_command(window, norm, command):
    words = norm.split()
    tokens = set(words)

    # "remember that my exam is on Friday"
    m = re.match(r"^\W*(?:hey jarvis\W+)?(?:please\s+)?remember\s+(?:that\s+)?(.+?)\W*$", command, re.I | re.S)
    if m and len(m.group(1)) >= 3:
        fact = m.group(1).strip()
        mem_add_fact(fact)
        respond(window, f"Okay, I'll remember that {fact}.", "Standby")
        return True

    # "what do you remember / know about me"
    if "what" in tokens and "you" in tokens and ({"remember", "know"} & tokens) and ({"me", "about"} & tokens):
        facts = mem_facts()
        summary = mem_meta_get("summary")
        if facts:
            respond(window, "You asked me to remember: " + "; ".join(facts[-8:]) + ".", "Standby")
        elif summary:
            respond(window, summary, "Standby")
        else:
            respond(window, "You haven't asked me to remember anything yet.", "Standby")
        return True

    # "forget everything"
    if "forget" in tokens and ({"everything", "all", "memory", "memories"} & tokens):
        if ask_permission(window, "ERASE JARVIS MEMORY?",
                          "This permanently deletes remembered facts, conversation history, summaries and the action log."):
            mem_clear_all()
            respond(window, "Memory erased. We start fresh.", "Standby")
        else:
            respond(window, "Okay, I kept my memory.", "Standby")
        return True

    # "what did you do today / yesterday / before", "show history"
    asks_done = ({"what", "show", "list"} & tokens) and (
        (({"did", "have", "had"} & tokens) and ({"you", "we"} & tokens)
         and ({"do", "done", "open", "opened", "play", "played", "run", "ran"} & tokens))
        or ({"history", "log", "activity"} & tokens))
    asks_said = ({"what", "show"} & tokens) and ({"did", "have"} & tokens) and "i" in tokens \
        and ({"ask", "asked", "say", "said"} & tokens)
    if asks_done or asks_said:
        now = datetime.datetime.now()
        midnight = datetime.datetime.combine(now.date(), datetime.time.min).timestamp()
        if "yesterday" in tokens:
            rows, label = mem_actions(midnight - 86400, midnight, 15), "yesterday"
        elif "today" in tokens:
            rows, label = mem_actions(midnight, None, 15), "today"
        else:
            rows, label = mem_actions(0, None, 10), "recently"
        if not rows:
            respond(window, f"I haven't done anything {label} yet.", "Standby")
            return True
        lines = [f"{_day_label(ts)} {datetime.datetime.fromtimestamp(ts):%H:%M}  -  "
                 f"{('you asked: ' + cmd) if asks_said else res}" for ts, cmd, res in rows]
        ui_message(window, "jarvis", "\n".join(lines))
        newest = [(cmd if asks_said else res) for _ts, cmd, res in rows[-3:]]
        what = "you asked" if asks_said else "I did"
        respond(window, f"{label.capitalize()}, {what} {len(rows)} things. Most recent: " + "; ".join(reversed(newest)), "Standby", log=False)
        return True
    return False


# ========================================================================= colors ====
COLORS = {
    "gold": (36, 100), "orange": (22, 100), "red": (0, 100), "pink": (330, 90), "purple": (275, 85),
    "blue": (212, 100), "cyan": (186, 100), "teal": (165, 90), "green": (130, 90), "yellow": (55, 100),
    "white": (0, 0),
}
COLOR_ALIASES = {"golden": "gold", "amber": "gold", "default": "gold", "original": "gold", "normal": "gold",
                 "violet": "purple", "magenta": "pink", "aqua": "cyan", "grey": "white", "gray": "white"}


_last_control_context = {"topic": ""}


def apply_theme(name, persist=True, push=True):
    h, s = COLORS[name]
    _last_control_context["topic"] = "theme"
    if push:
        ui_eval(f"setThemeHSL({json.dumps(name)}, {h}, {s});")
    if persist:
        cfg = _read_json(CONFIG_PATH, {})
        cfg["theme"] = name
        _write_json(CONFIG_PATH, cfg)


_VOICE_ENROLLING = threading.Event()
_LEARN_VOICE_RE = re.compile(
    r"\b(?:learn|enroll|recogni[sz]e|identify|verify|register|train\s+on|record|remember|save|know|set\s+up)\s+my\s+voice(?:\s+first)?\b"
    r"|\b(?:first\s+)?recogni[sz]e\s+my\s+voice\b",
    re.I,
)
_FORGET_VOICE_RE = re.compile(r"\b(?:forget|clear|reset|delete|remove)\s+my\s+voice\b", re.I)
_SCREEN_VISION_RE = re.compile(
    r"^(?:(?:hey\s+jarvis|jarvis|please|can\s+you|could\s+you|tell\s+me)\s+)*"
    r"(?:what(?:'s|\s+is)?\s+on\s+(?:my\s+|the\s+)?screen|look\s+at\s+(?:my\s+|the\s+)?screen|"
    r"describe\s+(?:my\s+|the\s+)?screen|read\s+(?:my\s+|the\s+)?screen|check\s+(?:my\s+|the\s+)?screen)\??$",
    re.I,
)


def handle_voice_id_command(window, norm, command):
    """OpenUltron-inspired local voiceprint enrollment ('learn my voice' / 'forget my voice')."""
    if _FORGET_VOICE_RE.search(norm or ""):
        had = voice_id.forget()
        msg = (
            "Cleared your voiceprint. Anyone can speak to JARVIS now."
            if had
            else "No owner voiceprint was enrolled."
        )
        respond(window, msg, "Standby")
        return True

    if _LEARN_VOICE_RE.search(norm or ""):
        allow_dl = (access_level() == "FULL") or (not network_permission.is_offline_mode())
        if not voice_id.MODEL_PATH.exists():
            ui_status(window, "Downloading voice model...")
            if allow_dl:
                ui_message(window, "jarvis", "Downloading local speaker verification model (26 MB)...", )
        if not voice_id.ensure_model(allow_download=allow_dl):
            respond(
                window,
                "Voice verification model isn't downloaded yet. Enable FULL access once so I can download the 26 MB WeSpeaker model safely.",
                "Standby",
            )
            return True
        mic = _ACTIVE_MIC_REF.get("stream")
        if mic is None:
            respond(window, "Voiceprint model is ready. Please start JARVIS with an active microphone to record 3 short phrases.", "Standby")
            return True
        clips = []
        _VOICE_ENROLLING.set()
        try:
            for idx, line in enumerate(voice_id.ENROLL_LINES, 1):
                respond(window, f"Voice training {idx} of 3. Please say: {line}", "Listening...", log=False)
                flush_mic(mic)
                clip = record_audio(mic, max_seconds=7, silence_seconds=0.65, start_timeout=8.0, return_array=True)
                if clip is not None and len(clip) >= int(0.8 * RATE):
                    clips.append(clip)
        finally:
            _VOICE_ENROLLING.clear()
        if clips and voice_id.enroll(clips):
            respond(window, f"Your voiceprint is enrolled from {len(clips)} samples. I recognize your voice first now.", "Standby")
        else:
            respond(window, "I couldn't capture enough clear audio for voice enrollment. Please speak near the mic and try again.", "Standby")
        return True

    return False


def handle_screen_vision_command(window, norm, command):
    """Handle 'what's on my screen' via confirmation-gated local screen_vision tool."""
    if not _SCREEN_VISION_RE.match((command or "").strip()):
        return False
    ui_status(window, "Working...")
    res = tool_registry.execute_tool("jarvis", "screen_vision", {"prompt": command}, confirm_cb=_ui_confirm_cb)
    msg = security_redaction.redact(res.get("message") or "Screen check finished.")
    _append_conversation_turn(command, msg)
    respond(window, msg, "Standby")
    return True


_skydive_watch = {"on": os.environ.get("JARVIS_SKYDIVE_WATCH", "1").strip().lower() not in ("0", "false", "no", "off")}
_SKYDIVE_GUIDE_RE = re.compile(
    r"^(?:(?:hey\s+jarvis|jarvis|please|can\s+you)\s+)*(?:guide\s+me\s+to|show\s+me(?:\s+where)?|highlight|point\s+(?:to|at))\s+(?:the\s+)?(.+?)(?:\s+(?:button|icon|tab|menu|field|is))?$",
    re.I,
)
_SKYDIVE_CLICK_RE = re.compile(
    r"^(?:(?:hey\s+jarvis|jarvis|please|can\s+you)\s+)*(double\s+click|right\s+click|click)(?:\s+on)?\s+(?:the\s+)?(.+?)(?:\s+(?:button|icon|tab|menu|link))?$",
    re.I,
)
_SKYDIVE_SCROLL_RE = re.compile(
    r"^(?:(?:hey\s+jarvis|jarvis|please|can\s+you)\s+)*scroll\s+(up|down|left|right)(?:\s+(\d+))?$",
    re.I,
)
_SKYDIVE_KEY_RE = re.compile(
    r"^(?:(?:hey\s+jarvis|jarvis|please|can\s+you)\s+)*(?:press|hit)\s+(.+)$",
    re.I,
)
_SKYDIVE_WATCH_ON_RE = re.compile(
    r"^(?:(?:hey\s+jarvis|jarvis|please)\s+)*(?:watch\s+(?:my\s+)?screen|start\s+watching\s+screen|skydive\s+(?:mode\s+)?on)$",
    re.I,
)
_SKYDIVE_WATCH_OFF_RE = re.compile(
    r"^(?:(?:hey\s+jarvis|jarvis|please)\s+)*(?:stop\s+watching\s+(?:my\s+)?screen|skydive\s+(?:mode\s+)?off|stop\s+controlling|take\s+over)$",
    re.I,
)
_SKYDIVE_LIST_UI_RE = re.compile(
    r"^(?:(?:hey\s+jarvis|jarvis|please|can\s+you)\s+)*(?:what\s+controls\s+are\s+(?:on\s+screen|visible)|list\s+ui(?:\s+elements)?|what\s+window\s+am\s+i\s+in)$",
    re.I,
)


def skydive_watch_on():
    return bool(_skydive_watch["on"])


def set_skydive_watch(enabled):
    _skydive_watch["on"] = bool(enabled)
    if enabled:
        skydive_engine.screen_watcher.start()
    else:
        skydive_engine.screen_watcher.stop()
        skydive_engine.guide_overlay.hide()
    ui_eval(f"if (typeof setSkydiveState === 'function') setSkydiveState({json.dumps(bool(enabled))});")
    return bool(_skydive_watch["on"])


def fast_path_skydive_intent(command):
    """Parse real-time Skydive desktop control/guide intents for instant execution without LLM wait."""
    raw = (command or "").strip().rstrip(".!?")
    if not raw:
        return None
    if _SKYDIVE_WATCH_ON_RE.match(raw):
        return {"tool": "_watch_on"}
    if _SKYDIVE_WATCH_OFF_RE.match(raw):
        return {"tool": "_watch_off"}
    if _SKYDIVE_LIST_UI_RE.match(raw):
        return {"tool": "desktop_control", "args": {"action": "list_ui"}}
    mg = _SKYDIVE_GUIDE_RE.match(raw)
    if mg and mg.group(1).strip():
        return {"tool": "desktop_guide", "args": {"target": mg.group(1).strip()}}
    mc = _SKYDIVE_CLICK_RE.match(raw)
    if mc and mc.group(2).strip():
        verb = mc.group(1).lower().replace(" ", "_")
        return {"tool": "desktop_control", "args": {"action": verb, "target": mc.group(2).strip()}}
    ms = _SKYDIVE_SCROLL_RE.match(raw)
    if ms:
        amt = int(ms.group(2)) if ms.group(2) else 4
        return {"tool": "desktop_control", "args": {"action": "scroll", "direction": ms.group(1).lower(), "amount": amt}}
    mk = _SKYDIVE_KEY_RE.match(raw)
    if mk and mk.group(1).strip():
        keys = mk.group(1).strip().lower()
        keys = re.sub(r"\s+(?:and|plus|\+)\s+", "+", keys)
        keys = keys.replace("control", "ctrl").replace(" ", "+")
        return {"tool": "desktop_control", "args": {"action": "hotkey", "keys": keys}}
    return None


def handle_skydive_command(window, command, norm):
    """Execute Skydive real-time desktop clicks, guides, scrolls, hotkeys, and screen watch."""
    intent = fast_path_skydive_intent(command)
    if not intent:
        return False
    tool_name = intent["tool"]
    if tool_name == "_watch_on":
        set_skydive_watch(True)
        respond(window, "Skydive screen awareness active.", "Listening (Live Call)..." if call_mode_on() else "Standby")
        return True
    if tool_name == "_watch_off":
        skydive_engine.safety_guard.abort("Stopped by voice command.")
        set_skydive_watch(False)
        respond(window, "Yielded desktop control and paused screen watching.", "Listening (Live Call)..." if call_mode_on() else "Standby")
        return True

    args = intent["args"]
    ui_status(window, "Guiding..." if tool_name == "desktop_guide" else "Working...")
    res = tool_registry.execute_tool("jarvis", tool_name, args, confirm_cb=_ui_confirm_cb)
    msg = security_redaction.redact(res.get("message") or "Done.")
    _append_conversation_turn(command, msg)
    next_st = "Yielded" if res.get("status") == "aborted" else ("Listening (Live Call)..." if call_mode_on() else "Standby")
    respond(window, msg, next_st)
    return True


def handle_voice_command(window, norm, command):
    """Change TTS voice (male/female/ryan/lessac/joe/libritts) and voice downloads.
    Never hijacks UI color/theme commands (e.g. 'change it into default' / 'colour default')
    or negated mentions like 'don't change the voice model'."""
    words = norm.split()
    tokens = set(words)

    if re.search(r"\b(?:don'?t|do\s+not|not|stop|never)\b[^.?!]{0,24}\bvoice\b", norm or ""):
        return False

    theme_words = {"color", "colour", "colors", "colours", "theme", "ui"}
    explicit_voice_change = bool(re.search(r"\b(?:change|switch|set|use)\s+(?:my\s+|the\s+)?voice\b", norm or ""))
    if (tokens & theme_words) and not explicit_voice_change:
        return False

    diagnostic_words = {"issue", "problem", "error", "broken", "working", "bug", "fix", "test", "manager", "synthesis"}
    explicit_model_names = set(VOICE_MODELS.keys()) | {"kusal"}
    has_explicit_model = bool(explicit_model_names & tokens)
    if (tokens & diagnostic_words) and not (has_explicit_model and explicit_voice_change):
        return False

    voice_words = {"voice", "voices", "accent", "speech", "gender"}
    has_voice_word = bool(voice_words & tokens)
    also_alias = any(w in VOICE_MODELS or w in VOICE_ALIASES for w in words)
    verbs = {"change", "switch", "use", "set", "make", "give", "pick", "choose", "select", "go"}
    has_verb = bool(verbs & set(words[:5]))

    is_search = bool({"search", "google", "youtube", "play"} & tokens)
    if is_search:
        return False

    download = bool(tokens & {"download", "fetch", "get", "install", "grab"})
    list_request = bool(tokens & {"list", "show", "available", "options"}) and has_voice_word

    # Mentioning a voice is not by itself a request to change one. This keeps
    # diagnostic questions and volume commands in the normal assistant pipeline.
    if not has_voice_word and not (len(words) == 1 and has_explicit_model):
        return False
    if not has_verb and not download and not list_request:
        return False

    if list_request and not also_alias:
        lines = []
        for n, g, label, avail in voice_list():
            tag = "ready" if avail else "not downloaded"
            lines.append(f"[{tag}] {label}")
        ui_message(window, "jarvis", "\n".join(lines))
        ready_names = [n for n, _g, _l, avail in voice_list() if avail]
        total = len(VOICE_MODELS)
        respond(window, f"I have {len(ready_names)} of {total} voices ready: " + ", ".join(ready_names) +
                f". {total - len(ready_names)} more can be downloaded. Say: download voice ryan, or change voice to male.",
                "Standby", log=False)
        return True

    requested = None
    for w in words:
        if w in VOICE_MODELS:
            requested = w
        elif w in VOICE_ALIASES:
            requested = VOICE_ALIASES[w]
    if requested is None:
        if {"man", "male", "guy", "boy"} & tokens:
            requested = "ryan"
        elif {"woman", "female", "lady", "girl"} & tokens:
            requested = "lessac"

    if not requested:
        if download:
            respond(window, "Which voice? I can download ryan male, joe male, lessac female, or libritts female.", "Listening...")
        else:
            respond(window, "Which voice? Try male (ryan), female (lessac), joe, libritts, or say list voices.", "Listening...")
        return True

    ok, msg = set_voice(requested, download_if_missing=download, window=window)
    respond(window, msg, "Standby")
    return True


def handle_personality_command(window, norm):
    """Switch AI modes: jarvis / buddy / coder / study / fast."""
    words = norm.split()
    tokens = set(words)
    joined = " " + norm + " "

    buddy_tokens = {"buddy", "friend", "pal", "companion", "chill", "casual", "friendly", "mate"}
    jarvis_tokens = {"jarvis", "pro", "professional", "assistant", "formal", "work", "butler", "tony", "original", "normal", "smart"}
    coder_tokens = {"coder", "coding", "code", "developer", "dev", "engineer", "programming"}
    study_tokens = {"study", "tutor", "learning", "learn", "teacher", "dsa", "explain"}
    fast_tokens = {"fast", "quick", "concise", "brief", "speed"}

    if (tokens & {"color", "colour", "colors", "colours", "theme"}) and not (tokens & {"buddy", "personality", "persona", "coder", "study", "fast"}):
        return False
    if _last_control_context.get("topic") == "theme" and (tokens & set(COLOR_ALIASES)) and not (tokens & {"buddy", "personality", "persona", "mode"}):
        return False

    imperative = bool({"be", "act", "switch", "change", "turn", "set", "go", "become",
                       "stay", "keep", "sound", "talk", "mode", "enable", "start", "use"} & tokens)
    has_mode_word = "mode" in tokens
    mode = None
    if coder_tokens & tokens and has_mode_word and imperative:
        mode = "coder"
    elif study_tokens & tokens and has_mode_word and imperative:
        mode = "study"
    elif fast_tokens & tokens and has_mode_word and imperative:
        mode = "fast"
    elif buddy_tokens & tokens and (imperative or len(words) == 1):
        mode = "buddy"
    elif jarvis_tokens & tokens and (imperative or len(words) == 1):
        mode = "jarvis"

    be_my_phrases = ["be my buddy", "be my friend", "be my pal", "be my companion",
                     "act like a buddy", "be more friendly", "be a friend", "be chill",
                     "talk like a buddy", "be casual", "chat with me"]
    for p in be_my_phrases:
        if p in joined or p in norm:
            mode = "buddy"
    be_pro_phrases = ["be professional", "be formal", "be jarvis", "be the butler",
                      "switch back to jarvis", "act like jarvis", "be an assistant", "normal mode"]
    for p in be_pro_phrases:
        if p in joined or p in norm:
            mode = "jarvis"

    if mode is None:
        return False
    ok, msg = set_personality(mode)
    refresh_system_prompt()
    if mode == "buddy":
        respond(window, msg + " Now let's chat — what's up?", "Standby")
    elif mode == "coder":
        respond(window, msg + " Ready for code, debugging, and Linux work.", "Standby")
    elif mode == "study":
        respond(window, msg + " Ready to explain concepts step by step.", "Standby")
    elif mode == "fast":
        respond(window, msg + " Short and direct replies enabled.", "Standby")
    else:
        respond(window, msg + " Ready when you are.", "Standby")
    return True


def handle_theme_command(window, norm):
    words = norm.split()
    tokens = set(words)

    names = []
    for w in words:
        if w in COLORS:
            names.append(w)
        elif w in COLOR_ALIASES:
            names.append(COLOR_ALIASES[w])

    if len(words) == 1 and names:
        apply_theme(names[0])
        respond(window, f"Color changed to {names[0]}.", "Standby")
        return True

    if len(words) == 2 and names and (tokens & {"color", "colour", "theme", "please"}):
        apply_theme(names[0])
        respond(window, f"Color changed to {names[0]}.", "Standby")
        return True

    verbs = {"change", "set", "make", "turn", "switch", "use", "paint", "go", "give", "apply", "pick", "choose", "select"}
    target = tokens & {"it", "ui", "interface", "screen", "color", "colour", "theme", "jarvis", "orb", "everything", "display",
                       "that", "this", "the", "to"}

    verb_ok = bool(verbs & set(words[:6]))
    color_mention = bool(tokens & {"color", "colour", "colors", "colours", "theme"})

    is_search = bool({"search", "google", "youtube", "play"} & tokens)
    if is_search:
        return False

    if names and (verb_ok or color_mention or len(words) <= 4):
        name = names[-1]
        apply_theme(name)
        respond(window, f"Color changed to {name}.", "Standby")
        return True

    if verb_ok and color_mention and not names:
        respond(window, "Which color? I can do " + ", ".join(COLORS) + ".", "Listening...")
        return True

    return False


# ===================================================================== permissions ====
_perm_pending = {}
FOLDER_MAP = {"documents": "Documents", "document": "Documents", "downloads": "Downloads", "download": "Downloads",
              "desktop": "Desktop", "pictures": "Pictures", "photos": "Pictures", "music": "Music", "videos": "Videos"}
_XDG = {"Documents": "DOCUMENTS", "Downloads": "DOWNLOAD", "Desktop": "DESKTOP",
        "Pictures": "PICTURES", "Music": "MUSIC", "Videos": "VIDEOS"}
BARE_FOLDER_WORDS = {"documents", "document", "downloads", "download", "desktop", "pictures", "photos"}

# Never run, even with "full access" and even if you click Allow.
BLOCKED_COMMANDS = [
    r"\bsudo\b", r"\bsu\s", r"\bpkexec\b", r"\bmkfs", r"\bdd\s+if=", r":\(\)\s*\{", r"\b(shutdown|reboot|poweroff|halt)\b",
    r">\s*/dev/sd", r"chmod\s+-R\s+7?77\s+/", r"curl[^|]*\|\s*(ba)?sh", r"wget[^|]*\|\s*(ba)?sh", r"/etc/(passwd|shadow|sudoers)",
    r"\brm\s+(-\w*\s+)*-\w*[rf]\w*\s+(-\w+\s+)*(/|~|\$HOME|\*)(\s|$)",
]


def load_perms():
    p = _read_json(PERMS_PATH, {})
    return {"folders": list(p.get("folders", [])), "shell": bool(p.get("shell", False))}


def save_perms(p):
    _write_json(PERMS_PATH, p)
    network_permission.set_offline_lock(not bool(p.get("shell", False)))
    push_access()


def access_level():
    p = load_perms()
    return "FULL" if p["shell"] else "FILES" if p["folders"] else "LOCKED"


def push_access():
    ui_eval(f"setAccess({json.dumps(access_level())});")


def user_folder(name):
    if name in _XDG and shutil.which("xdg-user-dir"):
        r = run(["xdg-user-dir", _XDG[name]])
        if r and r.returncode == 0 and r.stdout.strip():
            return r.stdout.strip()
    return os.path.join(HOME, name)


def path_ok(path):
    """Inside a granted folder, and not a hidden file/folder (so .ssh, .gnupg, browser profiles... stay private)."""
    rp = os.path.realpath(path)
    if rp == HOME or rp.startswith(HOME + os.sep):
        if any(part.startswith(".") and part != "." for part in os.path.relpath(rp, HOME).split(os.sep)):
            return False
    return any(rp == root or rp.startswith(root.rstrip(os.sep) + os.sep) for root in load_perms()["folders"])


_session_action_approvals = set()
_session_action_lock = threading.RLock()


def is_action_session_approved(session_key):
    if not session_key:
        return False
    with _session_action_lock:
        return session_key in _session_action_approvals


def grant_action_session_approval(session_key):
    if not session_key:
        return
    with _session_action_lock:
        _session_action_approvals.add(session_key)


def clear_action_session_approvals():
    with _session_action_lock:
        _session_action_approvals.clear()


_SENSITIVE_TARGET_RE = re.compile(
    r"(\.ssh|\.gnupg|\.mozilla|\.config/google-chrome|/etc/|/usr/|/bin/|/sbin/|/boot/|/lib/|/var/|/root/|/dev/|/proc/|/sys/|erase jarvis memory)",
    re.I,
)


def is_sensitive_action(title="", detail="", command="", risk=None, path=""):
    """Return True if an action targets protected/sensitive paths or is system-risky/blocked."""
    cmd = (command or "").strip()
    if cmd and any(re.search(p, cmd, re.I) for p in BLOCKED_COMMANDS):
        return True
    tier = (risk or {}).get("tier")
    if tier in ("blocked", "system_risky") or (risk or {}).get("requires_privilege"):
        return True
    blob = " ".join(str(x) for x in (title, detail, cmd, path) if x)
    return bool(_SENSITIVE_TARGET_RE.search(blob))


def should_bypass_permission(title="", detail="", command="", risk=None, path=""):
    """Bypass repetitive permission popups in FULL access mode for normal actions/commands/media,
    while still prompting for partial/locked access or sensitive/protected operations."""
    if access_level() != "FULL":
        return False
    return not is_sensitive_action(title=title, detail=detail, command=command, risk=risk, path=path)


def ask_permission(window, title, detail, timeout=45, session_key=None, force_prompt=False):
    """Shows Allow / Allow for Session / Deny on screen. Skips popup for normal actions in FULL mode."""
    if not force_prompt and should_bypass_permission(title=title, detail=detail):
        network_permission._log_audit("FULL_ACCESS_AUTO_APPROVE", f"Title={title}")
        return True
    key = session_key or f"perm::{title}::{detail}"
    if is_action_session_approved(key):
        return True
    req_id = str(time.time_ns())
    ev = threading.Event()
    _perm_pending[req_id] = {
        "event": ev,
        "allowed": False,
        "edited": None,
        "remember_session": False,
    }
    ui_eval(f"showPermission({json.dumps(req_id)}, {json.dumps(title)}, {json.dumps(detail)}, null, true);")
    ui_status(window, "Awaiting permission...")
    speak("I need your permission. Please confirm on the screen.")
    ev.wait(timeout)
    entry = _perm_pending.pop(req_id, {})
    ui_eval("hidePermission();")
    allowed = bool(entry.get("allowed", False))
    if allowed and entry.get("remember_session"):
        grant_action_session_approval(key)
    return allowed


def ask_command_permission(window, title, detail, initial_command="", timeout=45, session_key=None, risk=None):
    """Shows Allow / Allow for Session / Deny with an editable command preview.
    Skips popup in FULL access mode for normal non-sensitive commands."""
    cmd_risk = risk if risk is not None else tool_registry.classify_command_risk(initial_command)
    if initial_command and should_bypass_permission(title=title, detail=detail, command=initial_command, risk=cmd_risk):
        network_permission._log_audit("FULL_ACCESS_AUTO_APPROVE", f"Cmd={initial_command}")
        return True, initial_command
    cmd_key = session_key or f"cmd::{title}::{(initial_command or '').strip()}"
    if initial_command and is_action_session_approved(cmd_key):
        return True, initial_command
    req_id = str(time.time_ns())
    ev = threading.Event()
    _perm_pending[req_id] = {
        "event": ev,
        "allowed": False,
        "edited": initial_command,
        "remember_session": False,
    }
    ui_eval(
        f"showPermission({json.dumps(req_id)}, {json.dumps(title)}, {json.dumps(detail)}, {json.dumps(initial_command)}, true);"
    )
    ui_status(window, "Awaiting permission...")
    speak("Please check the command on screen and click Allow to run it.")
    ev.wait(timeout)
    entry = _perm_pending.pop(req_id, {})
    ui_eval("hidePermission();")
    allowed = bool(entry.get("allowed", False))
    edited = entry.get("edited")
    final_cmd = edited.strip() if isinstance(edited, str) and edited.strip() else initial_command
    if allowed and entry.get("remember_session"):
        grant_action_session_approval(f"cmd::{title}::{final_cmd}")
    return allowed, final_cmd


def _ui_confirm_cb(title, detail, risk):
    """Shared confirmation bridge for tool_registry supporting FULL bypass and editable previews."""
    editable = (risk or {}).get("editable_command")
    if should_bypass_permission(title=title, detail=detail, command=editable or "", risk=risk):
        network_permission._log_audit("FULL_ACCESS_AUTO_APPROVE", f"ToolTitle={title}")
        return (True, editable) if editable else True
    if WINDOW is None:
        return False
    if editable:
        return ask_command_permission(WINDOW, title, detail, initial_command=editable, risk=risk)
    return ask_permission(WINDOW, title, detail)


def handle_access_command(window, norm):
    words = norm.split()
    tokens = set(words)
    first = set(words[:4])
    joined = " " + norm + " "

    access_words = tokens & {"access", "permission", "permissions", "control", "power", "authority"}
    full_words = {"full", "everything", "complete", "unrestricted", "all", "total", "entire", "whole", "everything"}
    unlock_words = {"unlock", "grant", "give", "allow", "enable", "let", "turn on", "activate", "open up"}
    lock_words = {"lock", "revoke", "remove", "withdraw", "disable", "reset", "deny", "take away", "close"}

    # Lock / revoke / lockdown
    if (lock_words & first and access_words) or \
       norm in {"lock down", "lockdown", "lock everything", "lock it down", "lock me down",
                "revoke all access", "disable everything", "remove all permissions"} or \
       (("lock down" in joined or "lock it down" in joined or "revoke all" in joined or
         "disable all" in joined or "take everything" in joined) and
        (access_words or {"system", "control", "power"} & tokens)):
        save_perms({"folders": [], "shell": False})
        respond(window, "All access revoked. I'm locked down.", "Standby")
        return True

    # "what access / permissions / status do you have" — status
    if (access_words and ({"what", "which", "show", "check", "status", "current"} & tokens)
            and not ((unlock_words | {"give", "grant"}) & first)):
        p = load_perms()
        if p["shell"]:
            msg = "I have full access: files in your home folder, and terminal commands that you approve one by one."
        elif p["folders"]:
            msg = "I can use these folders: " + ", ".join(os.path.basename(f) or "home" for f in p["folders"]) + "."
        else:
            msg = "I'm locked down. I can only open apps, play media and change settings."
        respond(window, msg, "Standby", log=False)
        return True

    # Grant / unlock / give access
    wants_grant = bool((unlock_words | {"give", "grant"}) & first) or \
                  any(p in joined for p in
                      ["unlock full", "grant full", "give me full", "enable all", "give all",
                       "unlock everything", "grant everything", "give me everything",
                       "let me control all", "full control", "full system", "full permissions",
                       "complete control", "total access", "all permissions", "all access",
                       "unlock all", "open everything"])
    wants_full = bool((full_words | {"system", "control"}) & tokens) or \
                 any(p in joined for p in
                     ["everything", "full access", "full system", "full control", "unlock all",
                      "complete access", "total control", "all the control", "all the access"])

    if wants_grant or (access_words and wants_full):
        full = wants_full
        folders = []
        for w in words:
            if w in FOLDER_MAP:
                folders.append(user_folder(FOLDER_MAP[w]))
        if "home" in tokens:
            folders.append(HOME)
        if full:
            folders = [HOME]
        folders = list(dict.fromkeys(folders))
        if not folders and not full:
            respond(window, "Which folder? Documents, Downloads, Desktop, Pictures, Music, Videos, your home folder, or say: give full access.",
                    "Listening...")
            return True
        if full or not folders:
            # default to home when "unlock full …" was said but no folder named
            folders = [HOME]
            full = True
        if full:
            title = "GRANT FULL ACCESS?"
            detail = (f"JARVIS will be able to find, list and open any visible file in {HOME}, and run terminal commands.\n\n"
                      "Every terminal command still asks you first and shows the exact command. Hidden folders (.ssh, .gnupg, "
                      "browser profiles), sudo, disk formatting, shutdown and deleting system files stay blocked.")
        else:
            title = "GRANT FILE ACCESS?"
            detail = "JARVIS will be able to find, list and open files in:\n" + "\n".join(folders)
        if ask_permission(window, title, detail, force_prompt=True):
            p = load_perms()
            p["folders"] = list(dict.fromkeys(p["folders"] + folders))
            p["shell"] = p["shell"] or full
            save_perms(p)
            respond(window, "Full access granted. You can now use the full system via approved commands and home folder files."
                    if full else "Access granted.", "Standby")
        else:
            respond(window, "Okay, I won't get access.", "Standby")
        return True

    return False


# ============================================================== files & terminal ====
EXT_WORDS = {"pdf", "doc", "docx", "txt", "ppt", "pptx", "xlsx", "csv", "png", "jpg", "jpeg", "mp3", "mp4", "zip", "py"}
FILE_STOP = {"find", "search", "locate", "look", "for", "the", "my", "a", "an", "file", "files", "called", "named", "open",
             "please", "in", "on", "inside", "show", "list", "me", "folder", "directory", "from", "launch", "home", "to", "of"}
SKIP_DIRS = {"node_modules", "venv", ".venv", "__pycache__", "site-packages"}


def search_files(roots, name_tokens, ext, limit=5, max_scan=40000):
    found, scanned = [], 0
    for root in roots:
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if not d.startswith(".") and d not in SKIP_DIRS]
            for fn in filenames:
                scanned += 1
                if scanned > max_scan:
                    break
                if fn.startswith("."):
                    continue
                low = re.sub(r"[^a-z0-9]+", " ", fn.lower())
                if ext and not fn.lower().endswith("." + ext):
                    continue
                if all(t in low for t in name_tokens):
                    full = os.path.join(dirpath, fn)
                    try:
                        found.append((os.path.getmtime(full), full))
                    except OSError:
                        pass
            if scanned > max_scan:
                break
    found.sort(reverse=True)
    return [p for _m, p in found[:limit]], len(found)


def _xdg_open(path):
    subprocess.Popen(["xdg-open", path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)


_last_created_file = {"path": "", "folder": "", "content": ""}

_CREATE_FILE_WRITE_RE = re.compile(
    r"^(?:(?:hey\s+jarvis|jarvis|please|can\s+you|could\s+you|just)\s+)*"
    r"(?:create|make|new|write(?:\s+to)?)\s+(?:a\s+|an\s+|the\s+)?(?:new\s+)?(?:text\s+)?(?:document|doc|file|note)"
    r"(?P<spec>.*)$",
    re.I | re.S,
)
_WRITE_CONTENT_FIRST_RE = re.compile(
    r"^(?:(?:hey\s+jarvis|jarvis|please|can\s+you|could\s+you|just)\s+)*"
    r"(?:write|save|put)\s+(.+?)\s+(?:in|into|to|inside)\s+(?:a\s+|an\s+|the\s+)?(?:new\s+)?(?:text\s+)?(?:document|doc|file)\b(.*)$",
    re.I | re.S,
)
_FILE_LOCATION_RE = re.compile(
    r"^(?:where\s+(?:the\s+|that\s+|this\s+|is\s+the\s+|did\s+you\s+(?:save|create|put|write)\s+(?:the\s+)?)?(?:file|document|doc|it)"
    r"(?:\s+is(?:\s+located)?)?|what\s+is\s+the\s+(?:file\s+)?path|file\s+location)\??$",
    re.I,
)
_NAMED_FILE_RE = re.compile(
    r"\b(?:named|called)\s+([A-Za-z0-9_.\-]+(?:\.[A-Za-z0-9]{1,8})?)\b",
    re.I,
)
_EXPLICIT_EXT_FILE_RE = re.compile(
    r"\b([A-Za-z0-9_.\-/~]+\.(?:txt|md|log|py|json|csv))\b",
    re.I,
)
_WRITE_SPLIT_RE = re.compile(
    r"\s*(?:,?\s*\band\s+(?:write|put|add|type)\b|\b(?:writing|saying|with\s+(?:content|text))\b|\bwith\b)\s+(.+)$",
    re.I | re.S,
)


def _resolve_target_file_path(spec_text):
    """Resolve optional folder/filename hints into a concrete filepath inside user folders."""
    spec = (spec_text or "").strip()
    low = spec.lower()
    folder_path = None
    for kw, dir_name in FOLDER_MAP.items():
        if re.search(rf"\b(?:in|on|to|inside)\s+(?:the\s+|my\s+)?{re.escape(kw)}\b", low):
            folder_path = user_folder(dir_name)
            break
    if folder_path is None:
        folder_path = user_folder("Documents") or HOME

    filename = ""
    m_named = _NAMED_FILE_RE.search(spec)
    if m_named:
        filename = m_named.group(1).strip()
    else:
        m_ext = _EXPLICIT_EXT_FILE_RE.search(spec)
        if m_ext:
            filename = m_ext.group(1).strip()

    if filename:
        expanded = os.path.expanduser(filename)
        if os.path.isabs(expanded):
            return expanded
        if "/" in filename:
            return os.path.join(HOME, filename.lstrip("/"))
        if "." not in os.path.basename(filename):
            filename += ".txt"
        return os.path.join(folder_path, filename)

    return tool_registry._default_document_path(folder_path)


def _resolve_create_write_file_intent(command, norm):
    """Parse real document/file creation + optional content commands without hallucinating."""
    raw = (command or "").strip()
    if not raw:
        return None

    m1 = _CREATE_FILE_WRITE_RE.match(raw)
    if m1:
        tail = (m1.group("spec") or "").strip()
        meta_part, content = tail, ""
        m_split = _WRITE_SPLIT_RE.search(tail)
        if m_split:
            meta_part = tail[:m_split.start()].strip()
            content = m_split.group(1).strip()
        target_path = _resolve_target_file_path(meta_part)
        return target_path, content

    m2 = _WRITE_CONTENT_FIRST_RE.match(raw)
    if m2:
        content = (m2.group(1) or "").strip()
        meta_part = (m2.group(2) or "").strip()
        target_path = _resolve_target_file_path(meta_part)
        return target_path, content

    return None


def handle_create_write_file_command(window, command, norm):
    """Handle real disk creation of text documents/files and follow-up 'where is the file located'."""
    if _FILE_LOCATION_RE.match((norm or "").strip()):
        fpath = _last_created_file.get("path", "")
        if fpath and os.path.exists(fpath):
            msg = f"The file is saved at {fpath}."
        elif fpath:
            msg = f"The last created file path was {fpath}, though it is no longer on disk."
        else:
            msg = "No text document or file has been created in this session yet."
        _append_conversation_turn(command, msg)
        respond(window, msg, "Standby")
        return True

    parsed = _resolve_create_write_file_intent(command, norm)
    if not parsed:
        return False

    target_path, content = parsed
    if access_level() != "FULL" and not path_ok(target_path):
        allowed = ask_permission(window, "CREATE FILE?", f"Path: {target_path}\nContent: {content[:120]}")
        if not allowed:
            msg = f"I need file access permission before creating {target_path}."
            _append_conversation_turn(command, msg)
            respond(window, msg, "Standby")
            return True

    res = tool_registry.execute_tool("jarvis", "write_file", {"filepath": target_path, "content": content})
    if res.get("status") != "success":
        err_msg = res.get("message") or "I couldn't create that file."
        _append_conversation_turn(command, err_msg)
        respond(window, err_msg, "Standby")
        return True

    saved_path = res.get("filepath") or target_path
    _last_created_file.update({"path": saved_path, "folder": os.path.dirname(saved_path), "content": content})
    if content:
        msg = f"Created {saved_path} and wrote: {content}"
    else:
        msg = f"Created {saved_path}."
    _append_conversation_turn(command, msg)
    respond(window, msg, "Standby")
    return True


def handle_file_command(window, norm):
    words = norm.split()
    tokens = set(words)
    verb = next((w for w in words[:4] if w in {"open", "find", "search", "locate", "list", "show", "launch"}), None)
    if not verb:
        return False
    folder_word = next((w for w in words if w in FOLDER_MAP), None)
    if folder_word is None and "home" in tokens:
        folder_word = "home"
    ext = next((w for w in words if w in EXT_WORDS), None)
    file_intent = bool(tokens & {"file", "files"}) or ext is not None
    if tokens & {"manager", "explorer"}:                       # "open file manager" is an app, not a file search
        return False

    folder_path = None
    if folder_word:
        folder_path = HOME if folder_word == "home" else user_folder(FOLDER_MAP[folder_word])
    name_tokens = [w for w in words if w not in FILE_STOP and w not in FOLDER_MAP and w not in EXT_WORDS]

    # --- open a folder in the file manager
    if verb in {"open", "show", "launch"} and folder_word and not file_intent \
            and (folder_word in BARE_FOLDER_WORDS or tokens & {"folder", "directory"}):
        if not path_ok(folder_path):
            respond(window, f"I don't have permission for {folder_word} yet. Say: give access to {folder_word}.", "Standby")
            return True
        _xdg_open(folder_path)
        respond(window, f"Opening your {folder_word} folder.", "Launching App...")
        return True

    # --- list files in a folder
    if verb in {"list", "show"} and folder_word and file_intent:
        if not path_ok(folder_path):
            respond(window, f"I don't have permission for {folder_word} yet. Say: give access to {folder_word}.", "Standby")
            return True
        items = [n for n in os.listdir(folder_path) if not n.startswith(".")]
        items.sort(key=lambda n: os.path.getmtime(os.path.join(folder_path, n)), reverse=True)
        ui_message(window, "jarvis", f"{folder_word}:\n" + "\n".join(items[:15]))
        respond(window, f"There are {len(items)} items in {folder_word}. The newest are: " + ", ".join(items[:3]) + ".",
                "Standby", log=False)
        return True

    # --- find / open a file by name
    if (verb in {"find", "search", "locate"} and file_intent) or (verb == "open" and file_intent):
        opening = verb == "open"
        if opening and not name_tokens and not ext:
            return False                          # plain "open files" -> let the app launcher handle it
        if not name_tokens and not ext:
            respond(window, "What file should I look for?", "Listening...")
            return True
        roots = [folder_path] if folder_path else load_perms()["folders"]
        roots = [r for r in roots if r and path_ok(r)]
        if not roots:
            respond(window, "I need permission first. Say: give access to documents, or give full access.", "Standby")
            return True
        results, total = search_files(roots, name_tokens, ext)
        if not results:
            respond(window, "I couldn't find a matching file in the folders I can access.", "Standby", log=False)
            return True
        ui_message(window, "jarvis", "\n".join(results))
        if opening:
            _xdg_open(results[0])
            respond(window, f"Opening {os.path.basename(results[0])}.", "Launching App...")
        else:
            respond(window, f"I found {total} matching files. The newest is {os.path.basename(results[0])} in "
                            f"{os.path.basename(os.path.dirname(results[0]))}.", "Standby", log=False)
        return True
    return False


SHELL_RE = re.compile(
    r"^\W*(?:hey jarvis\W+)?(?:please\s+)?(?:(?:run|execute)\s+(?:the\s+|a\s+)?(?:terminal\s+|shell\s+)?command"
    r"|terminal\s+command|shell\s+command)\s*[:,]?\s+(.+?)\s*$", re.I | re.S)
TYPED_RE = re.compile(r"^\s*[$!]\s+(.+?)\s*$", re.S)


def handle_shell_command(window, command):
    m = SHELL_RE.match(command)
    voice = bool(m)
    m = m or TYPED_RE.match(command)
    if not m:
        return False
    cmd = m.group(1).strip()
    if voice:
        cmd = re.sub(r"(?<=\w)\.$", "", cmd)     # Whisper adds a full stop at the end of sentences
    if not load_perms()["shell"]:
        respond(window, "Terminal access is locked. Say: give full access, and confirm on the screen.", "Standby")
        return True
    if any(re.search(p, cmd, re.I) for p in BLOCKED_COMMANDS):
        respond(window, "I won't run that. It's on my blocked list: sudo, disk formatting, shutdown, or deleting system files.",
                "Standby")
        return True
    allowed, cmd = ask_command_permission(window, "RUN THIS COMMAND?", "Edit below if misheard, then click Allow.", initial_command=cmd)
    if not allowed:
        respond(window, "Okay, I didn't run it.", "Standby")
        return True
    if any(re.search(p, cmd, re.I) for p in BLOCKED_COMMANDS):
        respond(window, "I won't run that. It's on my blocked list: sudo, disk formatting, shutdown, or deleting system files.",
                "Standby")
        return True
    ui_status(window, "Working...")
    try:
        r = subprocess.run(cmd, shell=True, cwd=HOME, capture_output=True, text=True, timeout=30, executable="/bin/bash")
        out = ((r.stdout or "") + (r.stderr or "")).strip()
        code = r.returncode
    except subprocess.TimeoutExpired:
        out, code = "(stopped after 30 seconds)", 124
    ui_message(window, "jarvis", f"$ {cmd}\n{out[:800] or '(no output)'}")
    mem_log_action(f"Ran the terminal command {cmd} (exit code {code})")
    first = out.splitlines()[0] if out else ""
    if code == 0:
        spoken = "Done." + (f" {first}" if first and len(first) < 100 else "")
    else:
        spoken = f"The command failed with code {code}."
    respond(window, spoken, "Standby", log=False)
    return True


_mic_muted = {"on": os.environ.get("JARVIS_CHAT_ONLY", "0").strip().lower() in ("1", "true", "yes", "on")}
_CHAT_TURN_ACTIVE = threading.Event()
_CHAT_TURN_STATE_LOCK = threading.Lock()
_CHAT_TURN_COUNT = 0


def _begin_chat_turn():
    global _CHAT_TURN_COUNT
    with _CHAT_TURN_STATE_LOCK:
        _CHAT_TURN_COUNT += 1
        _CHAT_TURN_ACTIVE.set()


def _end_chat_turn():
    global _CHAT_TURN_COUNT
    with _CHAT_TURN_STATE_LOCK:
        _CHAT_TURN_COUNT = max(0, _CHAT_TURN_COUNT - 1)
        if not _CHAT_TURN_COUNT:
            _CHAT_TURN_ACTIVE.clear()


def is_mic_muted():
    return bool(_mic_muted["on"])


def set_mic_muted(muted):
    _mic_muted["on"] = bool(muted)
    if muted:
        voice_manager.stop_speech()
    ui_eval(f"if (typeof setMicState === 'function') setMicState({json.dumps(bool(muted))});")
    return _mic_muted["on"]


# =================================================================== GUI -> Python ====
# Call mode defaults ON for continuous hands-free Movie-JARVIS phone-call experience (toggle via CALL button or "end call")
_call_mode = {"on": os.environ.get("JARVIS_CALL_MODE", "1").strip().lower() not in ("0", "false", "no", "off")}
_CALL_ON_RE = re.compile(
    r"^(?:(?:hey\s+jarvis|jarvis|please|can\s+you)\s+)*(?:start(?:\s+a)?\s+call|call\s+mode(?:\s+on)?|talk\s+like\s+(?:a\s+)?(?:phone\s+)?call|hands\s+free\s+call)$",
    re.I,
)
_CALL_OFF_RE = re.compile(
    r"^(?:(?:hey\s+jarvis|jarvis|please)\s+)*(?:end\s+call|hang\s+up|call\s+mode\s+off|stop\s+call)$",
    re.I,
)

_LANG_SWITCH_ALIASES = {
    "auto": None, "multilingual": None, "automatic": None,
    "english": "en", "tamil": "ta", "hindi": "hi", "malayalam": "ml",
    "telugu": "te", "kannada": "kn", "bengali": "bn", "marathi": "mr",
    "gujarati": "gu", "punjabi": "pa", "spanish": "es", "french": "fr",
    "german": "de", "italian": "it", "portuguese": "pt", "arabic": "ar",
    "japanese": "ja", "korean": "ko", "chinese": "zh", "russian": "ru",
}
_LANG_SWITCH_RE = re.compile(
    r"^(?:(?:hey\s+)?jarvis\s+)?(?:switch|change|set)\s+(?:the\s+)?(?:speech|voice|whisper|stt|recognition|response|reply)?\s*language\s+to\s+([a-z]+)$"
    r"|^(?:(?:hey\s+)?jarvis\s+)?(?:use|enable)\s+(auto|multilingual|automatic)\s+language$",
    re.I,
)
_runtime_stt_language = {"lang": WHISPER_LANGUAGE}
_last_stt_language = {"lang": None, "prob": 0.0}
_last_stt_meta = {"avg_logprob": 0.0, "no_speech_prob": 0.0}
_preferred_reply_language = {"lang": None}

_quiet_mode = {"on": False}
_compact_mode = {"on": False}


def quiet_mode_on():
    return bool(_quiet_mode["on"])


def set_quiet_mode(enabled, persist=True):
    _quiet_mode["on"] = bool(enabled)
    if enabled:
        voice_manager.stop_speech()
    if persist:
        cfg = _read_json(CONFIG_PATH, {})
        cfg["quiet_mode"] = bool(enabled)
        _write_json(CONFIG_PATH, cfg)
    ui_eval(f"if (typeof setQuietState === 'function') setQuietState({json.dumps(bool(enabled))});")
    return bool(_quiet_mode["on"])


def compact_mode_on():
    return bool(_compact_mode["on"])


def set_compact_mode(enabled, persist=True):
    _compact_mode["on"] = bool(enabled)
    if persist:
        cfg = _read_json(CONFIG_PATH, {})
        cfg["compact_mode"] = bool(enabled)
        _write_json(CONFIG_PATH, cfg)
    ui_eval(f"if (typeof setCompactState === 'function') setCompactState({json.dumps(bool(enabled))});")
    return bool(_compact_mode["on"])


_NEW_CHAT_RE = re.compile(
    r"^(?:(?:hey\s+jarvis|jarvis|please|can\s+you|could\s+you|just)\s+)*"
    r"(?:create|start|open|make|begin|launch)\s+(?:a\s+|an\s+|the\s+)?(?:new|fresh)\s+(?:chat|conversation|session)\s*$"
    r"|^(?:(?:hey\s+jarvis|jarvis)\s+)?(?:new\s+chat|new\s+conversation)\s*$",
    re.I,
)
_CLEAR_CHAT_RE = re.compile(
    r"^(?:(?:hey\s+jarvis|jarvis|please|can\s+you|could\s+you|just)\s+)*"
    r"(?:clear|wipe|erase|reset|delete)\s+(?:the\s+|this\s+|all\s+|my\s+|entire\s+)?(?:chat|chats|chat\s+history|conversation|conversation\s+history|messages)\s*(?:completely|first|now|please)?\s*$",
    re.I,
)
_EXPORT_CHAT_RE = re.compile(
    r"(?:\b(?:save|store|export|write|put|copy|keep)\b.*\b(?:entire\s+|whole\s+|full\s+|all\s+)?(?:chat(?:\s+history)?|conversation)\b.*\b(?:text\s+file|txt|document|doc|file)\b"
    r"|\b(?:save|store|export)\s+(?:the\s+|this\s+|entire\s+)?(?:chat(?:\s+history)?|conversation)\b)",
    re.I,
)
_LIST_CHATS_RE = re.compile(
    r"^(?:(?:hey\s+jarvis|jarvis|please|can\s+you|show|list)\s+)*(?:chat\s+history|daily\s+chats|saved\s+chats|my\s+chats|past\s+chats)\b",
    re.I,
)
_SWITCH_DAY_CHAT_RE = re.compile(
    r"^(?:(?:hey\s+jarvis|jarvis|please|can\s+you)\s+)*(?:open|continue|resume|load|show)\s+(today|yesterday)(?:'s)?\s+(?:chat|conversation)\s*$",
    re.I,
)


def handle_chat_session_command(window, norm, command):
    """Handle daily chat history, 'create new chat', 'clear chat history', and chat export."""
    raw = (command or "").strip()
    if _NEW_CHAT_RE.match(norm or "") or _NEW_CHAT_RE.match(raw):
        sid = create_chat_session(day_key=_today_key(), switch=True, push_ui=True)
        respond(window, f"New chat created for today. Ready when you are.", "Standby", log=False)
        return True

    if _CLEAR_CHAT_RE.match(norm or "") or _CLEAR_CHAT_RE.match(raw):
        tokens = set((norm or "").split())
        if tokens & {"all", "history", "completely", "entire"}:
            mem_clear_all()
            respond(window, "Chat history completely cleared. Starting a fresh chat for today.", "Standby", log=False)
        else:
            clear_current_chat(push_ui=True)
            respond(window, "Current chat cleared.", "Standby", log=False)
        return True

    if _EXPORT_CHAT_RE.search(raw) or _EXPORT_CHAT_RE.search(norm or ""):
        custom_path = None
        m_named = _NAMED_FILE_RE.search(raw) or _EXPLICIT_EXT_FILE_RE.search(raw)
        if m_named:
            custom_path = _resolve_target_file_path(raw)
        ok, path_or_err, count = export_chat_to_document(filepath=custom_path)
        if ok:
            msg = f"Saved this chat ({count} messages) to {path_or_err}."
        else:
            msg = f"I couldn't save the chat file: {path_or_err}"
        _append_conversation_turn(raw, msg)
        respond(window, msg, "Standby")
        return True

    if _SWITCH_DAY_CHAT_RE.match(norm or ""):
        which = _SWITCH_DAY_CHAT_RE.match(norm or "").group(1).lower()
        target_date = datetime.date.today() if which == "today" else (datetime.date.today() - datetime.timedelta(days=1))
        dkey = target_date.strftime("%Y-%m-%d")
        matches = [s for s in list_chat_sessions(50) if s["day_key"] == dkey]
        if not matches:
            respond(window, f"There is no saved chat for {which} yet.", "Standby", log=False)
            return True
        switch_chat_session(matches[0]["id"], push_ui=True)
        respond(window, f"Loaded {which}'s chat ({matches[0]['turn_count']} messages). You can continue from here.", "Standby", log=False)
        return True

    if _LIST_CHATS_RE.match(norm or ""):
        sessions = list_chat_sessions(20)
        if not sessions:
            respond(window, "No saved daily chats yet.", "Standby", log=False)
            return True
        lines = [f"[{s['day_label']}] {s['title']} ({s['turn_count']} msgs)" for s in sessions[:10]]
        ui_message(window, "jarvis", "Daily Chats:\n" + "\n".join(lines))
        respond(window, f"You have {len(sessions)} saved daily chats. Opening the chat list.", "Standby", log=False)
        return True

    return False


_QUIET_ON_RE = re.compile(
    r"^(?:(?:hey\s+jarvis|jarvis|please|can\s+you)\s+)*(?:(?:enable|turn\s+on|switch\s+to|use)\s+)?(?:quiet|silent)\s+mode(?:\s+on)?$|^(?:mute|silence)\s+(?:your\s+)?(?:voice|speech|tts|audio)$",
    re.I,
)
_QUIET_OFF_RE = re.compile(
    r"^(?:(?:hey\s+jarvis|jarvis|please|can\s+you)\s+)*(?:(?:disable|turn\s+off|exit)\s+)?(?:quiet|silent)\s+mode\s+off$|^(?:unmute\s+(?:your\s+)?(?:voice|speech|tts|audio)|speak\s+again|voice\s+output\s+on)$",
    re.I,
)
_COMPACT_ON_RE = re.compile(
    r"^(?:(?:hey\s+jarvis|jarvis|please|can\s+you)\s+)*(?:(?:enable|turn\s+on|switch\s+to|make\s+it|go)\s+)?(?:compact|mini)(?:\s+hud|\s+mode|\s+view)?(?:\s+on)?$",
    re.I,
)
_COMPACT_OFF_RE = re.compile(
    r"^(?:(?:hey\s+jarvis|jarvis|please|can\s+you)\s+)*(?:(?:disable|turn\s+off|exit)\s+(?:compact|mini)(?:\s+hud|\s+mode|\s+view)?|(?:full|expanded)\s+(?:hud|view)|compact\s+mode\s+off)$",
    re.I,
)


def handle_mode_command(window, norm):
    """Handle operational UI/audio modes: quiet mode & compact HUD mode."""
    if _QUIET_ON_RE.match(norm or ""):
        set_quiet_mode(True)
        respond(window, "Quiet mode enabled. Replies will appear in text without spoken audio.", "Standby", log=False)
        return True
    if _QUIET_OFF_RE.match(norm or ""):
        set_quiet_mode(False)
        respond(window, "Voice output restored.", "Standby", log=False)
        return True
    if _COMPACT_ON_RE.match(norm or ""):
        set_compact_mode(True)
        respond(window, "Compact HUD mode enabled.", "Standby", log=False)
        return True
    if _COMPACT_OFF_RE.match(norm or ""):
        set_compact_mode(False)
        respond(window, "Expanded HUD mode restored.", "Standby", log=False)
        return True
    return False


_AUDIO_DIAG_RE = re.compile(
    r"^(?:(?:hey\s+jarvis|jarvis|please)\s+)*(?:i\s+can'?t\s+hear\s+you(?:\s+can\s+you)?|can'?t\s+hear\s+you|no\s+sound|your\s+voice\s+(?:is\s+)?not\s+working(?:\s+properly)?)\??$",
    re.I,
)


def handle_audio_diagnostic(window, norm):
    """Give a real diagnostic response instead of LLM hallucinating 'I am a text-based AI'."""
    if not _AUDIO_DIAG_RE.match(norm or ""):
        return False
    if quiet_mode_on():
        set_quiet_mode(False)
        respond(window, f"Quiet mode was on, so I turned voice output back on using {current_voice()}. Can you hear me now?", "Standby", log=False)
        return True
    piper_bin = voice_manager.find_piper_binary()
    v_ok = voice_available(current_voice())
    players = [p for p in ("aplay", "paplay", "pw-play") if shutil.which(p)]
    if piper_bin and v_ok and players:
        msg = f"Audio output is active with Piper voice {current_voice()} via {players[0]}. Checking speaker output now."
    else:
        missing = []
        if not piper_bin:
            missing.append("piper binary")
        if not v_ok:
            missing.append(f"voice model {current_voice()}")
        if not players:
            missing.append("audio player (aplay/paplay/pw-play)")
        msg = "Audio check found missing components: " + ", ".join(missing) + "."
    respond(window, msg, "Standby", log=False)
    return True


def handle_language_command(window, norm):
    m = _LANG_SWITCH_RE.match((norm or "").strip())
    if not m:
        return False
    key = (m.group(1) or m.group(2) or "").lower().strip()
    if key not in _LANG_SWITCH_ALIASES:
        return False
    lang_code = _LANG_SWITCH_ALIASES[key]
    _runtime_stt_language["lang"] = lang_code
    _preferred_reply_language["lang"] = None if lang_code in (None, "en") else lang_code
    voice_manager.set_active_tts_language(_preferred_reply_language["lang"])
    label = "auto-detect multilingual" if lang_code is None else key.capitalize()
    respond(window, f"Speech language set to {label}.", "Standby")
    return True


def call_mode_on():
    return bool(_call_mode["on"])


def set_call_mode(enabled):
    _call_mode["on"] = bool(enabled)
    ui_eval(f"if (typeof setCallState === 'function') setCallState({json.dumps(bool(enabled))});")
    return bool(_call_mode["on"])


class Api:
    """Methods the page can call (window.pywebview.api.*)."""

    def set_theme(self, name):
        if name in COLORS:
            apply_theme(name, persist=True, push=False)

    def toggle_quiet_mode(self):
        enabled = set_quiet_mode(not quiet_mode_on())
        if WINDOW is not None:
            ui_message(WINDOW, "jarvis", "Quiet mode ON (text-only output)." if enabled else "Quiet mode OFF (voice output active).")
        return enabled

    def toggle_compact_mode(self):
        enabled = set_compact_mode(not compact_mode_on())
        return enabled

    def set_mode(self, mode_name):
        m = (mode_name or "").strip().lower()
        if m in PERSONALITY_MODES:
            ok, msg = set_personality(m)
            refresh_system_prompt()
            if WINDOW is not None:
                ui_message(WINDOW, "jarvis", msg)
            return ok
        return False

    def new_chat(self):
        sid = create_chat_session(day_key=_today_key(), switch=True, push_ui=True)
        if WINDOW is not None:
            ui_message(WINDOW, "jarvis", "New chat created for today.")
        return sid

    def switch_chat(self, session_id):
        ok, info = switch_chat_session(session_id, push_ui=True)
        return bool(ok)

    def clear_chat(self, all_days=False):
        if all_days:
            mem_clear_all()
        else:
            clear_current_chat(push_ui=True)
        return True

    def export_chat(self):
        ok, path_or_err, count = export_chat_to_document()
        if WINDOW is not None:
            ui_message(WINDOW, "jarvis", f"Saved chat ({count} messages) to {path_or_err}." if ok else f"Save failed: {path_or_err}")
        return {"ok": ok, "path": path_or_err, "count": count}

    def toggle_call_mode(self):
        enabled = set_call_mode(not call_mode_on())
        if enabled:
            set_mic_muted(False)
            if WINDOW is not None:
                ui_status(WINDOW, "Listening (Live Call)...")
        else:
            if WINDOW is not None:
                ui_status(WINDOW, "Standby")
        return enabled

    def toggle_skydive_watch(self):
        enabled = set_skydive_watch(not skydive_watch_on())
        if WINDOW is not None:
            ui_message(WINDOW, "jarvis", "Skydive screen awareness ON (Ctrl+Space hotkey, double-Esc abort)." if enabled else "Skydive screen awareness OFF.")
        return enabled

    def toggle_mic(self):
        muted = set_mic_muted(not is_mic_muted())
        if WINDOW is not None:
            ui_status(WINDOW, "Chat Mode (Mic Paused)" if muted else "Standby")
        return muted

    def toggle_typing_plugin(self):
        enabled = set_typing_mode(not typing_mode_on())
        if enabled:
            # Ensure mic is listening so offline dictation works right away without wake word
            set_mic_muted(False)
            if WINDOW is not None:
                ui_status(WINDOW, "Dictating (Human Speed)...")
        else:
            if WINDOW is not None:
                ui_status(WINDOW, "Standby")
        return enabled

    def cycle_access(self):
        if WINDOW is None:
            return
        threading.Thread(target=_cycle_access_worker, args=(WINDOW,), daemon=True).start()

    def permission_response(self, req_id, allowed, edited_value=None, remember_session=False):
        if network_permission.resolve_permission_request(req_id, allowed, remember_session=bool(remember_session)):
            return
        item = _perm_pending.get(req_id)
        if item:
            item["allowed"] = bool(allowed)
            item["remember_session"] = bool(allowed and remember_session)
            if edited_value is not None:
                item["edited"] = edited_value
            item["event"].set()

    def submit_text(self, text):
        text = (text or "").strip()
        if text and WINDOW is not None:
            _begin_chat_turn()
            voice_manager.stop_speech()
            def _run_text():
                try:
                    process_command(text, WINDOW, source="chat")
                    ui_status(
                        WINDOW,
                        "Dictating (Human Speed)..." if typing_mode_on() else (
                            "Listening (Live Call)..." if call_mode_on() else "Standby"
                        ),
                    )
                finally:
                    _end_chat_turn()
            try:
                threading.Thread(target=_run_text, daemon=True).start()
            except Exception:
                _end_chat_turn()
                raise

    def switch_persona(self, persona_id):
        return switch_persona_handler(persona_id)

    def cycle_persona(self):
        curr = persona_manager.get_active_persona().id
        order = ["jarvis", "friday", "karen", "edith"]
        idx = order.index(curr) if curr in order else 0
        next_id = order[(idx + 1) % len(order)]
        return switch_persona_handler(next_id)

    def submit_persona_text(self, persona_id, text):
        text = (text or "").strip()
        if not text:
            return
        _begin_chat_turn()
        voice_manager.stop_speech()
        def _run_persona():
            try:
                pid = persona_id.lower().strip()
                outcome = ollama_service.respond_with_tools(pid, text, confirm_cb=_ui_confirm_cb)
                reply = outcome.get("reply") or ""
                if WINDOW is not None:
                    try:
                        if outcome.get("tool_result"):
                            WINDOW.evaluate_js(f"if (typeof receiveToolResult === 'function') receiveToolResult({json.dumps(outcome.get('tool'))}, {json.dumps(outcome.get('tool_result'))});")
                        WINDOW.evaluate_js(f"if (typeof receivePersonaResponse === 'function') receivePersonaResponse({json.dumps(reply)});")
                    except Exception as e:
                        print(f"Persona response JS error: {e}")
                voice_manager.synthesize_and_play(reply, persona_id=pid)
            finally:
                _end_chat_turn()
        try:
            threading.Thread(target=_run_persona, daemon=True).start()
        except Exception:
            _end_chat_turn()
            raise

    def execute_tool(self, persona_id, tool_name, args=None):
        def _run_tool():
            res = tool_registry.execute_tool(persona_id, tool_name, args or {}, confirm_cb=_ui_confirm_cb)
            if WINDOW is not None:
                try:
                    WINDOW.evaluate_js(f"if (typeof receiveToolResult === 'function') receiveToolResult({json.dumps(tool_name)}, {json.dumps(res)});")
                except Exception as e:
                    print(f"Tool result JS error: {e}")
        threading.Thread(target=_run_tool, daemon=True).start()


def switch_persona_handler(persona_id):
    """Switch active persona, load its dedicated UI, and configure voice profile."""
    voice_manager.stop_speech()
    p = persona_manager.set_active_persona(persona_id)
    print(f"[Platform] Switched active persona to: {p.name} ({p.id})")
    if WINDOW is not None:
        if p.id == "jarvis":
            WINDOW.load_html(HTML_GUI)
            ui_init(WINDOW)
            respond(WINDOW, "JARVIS systems restored and ready.", "Standby")
        else:
            tpl_path = os.path.join(JARVIS_DIR_ABS, "ui", f"persona_{p.id}.html")
            if os.path.exists(tpl_path):
                with open(tpl_path, "r", encoding="utf-8") as f:
                    html_content = f.read()
                WINDOW.load_html(html_content)
                voice_manager.synthesize_and_play(f"Switched to {p.name}. Ready.", persona_id=p.id)
    return p.to_dict()


def _cycle_access_worker(window):
    cur = access_level()
    if cur == "LOCKED":
        folders = [user_folder(FOLDER_MAP[k]) for k in
                   ["documents", "downloads", "desktop", "pictures", "music", "videos"]]
        folders = list(dict.fromkeys([f for f in folders if f]))
        detail = "JARVIS will be able to find, list and open files in:\n" + "\n".join(folders)
        if ask_permission(window, "GRANT FILE ACCESS?", detail):
            p = load_perms()
            p["folders"] = list(dict.fromkeys(p["folders"] + folders))
            save_perms(p)
            respond(window, "File access granted. Documents, Downloads, Desktop, Pictures, Music, Videos.", "Standby")
        else:
            respond(window, "Okay, staying locked.", "Standby")
    elif cur == "FILES":
        title = "GRANT FULL ACCESS?"
        detail = (f"JARVIS will be able to use any visible file in {HOME}, and run terminal commands you approve.\n\n"
                  "Hidden folders (.ssh, .gnupg, browser profiles), sudo, disk formatting, shutdown and deleting "
                  "system files stay blocked.")
        if ask_permission(window, title, detail, force_prompt=True):
            p = load_perms()
            p["folders"] = list(dict.fromkeys(p["folders"] + [HOME]))
            p["shell"] = True
            save_perms(p)
            respond(window, "Full access granted.", "Standby")
        else:
            respond(window, "Okay, keeping file-only access.", "Standby")
    else:
        save_perms({"folders": [], "shell": False})
        respond(window, "All access revoked. I'm locked down.", "Standby")


def ui_init(window):
    ui_eval(f"initThemes({json.dumps({k: list(v) for k, v in COLORS.items()})});")
    cfg = _read_json(CONFIG_PATH, {})
    name = cfg.get("theme", "gold")
    apply_theme(name if name in COLORS else "gold", persist=False)
    v = cfg.get("voice")
    if v == "libritts" and voice_available("ryan"):
        set_voice("ryan", persist=True)
    elif v in VOICE_MODELS and voice_available(v):
        set_voice(v, persist=False)
    p = cfg.get("personality")
    if p in PERSONALITY_MODES:
        set_personality(p, persist=False)
    set_quiet_mode(bool(cfg.get("quiet_mode", False)), persist=False)
    set_compact_mode(bool(cfg.get("compact_mode", False)), persist=False)
    refresh_system_prompt()
    network_permission.set_offline_lock(access_level() != "FULL")
    ui_eval(f"if (typeof setCallState === 'function') setCallState({json.dumps(call_mode_on())});")
    ui_eval(f"if (typeof setSkydiveState === 'function') setSkydiveState({json.dumps(skydive_watch_on())});")
    ui_eval(f"if (typeof setModeState === 'function') setModeState({json.dumps(current_personality())});")
    push_access()
    push_memory()
    push_session_log()
    push_chat_sessions()
    ui_eval(
        f"setPersona({json.dumps(persona_manager.get_active_persona().name)}); "
        f"setModel({json.dumps(OLLAMA_MODEL)}); "
        f"setMicState({json.dumps(is_mic_muted())}); "
        f"if (typeof setTypingState === 'function') setTypingState({json.dumps(typing_mode_on())});"
    )


def process_command(command, window, source="voice"):
    """One command at a time (voice and typed input share this lock)."""
    global _current_command
    with _cmd_lock:
        _current_command = command
        try:
            _process_command(command, window, source=source)
        finally:
            push_memory()


_COMPOUND_SPLITTERS = re.compile(
    r'\s+(?:and\s+then|then|after\s+that|next|and)\s+',
    re.IGNORECASE
)

# Verbs that are valid as sub-commands so we don't split on innocuous "and"
_COMMAND_STARTERS = {
    "open", "launch", "start", "close", "shut", "type", "search", "google",
    "browse", "play", "pause", "stop", "volume", "brightness", "set",
    "enable", "disable", "show", "hide", "run", "execute", "terminal",
    "find", "where", "what", "who", "go",
}


_BROWSER_OPENER_RE = re.compile(
    r"^(?:(?:hey|jarvis|please|can|you|just)\s+)*(?:open|launch|start|use)\s+(?:the\s+|a\s+)?(?:(?:web\s+)?browser|firefox|chrome|chromium|youtube|internet|(?:new|another|separate)\s+tab)$",
    re.I,
)
_TERMINAL_OPENER_RE = re.compile(
    r"^(?:(?:hey|jarvis|please|can|you|could|just)\s+)*(?:open|launch|start)\s+(?:the\s+|a\s+|new\s+)?terminal(?:\s+window)?$",
    re.I,
)
_BROWSER_FOLLOWUP_VERBS = {"search", "google", "browse", "find", "go", "open", "play", "login", "log", "sign"}
_TERMINAL_FOLLOWUP_VERBS = {"run", "execute", "launch", "start", "open", "type"}


def _split_compound_command(command):
    """'Open Firefox and type Hello World' -> ['Open Firefox', 'type Hello World'].
    Keeps 'open browser and search for X', 'open youtube and play X', and
    'open terminal and run/type X' together as unified commands."""
    matches = list(_COMPOUND_SPLITTERS.finditer(command.strip()))
    if not matches:
        return [command]
    
    result = []
    last_end = 0
    for match in matches:
        part = command[last_end:match.start()].strip()
        next_part = command[match.end():].strip()
        first_word = normalize(next_part).split()[0] if next_part else ""
        norm_part = normalize(part)
        if _BROWSER_OPENER_RE.match(norm_part) and first_word in _BROWSER_FOLLOWUP_VERBS:
            continue
        if _TERMINAL_OPENER_RE.match(norm_part) and first_word in _TERMINAL_FOLLOWUP_VERBS:
            continue
        
        if first_word in _COMMAND_STARTERS:
            # We split here
            result.append(part)
            last_end = match.end()
            
    # append the remainder
    result.append(command[last_end:].strip())
    return [p for p in result if p]


def handle_hey_jarvis(window, norm):
    if norm in ["hey jarvis", "hello jarvis", "hi jarvis", "jarvis", "jarvis you there", "are you there jarvis", "hey"]:
        msg = "I'm here, buddy. What's up?" if current_personality() == "buddy" else "Yes, I'm online and ready."
        respond(window, msg, "Standby")
        chat_memory.append({"role": "user", "content": norm})
        chat_memory.append({"role": "assistant", "content": msg})
        mem_add_turn("user", norm)
        mem_add_turn("assistant", msg)
        return True
    return False

_TOOL_HINT_RE = re.compile(
    r"\b(?:search|find|look\s+up|google|web|internet|browser|firefox|open|visit|launch|"
    r"file|folder|directory|save\s+(?:this|that|it|a|the)?\s*(?:to|as|in)?\s*(?:a\s+)?file|"
    r"(?:write|create|read)\s+(?:a\s+|the\s+)?(?:text\s+|python\s+|json\s+|log\s+)?file|"
    r"check\s+syntax|git|log|diagnostic|"
    r"cpu|ram|gpu|vram|battery|vitals|disk|network|security|audit|screen|capture|"
    r"click|scroll|highlight|guide|button|tab|menu|shortcut|hotkey|window|"
    r"install|pip|apt|command|terminal|shell|task|note|remind|weather|news|score|"
    r"latest|release|released|movie|padam|date|current\s+year|202\d)\b"
    r"|\btoday(?:'s)?\s+(?:news|weather|date|match|score|releases?|movies?)\b",
    re.I,
)


def _might_need_tool(query_text):
    return bool(_TOOL_HINT_RE.search(query_text or ""))


def _process_command(command, window, source="voice"):
    _buddy = current_personality() == "buddy"
    # ── Compound command handling ────────────────────────────────────────────
    # Skip splitting while live offline voice dictation is active or in Companion/Buddy mode.
    if not _buddy and not (typing_mode_on() and source == "voice"):
        sub_cmds = _split_compound_command(command)
        if len(sub_cmds) > 1:
            for sub in sub_cmds:
                _process_command(sub, window, source=source)
            return

    norm = normalize(command)
    tokens = set(norm.split())

    # Ignore silence/noise hallucinations
    if len(norm) < 2 or "www" in norm or norm in NOISE_WORDS:
        print(f"Ignored noise/hallucination: {command}")
        return

    # −1) Shut JARVIS down entirely
    if _is_jarvis_exit(norm):
        respond(window, "Shutting down. Goodbye.", "Offline")
        time.sleep(1.2)
        import os as _os
        _os._exit(0)

    ui_message(window, "user", command)

    # 0) Live offline voice-to-type plugin intercepts spoken dictation (never hijacks chat-box commands)
    if typing_mode_on() and source == "voice" and handle_typing_command(window, norm, command, allow_dictate=True):
        return

    # Spoken multi-persona switching
    if norm in ["switch to friday", "switch persona to friday", "activate friday", "hey friday"]:
        switch_persona_handler("friday")
        return
    if norm in ["switch to karen", "switch persona to karen", "activate karen", "hey karen"]:
        switch_persona_handler("karen")
        return
    if norm in ["switch to edith", "switch persona to edith", "activate edith", "hey edith"]:
        switch_persona_handler("edith")
        return
    if norm in ["switch to jarvis", "switch persona to jarvis", "activate jarvis"]:
        switch_persona_handler("jarvis")
        return

    if handle_hey_jarvis(window, norm):
        return

    if _CALL_ON_RE.match(norm or ""):
        set_call_mode(True)
        set_mic_muted(False)
        respond(window, "Live call active. Speak naturally, and interrupt anytime.", "Listening...")
        return

    if _CALL_OFF_RE.match(norm or ""):
        set_call_mode(False)
        respond(window, "Call ended. Standing by.", "Standby")
        return

    if handle_language_command(window, norm):
        return

    if handle_chat_session_command(window, norm, command):
        return

    if handle_mode_command(window, norm):
        return

    if handle_audio_diagnostic(window, norm):
        return

    # 0b) typing / dictation activation & one-shot typing
    if not _buddy and handle_typing_command(window, norm, command, allow_dictate=(source == "voice")):
        return

    # 1) say / repeat
    if not _buddy and (norm.startswith("say ") or norm.startswith("repeat ")):
        phrase = command.split(" ", 1)[1].strip()
        if phrase:
            respond(window, phrase, "Speaking...")
        else:
            respond(window, "What should I say?", "Speaking...")
        return

    # colors, memory, voice-id, screen vision, permissions, files, terminal
    if handle_personality_command(window, norm):
        return

    if handle_voice_id_command(window, norm, command):
        return

    if handle_voice_command(window, norm, command):
        return

    if not _buddy and handle_screen_vision_command(window, norm, command):
        return

    if not _buddy and handle_skydive_command(window, command, norm):
        return

    if handle_theme_command(window, norm):
        return

    if handle_memory_command(window, norm, command):
        return

    # Fast-path direct media/play/YouTube intents without waiting for an Ollama decision call
    media_intent = fast_path_media_intent(command)
    if media_intent:
        kind = media_intent["intent"]
        if kind == "stop_media":
            stop_player()
            respond(window, "Stopping playback.", "Standby")
            return
        if kind == "media_control":
            action = media_intent["action"]
            ok = media_control(action)
            if ok is None and action != "play":
                respond(window, "Nothing is playing right now.", "Standby")
                return
            if ok is False:
                respond(window, "I couldn't control the player.", "Standby")
                return
            if ok is True:
                respond(window, {"pause": "Paused.", "play": "Resuming.", "next": "Next track.",
                                 "previous": "Previous track."}[action], "Standby")
                return
        if kind == "open_url":
            url = media_intent["url"]
            svc = media_intent.get("service")
            q = media_intent.get("query", "")
            slot = media_intent.get("slot")
            new_tab = bool(media_intent.get("new_tab", False))
            new_win = bool(media_intent.get("new_window", False))
            msg = f"Opening {svc} for {q}." if svc and q else f"Opening {url}."
            respond(window, msg, "Browsing...")
            if new_win:
                open_url_browser(url, slot=slot, new_tab=new_tab, new_window=True)
            else:
                open_url_browser(url, slot=slot, new_tab=new_tab)
            return
        if kind == "open_streaming_app":
            svc = media_intent["service"]
            new_tab = bool(media_intent.get("new_tab", False))
            new_win = bool(media_intent.get("new_window", False))
            entry = find_app(svc)
            if entry:
                respond(window, f"Opening {entry['name']}.", "Launching App...")
                launch_app(entry)
                return
            if svc in SITES:
                respond(window, f"Opening {svc}.", "Browsing...")
                if new_win:
                    open_url_browser(SITES[svc], slot="song", new_tab=new_tab, new_window=True)
                else:
                    open_url_browser(SITES[svc], slot="song", new_tab=new_tab)
                return
        if kind in ("play_youtube", "search_youtube"):
            query = media_intent.get("query", "")
            new_tab = bool(media_intent.get("new_tab", False))
            new_win = bool(media_intent.get("new_window", False))
            if kind == "play_youtube":
                if query:
                    respond(window, f"Playing {query} on YouTube.", "Browsing...")
                    if new_win:
                        play_on_youtube(query, new_tab=new_tab, new_window=True)
                    else:
                        play_on_youtube(query, new_tab=new_tab)
                else:
                    respond(window, "Opening YouTube.", "Browsing...")
                    if new_win:
                        open_url_browser("https://www.youtube.com", slot="song", new_tab=new_tab, new_window=True)
                    else:
                        open_url_browser("https://www.youtube.com", slot="song", new_tab=new_tab)
            else:
                if query:
                    respond(window, f"Searching YouTube for {query}.", "Browsing...")
                    _yt_url = f"https://www.youtube.com/results?search_query={urllib.parse.quote(query)}"
                    if new_win:
                        open_url_browser(_yt_url, slot="search", new_tab=new_tab, new_window=True)
                    else:
                        open_url_browser(_yt_url, slot="search", new_tab=new_tab)
                else:
                    respond(window, "Opening YouTube.", "Browsing...")
                    if new_win:
                        open_url_browser("https://www.youtube.com", slot="search", new_tab=new_tab, new_window=True)
                    else:
                        open_url_browser("https://www.youtube.com", slot="search", new_tab=new_tab)
            return

    # ── COMPANION MODE SANDBOX ──
    # In Buddy mode, we add `not _buddy` to local system commands to skip them
    # and fall straight through to the chat logic at the end.

    if handle_mail_command(window, command, norm):
        pass

    elif handle_web_search(window, norm):
        pass

    elif handle_browser_followup_info(window, command, norm):
        pass

    elif handle_desktop_context_question(window, command, norm):
        pass

    elif handle_live_info_lookup(window, command, norm):
        pass

    elif not _buddy and handle_access_command(window, norm):
        pass

    elif not _buddy and handle_shell_command(window, command):
        pass

    elif not _buddy and handle_create_write_file_command(window, command, norm):
        pass

    elif not _buddy and handle_file_command(window, norm):
        pass

    # volume / brightness / battery / CPU-RAM-GPU status
    elif not _buddy and handle_system_command(window, norm):
        pass

    # 4) open / close ANY installed application (sentence must START with the verb)
    elif not _buddy and handle_terminal_launch_command(window, command, norm):
        pass

    elif not _buddy and handle_app_command(window, norm):
        pass

    # 5) instant reply for greetings, pleasantries, time/date
    else:
        # Don't swallow contextual 'yes'/'ok' with a canned reply when JARVIS just asked a question
        last_asst = next((m.get("content", "") for m in reversed(chat_memory) if m.get("role") == "assistant"), "")
        is_ctx_ack = norm in {"yes", "yeah", "yep", "sure", "no", "nope", "ok", "okay"} and last_asst.strip().endswith("?")
        instant = None if is_ctx_ack else fast_reply(norm)
        if instant:
            respond(window, instant, "Standby")
            chat_memory.append({"role": "user", "content": command})
            chat_memory.append({"role": "assistant", "content": instant})
            mem_add_turn("user", command)
            mem_add_turn("assistant", instant)
            return

        fast_mode = False
        user_query = command
        if {"fast", "quick", "quickly", "hurry", "short"} & tokens:
            fast_mode = True
            stripped = re.sub(r"\b(fast|quick|quickly|hurry|short|brief|shortly)\b", "", norm, flags=re.I).strip()
            if len(stripped) >= 2:
                user_query = re.sub(r"\b(fast|quick|quickly|hurry|short|brief|shortly)\b", "", command, flags=re.I).strip()

        stt_hint = (
            _last_stt_language.get("lang")
            if (source == "voice" and float(_last_stt_language.get("prob") or 0.0) >= 0.55)
            else None
        )
        detected_lang = ollama_service.detect_prompt_language(user_query, stt_lang=stt_hint)
        if detected_lang != "en":
            reply_lang = detected_lang
        elif _preferred_reply_language.get("lang") and not re.search(r"\benglish\b", norm):
            reply_lang = _preferred_reply_language["lang"]
        else:
            reply_lang = "en"
        tts_lang = None if reply_lang in ("en", "tanglish") else reply_lang
        prev_tts_lang = voice_manager.get_active_tts_language()
        voice_manager.set_active_tts_language(tts_lang)

        ui_status(window, "Thinking...")
        refresh_system_prompt()
        net_allowed = (access_level() == "FULL") or (not network_permission.is_offline_mode())
        net_ctx = (
            "Web access is ENABLED (ACCESS: FULL). Use tool 'web_search_permission' for web lookups, current events, news, or unknown facts; never claim you lack internet access."
            if net_allowed
            else "Strict offline mode is active unless the user approves outbound web search."
        )
        screen_summary = ""
        if skydive_watch_on():
            screen_summary = skydive_engine.screen_watcher.get_latest_context().get("summary", "")
        screen_ctx = f" Live desktop context: {screen_summary}." if screen_summary else ""
        extra_ctx = f"Active personality mode: {current_personality()}. Current date/time: {datetime.datetime.now():%A %d %B %Y, %H:%M}. {net_ctx}{screen_ctx}"
        try:
            if is_ctx_ack or _might_need_tool(user_query):
                decision = ollama_service.decide_action(
                    "jarvis", user_query, extra_system_context=extra_ctx, stt_lang=stt_hint
                )
            else:
                decision = {"mode": "chat", "tool": None, "args": {}, "reply": "", "fallback": True}

            if decision.get("mode") == "tool_call" and decision.get("tool"):
                tool_name = decision["tool"]
                tool_args = decision.get("args") or {}
                ui_status(window, "Working...")

                tool_res = tool_registry.execute_tool("jarvis", tool_name, tool_args, confirm_cb=_ui_confirm_cb)
                if tool_name == "write_file" and tool_res.get("status") == "success" and tool_res.get("filepath"):
                    _last_created_file.update({
                        "path": tool_res["filepath"],
                        "folder": os.path.dirname(tool_res["filepath"]),
                        "content": str(tool_args.get("content", "")),
                    })
                if tool_name in ("web_search_permission", "open_website") and tool_res.get("open_browser_url"):
                    open_url_browser(tool_res["open_browser_url"], slot=tool_res.get("slot", "search"), new_tab=False)
                if tool_name == "install_package":
                    status_line = tool_res.get("message") or f"Package status: {tool_res.get('status', 'done')}"
                    ui_message(window, "jarvis", f"[{tool_name}] {status_line}")
                elif tool_res.get("output"):
                    out_str = str(tool_res["output"])
                    if tool_name == "run_command" and any(k in str(tool_args.get("command", "")).lower() for k in ("pip ", "apt ", "apt-get ")):
                        ui_message(window, "jarvis", f"[{tool_name}] {tool_res.get('message', 'Completed.')}")
                    else:
                        ui_message(window, "jarvis", f"[{tool_name}]\n{out_str[:800]}")
                reply = ollama_service.summarize_tool_result("jarvis", user_query, tool_name, tool_res, model_override=OLLAMA_MODEL)
                chat_memory.append({"role": "user", "content": user_query})
                chat_memory.append({"role": "assistant", "content": reply})
                mem_add_turn("user", user_query)
                mem_add_turn("assistant", reply)
                respond(window, reply, "Standby")
                maybe_summarize()
                while len(chat_memory) > 11:
                    del chat_memory[1:3]
                return

            if decision.get("mode") == "clarify" and decision.get("reply"):
                clarify_msg = decision["reply"]
                chat_memory.append({"role": "user", "content": user_query})
                chat_memory.append({"role": "assistant", "content": clarify_msg})
                mem_add_turn("user", user_query)
                mem_add_turn("assistant", clarify_msg)
                respond(window, clarify_msg, "Listening...", log=False)
                return

            if decision.get("mode") == "chat" and decision.get("reply") and not decision.get("fallback"):
                reply = decision["reply"]
                chat_memory.append({"role": "user", "content": user_query})
                chat_memory.append({"role": "assistant", "content": reply})
                mem_add_turn("user", user_query)
                mem_add_turn("assistant", reply)
                respond(window, reply, "Standby", log=False)
                maybe_summarize()
                while len(chat_memory) > 11:
                    del chat_memory[1:3]
                return

            chat_memory.append({"role": "user", "content": user_query})
            try:
                reply = chat_streaming(window, fast_mode=fast_mode, target_lang=reply_lang) or "Done."
                chat_memory.append({"role": "assistant", "content": reply})
                mem_add_turn("user", user_query)
                mem_add_turn("assistant", reply)
                maybe_summarize()
                while len(chat_memory) > 11:
                    del chat_memory[1:3]  # drop the oldest user+assistant PAIR, keep the system prompt
            except RuntimeError as e:  # Ollama answered with an error (e.g. model not pulled)
                chat_memory.pop()
                print(f"Ollama error: {e}")
                respond(window, f"I ran into a model error: {e}", "Error", log=False)
            except Exception as e:
                chat_memory.pop()  # drop the unanswered user message
                print(f"Connection Error: {e}")
                respond(window, "I couldn't reach Ollama right now. Please make sure ollama serve is running.", "Disconnected", log=False)
        finally:
            voice_manager.set_active_tts_language(prev_tts_lang)


# --------------------------------------------------------------- backend ----
def load_whisper():
    """Load FasterWhisper via OpenJarvis VoiceSession respecting RAM/VRAM guardrails."""
    profile = _VOICE_SESSION.resolve_runtime_stt_profile(
        WHISPER_MODEL, WHISPER_DEVICE, WHISPER_COMPUTE, WHISPER_THREADS, WHISPER_BEAM
    )
    model_name = profile["model"]
    compute_type = profile["compute_type"]
    threads = profile["cpu_threads"]

    if profile["device"] in ("auto", "cuda"):
        try:
            backend = _VOICE_SESSION.get_stt_backend(
                model_size=model_name,
                device="cuda",
                compute_type=compute_type,
                cpu_threads=threads,
            )
            model = backend.ensure_model()
            backend.warm_up(RATE)
            print(f"Whisper: GPU ({model_name}, {compute_type})")
            return model
        except Exception as e:
            print(f"GPU Whisper unavailable ({e}); falling back to CPU ({model_name}, int8)")
    elif WHISPER_DEVICE in ("auto", "cuda"):
        print(f"[Guardrail] Pressure={profile['pressure']}; keeping Whisper on CPU ({model_name}, int8) to protect 4GB VRAM")

    print(f"Whisper: CPU ({model_name}, {compute_type}, threads={threads})")
    backend = _VOICE_SESSION.get_stt_backend(
        model_size=model_name,
        device="cpu",
        compute_type=compute_type,
        cpu_threads=threads,
    )
    return backend.ensure_model()


def _warm_brain():
    """Pre-load the optimal Ollama model onto RTX GPU respecting Victus 15 RAM/VRAM guardrails."""
    guard = ollama_service.compute_resource_guardrails()
    active_model = ollama_service.select_runtime_llm_model(OLLAMA_MODEL, guard, fast_call=False)
    opts = ollama_service._gpu_ollama_options(guard, {"num_ctx": guard["num_ctx"]})
    try:
        requests.post(
            OLLAMA_URL,
            json={
                "model": active_model,
                "keep_alive": guard["keep_alive"],
                "stream": False,
                "messages": [{"role": "user", "content": "hello"}],
                "options": opts,
            },
            timeout=120,
        )
        print(f"Brain warm ({active_model}, pressure={guard['pressure']}, num_ctx={guard['num_ctx']}, gpu={opts.get('num_gpu', 0) > 0}) ready")
    except Exception as e:
        print(f"Brain warm-up failed: {e}")


def load_wake_model():
    def find():
        return [m for m in openwakeword.get_pretrained_model_paths() if "hey_jarvis" in m.lower()]

    paths = find()
    if not paths:
        print("Wake-word model not found locally; downloading...")
        openwakeword.utils.download_models()
        paths = find()
    if not paths:
        raise RuntimeError("Could not locate the 'hey_jarvis' wake-word model.")

    from inspect import signature
    init_params = signature(Model.__init__).parameters
    if "wakeword_model_paths" in init_params:
        return Model(wakeword_model_paths=paths)
    return Model(wakeword_models=paths)


def normalize_audio_for_stt(audio_input):
    """Strip hardware DMIC DC offset + sub-85 Hz drift (when present) and gently boost low-gain
    laptop mic speech before Whisper/Silero VAD, without amplifying low-energy fan hiss."""
    if audio_input is None:
        return audio_input
    arr = np.asarray(audio_input, dtype=np.float32)
    if arr.size == 0:
        return arr
    raw_mean = float(np.mean(arr))
    sub_drift = float(np.std([np.mean(c) for c in np.array_split(arr, max(1, min(8, arr.size // 400)))])) if arr.size >= 800 else 0.0
    if abs(raw_mean) > 0.05 or sub_drift > 0.012:
        arr, _ = _highpass_85hz(arr)
    arr = arr - float(np.mean(arr))
    rms = float(np.sqrt(np.mean(arr ** 2)))
    peak_995 = float(np.percentile(np.abs(arr), 99.5)) if arr.size >= 200 else float(np.max(np.abs(arr)))
    if rms > 0.006 and peak_995 > 0.018 and peak_995 < 0.65:
        gain = min(12.0, 0.65 / peak_995)
        arr = arr * gain
    return np.clip(arr, -1.0, 1.0)


def transcribe_audio(whisper_model, audio_input, beam_size=None):
    """Transcribe captured audio with multilingual Tanglish/Tamil/Hindi/English auto-detection,
    task='transcribe', domain/Tanglish priming, gain normalization, and hallucination suppression."""
    beam = WHISPER_BEAM if beam_size is None else beam_size
    pref_lang = _runtime_stt_language.get("lang", WHISPER_LANGUAGE)
    eff_language = "en" if (pref_lang is None and WHISPER_MODEL.endswith(".en")) else pref_lang
    norm_audio = normalize_audio_for_stt(audio_input)
    kwargs = dict(
        language=eff_language,            # None = multilingual auto-detect (Tamil, Tanglish, Hindi, English)
        task="transcribe",
        beam_size=beam,                   # beam_size=2 for multilingual small int8
        best_of=1,
        vad_filter=True,
        vad_parameters={"threshold": 0.45, "min_silence_duration_ms": 420, "speech_pad_ms": 160},
        condition_on_previous_text=False,
        initial_prompt=WHISPER_PROMPT,
        hotwords=WHISPER_HOTWORDS,
        no_speech_threshold=0.6,
        log_prob_threshold=-1.0,
        compression_ratio_threshold=2.0,
        repetition_penalty=1.15,
    )
    for _ in range(2):
        try:
            segments, info = whisper_model.transcribe(norm_audio, **kwargs)
            break
        except TypeError as exc:
            msg = str(exc)
            if "hotwords" in msg and "hotwords" in kwargs:
                kwargs.pop("hotwords", None)
            elif "repetition_penalty" in msg and "repetition_penalty" in kwargs:
                kwargs.pop("repetition_penalty", None)
            else:
                raise
    else:
        segments, info = whisper_model.transcribe(norm_audio, **kwargs)
    segments = list(segments)
    detected_lang = getattr(info, "language", None)
    detected_prob = float(getattr(info, "language_probability", 0.0) or 0.0)
    _expected_auto_langs = {"en", "ta", "hi", "ml", "te", "kn", "es", "fr", "de", "pt", "it"}

    def _kept_segments(items):
        return [
            seg
            for seg in items
            if getattr(seg, "no_speech_prob", 0.0) <= 0.62
            and getattr(seg, "avg_logprob", 0.0) >= -0.92
            and not (
                getattr(seg, "no_speech_prob", 0.0) >= 0.42
                and getattr(seg, "avg_logprob", 0.0) < -0.78
            )
        ]

    def _join_confident_segments(items):
        return "".join(seg.text for seg in _kept_segments(items))

    kept = _kept_segments(segments)
    transcript = "".join(seg.text for seg in kept)
    unexpected_lang = bool(detected_lang and detected_lang not in _expected_auto_langs)
    low_conf_non_en = bool(
        pref_lang is None
        and detected_lang
        and detected_lang != "en"
        and (
            (unexpected_lang and detected_prob < 0.92)
            or (0.0 < detected_prob <= 0.75)
        )
    )
    if low_conf_non_en:
        retry_kwargs = dict(kwargs, language="en")
        retry_segments, retry_info = whisper_model.transcribe(norm_audio, **retry_kwargs)
        retry_segments = list(retry_segments)
        retry_kept = _kept_segments(retry_segments)
        retry_text = "".join(seg.text for seg in retry_kept)
        if retry_text.strip():
            detected_lang = getattr(retry_info, "language", "en") or "en"
            detected_prob = float(getattr(retry_info, "language_probability", 1.0) or 1.0)
            kept = retry_kept
            transcript = retry_text
        elif unexpected_lang:
            # Drop unexpected hallucinated script (e.g. Arabic static burst) when English retry yields nothing
            transcript = ""
            kept = []

    _last_stt_language["lang"] = detected_lang
    _last_stt_language["prob"] = detected_prob
    if kept:
        _last_stt_meta["avg_logprob"] = sum(float(getattr(s, "avg_logprob", 0.0) or 0.0) for s in kept) / len(kept)
        _last_stt_meta["no_speech_prob"] = sum(float(getattr(s, "no_speech_prob", 0.0) or 0.0) for s in kept) / len(kept)
    else:
        _last_stt_meta["avg_logprob"] = -1.0
        _last_stt_meta["no_speech_prob"] = 1.0
    return _strip_hallucination(transcript)


_WAKE_ANY_RE = re.compile(
    r"\b(?:jarvis|jervis|charvis|jarvish|charis)\b",
    re.I,
)
_WAKE_PREFIX_STRIP_RE = re.compile(
    r"^\W*(?:(?:okay|ok|hey|hi|he|hello|yeah|so)\W+)*"
    r"(?:jarvis|jervis|charvis|jarvish|charis)\b\W*",
    re.I,
)


def is_wake_phrase(text):
    """Detect Jarvis wake word phonetics (including Whisper variants like Jervis/Charis)."""
    return bool(_WAKE_ANY_RE.search(text or ""))


def strip_wake_prefix(text):
    """Strip leading 'Hey Jarvis' / 'Okay Jarvis' prefix from single-breath commands."""
    s = (text or "").strip()
    if not s:
        return ""
    stripped = _WAKE_PREFIX_STRIP_RE.sub("", s).strip(" ,.!?")
    return stripped


def load_wake_burst_stt():
    """Cached tiny.en burst wake recognizer (~33ms on RTX GPU / ~0.3s on CPU) verifying
    'Jarvis'/'Okay Jarvis' even when openWakeWord misses non-'Hey' phonetics."""
    try:
        profile = _VOICE_SESSION.resolve_runtime_stt_profile(
            WHISPER_MODEL, WHISPER_DEVICE, WHISPER_COMPUTE, WHISPER_THREADS, WHISPER_BEAM
        )
        if profile["pressure"] == "critical":
            return None
        if profile["device"] == "cuda":
            voice_session.preload_cuda_libs()
            try:
                return WhisperModel(
                    "tiny.en",
                    device="cuda",
                    compute_type="int8_float16",
                    local_files_only=True,
                )
            except Exception:
                pass
        return WhisperModel(
            "tiny.en",
            device="cpu",
            compute_type="int8",
            cpu_threads=2,
            local_files_only=True,
        )
    except Exception:
        return None


def _start_barge_in_watcher(mic_stream, noise_est):
    """Full-duplex call watcher: stays active for the entire response turn (never exiting
    between sentences or during slow LLM thinking), monitors mic energy whenever TTS is
    playing, immediately mutes TTS via stop_speech(), and returns captured seed frames."""
    stop_ev = threading.Event()
    result = {"frames": None}

    def _watch():
        ambient = min(max(float(noise_est or 260.0), 160.0), 500.0)
        barge_thr = min(MAX_SPEECH_RMS * 0.90, max(ambient * 3.0, 800.0))
        ring = deque(maxlen=6)
        streak = 0
        was_speaking = False
        hp_state = None
        while not stop_ev.is_set():
            if _CHAT_TURN_ACTIVE.is_set():
                return
            speaking = voice_manager.is_speaking()
            if not speaking:
                if was_speaking:
                    streak = 0
                    ring.clear()
                    hp_state = None
                was_speaking = False
                time.sleep(0.025)
                continue
            if not was_speaking:
                # Discard stale mic audio that piled up while Ollama was thinking before TTS began
                try:
                    stale = int(mic_stream.get_read_available())
                    for _ in range(min(16, max(0, (stale // CHUNK) - 1))):
                        mic_stream.read(CHUNK, exception_on_overflow=False)
                except Exception:
                    pass
                hp_state = None
            was_speaking = True
            try:
                avail = mic_stream.get_read_available()
            except Exception:
                avail = CHUNK
            if avail < CHUNK:
                time.sleep(0.015)
                continue
            try:
                raw = mic_stream.read(CHUNK, exception_on_overflow=False)
            except Exception:
                break
            ring.append(raw)
            rms, hp_state = _chunk_rms_filtered(raw, hp_state)
            if rms > barge_thr * 1.65 or (rms > barge_thr and streak >= 2):
                voice_manager.stop_speech()
                result["frames"] = list(ring)
                return
            if rms > barge_thr:
                streak += 1
            else:
                streak = 0

    t = threading.Thread(target=_watch, name="jarvis-barge-in", daemon=True)
    t.start()
    return stop_ev, t, result


def _burst_has_wake(wake_stt, audio_f32):
    if wake_stt is None or audio_f32 is None or len(audio_f32) < int(0.35 * RATE):
        return False
    try:
        segs, _ = wake_stt.transcribe(
            audio_f32,
            language="en",
            beam_size=1,
            hotwords="Jarvis",
            without_timestamps=True,
        )
        heard = " ".join(getattr(seg, "text", "") for seg in segs).strip()
        return is_wake_phrase(heard)
    except TypeError:
        try:
            segs, _ = wake_stt.transcribe(audio_f32, language="en", beam_size=1, without_timestamps=True)
            heard = " ".join(getattr(seg, "text", "") for seg in segs).strip()
            return is_wake_phrase(heard)
        except Exception:
            return False
    except Exception:
        return False


def run_jarvis_backend(window):
    # Don't touch the UI until the page has finished loading
    window.events.loaded.wait()
    ui_init(window)

    try:
        print("Loading Whisper Speech-to-Text model...")
        whisper_model = load_whisper()

        print("Locating JARVIS Wake Word Model...")
        oww_model = load_wake_model()
        wake_burst_stt = None if call_mode_on() else load_wake_burst_stt()

        audio = pyaudio.PyAudio()
        mic_stream = audio.open(format=FORMAT, channels=CHANNELS, rate=RATE,
                                input=True, frames_per_buffer=CHUNK)
        _ACTIVE_MIC_REF["stream"] = mic_stream
    except Exception as e:
        print(f"Startup failed: {e}")
        ui_message(window, "jarvis", f"Startup failed: {e}")
        ui_status(window, "Error")
        return

    get_app_index()
    threading.Thread(target=ensure_browser_autoplay, daemon=True).start()
    threading.Thread(target=_warm_brain, daemon=True).start()
    try:
        stt_b = _VOICE_SESSION.get_stt_backend()
        stt_b._model = whisper_model
        _VOICE_SESSION.warm_up_async(
            stt_b,
            tts_warmup_fn=lambda: voice_manager.synthesize_to_wav("Ok.", persona_id="jarvis", wav_path="/tmp/jarvis_warmup.wav"),
        )
    except Exception:
        pass
    if skydive_watch_on():
        skydive_engine.screen_watcher.start()

    def _on_skydive_hotkey():
        voice_manager.stop_speech()
        if not call_mode_on():
            set_call_mode(True)
        set_mic_muted(False)
        _play_beep()
        ui_status(window, "Listening (Live Call)...")

    def _on_double_esc():
        skydive_engine.safety_guard.abort("Double-Esc safety stop.")
        voice_manager.stop_speech()
        skydive_engine.guide_overlay.hide()
        ui_status(window, "Yielded")

    _hotkeys = skydive_engine.GlobalHotkeyWatcher(
        skydive_engine.safety_guard,
        on_hotkey=_on_skydive_hotkey,
        on_double_esc=_on_double_esc,
    )
    _hotkeys.start()
    print("\n🟢 JARVIS is fully active. Waiting for 'Hey Jarvis'...")

    wake_tail = deque(maxlen=5)
    noise_est = float(MIN_SPEECH_RMS)
    while True:
        try:
            if _CHAT_TURN_ACTIVE.is_set():
                time.sleep(0.05)
                continue
            if _VOICE_ENROLLING.is_set():
                time.sleep(0.1)
                continue
            direct_dictation = typing_mode_on()
            live_call = call_mode_on()
            seed_frames = None
            if not direct_dictation and not live_call:
                if is_mic_muted():
                    flush_mic(mic_stream)
                    wake_tail.clear()
                    time.sleep(0.15)
                    continue
                raw_chunk = mic_stream.read(CHUNK, exception_on_overflow=False)
                if _CHAT_TURN_ACTIVE.is_set():
                    flush_mic(mic_stream)
                    wake_tail.clear()
                    continue
                wake_tail.append(raw_chunk)
                audio_data = np.frombuffer(raw_chunk, dtype=np.int16)
                chunk_rms, _ = _chunk_rms_filtered(raw_chunk)
                if not voice_manager.is_speaking():
                    noise_est = 0.98 * noise_est + 0.02 * chunk_rms
                prediction = oww_model.predict(_prepare_wake_chunk(audio_data))
                oww_hit = any(score > WAKE_THRESHOLD for score in prediction.values())

                # OpenUltron dual-stage burst check: catches "Jarvis..." / "Okay Jarvis..." even if openWakeWord misses
                burst_hit = False
                if not oww_hit and wake_burst_stt is None:
                    wake_burst_stt = load_wake_burst_stt()
                if not oww_hit and wake_burst_stt is not None and chunk_rms > max(noise_est * 3.0, MIN_SPEECH_RMS * 1.4):
                    b_frames = list(wake_tail)
                    quiet = 0
                    while len(b_frames) < 16 and quiet < 4:
                        nxt = mic_stream.read(CHUNK, exception_on_overflow=False)
                        b_frames.append(nxt)
                        lv, _ = _chunk_rms_filtered(nxt)
                        nxt_pred = oww_model.predict(_prepare_wake_chunk(np.frombuffer(nxt, dtype=np.int16)))
                        if nxt_pred and any(v > WAKE_THRESHOLD for v in nxt_pred.values()):
                            oww_hit = True
                            break
                        quiet = quiet + 1 if lv < max(noise_est * 1.8, MIN_SPEECH_RMS) else 0
                    if not oww_hit:
                        b_audio = np.frombuffer(b"".join(b_frames), dtype=np.int16).astype(np.float32) / 32768.0
                        b_pad = np.concatenate([b_audio, np.zeros(RATE // 5, dtype=np.float32)])
                        if _burst_has_wake(wake_burst_stt, b_pad):
                            burst_hit = True
                            seed_frames = b_frames

                if not (oww_hit or burst_hit):
                    continue

                if voice_id.active() and wake_tail:
                    v_arr = np.frombuffer(b"".join(seed_frames or list(wake_tail)), dtype=np.int16).astype(np.float32) / 32768.0
                    if not voice_id.is_owner(v_arr):
                        print("Ignored non-owner wake voice")
                        wake_tail.clear()
                        seed_frames = None
                        continue

                print("\n*** WAKE WORD DETECTED! ***")
                voice_manager.stop_speech()
                _VOICE_SESSION.set_state("wake")
                ui_status(window, "Wake")
                _play_beep()
                time.sleep(0.03)
                ui_status(window, "Listening...")

                if seed_frames is None:
                    try:
                        avail = mic_stream.get_read_available()
                    except Exception:
                        avail = 0
                    if avail > 0:
                        extra = []
                        while avail >= CHUNK:
                            extra.append(mic_stream.read(CHUNK, exception_on_overflow=False))
                            avail -= CHUNK
                        if extra:
                            seed_frames = extra[-4:]
                if not seed_frames:
                    wake_tail.clear()
            elif direct_dictation:
                _VOICE_SESSION.set_state("listening")
                ui_status(window, "Dictating (Human Speed)...")
                flush_mic(mic_stream)
            else:
                _VOICE_SESSION.set_state("listening")
                ui_status(window, "Listening (Live Call)...")
                flush_mic(mic_stream)

            idle_chunks = 0
            retry_count = 0
            turn = 0
            started_in_call = bool(live_call)
            while True:
                if _CHAT_TURN_ACTIVE.is_set():
                    break
                if is_mic_muted() and not typing_mode_on():
                    break
                if started_in_call and not call_mode_on() and not typing_mode_on():
                    break
                turn += 1
                while voice_manager.is_speaking():
                    time.sleep(0.05)
                    flush_mic(mic_stream)
                _sil   = 0.65 if typing_mode_on() else 0.50
                _max_s = 16 if typing_mode_on() else 12
                _rt_prof = _VOICE_SESSION.resolve_runtime_stt_profile(
                    WHISPER_MODEL, WHISPER_DEVICE, WHISPER_COMPUTE, WHISPER_THREADS, WHISPER_BEAM
                )
                _beam = _rt_prof["beam_size"]
                was_barge_in = bool(seed_frames)
                audio_input = record_audio(
                    mic_stream,
                    max_seconds=_max_s,
                    silence_seconds=_sil,
                    start_timeout=4.5 if call_mode_on() else (7.5 if turn > 1 else 6.0),
                    return_array=True,
                    pre_roll_ms=320,
                    on_capture_stop=lambda: ui_status(window, "TRANSCRIBING"),
                    initial_frames=seed_frames,
                )
                seed_frames = None
                if _CHAT_TURN_ACTIVE.is_set():
                    flush_mic(mic_stream)
                    break
                if audio_input is None:
                    retry_count = 0
                    if call_mode_on():
                        # In Live Call mode, stay quietly ready for next spoken turn unless mic muted or call ended
                        continue
                    idle_chunks += 1
                    idle_limit = 15 if typing_mode_on() else 6
                    if idle_chunks > idle_limit:
                        if typing_mode_on():
                            set_typing_mode(False)
                        ui_message(window, "jarvis", "Going to sleep. Say Hey Jarvis to wake me.")
                        speak("Going to sleep. Say Hey Jarvis to wake me.")
                        break
                    continue

                if voice_id.active() and not voice_id.is_owner(audio_input):
                    print("Ignored non-owner utterance")
                    flush_mic(mic_stream)
                    ui_status(window, "Listening (Live Call)..." if call_mode_on() else "Listening...")
                    continue

                ui_status(window, "TRANSCRIBING")
                command = transcribe_audio(whisper_model, audio_input, beam_size=_beam)
                if command:
                    stripped_cmd = strip_wake_prefix(command)
                    if stripped_cmd:
                        command = stripped_cmd
                    elif is_wake_phrase(command):
                        command = "hey jarvis"
                print(f"You said: {command!r}")

                if (
                    call_mode_on()
                    and not typing_mode_on()
                    and command
                    and len(normalize(command).split()) <= 2
                    and not is_wake_phrase(command)
                    and (
                        _last_stt_meta.get("avg_logprob", 0.0) < -0.68
                        or _last_stt_meta.get("no_speech_prob", 0.0) > 0.40
                    )
                ):
                    print(f"Ignored low-confidence short noise in Call Mode: {command!r}")
                    flush_mic(mic_stream)
                    ui_status(window, "Listening (Live Call)...")
                    continue

                if command and _is_tts_echo(command, interrupted=was_barge_in):
                    print(f"Ignored TTS echo: {command!r}")
                    flush_mic(mic_stream)
                    ui_status(window, "Dictating (Human Speed)..." if typing_mode_on() else (
                        "Listening (Live Call)..." if call_mode_on() else "Listening..."
                    ))
                    continue

                if not command:
                    # Audio was recorded but Whisper found nothing useful.
                    if call_mode_on() and not typing_mode_on():
                        ui_status(window, "Listening (Live Call)...")
                        continue
                    if retry_count < VOICE_RETRY_MAX:
                        retry_count += 1
                        print(f"Empty transcription — retry {retry_count}/{VOICE_RETRY_MAX}")
                        ui_status(window, "Dictating (Human Speed)..." if typing_mode_on() else "Listening...")
                        continue
                    retry_count = 0
                    idle_chunks += 1
                    if not typing_mode_on():
                        respond(window, "I heard you, but couldn't catch the words clearly. Please say that again.", "Listening...", log=False)
                    if idle_chunks > (15 if typing_mode_on() else 6):
                        if typing_mode_on():
                            set_typing_mode(False)
                        ui_message(window, "jarvis", "Going to sleep. Say Hey Jarvis to wake me.")
                        speak("Going to sleep. Say Hey Jarvis to wake me.")
                        break
                    continue

                # Got a valid transcription — reset all counters
                retry_count = 0
                idle_chunks = 0

                norm_cmd = normalize(command)
                # Full shutdown (kills the process)
                if _is_jarvis_exit(norm_cmd):
                    speak("Shutting down. Goodbye.")
                    import os as _os
                    _os._exit(0)
                if _CALL_OFF_RE.match(norm_cmd or ""):
                    set_call_mode(False)
                    respond(window, "Call ended. Standing by.", "Standby")
                    break
                # When dictating, let 'stop typing' / 'stop' cleanly exit typing mode first
                if typing_mode_on() and (norm_cmd in TYPING_OFF_PHRASES or norm_cmd in STOP_PHRASES or is_end_session(norm_cmd)):
                    set_typing_mode(False)
                    respond(window, "Typing mode off.", "Standby", log=False)
                    if norm_cmd in STOP_PHRASES or is_end_session(norm_cmd):
                        break
                    ui_status(window, "Listening for next command...")
                    continue
                # In Live Call mode, bare "stop" just keeps listening after barge-in; "end call" exits call mode
                if call_mode_on() and not typing_mode_on() and norm_cmd in STOP_PHRASES:
                    voice_manager.stop_speech()
                    ui_status(window, "Listening (Live Call)...")
                    continue
                # End session (goes back to wake-word standby)
                if not typing_mode_on() and (norm_cmd in STOP_PHRASES or is_end_session(norm_cmd)):
                    ui_message(window, "jarvis", "Standing by. Say Hey Jarvis when you need me.")
                    speak("Standing by. Say Hey Jarvis when you need me.")
                    break

                barge_stop, barge_thread, barge_res = _start_barge_in_watcher(mic_stream, noise_est)
                try:
                    process_command(command, window)
                finally:
                    barge_stop.set()
                    barge_thread.join(timeout=0.35)
                if barge_res.get("frames"):
                    seed_frames = barge_res["frames"]
                else:
                    if not typing_mode_on():
                        time.sleep(TTS_COOLDOWN)
                    flush_mic(mic_stream)
                ui_status(
                    window,
                    "Dictating (Human Speed)..." if typing_mode_on() else (
                        "Listening (Live Call)..." if call_mode_on() else "Listening for next command..."
                    ),
                )

            if _CHAT_TURN_ACTIVE.is_set():
                flush_mic(mic_stream)
                _VOICE_SESSION.set_state("idle")
                continue

            # Clear the wake-word model's internal buffer and stale mic audio so
            # the tail of the session can't immediately re-trigger it.
            if hasattr(oww_model, "reset"):
                oww_model.reset()
            _VOICE_SESSION.reset_wake_envelope()
            flush_mic(mic_stream)
            _VOICE_SESSION.set_state("idle")
            ui_status(window, "Standby")

        except Exception as e:
            print(f"Backend loop error: {e}")
            ui_status(window, "Error - recovering")
            time.sleep(1)


if __name__ == "__main__":
    bootstrap_memory()                      # reload past conversations, facts and actions
    window = webview.create_window(
        "JARVIS AI Control Center",
        html=HTML_GUI,
        js_api=Api(),
        width=1100,
        height=760,
        background_color="#040302",
    )
    WINDOW = window

    backend_thread = threading.Thread(target=run_jarvis_backend, args=(window,), daemon=True)
    backend_thread.start()
    webview.start()
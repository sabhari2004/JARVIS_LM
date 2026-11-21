"""
voice_manager.py
Multi-Voice Offline Speech Engine for JARVIS Multi-Persona Platform.
Maps distinct local Piper ONNX voice profiles to each persona.
"""

import os
import sys
import shutil
import subprocess
import threading
from typing import Dict, Optional, Tuple, Any

import persona_manager

VOICE_SEARCH_DIRS = [
    os.path.expanduser("~/.jarvis/voices"),
    "/home/sabhari/JARVIS/.jarvis/voices",
    "/home/sabhari/JARVIS",
]

# Canonical filenames for voices
VOICE_FILE_CANDIDATES = {
    "ryan": ["en_US-ryan-low.onnx", "en_US-ryan-medium.onnx"],
    "libritts": ["en_US-libritts_r-medium.onnx", "en_US-libritts_r-low.onnx"],
    "lessac": ["en_US-lessac-low.onnx", "en_US-lessac-medium.onnx"],
    "joe": ["en_US-joe-medium.onnx", "en_US-joe-low.onnx"],
    "kusal": ["en_US-kusal-medium.onnx", "en_US-kusal-low.onnx"],
}

_piper_path: Optional[str] = None
_current_play_proc: Optional[subprocess.Popen] = None
_speech_lock = threading.RLock()


def find_piper_binary() -> Optional[str]:
    """Locate piper binary in venv or system PATH."""
    global _piper_path
    if _piper_path and os.path.exists(_piper_path):
        return _piper_path

    # Check active python environment bin directory
    venv_piper = os.path.join(os.path.dirname(os.path.abspath(sys.executable)), "piper")
    if os.path.exists(venv_piper) and os.access(venv_piper, os.X_OK):
        _piper_path = venv_piper
        return _piper_path

    # Check project venv explicitly
    proj_venv_piper = "/home/sabhari/JARVIS/venv/bin/piper"
    if os.path.exists(proj_venv_piper) and os.access(proj_venv_piper, os.X_OK):
        _piper_path = proj_venv_piper
        return _piper_path

    # Check system PATH
    sys_piper = shutil.which("piper")
    if sys_piper:
        _piper_path = sys_piper
        return _piper_path

    return None


def resolve_voice_paths(voice_id: str) -> Tuple[Optional[str], Optional[str]]:
    """Return (onnx_path, json_path) for given voice_id."""
    candidates = VOICE_FILE_CANDIDATES.get(voice_id.lower(), [f"{voice_id}.onnx"])
    for d in VOICE_SEARCH_DIRS:
        if not os.path.exists(d):
            continue
        for c in candidates:
            onnx = os.path.join(d, c)
            cfg = onnx + ".json"
            if os.path.exists(onnx) and os.path.exists(cfg):
                return onnx, cfg
            if os.path.exists(onnx):
                return onnx, None
    return None, None


def is_voice_available(voice_id: str) -> bool:
    """Check if voice model files exist locally."""
    onnx, _ = resolve_voice_paths(voice_id)
    return onnx is not None


def stop_speech() -> None:
    """Terminate any ongoing audio playback."""
    global _current_play_proc
    with _speech_lock:
        if _current_play_proc and _current_play_proc.poll() is None:
            try:
                _current_play_proc.terminate()
            except Exception:
                pass
            _current_play_proc = None


def synthesize_and_play(
    text: str,
    persona_id: str = "jarvis",
    wav_path: str = "/tmp/jarvis_response.wav",
    blocking: bool = True
) -> bool:
    """
    Synthesize text using the persona's configured voice profile and play it via aplay.
    Falls back gracefully to espeak-ng if Piper or voice files are missing.
    """
    global _current_play_proc
    clean_text = text.strip()
    if not clean_text:
        return True

    p = persona_manager.get_persona(persona_id)
    voice_id = p.voice_id if p else "ryan"
    length_scale = p.voice_length_scale if p else 1.0
    noise_scale = p.voice_noise_scale if p else 0.667

    piper = find_piper_binary()
    onnx, cfg = resolve_voice_paths(voice_id)

    stop_speech()

    # Piper path
    if piper and onnx:
        cmd = [piper, "--model", onnx, "--output_file", wav_path]
        if cfg:
            cmd.extend(["--config", cfg])
        if length_scale != 1.0:
            cmd.extend(["--length_scale", str(length_scale)])
        if noise_scale != 0.667:
            cmd.extend(["--noise_scale", str(noise_scale)])

        try:
            p_synth = subprocess.run(
                cmd,
                input=clean_text,
                text=True,
                capture_output=True,
                timeout=20
            )
            if p_synth.returncode == 0 and os.path.exists(wav_path):
                with _speech_lock:
                    _current_play_proc = subprocess.Popen(
                        ["aplay", "-q", wav_path],
                        stderr=subprocess.DEVNULL
                    )
                if blocking:
                    _current_play_proc.wait()
                return True
        except Exception as e:
            print(f"[VoiceManager] Piper synthesis failed ({e}); attempting fallback")

    # Fallback to espeak-ng if Piper failed
    espeak = shutil.which("espeak-ng") or shutil.which("espeak")
    if espeak:
        try:
            gender_voice = "en-us+f3" if voice_id in ("libritts", "lessac") else "en-us+m3"
            with _speech_lock:
                _current_play_proc = subprocess.Popen(
                    [espeak, "-v", gender_voice, "-s", "150", clean_text],
                    stderr=subprocess.DEVNULL
                )
            if blocking:
                _current_play_proc.wait()
            return True
        except Exception as e:
            print(f"[VoiceManager] espeak fallback failed: {e}")

    return False


def list_available_voices() -> Dict[str, Dict[str, Any]]:
    """Return dictionary of local voice availability across all personas."""
    result = {}
    for vid, cand_list in VOICE_FILE_CANDIDATES.items():
        onnx, cfg = resolve_voice_paths(vid)
        result[vid] = {
            "installed": onnx is not None,
            "onnx_path": onnx,
            "config_path": cfg,
            "piper_installed": find_piper_binary() is not None
        }
    return result

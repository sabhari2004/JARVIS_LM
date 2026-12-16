"""
voice_id.py
Local Speaker Verification (OpenUltron-inspired Voiceprint Guard).

Uses WeSpeaker ResNet34-LM ONNX (VoxCeleb) with pure NumPy Kaldi-style 80-band
log-mel filterbanks + onnxruntime CPU inference so JARVIS can answer only its
enrolled owner and ignore background TV, videos, strangers, or speaker echo.

When no voiceprint is enrolled yet (default), all voices are allowed through
so JARVIS works immediately out of the box. Say "learn my voice" to enroll or
"forget my voice" to reset.
"""

from __future__ import annotations

import hashlib
import logging
import os
from functools import lru_cache
from pathlib import Path
from typing import List, Optional

import numpy as np
import persona_manager

log = logging.getLogger("jarvis.voice_id")

VOICEID_DIR = Path(persona_manager.get_config_dir()) / "voiceid"
MODEL_PATH = VOICEID_DIR / "voxceleb_resnet34_LM.onnx"
VOICEPRINT_PATH = VOICEID_DIR / "owner.npy"

THRESHOLD = float(os.environ.get("JARVIS_VOICE_ID", "0.30"))
MIN_SECONDS = 0.8
SR = 16000

ENROLL_LINES = [
    "Jarvis, what is the weather like today?",
    "Jarvis, open Firefox and check my workspace.",
    "Jarvis, remind me to take a break in ten minutes.",
]

MODEL_URL = (
    "https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34-LM"
    "/resolve/main/voxceleb_resnet34_LM.onnx"
)
MODEL_SHA256 = "7bb2f06e9df17cdf1ef14ee8a15ab08ed28e8d0ef5054ee135741560df2ec068"


@lru_cache(maxsize=1)
def _mel_bank() -> np.ndarray:
    """Kaldi's 80 triangular mel filters over 256 FFT bins (20 Hz to 8 kHz)."""
    def mel(f: np.ndarray | float) -> np.ndarray:
        return 1127.0 * np.log(1.0 + np.asarray(f) / 700.0)

    edges = np.linspace(mel(20.0), mel(SR / 2.0), 82)
    bins = mel(np.arange(256) * SR / 512.0)
    lo, mid, hi = edges[:-2, None], edges[1:-1, None], edges[2:, None]
    up = (bins - lo) / (mid - lo)
    down = (hi - bins) / (hi - mid)
    return np.maximum(0.0, np.minimum(up, down))


def fbank(audio: np.ndarray) -> np.ndarray:
    """Compute (frames, 80) mean-normalized log-mel filterbanks matching Kaldi/WeSpeaker."""
    arr = np.asarray(audio, dtype=np.float64).ravel()
    if len(arr) < 400:
        arr = np.pad(arr, (0, 400 - len(arr)))
    x = arr * 32768.0
    n = 1 + (len(x) - 400) // 160
    frames = x[np.arange(400)[None, :] + 160 * np.arange(n)[:, None]].copy()
    frames -= frames.mean(axis=1, keepdims=True)
    frames[:, 1:] -= 0.97 * frames[:, :-1].copy()
    frames[:, 0] *= 0.03
    window = (0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(400) / 399.0)) ** 0.85
    power = np.abs(np.fft.rfft(frames * window, 512)) ** 2
    feats = np.log(np.maximum(power[:, :256] @ _mel_bank().T, 1.19e-7))
    return (feats - feats.mean(axis=0)).astype(np.float32)


def ensure_model(allow_download: bool = False) -> bool:
    """Verify speaker embedding ONNX model exists locally (optional verified download)."""
    if MODEL_PATH.exists():
        return True
    if not allow_download:
        return False
    import requests

    try:
        VOICEID_DIR.mkdir(parents=True, exist_ok=True)
        tmp = MODEL_PATH.with_suffix(".part")
        with requests.get(MODEL_URL, stream=True, timeout=120) as r:
            r.raise_for_status()
            with open(tmp, "wb") as f:
                for chunk in r.iter_content(chunk_size=64 * 1024):
                    if chunk:
                        f.write(chunk)
        digest = hashlib.sha256(tmp.read_bytes()).hexdigest()
        if digest != MODEL_SHA256:
            tmp.unlink(missing_ok=True)
            log.warning("Speaker verification model SHA256 mismatch")
            return False
        tmp.replace(MODEL_PATH)
        return True
    except Exception as exc:
        log.warning("Speaker verification model download failed: %s", exc)
        return False


@lru_cache(maxsize=1)
def _session():
    import onnxruntime as ort

    return ort.InferenceSession(str(MODEL_PATH), providers=["CPUExecutionProvider"])


def embed(audio: np.ndarray) -> np.ndarray:
    """Compute unit-normalized 256-dim speaker embedding for 16 kHz float audio."""
    out = _session().run(None, {"feats": fbank(audio)[None]})[0][0]
    norm = float(np.linalg.norm(out)) or 1.0
    return (out / norm).astype(np.float32)


def enroll(clips: List[np.ndarray]) -> bool:
    """Enroll the owner's voiceprint from multiple spoken clips."""
    if not clips:
        return False
    embs = [embed(c) for c in clips]
    mean = np.mean(embs, axis=0)
    norm = float(np.linalg.norm(mean)) or 1.0
    VOICEID_DIR.mkdir(parents=True, exist_ok=True)
    np.save(VOICEPRINT_PATH, (mean / norm).astype(np.float32))
    _owner.cache_clear()
    return True


def forget() -> bool:
    """Delete enrolled voiceprint so JARVIS answers everyone again."""
    had = VOICEPRINT_PATH.exists()
    VOICEPRINT_PATH.unlink(missing_ok=True)
    _owner.cache_clear()
    return had


@lru_cache(maxsize=1)
def _owner() -> Optional[np.ndarray]:
    return np.load(VOICEPRINT_PATH) if VOICEPRINT_PATH.exists() else None


def active() -> bool:
    return MODEL_PATH.exists() and _owner() is not None


def score(audio: np.ndarray) -> Optional[float]:
    """Cosine similarity to the enrolled owner (-1..1), or None if disabled/too short."""
    if not active() or audio is None or len(audio) < int(MIN_SECONDS * SR):
        return None
    owner_vec = _owner()
    if owner_vec is None:
        return None
    return float(embed(audio) @ owner_vec)


def is_owner(audio: np.ndarray) -> bool:
    """Return True if voice ID is off or utterance matches enrolled owner."""
    try:
        s = score(audio)
    except Exception as exc:
        log.warning("Voice ID check skipped (%s)", exc)
        return True
    if s is not None:
        log.info("Voice ID similarity=%.2f (threshold=%.2f)", s, THRESHOLD)
    return s is None or s >= THRESHOLD

"""
voice_session.py
OpenJarvis-inspired modular VoiceSession and FasterWhisperBackend.

Applies key patterns from open-jarvis/OpenJarvis:
- FasterWhisperBackend: CTranslate2 compute-type auto-resolution, signature-checked
  hotwords + vad_filter pairing, and RAM/VRAM-guarded fast CPU model selection.
- VoiceSession: thread-safe singleton lifecycle with background model warm-up so
  the first voice turn avoids cold-start lag, plus smooth EMA microphone wake gain.
"""

from __future__ import annotations

import ctypes
import logging
import os
import tempfile
import threading
import wave
from inspect import signature
from typing import Any, Callable, Optional

import numpy as np

try:
    from faster_whisper import WhisperModel
except ImportError:
    WhisperModel = None  # type: ignore[assignment, misc]

try:
    import ctranslate2
except ImportError:
    ctranslate2 = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)


class WakeEnvelopeTracker:
    """Slow-adapting EMA gain normalizer for wake-word detection.

    Unlike instantaneous per-chunk AGC (which boosts inter-syllable silences and
    flattens speech envelopes), this tracks speaking level slowly across turns so
    temporal contrast across 80ms openWakeWord frames remains intact.
    """

    def __init__(self, target_rms: float = 2200.0, noise_floor: float = 45.0, max_gain: float = 3.5) -> None:
        self._target_rms = float(target_rms)
        self._noise_floor = float(noise_floor)
        self._max_gain = float(max_gain)
        self._ema_speech_rms = 0.0
        self._gain = 1.0

    def process(self, audio_int16: Any) -> Any:
        if audio_int16 is None or len(audio_int16) == 0:
            return audio_int16
        arr = np.asarray(audio_int16, dtype=np.float32)
        rms = float(np.sqrt(np.mean(arr ** 2)))
        if rms < self._noise_floor:
            return audio_int16

        # Smoothly update speech RMS estimate (~20% blend only during speech)
        if rms >= max(self._noise_floor * 2.0, 90.0):
            if self._ema_speech_rms <= 0.0:
                self._ema_speech_rms = rms
            else:
                self._ema_speech_rms = 0.85 * self._ema_speech_rms + 0.15 * rms
            desired = min(self._max_gain, max(1.0, self._target_rms / max(self._ema_speech_rms, 1.0)))
            self._gain = 0.85 * self._gain + 0.15 * desired

        peak = float(np.max(np.abs(arr)))
        if self._gain <= 1.05 or peak * self._gain >= 32000.0:
            eff_gain = min(self._gain, 32000.0 / max(peak, 1.0)) if self._gain > 1.0 else 1.0
        else:
            eff_gain = self._gain
        if eff_gain <= 1.02:
            return audio_int16
        return np.clip(arr * eff_gain, -32767.0, 32767.0).astype(np.int16)

    def reset(self) -> None:
        self._ema_speech_rms = 0.0
        self._gain = 1.0


_CUDA_PRELOADED = False


def preload_cuda_libs() -> bool:
    """Preload system/Ollama CUDA 12 cuBLAS shared libraries so CTranslate2/faster-whisper
    can run on NVIDIA GPUs (e.g. RTX 3050) without requiring external LD_LIBRARY_PATH."""
    global _CUDA_PRELOADED
    if _CUDA_PRELOADED:
        return True
    search_dirs = (
        "/usr/lib/ollama/cuda_v12",
        "/usr/local/lib/ollama/cuda_v12",
        "/usr/local/cuda/lib64",
    )
    loaded_any = False
    for d in search_dirs:
        if not os.path.isdir(d):
            continue
        for lib in ("libcudart.so.12", "libcublasLt.so.12", "libcublas.so.12"):
            p = os.path.join(d, lib)
            if os.path.exists(p):
                try:
                    ctypes.CDLL(p, mode=ctypes.RTLD_GLOBAL)
                    loaded_any = True
                except OSError:
                    pass
    _CUDA_PRELOADED = loaded_any
    return loaded_any


class FasterWhisperBackend:
    """CTranslate2 / faster-whisper backend modeled after OpenJarvis's FasterWhisperBackend."""

    backend_id = "faster-whisper"
    supports_hotwords = True

    def __init__(
        self,
        model_size: str = "base",
        device: str = "cpu",
        compute_type: str = "int8",
        cpu_threads: int = 6,
    ) -> None:
        self._model_size = model_size
        self._device = device
        self._compute_type = compute_type
        self._cpu_threads = max(1, int(cpu_threads))
        self._model: Optional[Any] = None
        self._lock = threading.RLock()
        self._last_error: Optional[str] = None

    def _resolve_compute_type(self) -> str:
        """Pick a CTranslate2 compute type supported by the configured device."""
        if self._device == "cuda":
            preload_cuda_libs()
        if ctranslate2 is None or self._device == "auto":
            return self._compute_type
        try:
            supported = set(ctranslate2.get_supported_compute_types(self._device))
        except Exception:
            return self._compute_type

        if self._device == "cuda" and self._compute_type == "int8" and "int8_float16" in supported:
            return "int8_float16"
        if self._compute_type in supported:
            return self._compute_type

        prefs = (
            ("int8_float16", "float16", "int8", "float32")
            if self._device == "cuda"
            else ("int8", "int8_float32", "float32", "int16")
        )
        return next((p for p in prefs if p in supported), self._compute_type)

    def ensure_model(self) -> Any:
        with self._lock:
            if self._model is not None:
                return self._model
            if WhisperModel is None:
                self._last_error = "faster-whisper is not installed."
                raise ImportError(self._last_error)

            if self._device in ("cuda", "auto"):
                preload_cuda_libs()
            resolved_type = self._resolve_compute_type()
            kwargs: dict[str, Any] = {
                "device": self._device,
                "compute_type": resolved_type,
            }
            if self._device in ("cpu", "auto"):
                kwargs["cpu_threads"] = self._cpu_threads
            self._model = WhisperModel(self._model_size, **kwargs)
            self._last_error = None
            return self._model

    def warm_up(self, sample_rate: int = 16000) -> bool:
        """Load weights and run a short 0.5s warm-up pass in background."""
        try:
            model = self.ensure_model()
            silence = np.zeros(sample_rate // 2, dtype=np.float32)
            list(model.transcribe(silence, beam_size=1, best_of=1)[0])
            return True
        except Exception as exc:
            self._last_error = str(exc)
            logger.debug("Whisper warm-up failed: %s", exc)
            return False

    def transcribe(
        self,
        audio_input: Any,
        *,
        language: Optional[str] = None,
        beam_size: int = 1,
        hotwords: Optional[str] = None,
        initial_prompt: Optional[str] = None,
        vad_parameters: Optional[dict[str, Any]] = None,
        no_speech_threshold: float = 0.6,
        log_prob_threshold: float = -1.0,
        compression_ratio_threshold: float = 2.4,
    ) -> list[Any]:
        """Transcribe waveform or audio bytes/path cleanly, pairing hotwords with vad_filter."""
        model = self.ensure_model()
        kwargs: dict[str, Any] = {
            "language": language,
            "task": "transcribe",
            "beam_size": max(1, int(beam_size)),
            "best_of": 1,
            "vad_filter": True,
            "vad_parameters": vad_parameters or {"threshold": 0.4, "min_silence_duration_ms": 420, "speech_pad_ms": 160},
            "condition_on_previous_text": False,
            "no_speech_threshold": no_speech_threshold,
            "log_prob_threshold": log_prob_threshold,
            "compression_ratio_threshold": compression_ratio_threshold,
        }
        if initial_prompt:
            kwargs["initial_prompt"] = initial_prompt
        if hotwords and "hotwords" in signature(model.transcribe).parameters:
            kwargs["hotwords"] = hotwords

        if isinstance(audio_input, (bytes, bytearray)):
            tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
            try:
                with tmp:
                    tmp.write(audio_input)
                segments_iter, _ = model.transcribe(tmp.name, **kwargs)
                return list(segments_iter)
            finally:
                try:
                    os.unlink(tmp.name)
                except OSError:
                    pass

        try:
            segments_iter, _ = model.transcribe(audio_input, **kwargs)
            return list(segments_iter)
        except TypeError as exc:
            if "hotwords" in str(exc):
                kwargs.pop("hotwords", None)
                segments_iter, _ = model.transcribe(audio_input, **kwargs)
                return list(segments_iter)
            raise


class VoiceSession:
    """Thread-safe voice lifecycle coordinator inspired by OpenJarvis VoiceSession."""

    def __init__(self, guardrail_fn: Optional[Callable[[], dict[str, Any]]] = None) -> None:
        self._guardrail_fn = guardrail_fn
        self._stt_lock = threading.RLock()
        self._stt_backend: Optional[FasterWhisperBackend] = None
        self._wake_tracker = WakeEnvelopeTracker()
        self._state = "idle"

    @property
    def state(self) -> str:
        return self._state

    def set_state(self, state: str) -> str:
        self._state = state
        return self._state

    def resolve_runtime_stt_profile(
        self,
        configured_model: str,
        configured_device: str,
        configured_compute: str,
        configured_threads: int,
        configured_beam: int,
    ) -> dict[str, Any]:
        """Choose model/threads/beam tuned to live RAM & VRAM pressure without breaking explicit overrides."""
        guard = self._guardrail_fn() if self._guardrail_fn else {"pressure": "normal", "allow_gpu_whisper": False, "whisper_profile": {"cpu_threads": configured_threads}}
        pressure = guard.get("pressure", "normal")
        vram_free = (guard.get("snapshot") or {}).get("vram_free_mb")
        explicit_model = "JARVIS_WHISPER_MODEL" in os.environ
        explicit_beam = "JARVIS_WHISPER_BEAM" in os.environ

        explicit_device = "JARVIS_DEVICE" in os.environ
        eff_device = configured_device
        if not explicit_device and guard.get("allow_gpu_whisper", False):
            eff_device = "cuda"
        elif eff_device in ("auto", "cuda") and not guard.get("allow_gpu_whisper", False):
            eff_device = "cpu"

        eff_model = configured_model
        # Keep multilingual 'small' on CUDA GPU when allow_gpu_whisper is True (~950MB VRAM, ~124ms);
        # only step down to 'base' on CPU or under critical pressure so CPU latency never stalls.
        if not explicit_model and configured_model == "small" and (
            pressure == "critical" or (eff_device == "cpu" and (pressure != "normal" or (vram_free is not None and vram_free < 2400.0)))
        ):
            eff_model = "base"

        eff_compute = configured_compute
        if eff_device == "cuda" and "JARVIS_WHISPER_COMPUTE" not in os.environ:
            eff_compute = "int8_float16"

        if pressure == "critical":
            eff_threads = guard.get("whisper_profile", {}).get("cpu_threads", 4)
        else:
            eff_threads = max(int(configured_threads), min(8, os.cpu_count() or 6))

        eff_beam = int(configured_beam)
        if not explicit_beam:
            if eff_device == "cuda" and eff_model == "small" and pressure != "critical":
                eff_beam = max(2, eff_beam)
            elif eff_device == "cuda" or pressure != "normal":
                eff_beam = 1

        return {
            "model": eff_model,
            "device": eff_device,
            "compute_type": eff_compute,
            "cpu_threads": eff_threads,
            "beam_size": eff_beam,
            "pressure": pressure,
        }

    def get_stt_backend(
        self,
        *,
        model_size: str = "base",
        device: str = "cpu",
        compute_type: str = "int8",
        cpu_threads: int = 6,
    ) -> FasterWhisperBackend:
        with self._stt_lock:
            if (
                self._stt_backend is None
                or self._stt_backend._model_size != model_size
                or self._stt_backend._device != device
            ):
                self._stt_backend = FasterWhisperBackend(
                    model_size=model_size,
                    device=device,
                    compute_type=compute_type,
                    cpu_threads=cpu_threads,
                )
            return self._stt_backend

    def prepare_wake_chunk(self, audio_int16: Any) -> Any:
        return self._wake_tracker.process(audio_int16)

    def reset_wake_envelope(self) -> None:
        self._wake_tracker.reset()

    def warm_up_async(
        self,
        backend: FasterWhisperBackend,
        tts_warmup_fn: Optional[Callable[[], Any]] = None,
    ) -> threading.Thread:
        """Warm up STT and TTS in background threads so the first spoken command has zero cold lag."""
        def _worker() -> None:
            with self._stt_lock:
                backend.warm_up()
            if callable(tts_warmup_fn):
                try:
                    tts_warmup_fn()
                except Exception:
                    pass

        t = threading.Thread(target=_worker, name="voice-session-warmup", daemon=True)
        t.start()
        return t

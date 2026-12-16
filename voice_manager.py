"""
voice_manager.py
Multi-Voice Offline Speech Engine for JARVIS Multi-Persona Platform.
Maps distinct local Piper ONNX voice profiles to each persona.
"""

import os
import re
import sys
import glob
import queue
import shutil
import subprocess
import threading
from typing import Dict, Optional, Tuple, Any, List

import persona_manager
import network_permission

VOICE_SEARCH_DIRS = [
    os.path.expanduser("~/.jarvis/voices"),
    "/home/sabhari/JARVIS/.jarvis/voices",
    "/home/sabhari/JARVIS",
]

# Canonical filenames for voices (medium/high quality preferred over low quality)
VOICE_FILE_CANDIDATES = {
    "libritts": [
        "en_US-libritts-medium.onnx",
        "en_US-libritts_r-medium.onnx",
        "en_US-libritts-low.onnx",
        "en_US-libritts_r-low.onnx",
    ],
    "lessac": [
        "en_US-lessac-high.onnx",
        "en_US-lessac-medium.onnx",
        "en_US-lessac-low.onnx",
    ],
    "ryan": [
        "en_US-ryan-high.onnx",
        "en_US-ryan-medium.onnx",
        "en_US-ryan-low.onnx",
    ],
    "joe": [
        "en_US-joe-medium.onnx",
        "en_US-joe-low.onnx",
    ],
    "kusal": [
        "en_US-kusal-medium.onnx",
        "en_US-kusal-low.onnx",
    ],
    "tamil": [
        "ta_IN-vaani-medium.onnx",
        "ta_IN-medium.onnx",
        "ta_IN-vaani-low.onnx",
        "ta_IN-low.onnx",
        "tamil.onnx",
    ],
}

DEFAULT_SENTENCE_SILENCE = float(os.environ.get("JARVIS_TTS_SENTENCE_SILENCE", "0.20"))
DEFAULT_NOISE_SCALE = float(os.environ.get("JARVIS_TTS_NOISE_SCALE", "0.667"))
DEFAULT_NOISE_W = float(os.environ.get("JARVIS_TTS_NOISE_W", "0.8"))
DEFAULT_LENGTH_SCALE = float(os.environ.get("JARVIS_TTS_LENGTH_SCALE", "1.0"))

_LANGUAGE_NAMES = {
    "en": "English",
    "ta": "Tamil",
    "hi": "Hindi",
    "ml": "Malayalam",
    "te": "Telugu",
    "kn": "Kannada",
    "bn": "Bengali",
    "gu": "Gujarati",
    "mr": "Marathi",
    "pa": "Punjabi",
    "ar": "Arabic",
    "ja": "Japanese",
    "ko": "Korean",
    "zh": "Chinese",
    "ru": "Russian",
    "es": "Spanish",
    "fr": "French",
    "de": "German",
    "pt": "Portuguese",
    "it": "Italian",
}

_LATIN_LANG_HINTS = {
    "es": {"hola", "gracias", "buenos", "buenas", "como", "estas", "que", "por", "favor", "donde", "esta", "necesito", "puedes", "espanol"},
    "fr": {"bonjour", "bonsoir", "merci", "comment", "allez", "vous", "avec", "pour", "etre", "pouvez", "francais", "salut"},
    "de": {"hallo", "guten", "morgen", "danke", "bitte", "wie", "geht", "kannst", "ich", "nicht", "deutsch", "warum"},
    "pt": {"ola", "obrigado", "obrigada", "bom", "dia", "como", "voce", "esta", "por", "favor", "portugues"},
    "it": {"ciao", "grazie", "buongiorno", "come", "stai", "per", "favore", "dove", "posso", "italiano"},
}

_active_tts_lang = {"lang": None}


def set_active_tts_language(lang_code: Optional[str]) -> Optional[str]:
    """Set the active preferred TTS language (e.g. 'ta', 'hi', 'es', 'en', or None)."""
    code = (lang_code or "").strip().lower()[:2] or None
    _active_tts_lang["lang"] = code
    return code


def get_active_tts_language() -> Optional[str]:
    return _active_tts_lang.get("lang")


def is_tamil_speech_enabled() -> bool:
    """Return False when JARVIS_TAMIL_SPEECH=0/false/off to suppress unnatural Tamil TTS."""
    val = os.environ.get("JARVIS_TAMIL_SPEECH", "1").strip().lower()
    return val not in ("0", "false", "no", "off")


def has_tamil_script(text: str) -> bool:
    return any("\u0B80" <= ch <= "\u0BFF" for ch in (text or ""))

_SENTENCE_SPLIT_RE = re.compile(r"(.+?[.!?\u2026])(?:\s+|$)", re.S)

_piper_path: Optional[str] = None
_current_play_proc: Optional[subprocess.Popen] = None
_current_synth_proc: Optional[subprocess.Popen] = None
_speech_lock = threading.RLock()
_speech_gen: int = 0
_active_streamer: Optional["SpeechStreamer"] = None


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
    """Return (onnx_path, json_path) for given voice_id, preferring medium/high-quality
    models across all search directories before falling back to low-quality models."""
    vid = (voice_id or "libritts").lower().strip()
    if vid in ("libritts_r", "default"):
        vid = "libritts"
    candidates = VOICE_FILE_CANDIDATES.get(
        vid,
        [f"{vid}-medium.onnx", f"en_US-{vid}-medium.onnx", f"{vid}.onnx", f"en_US-{vid}-low.onnx"],
    )
    for c in candidates:
        for d in VOICE_SEARCH_DIRS:
            if not os.path.exists(d):
                continue
            onnx = os.path.join(d, c)
            cfg = onnx + ".json"
            if os.path.exists(onnx) and os.path.exists(cfg):
                return onnx, cfg
            if os.path.exists(onnx):
                return onnx, None
    return None, None


def resolve_tamil_voice_paths() -> Tuple[Optional[str], Optional[str]]:
    """Locate a configured Tamil Piper/neural ONNX voice model if installed locally."""
    env_model = os.environ.get("JARVIS_TAMIL_VOICE", "").strip()
    if env_model:
        expanded = os.path.expanduser(env_model)
        if os.path.isfile(expanded):
            cfg = expanded + ".json"
            return expanded, (cfg if os.path.isfile(cfg) else None)
        for d in VOICE_SEARCH_DIRS:
            cand = os.path.join(d, env_model if env_model.endswith(".onnx") else f"{env_model}.onnx")
            if os.path.isfile(cand):
                cfg = cand + ".json"
                return cand, (cfg if os.path.isfile(cfg) else None)

    onnx, cfg = resolve_voice_paths("tamil")
    if onnx:
        return onnx, cfg

    for d in VOICE_SEARCH_DIRS:
        if not os.path.isdir(d):
            continue
        for pat in ("ta_*.onnx", "*tamil*.onnx"):
            matches = sorted(glob.glob(os.path.join(d, pat)))
            if matches:
                chosen = matches[0]
                c_cfg = chosen + ".json"
                return chosen, (c_cfg if os.path.isfile(c_cfg) else None)
    return None, None


def is_voice_available(voice_id: str) -> bool:
    """Check if voice model files exist locally."""
    onnx, _ = resolve_voice_paths(voice_id)
    return onnx is not None


def sanitize_spoken_text(text: str) -> str:
    """Clean markdown, URLs, and stiff symbols/punctuation so Piper speaks smoothly."""
    cleaned = text or ""
    # Convert markdown links [label](url) -> label; strip bare URLs
    cleaned = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", cleaned)
    cleaned = re.sub(r"https?://\S+", "", cleaned)
    # Strip markdown formatting, code fences, bullet prefixes
    cleaned = re.sub(r"```[\s\S]*?```", " ", cleaned)
    cleaned = re.sub(r"(?m)^\s*(?:[-*•]+|\d+[.)])\s+", "", cleaned)
    cleaned = re.sub(r"[*_`#~^|\\<>]", "", cleaned)
    cleaned = re.sub(r"[\[\]{}()]", " ", cleaned)
    # Turn dashes, colons, semicolons, slashes, and ellipses into natural breath pauses
    cleaned = re.sub(r"\s*[—–]+\s*|\s+--\s+", ", ", cleaned)
    cleaned = re.sub(r"\.{3,}|…", ".", cleaned)
    cleaned = re.sub(r"\s*[:;]\s*", ", ", cleaned)
    cleaned = re.sub(r"\s+/\s+", " or ", cleaned)
    cleaned = re.sub(r'["“”„«»]', "", cleaned)
    # Collapse repeated sentence punctuation (e.g. "!!" -> "!", "??" -> "?")
    cleaned = re.sub(r"([!?.,])\1+", r"\1", cleaned)
    # Replace newlines with brief pauses if line didn't end in punctuation
    cleaned = re.sub(r"(?<![.!?,])\n+", ". ", cleaned)
    cleaned = re.sub(r"\n+", " ", cleaned)
    return " ".join(cleaned.split())


_TAMIL_VOWELS = {
    "அ": "a", "ஆ": "aa", "இ": "i", "ஈ": "ee", "உ": "u", "ஊ": "oo",
    "எ": "e", "ஏ": "ae", "ஐ": "ai", "ஒ": "o", "ஓ": "oo", "ஔ": "au", "ஃ": "h",
}
_TAMIL_CONSONANTS = {
    "க": "k", "ங": "ng", "ச": "ch", "ஜ": "j", "ஞ": "nj", "ட": "t", "ண": "n",
    "த": "th", "ந": "n", "ன": "n", "ப": "p", "ம": "m", "ய": "y", "ர": "r",
    "ற": "r", "ல": "l", "ள": "l", "ழ": "zh", "வ": "v", "ஷ": "sh", "ஸ": "s",
    "ஹ": "h",
}
_TAMIL_MATRAS = {
    "ா": "aa", "ி": "i", "ீ": "ee", "ு": "u", "ூ": "oo",
    "ெ": "e", "ே": "ae", "ை": "ai", "ொ": "o", "ோ": "oo", "ௌ": "au", "்": "",
}
_TANGLISH_PHONETIC_MAP = {
    "vanakkam": "vanakkam",
    "epdi": "epdee",
    "eppadi": "eppadee",
    "irukka": "irukkaa",
    "irukken": "irukkayn",
    "irukku": "irukkoo",
    "pannu": "punnoo",
    "pannunga": "punnungaa",
    "sollu": "solloo",
    "sollunga": "sollungaa",
    "podu": "podoo",
    "paattu": "paattoo",
    "pattu": "paattoo",
    "nandri": "nandree",
    "venum": "vaynum",
    "vendaam": "vayndaam",
    "illa": "illaa",
    "illai": "illai",
    "konjam": "konjum",
    "machan": "machaan",
    "innaiku": "innaikoo",
    "naalaiku": "naalaikoo",
    "theriyum": "theriyum",
    "theriyala": "theriyalaa",
    "puriyuthu": "puriyuthoo",
    "puriyala": "puriyalaa",
}


def transliterate_tamil_to_tanglish(text: str) -> str:
    """Convert any Tamil Unicode script words into readable Latin-script Tanglish
    so English Piper ONNX voices can pronounce them instead of dropping characters."""
    if not any("\u0B80" <= ch <= "\u0BFF" for ch in text):
        return text
    out: List[str] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch in _TAMIL_VOWELS:
            out.append(_TAMIL_VOWELS[ch])
        elif ch in _TAMIL_CONSONANTS:
            base = _TAMIL_CONSONANTS[ch]
            nxt = text[i + 1] if i + 1 < n else ""
            if nxt in _TAMIL_MATRAS:
                out.append(base + _TAMIL_MATRAS[nxt])
                i += 1
            else:
                out.append(base + "a")
        elif ch not in _TAMIL_MATRAS:
            out.append(ch)
        i += 1
    return "".join(out)


_DEVANAGARI_VOWELS = {
    "अ": "a", "आ": "aa", "इ": "i", "ई": "ee", "उ": "u", "ऊ": "oo",
    "ऋ": "ri", "ए": "e", "ऐ": "ai", "ओ": "o", "औ": "au", "अं": "am", "अः": "ah",
}
_DEVANAGARI_CONSONANTS = {
    "क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "ng",
    "च": "ch", "छ": "chh", "ज": "j", "झ": "jh", "ञ": "nj",
    "ट": "t", "ठ": "th", "ड": "d", "ढ": "dh", "ण": "n",
    "त": "t", "थ": "th", "द": "d", "ध": "dh", "न": "n",
    "प": "p", "फ": "ph", "ब": "b", "भ": "bh", "म": "m",
    "य": "y", "र": "r", "ल": "l", "व": "v", "श": "sh", "ष": "sh", "स": "s", "ह": "h",
    "क़": "q", "ख़": "kh", "ग़": "gh", "ज़": "z", "ड़": "r", "ढ़": "rh", "फ़": "f",
}
_DEVANAGARI_MATRAS = {
    "ा": "aa", "ि": "i", "ी": "ee", "ु": "u", "ू": "oo", "ृ": "ri",
    "े": "e", "ै": "ai", "ो": "o", "ौ": "au", "ं": "n", "ँ": "n", "ः": "h", "्": "",
}


def transliterate_devanagari_to_hinglish(text: str) -> str:
    """Convert Devanagari (Hindi) script into pronounceable Latin phonetics for English Piper fallback."""
    if not any("\u0900" <= ch <= "\u097F" for ch in (text or "")):
        return text
    out: List[str] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch in _DEVANAGARI_VOWELS:
            out.append(_DEVANAGARI_VOWELS[ch])
        elif ch in _DEVANAGARI_CONSONANTS:
            base = _DEVANAGARI_CONSONANTS[ch]
            nxt = text[i + 1] if i + 1 < n else ""
            if nxt in _DEVANAGARI_MATRAS:
                out.append(base + _DEVANAGARI_MATRAS[nxt])
                i += 1
            else:
                out.append(base + "a")
        elif ch not in _DEVANAGARI_MATRAS:
            out.append(ch)
        i += 1
    return "".join(out)


def detect_script_language(text: str) -> Optional[str]:
    """Detect non-English Unicode script code (ta, hi, ml, te, kn, bn, gu, pa, ar, ja, ko, zh, ru) when present."""
    for ch in (text or ""):
        if "\u0B80" <= ch <= "\u0BFF":
            return "ta"
        if "\u0900" <= ch <= "\u097F":
            return "hi"
        if "\u0D00" <= ch <= "\u0D7F":
            return "ml"
        if "\u0C00" <= ch <= "\u0C7F":
            return "te"
        if "\u0C80" <= ch <= "\u0CFF":
            return "kn"
        if "\u0980" <= ch <= "\u09FF":
            return "bn"
        if "\u0A80" <= ch <= "\u0AFF":
            return "gu"
        if "\u0A00" <= ch <= "\u0A7F":
            return "pa"
        if "\u0600" <= ch <= "\u06FF":
            return "ar"
        if ("\u3040" <= ch <= "\u30FF"):
            return "ja"
        if "\uAC00" <= ch <= "\uD7AF":
            return "ko"
        if "\u4E00" <= ch <= "\u9FFF":
            return "zh"
        if "\u0400" <= ch <= "\u04FF":
            return "ru"
    return None


def detect_spoken_language(text: str, hint_lang: Optional[str] = None) -> Optional[str]:
    """Detect output speech language code from script first, then hint_lang, then Latin-script language cues."""
    script = detect_script_language(text)
    if script:
        return script
    h = (hint_lang or "").strip().lower()[:2]
    if h and h != "en" and h in _LANGUAGE_NAMES:
        return h
    low_words = set(re.findall(r"[a-zA-ZÀ-ÿ]+", (text or "").lower()))
    if low_words:
        # Check strong accented Latin cues or multi-word European stopwords
        best_lang, best_hits = None, 0
        for code, vocab in _LATIN_LANG_HINTS.items():
            hits = len(low_words & vocab)
            if hits > best_hits:
                best_lang, best_hits = code, hits
        if best_hits >= 2 or (best_hits == 1 and any(ord(c) > 127 for c in (text or ""))):
            return best_lang
    return None


def resolve_multilingual_voice_paths(lang_code: str) -> Tuple[Optional[str], Optional[str]]:
    """Locate an installed Piper ONNX voice matching an ISO language code (e.g. hi, es, fr, de)."""
    if lang_code == "ta":
        return resolve_tamil_voice_paths()
    for d in VOICE_SEARCH_DIRS:
        if not os.path.isdir(d):
            continue
        for pat in (f"{lang_code}_*.onnx", f"{lang_code}-*.onnx"):
            matches = sorted(glob.glob(os.path.join(d, pat)))
            if matches:
                chosen = matches[0]
                cfg = chosen + ".json"
                return chosen, (cfg if os.path.isfile(cfg) else None)
    return None, None


def prepare_tts_text(text: str) -> str:
    """Prepare English/Tanglish/Tamil/Hindi text for smooth Piper en_US pronunciation."""
    cleaned = transliterate_devanagari_to_hinglish(
        transliterate_tamil_to_tanglish(sanitize_spoken_text(text))
    )
    if not cleaned:
        return ""
    tokens = []
    for tok in cleaned.split():
        m = re.match(r"^([^A-Za-z]*)([A-Za-z]+)([^A-Za-z]*)$", tok)
        if m:
            lead, word, trail = m.groups()
            mapped = _TANGLISH_PHONETIC_MAP.get(word.lower())
            if mapped:
                tokens.append(f"{lead}{mapped}{trail}")
                continue
        tokens.append(tok)
    return " ".join(tokens)


def is_speaking() -> bool:
    """Return True ONLY when TTS synthesis or playback is actually happening
    (or queued/playing inside SpeechStreamer after at least one sentence started)."""
    with _speech_lock:
        if _current_play_proc and _current_play_proc.poll() is None:
            return True
        if _current_synth_proc and _current_synth_proc.poll() is None:
            return True
        if (
            _active_streamer is not None
            and not _active_streamer._done.is_set()
            and getattr(_active_streamer, "_has_started_output", False)
        ):
            return True
        return False


def was_interrupted(gen_token: int) -> bool:
    """Return True if stop_speech() advanced the global speech generation since gen_token."""
    with _speech_lock:
        return gen_token != _speech_gen


def current_speech_generation() -> int:
    with _speech_lock:
        return _speech_gen


def _terminate_proc(proc: Optional[subprocess.Popen]) -> None:
    if proc and proc.poll() is None:
        try:
            proc.terminate()
            proc.wait(timeout=0.15)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass


def stop_speech() -> None:
    """Immediately interrupt any ongoing synthesis, playback, or streamed speech queue."""
    global _current_play_proc, _current_synth_proc, _speech_gen, _active_streamer
    with _speech_lock:
        _speech_gen += 1
        streamer = _active_streamer
        _active_streamer = None
        play_proc = _current_play_proc
        synth_proc = _current_synth_proc
        _current_play_proc = None
        _current_synth_proc = None
    if streamer is not None:
        streamer._abort_local()
    _terminate_proc(synth_proc)
    _terminate_proc(play_proc)


def _split_tts_chunks(text: str, max_chars: int = 175) -> List[str]:
    """Split text on sentence/clause boundaries into chunks <= max_chars for online TTS."""
    words = (text or "").split()
    chunks: List[str] = []
    cur = ""
    for w in words:
        cand = f"{cur} {w}".strip() if cur else w
        if len(cand) <= max_chars:
            cur = cand
        else:
            if cur:
                chunks.append(cur)
            cur = w[:max_chars]
    if cur:
        chunks.append(cur)
    return chunks


def _synthesize_online_multilingual_tts(
    text: str,
    lang_code: str,
    *,
    active_gen: int,
    blocking: bool = True,
) -> Optional[bool]:
    """Synthesize native-pronunciation speech in 20+ languages via Google Translate TTS
    played with mpv (or ffplay), strictly respecting network_permission.is_offline_mode()."""
    global _current_play_proc
    if network_permission.is_offline_mode():
        return None
    if os.environ.get("JARVIS_ONLINE_MULTILINGUAL_TTS", "1").strip().lower() in ("0", "false", "no", "off"):
        return None
    player_bin = shutil.which("mpv")
    if not player_bin:
        return None
    try:
        import urllib.parse
        import requests
    except Exception:
        return None

    chunks = _split_tts_chunks(text, max_chars=175)
    if not chunks:
        return True

    mp3_path = f"/tmp/jarvis_tts_{os.getpid()}.mp3"
    any_played = False
    for idx, part in enumerate(chunks):
        with _speech_lock:
            if active_gen != _speech_gen:
                return False
        try:
            url = (
                "https://translate.google.com/translate_tts?"
                f"ie=UTF-8&client=tw-ob&tl={urllib.parse.quote(lang_code)}&q={urllib.parse.quote(part)}"
            )
            resp = requests.get(
                url,
                headers={"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36"},
                timeout=8,
            )
            if resp.status_code != 200 or len(resp.content or b"") < 256:
                return False if not any_played else True
            with open(mp3_path, "wb") as mf:
                mf.write(resp.content)
        except Exception:
            return None if not any_played else True

        play_cmd = [player_bin, "--no-video", "--really-quiet", "--no-terminal", mp3_path]
        with _speech_lock:
            if active_gen != _speech_gen:
                return False
            _current_play_proc = subprocess.Popen(
                play_cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            play_proc = _current_play_proc
        any_played = True
        if blocking or idx < len(chunks) - 1:
            play_proc.wait()
            with _speech_lock:
                if _current_play_proc is play_proc:
                    _current_play_proc = None
            if active_gen != _speech_gen:
                return False
    return True if any_played else None


def _play_wav_with_fallback(
    wav_path: str,
    *,
    active_gen: int,
    blocking: bool = True,
) -> bool:
    """Play WAV via aplay first, falling back to paplay/pw-play if unavailable or failing."""
    global _current_play_proc
    players = [
        cmd
        for cmd in (["aplay", "-q", wav_path], ["paplay", wav_path], ["pw-play", wav_path])
        if cmd[0] == "aplay" or shutil.which(cmd[0])
    ]
    for idx, cmd in enumerate(players):
        if idx == 0 and cmd[0] == "aplay" and not shutil.which("aplay"):
            continue
        with _speech_lock:
            if active_gen != _speech_gen:
                return False
            try:
                _current_play_proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.DEVNULL if cmd[0] != "aplay" else None,
                    stderr=subprocess.DEVNULL,
                )
            except FileNotFoundError:
                _current_play_proc = None
                continue
            play_proc = _current_play_proc
        if not blocking:
            return True
        rc = play_proc.wait()
        with _speech_lock:
            if _current_play_proc is play_proc:
                _current_play_proc = None
        if active_gen != _speech_gen:
            return False
        eff_rc = rc if isinstance(rc, int) else (
            play_proc.returncode if isinstance(getattr(play_proc, "returncode", 0), int) else 0
        )
        if eff_rc == 0:
            return True
    return False


def _synthesize_piper_to_wav(
    piper: str,
    onnx: str,
    cfg: Optional[str],
    text: str,
    wav_path: str,
    *,
    active_gen: int,
    length_scale: float,
    noise_scale: float,
    noise_w: float,
    sentence_silence: float,
) -> bool:
    """Synthesize text to wav_path using Piper, respecting active_gen interruption."""
    global _current_synth_proc
    cmd = [piper, "--model", onnx, "--output_file", wav_path]
    if cfg:
        cmd.extend(["--config", cfg])
    if length_scale != 1.0:
        cmd.extend(["--length_scale", str(length_scale)])
    if noise_scale != 0.667:
        cmd.extend(["--noise_scale", str(noise_scale)])
    if noise_w != 0.8:
        cmd.extend(["--noise_w", str(noise_w)])
    if sentence_silence >= 0.0:
        cmd.extend(["--sentence_silence", str(sentence_silence)])

    try:
        with _speech_lock:
            if active_gen != _speech_gen:
                return False
            _current_synth_proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                text=True,
            )
            synth_proc = _current_synth_proc
        synth_proc.communicate(input=text, timeout=20)
        with _speech_lock:
            if _current_synth_proc is synth_proc:
                _current_synth_proc = None
            if active_gen != _speech_gen:
                return False

        if synth_proc.returncode == 0 and os.path.exists(wav_path) and os.path.getsize(wav_path) > 44:
            return True
        print(f"[VoiceManager] Piper synthesis returned code {synth_proc.returncode}; skipping espeak-ng")
        return False
    except Exception as e:
        with _speech_lock:
            _current_synth_proc = None
        if active_gen != _speech_gen:
            return False
        print(f"[VoiceManager] Piper synthesis failed ({e}); skipping espeak-ng")
        return False


def _resolve_tts_prosody(
    persona_id: str,
    voice_id: Optional[str],
    speed: Optional[float],
    length_scale: Optional[float],
    noise_scale: Optional[float],
    sentence_silence: Optional[float],
) -> Tuple[str, float, float, float, float]:
    p = persona_manager.get_persona(persona_id)
    resolved_voice = (voice_id or (p.voice_id if p else "libritts")).lower()
    base_len = length_scale if length_scale is not None else (p.voice_length_scale if p else DEFAULT_LENGTH_SCALE)
    eff_speed = float(speed) if (speed is not None and speed > 0) else 1.0
    eff_length_scale = round(max(0.4, min(2.5, float(base_len) / eff_speed)), 3)
    eff_noise_scale = float(noise_scale if noise_scale is not None else (p.voice_noise_scale if p else DEFAULT_NOISE_SCALE))
    eff_sentence_silence = float(DEFAULT_SENTENCE_SILENCE if sentence_silence is None else sentence_silence)
    return resolved_voice, eff_length_scale, eff_noise_scale, DEFAULT_NOISE_W, eff_sentence_silence


def synthesize_to_wav(
    text: str,
    persona_id: str = "jarvis",
    wav_path: str = "/tmp/jarvis_warmup.wav",
    voice_id: Optional[str] = None,
    speed: Optional[float] = None,
    length_scale: Optional[float] = None,
    noise_scale: Optional[float] = None,
    sentence_silence: Optional[float] = None,
    lang_code: Optional[str] = None,
    gen_token: Optional[int] = None,
) -> bool:
    """Synthesize speech offline to wav_path using local Piper ONNX without playing audio."""
    raw_clean = sanitize_spoken_text(text)
    if not raw_clean:
        return True
    piper = find_piper_binary()
    if not piper:
        return False
    with _speech_lock:
        active_gen = _speech_gen if gen_token is None else gen_token
        if active_gen != _speech_gen:
            return False

    resolved_voice, eff_length_scale, eff_noise_scale, eff_noise_w, eff_sentence_silence = _resolve_tts_prosody(
        persona_id, voice_id, speed, length_scale, noise_scale, sentence_silence
    )
    hint_lang = lang_code or get_active_tts_language()
    script_lang = detect_script_language(raw_clean)
    detected_lang = detect_spoken_language(raw_clean, hint_lang=hint_lang)
    non_en_lang = detected_lang if (detected_lang and detected_lang != "en") else script_lang

    onnx, cfg = resolve_multilingual_voice_paths(non_en_lang) if non_en_lang else (None, None)
    clean_text = raw_clean
    if not onnx:
        clean_text = prepare_tts_text(raw_clean)
        if not clean_text:
            return True
        onnx, cfg = resolve_voice_paths(resolved_voice)
    if not onnx:
        return False

    return _synthesize_piper_to_wav(
        piper,
        onnx,
        cfg,
        clean_text,
        wav_path,
        active_gen=active_gen,
        length_scale=eff_length_scale,
        noise_scale=eff_noise_scale,
        noise_w=eff_noise_w,
        sentence_silence=eff_sentence_silence,
    )


def synthesize_and_play(
    text: str,
    persona_id: str = "jarvis",
    wav_path: str = "/tmp/jarvis_response.wav",
    blocking: bool = True,
    voice_id: Optional[str] = None,
    interrupt_existing: bool = True,
    gen_token: Optional[int] = None,
    speed: Optional[float] = None,
    length_scale: Optional[float] = None,
    noise_scale: Optional[float] = None,
    sentence_silence: Optional[float] = None,
    lang_code: Optional[str] = None,
) -> bool:
    """
    Synthesize text using the persona's configured (or overridden) voice profile
    and play it. Supports multilingual speech via:
      1) Local Piper neural ONNX voice for the target language
      2) Native online neural TTS when outbound network is allowed (non-English)
      3) Local espeak-ng / espeak fallback
      4) Offline phonetic transliteration onto local Piper as last resort.
    """
    global _current_play_proc
    raw_clean = sanitize_spoken_text(text)
    if not raw_clean:
        return True

    hint_lang = lang_code or get_active_tts_language()
    script_lang = detect_script_language(raw_clean)
    detected_lang = detect_spoken_language(raw_clean, hint_lang=hint_lang)
    tamil_mode = (script_lang == "ta") or has_tamil_script(raw_clean)
    if tamil_mode and not is_tamil_speech_enabled():
        print("[VoiceManager] Tamil speech output disabled (JARVIS_TAMIL_SPEECH=0)")
        return True

    if interrupt_existing:
        stop_speech()
    with _speech_lock:
        active_gen = _speech_gen if gen_token is None else gen_token
        if active_gen != _speech_gen:
            return False

    resolved_voice, eff_length_scale, eff_noise_scale, eff_noise_w, eff_sentence_silence = _resolve_tts_prosody(
        persona_id, voice_id, speed, length_scale, noise_scale, sentence_silence
    )

    piper = find_piper_binary()
    onnx: Optional[str] = None
    cfg: Optional[str] = None
    clean_text = raw_clean
    espeak = shutil.which("espeak-ng") or shutil.which("espeak")

    non_en_lang = detected_lang if (detected_lang and detected_lang != "en") else script_lang
    if non_en_lang:
        onnx, cfg = resolve_multilingual_voice_paths(non_en_lang)
        if not onnx:
            # Prefer real native online neural speech over robotic espeak/phonetic English-Piper when online
            online_res = _synthesize_online_multilingual_tts(
                raw_clean,
                non_en_lang,
                active_gen=active_gen,
                blocking=blocking,
            )
            if online_res is not None:
                return online_res
        if not onnx and not espeak and script_lang in ("ta", "hi"):
            # Offline fallback when neither native ONNX nor espeak-ng exists: transliterate for Piper
            clean_text = prepare_tts_text(raw_clean)
            if clean_text:
                onnx, cfg = resolve_voice_paths(resolved_voice)
        elif not onnx and not espeak and not script_lang:
            # Latin-script language (es/fr/de/etc.) offline: let local Piper read the cleaned text
            clean_text = prepare_tts_text(raw_clean)
            if clean_text:
                onnx, cfg = resolve_voice_paths(resolved_voice)
    else:
        clean_text = prepare_tts_text(raw_clean)
        if not clean_text:
            return True
        onnx, cfg = resolve_voice_paths(resolved_voice)

    # Piper path (runs native neural model first when available)
    if piper and onnx:
        ok = _synthesize_piper_to_wav(
            piper,
            onnx,
            cfg,
            clean_text,
            wav_path,
            active_gen=active_gen,
            length_scale=eff_length_scale,
            noise_scale=eff_noise_scale,
            noise_w=eff_noise_w,
            sentence_silence=eff_sentence_silence,
        )
        if not ok:
            return False
        return _play_wav_with_fallback(wav_path, active_gen=active_gen, blocking=blocking)

    # Fallback to espeak-ng only when Piper isn't available or a voice model isn't found
    if espeak:
        try:
            if non_en_lang:
                espeak_voice = non_en_lang
                espeak_text = raw_clean
            else:
                espeak_voice = "en-us+f3" if resolved_voice in ("libritts", "lessac") else "en-us+m3"
                espeak_text = clean_text
            with _speech_lock:
                if active_gen != _speech_gen:
                    return False
                _current_play_proc = subprocess.Popen(
                    [espeak, "-v", espeak_voice, "-s", "160", espeak_text],
                    stderr=subprocess.DEVNULL,
                )
                play_proc = _current_play_proc
            if blocking:
                play_proc.wait()
                with _speech_lock:
                    if _current_play_proc is play_proc:
                        _current_play_proc = None
                if active_gen != _speech_gen:
                    return False
            return True
        except Exception as e:
            print(f"[VoiceManager] espeak fallback failed: {e}")

    return False


class SpeechStreamer:
    """
    Sentence-by-sentence streaming TTS queue with barge-in support.
    Feed streamed LLM text chunks via feed(); complete sentences begin playing
    immediately while later sentences are still generating.
    """

    def __init__(
        self,
        persona_id: str = "jarvis",
        voice_id: Optional[str] = None,
        wav_path: str = "/tmp/jarvis_response.wav",
        speed: Optional[float] = None,
        length_scale: Optional[float] = None,
        noise_scale: Optional[float] = None,
        sentence_silence: Optional[float] = None,
        lang_code: Optional[str] = None,
    ):
        global _active_streamer
        stop_speech()
        with _speech_lock:
            self._gen = _speech_gen
            _active_streamer = self
        self.persona_id = persona_id
        self.voice_id = voice_id
        self.wav_path = wav_path
        self.speed = speed
        self.length_scale = length_scale
        self.noise_scale = noise_scale
        self.sentence_silence = sentence_silence
        self.lang_code = lang_code
        self._buf = ""
        self._q: "queue.Queue[Optional[str]]" = queue.Queue()
        self._stopped = threading.Event()
        self._done = threading.Event()
        self._has_started_output = False
        self.interrupted = False
        self._worker = threading.Thread(target=self._run, daemon=True)
        self._worker.start()

    def _abort_local(self) -> None:
        self.interrupted = True
        self._stopped.set()
        while not self._q.empty():
            try:
                self._q.get_nowait()
            except queue.Empty:
                break
        try:
            self._q.put_nowait(None)
        except Exception:
            pass

    def _run(self) -> None:
        try:
            while not self._stopped.is_set():
                try:
                    sentence = self._q.get(timeout=0.1)
                except queue.Empty:
                    continue
                if sentence is None or self._stopped.is_set() or was_interrupted(self._gen):
                    if was_interrupted(self._gen):
                        self.interrupted = True
                    break
                self._has_started_output = True
                ok = synthesize_and_play(
                    sentence,
                    persona_id=self.persona_id,
                    wav_path=self.wav_path,
                    blocking=True,
                    voice_id=self.voice_id,
                    interrupt_existing=False,
                    gen_token=self._gen,
                    speed=self.speed,
                    length_scale=self.length_scale,
                    noise_scale=self.noise_scale,
                    sentence_silence=self.sentence_silence,
                    lang_code=self.lang_code,
                )
                if not ok and was_interrupted(self._gen):
                    self.interrupted = True
                    break
        finally:
            with _speech_lock:
                global _active_streamer
                if _active_streamer is self:
                    _active_streamer = None
            self._done.set()

    def feed(self, chunk: str) -> List[str]:
        """Append a streamed token/chunk and enqueue any completed sentences."""
        if not chunk or self._stopped.is_set() or was_interrupted(self._gen):
            if was_interrupted(self._gen):
                self.interrupted = True
            return []
        self._buf += chunk
        emitted: List[str] = []
        while True:
            m = _SENTENCE_SPLIT_RE.match(self._buf)
            if not m:
                break
            raw_part = m.group(1)
            # Don't split on standalone list prefixes like "1." or "2." — wait for the actual clause text.
            if re.fullmatch(r"\s*\d+[.)]?", raw_part):
                next_m = _SENTENCE_SPLIT_RE.match(self._buf[m.end():])
                if not next_m:
                    break
                combined = self._buf[: m.end() + next_m.end()]
                sentence = sanitize_spoken_text(combined)
                self._buf = self._buf[len(combined):]
            else:
                sentence = sanitize_spoken_text(raw_part)
                self._buf = self._buf[m.end():]
            if sentence:
                emitted.append(sentence)
                self._q.put(sentence)
        return emitted

    def flush(self) -> Optional[str]:
        """Enqueue any remaining buffered text and signal end of stream."""
        rem = sanitize_spoken_text(self._buf)
        self._buf = ""
        if rem and not self._stopped.is_set() and not was_interrupted(self._gen):
            self._q.put(rem)
        self._q.put(None)
        return rem or None

    def wait(self, timeout: Optional[float] = None) -> bool:
        """Wait until all queued sentences finish playing (or speech is interrupted)."""
        return self._done.wait(timeout=timeout)

    def stop(self) -> None:
        """Interrupt playback and drain remaining queued sentences."""
        self.interrupted = True
        stop_speech()
        self._done.wait(timeout=1.0)


def list_available_voices() -> Dict[str, Dict[str, Any]]:
    """Return dictionary of local voice availability across all personas."""
    result = {}
    for vid, cand_list in VOICE_FILE_CANDIDATES.items():
        onnx, cfg = resolve_tamil_voice_paths() if vid == "tamil" else resolve_voice_paths(vid)
        result[vid] = {
            "installed": onnx is not None,
            "onnx_path": onnx,
            "config_path": cfg,
            "piper_installed": find_piper_binary() is not None,
            **({"tamil_speech_enabled": is_tamil_speech_enabled()} if vid == "tamil" else {}),
        }
    return result

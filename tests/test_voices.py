"""
tests/test_voices.py
Automated Voice Inventory and Synthesis Test Suite for JARVIS Multi-Persona Platform.
"""

import os
import sys
import time
import threading
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import voice_manager
import persona_manager


class TestVoiceManager(unittest.TestCase):
    def test_piper_binary_available(self):
        """Verify piper binary is installed locally."""
        piper = voice_manager.find_piper_binary()
        self.assertIsNotNone(piper)
        self.assertTrue(os.path.exists(piper))

    def test_all_persona_voices_installed(self):
        """Verify all 4 persona voice models exist on local disk."""
        personas = ["jarvis", "friday", "karen", "edith"]
        for pid in personas:
            p = persona_manager.get_persona(pid)
            self.assertIsNotNone(p, f"Persona '{pid}' must exist.")
            voice_id = p.voice_id
            onnx, cfg = voice_manager.resolve_voice_paths(voice_id)
            self.assertIsNotNone(onnx, f"Voice '{voice_id}' for persona '{pid}' must exist locally.")
            self.assertTrue(os.path.exists(onnx), f"Model file '{onnx}' must exist.")

    def test_jarvis_uses_deep_ryan_voice_by_default(self):
        import jarvis

        self.assertEqual(persona_manager.DEFAULT_PERSONAS["jarvis"].voice_id, "ryan")
        self.assertEqual(jarvis.VOICE_ALIASES["jarvis"], "ryan")
        self.assertEqual(jarvis.VOICE_ALIASES["default"], "ryan")
        self.assertEqual(jarvis.current_voice(), "ryan")

    def test_respond_surfaces_speech_output_failure(self):
        import jarvis

        statuses = []
        with patch("jarvis.voice_manager.synthesize_and_play", return_value=False), \
             patch("jarvis._record_tts_spoken"), \
             patch("jarvis.mem_log_action"), \
             patch("jarvis.ui_message"), \
             patch("jarvis.ui_status", side_effect=lambda _window, status: statuses.append(status)):
            jarvis.respond(MagicMock(), "The reply is visible.", "Standby")

        self.assertEqual(statuses[-1], "Voice unavailable (check audio output)")

    def test_typed_chat_pauses_voice_listener_until_reply_finishes(self):
        import jarvis

        class ImmediateThread:
            def __init__(self, target, daemon=False):
                self.target = target

            def start(self):
                self.target()

        seen_active = []
        with patch.object(jarvis, "WINDOW", MagicMock()), \
             patch("jarvis.threading.Thread", ImmediateThread), \
             patch("jarvis.voice_manager.stop_speech"), \
             patch("jarvis.ui_status"), \
             patch(
                 "jarvis.process_command",
                 side_effect=lambda *_args, **_kwargs: seen_active.append(jarvis._CHAT_TURN_ACTIVE.is_set()),
             ):
            jarvis.Api().submit_text("Hello, Jarvis")

        self.assertEqual(seen_active, [True])
        self.assertFalse(jarvis._CHAT_TURN_ACTIVE.is_set())

        class UnreadableMic:
            def get_read_available(self):
                raise AssertionError("The barge-in watcher must not read during a typed chat turn.")

        jarvis._begin_chat_turn()
        try:
            with patch("jarvis.voice_manager.is_speaking", return_value=True), \
                 patch("jarvis.voice_manager.stop_speech") as stop_tts:
                stop_event, watcher, result = jarvis._start_barge_in_watcher(UnreadableMic(), 150.0)
                watcher.join(timeout=1.0)
            self.assertFalse(watcher.is_alive())
            stop_tts.assert_not_called()
            self.assertIsNone(result["frames"])
        finally:
            jarvis._end_chat_turn()

    def test_offline_synthesis_to_wav(self):
        """Verify speech synthesis creates a valid WAV file offline."""
        test_wav = "/tmp/test_persona_synth.wav"
        if os.path.exists(test_wav):
            os.remove(test_wav)

        success = voice_manager.synthesize_and_play(
            text="Offline speech test successful.",
            persona_id="friday",
            wav_path=test_wav,
            blocking=False
        )
        self.assertTrue(success)
        self.assertTrue(os.path.exists(test_wav))
        self.assertGreater(os.path.getsize(test_wav), 1000)

        # Cleanup
        if os.path.exists(test_wav):
            os.remove(test_wav)

    def test_speech_streamer_sentence_splitting_and_order(self):
        """Verify SpeechStreamer plays each finished sentence in order and flushes tail."""
        played = []

        def _fake_synth(text, **_kwargs):
            played.append(text)
            return True

        with patch("voice_manager.synthesize_and_play", side_effect=_fake_synth):
            streamer = voice_manager.SpeechStreamer(persona_id="jarvis", voice_id="lessac")
            streamer.feed("First sentence. Second ")
            streamer.feed("sentence! Final tail")
            streamer.flush()
            self.assertTrue(streamer.wait(timeout=3.0))

        self.assertFalse(streamer.interrupted)
        self.assertEqual(played, ["First sentence.", "Second sentence!", "Final tail"])

    def test_speech_streamer_barge_in_interrupts(self):
        """Verify stop_speech() / barge-in halts ongoing speech and drops queued sentences."""
        started = threading.Event()
        release = threading.Event()
        played = []

        def _slow_synth(text, **kwargs):
            gen_token = kwargs.get("gen_token")
            played.append(text)
            started.set()
            release.wait(timeout=2.0)
            return not voice_manager.was_interrupted(gen_token)

        with patch("voice_manager.synthesize_and_play", side_effect=_slow_synth):
            streamer = voice_manager.SpeechStreamer(persona_id="jarvis", voice_id="lessac")
            streamer.feed("Sentence one. Sentence two. Sentence three.")
            streamer.flush()
            self.assertTrue(started.wait(timeout=1.5))
            voice_manager.stop_speech()
            release.set()
            self.assertTrue(streamer.wait(timeout=2.0))

        self.assertTrue(streamer.interrupted)
        self.assertEqual(played, ["Sentence one."])

    def test_stop_speech_terminates_active_subprocesses(self):
        """Verify stop_speech() terminates active synthesis and playback subprocesses."""
        fake_play = MagicMock()
        fake_play.poll.return_value = None
        with voice_manager._speech_lock:
            voice_manager._current_play_proc = fake_play
        voice_manager.stop_speech()
        fake_play.terminate.assert_called_once()
        self.assertFalse(voice_manager.is_speaking())

    def test_speech_streamer_reports_playback_failure(self):
        """A failed voice backend must be visible instead of silently consuming streamed speech."""
        with patch("voice_manager.synthesize_and_play", return_value=False):
            streamer = voice_manager.SpeechStreamer(persona_id="jarvis", voice_id="ryan")
            streamer.feed("Audio check.")
            streamer.flush()
            self.assertTrue(streamer.wait(timeout=3.0))

        self.assertFalse(streamer.interrupted)
        self.assertIn("failed", (streamer.error or "").lower())

    def test_tamil_piper_voice_preferred_over_espeak_and_flag_suppresses(self):
        import tempfile
        # 1) JARVIS_TAMIL_SPEECH=0 skips Tamil TTS completely without calling Piper or espeak-ng
        with patch.dict(os.environ, {"JARVIS_TAMIL_SPEECH": "0"}), \
             patch("voice_manager.subprocess.Popen") as popen_mock:
            ok = voice_manager.synthesize_and_play("வணக்கம் நண்பா", persona_id="jarvis")
        self.assertTrue(ok)
        popen_mock.assert_not_called()

        # 2) Configured Tamil Piper ONNX model is used first before espeak-ng fallback
        with tempfile.TemporaryDirectory() as tmpdir:
            ta_onnx = os.path.join(tmpdir, "ta_IN-vaani-medium.onnx")
            ta_json = ta_onnx + ".json"
            with open(ta_onnx, "wb") as f:
                f.write(b"fake-onnx")
            with open(ta_json, "w", encoding="utf-8") as f:
                f.write("{}")
            wav_out = os.path.join(tmpdir, "out.wav")

            def _fake_popen(cmd, **_kwargs):
                proc = MagicMock(returncode=0)
                if "piper" in os.path.basename(cmd[0]):
                    with open(wav_out, "wb") as wf:
                        wf.write(b"RIFF" + b"\x00" * 100)
                return proc

            with patch.dict(os.environ, {"JARVIS_TAMIL_SPEECH": "1", "JARVIS_TAMIL_VOICE": ta_onnx}), \
                 patch("voice_manager.find_piper_binary", return_value="/usr/bin/piper"), \
                 patch("voice_manager.shutil.which", return_value="/usr/bin/espeak-ng"), \
                 patch("voice_manager.subprocess.Popen", side_effect=_fake_popen) as popen_mock:
                ok2 = voice_manager.synthesize_and_play("வணக்கம்", persona_id="jarvis", wav_path=wav_out, blocking=True)
            self.assertTrue(ok2)
            # First call must be Piper with ta_IN-vaani-medium.onnx, NOT espeak-ng
            first_cmd = popen_mock.call_args_list[0][0][0]
            self.assertEqual(first_cmd[0], "/usr/bin/piper")
            self.assertIn(ta_onnx, first_cmd)
            self.assertEqual(popen_mock.call_args_list[1][0][0][0], "aplay")

        # 3) Falls back to espeak-ng -v ta only when no Tamil Piper model is available
        with patch.dict(os.environ, {"JARVIS_TAMIL_SPEECH": "1"}), \
             patch("voice_manager.resolve_tamil_voice_paths", return_value=(None, None)), \
             patch("voice_manager.shutil.which", side_effect=lambda n: "/usr/bin/espeak-ng" if n == "espeak-ng" else None), \
             patch("voice_manager.subprocess.Popen", return_value=MagicMock(returncode=0)) as espeak_mock:
            ok3 = voice_manager.synthesize_and_play("வணக்கம்", persona_id="jarvis", blocking=True)
        self.assertTrue(ok3)
        espeak_cmd = espeak_mock.call_args[0][0]
        self.assertEqual(espeak_cmd[:3], ["/usr/bin/espeak-ng", "-v", "ta"])

    def test_medium_voice_preference_prosody_sanitization_and_strict_espeak_fallback(self):
        import tempfile
        # 1) Prefer medium-quality voice model over low-quality even across separate search dirs
        with tempfile.TemporaryDirectory() as low_dir, tempfile.TemporaryDirectory() as med_dir:
            low_onnx = os.path.join(low_dir, "en_US-libritts_r-low.onnx")
            med_onnx = os.path.join(med_dir, "en_US-libritts-medium.onnx")
            open(low_onnx, "wb").close()
            open(med_onnx, "wb").close()
            with patch.object(voice_manager, "VOICE_SEARCH_DIRS", [low_dir, med_dir]):
                chosen, _ = voice_manager.resolve_voice_paths("libritts")
            self.assertEqual(chosen, med_onnx)

        # 2) Clean markdown/stiff symbols smoothly without breaking sentence text
        cleaned = voice_manager.sanitize_spoken_text(
            "**Hey!** Check [Python docs](https://python.org) — version 3.12: ready!! `ok`"
        )
        self.assertEqual(cleaned, "Hey! Check Python docs, version 3.12, ready! ok")

        # 3) Pass length_scale/speed, noise_scale, and sentence_silence to Piper
        with tempfile.TemporaryDirectory() as tmpdir:
            wav_out = os.path.join(tmpdir, "prosody.wav")

            def _fake_popen(cmd, **_kwargs):
                proc = MagicMock(returncode=0)
                if "piper" in os.path.basename(cmd[0]):
                    with open(wav_out, "wb") as wf:
                        wf.write(b"RIFF" + b"\x00" * 100)
                return proc

            with patch("voice_manager.find_piper_binary", return_value="/usr/bin/piper"), \
                 patch("voice_manager.resolve_voice_paths", return_value=("/tmp/en_US-libritts-medium.onnx", None)), \
                 patch("voice_manager.subprocess.Popen", side_effect=_fake_popen) as popen_mock:
                ok = voice_manager.synthesize_and_play(
                    "First sentence. Second sentence.",
                    persona_id="jarvis",
                    voice_id="libritts",
                    wav_path=wav_out,
                    speed=1.25,
                    length_scale=1.0,
                    noise_scale=0.72,
                    sentence_silence=0.15,
                )
            self.assertTrue(ok)
            piper_cmd = popen_mock.call_args_list[0][0][0]
            self.assertIn("--length_scale", piper_cmd)
            self.assertEqual(piper_cmd[piper_cmd.index("--length_scale") + 1], "0.8")
            self.assertIn("--noise_scale", piper_cmd)
            self.assertEqual(piper_cmd[piper_cmd.index("--noise_scale") + 1], "0.72")
            self.assertIn("--sentence_silence", piper_cmd)
            self.assertEqual(piper_cmd[piper_cmd.index("--sentence_silence") + 1], "0.15")

        # 4) Do NOT fall back to espeak-ng when Piper & voice model exist (only when missing)
        with patch("voice_manager.find_piper_binary", return_value="/usr/bin/piper"), \
             patch("voice_manager.resolve_voice_paths", return_value=("/tmp/en_US-libritts-medium.onnx", None)), \
             patch("voice_manager.shutil.which", return_value="/usr/bin/espeak-ng"), \
             patch("voice_manager.subprocess.Popen", return_value=MagicMock(returncode=1)) as p_fail:
            ok_fail = voice_manager.synthesize_and_play("Hello", voice_id="libritts")
        self.assertFalse(ok_fail)
        self.assertEqual(len(p_fail.call_args_list), 1)
        self.assertEqual(p_fail.call_args_list[0][0][0][0], "/usr/bin/piper")

        with patch("voice_manager.find_piper_binary", return_value=None), \
             patch("voice_manager.resolve_voice_paths", return_value=(None, None)), \
             patch("voice_manager.shutil.which", return_value="/usr/bin/espeak-ng"), \
             patch("voice_manager.subprocess.Popen", return_value=MagicMock(returncode=0)) as espeak_fb:
            ok_fb = voice_manager.synthesize_and_play("Hello", voice_id="libritts")
        self.assertTrue(ok_fb)
        self.assertEqual(espeak_fb.call_args[0][0][0], "/usr/bin/espeak-ng")

    def test_synthesize_to_wav_aliases_and_player_fallback(self):
        """Verify synthesize_to_wav() works for startup warmup, aliases resolve, and player falls back when aplay is absent."""
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            warm_wav = os.path.join(tmpdir, "warmup.wav")
            ok = voice_manager.synthesize_to_wav("Ok.", persona_id="jarvis", wav_path=warm_wav)
            self.assertTrue(ok)
            self.assertTrue(os.path.isfile(warm_wav))
            self.assertGreater(os.path.getsize(warm_wav), 44)

        onnx_r, _ = voice_manager.resolve_voice_paths("libritts_r")
        onnx_def, _ = voice_manager.resolve_voice_paths("default")
        onnx_lib, _ = voice_manager.resolve_voice_paths("libritts")
        self.assertEqual(onnx_r, onnx_lib)
        self.assertEqual(onnx_def, onnx_lib)

        with patch("voice_manager.shutil.which", side_effect=lambda name: "/usr/bin/paplay" if name == "paplay" else None), \
             patch("voice_manager.subprocess.Popen", return_value=MagicMock(returncode=0)) as popen_mock:
            gen = voice_manager.current_speech_generation()
            self.assertTrue(voice_manager._play_wav_with_fallback("/tmp/dummy.wav", active_gen=gen, blocking=True))
        self.assertEqual(popen_mock.call_args[0][0], ["paplay", "/tmp/dummy.wav"])


class TestAudioCaptureAndWhisperConfig(unittest.TestCase):
    def test_record_audio_keeps_preroll_ring_buffer_and_trims_old_silence(self):
        """Verify ~320ms pre-roll right before speech onset is preserved without keeping multi-second leading silence."""
        import numpy as np
        import jarvis

        # 1 chunk = 1280 samples @ 16kHz = 80ms -> 320ms pre-roll = 4 chunks
        old_silence = (np.zeros(jarvis.CHUNK, dtype=np.int16)).tobytes()
        preroll_marker = (np.full(jarvis.CHUNK, 50, dtype=np.int16)).tobytes()  # RMS=50 < threshold(350)
        speech_chunk = (np.full(jarvis.CHUNK, 2500, dtype=np.int16)).tobytes()  # RMS=2500 > threshold
        trailing_silence = (np.zeros(jarvis.CHUNK, dtype=np.int16)).tobytes()

        # Feed: 15 old silence chunks (1.2s), 4 preroll marker chunks (320ms), 2 speech chunks, then 15 trailing silence chunks
        stream_chunks = (
            [old_silence] * 15
            + [preroll_marker] * 4
            + [speech_chunk] * 2
            + [trailing_silence] * 15
        )

        class _FakeMic:
            def __init__(self, chunks):
                self._it = iter(chunks)
            def get_read_available(self):
                return 0
            def read(self, _n, exception_on_overflow=False):
                return next(self._it)

        arr = jarvis.record_audio(
            _FakeMic(stream_chunks),
            max_seconds=5,
            silence_seconds=0.3,
            start_timeout=4.0,
            return_array=True,
            pre_roll_ms=320,
        )
        self.assertIsNotNone(arr)
        self.assertEqual(arr.dtype, np.float32)
        # First 4 chunks (4 * 1280 = 5120 samples) must be our 320ms pre-roll marker (50 / 32768.0)
        expected_marker = np.float32(50.0 / 32768.0)
        self.assertAlmostEqual(float(arr[0]), float(expected_marker), places=5)
        self.assertAlmostEqual(float(arr[4 * jarvis.CHUNK - 1]), float(expected_marker), places=5)
        # Old 1.2s silence before pre-roll was trimmed, so total length << 21 chunks
        self.assertLess(len(arr), 15 * jarvis.CHUNK)

    def test_whisper_prompt_beam_and_cooldown_defaults(self):
        import jarvis
        self.assertEqual(jarvis.WHISPER_MODEL, "small")
        self.assertEqual(jarvis.WHISPER_COMPUTE, "int8")
        self.assertIsNone(jarvis.WHISPER_LANGUAGE)
        self.assertIn("end conversation", jarvis.WHISPER_PROMPT.lower())
        self.assertIn("stop listening", jarvis.WHISPER_PROMPT.lower())
        self.assertIn("jarvis", jarvis.WHISPER_PROMPT.lower())
        for w in ("ippo", "enna", "padam", "release", "aayirukku", "theatre", "oditu", "irukku", "sollu", "pannu", "current", "tamil", "movies"):
            self.assertIn(w, jarvis.WHISPER_PROMPT.lower())
        self.assertEqual(jarvis.WHISPER_BEAM, 2)
        self.assertAlmostEqual(jarvis.TTS_COOLDOWN, 0.25, places=3)
        self.assertEqual(jarvis._strip_hallucination("end conversation"), "end conversation")
        self.assertEqual(jarvis._strip_hallucination("JARVIS multilingual commands (English, Tamil)"), "")

    def test_multilingual_normalize_preserves_tamil_and_prompt_matches_language(self):
        import jarvis
        import persona_manager
        import ollama_service
        self.assertEqual(jarvis.normalize("வணக்கம்!"), "வணக்கம்")
        p = persona_manager.get_persona("jarvis")
        self.assertIn("default to natural english", p.system_prompt.lower())
        self.assertIn("only respond in tamil when the user explicitly requests tamil", p.system_prompt.lower())

        self.assertFalse(ollama_service.is_explicit_tamil_request("Tell me about Tamil films"))
        self.assertFalse(ollama_service.is_explicit_tamil_request("Play Tamil songs"))
        self.assertTrue(ollama_service.is_explicit_tamil_request("Please speak in Tamil"))
        self.assertTrue(ollama_service.is_explicit_tamil_request("Reply in Tamil"))

        chat_resp = MagicMock(status_code=200)
        chat_resp.json.return_value = {"message": {"content": '{"mode": "chat", "tool": null, "args": {}, "reply": "Tamil cinema has great classics like Nayakan."}'}}
        with patch("ollama_service.requests.post", return_value=chat_resp) as post_mock:
            ollama_service.decide_action("jarvis", "Tell me about Tamil films")
        sys_msg = post_mock.call_args[1]["json"]["messages"][0]["content"].lower()
        self.assertIn("do not reply in tamil script", sys_msg)

        with patch("ollama_service.requests.post", return_value=chat_resp) as post_mock2:
            ollama_service.decide_action("jarvis", "Please speak in Tamil")
        sys_msg2 = post_mock2.call_args[1]["json"]["messages"][0]["content"].lower()
        self.assertIn("explicitly asked you to respond in tamil", sys_msg2)

    def test_song_correction_routes_directly_to_youtube_slot(self):
        import jarvis
        for phrase in (
            "it's Minnale, play Minnale",
            "No, I meant Minnale, play Minnale",
            "is it finale? no, play Minnale",
        ):
            intent = jarvis.fast_path_media_intent(phrase)
            self.assertEqual(intent, {"intent": "play_youtube", "query": "minnale", "new_tab": False})

        # Ensure non-media 'play a game' does not hijack chat
        self.assertIsNone(jarvis.fast_path_media_intent("I want to play a game tonight"))

    def test_clean_query_and_youtube_browser_playback_without_mpv(self):
        import jarvis
        norm = jarvis.normalize("Play Minnale song in YouTube from the existing YouTube tab")
        self.assertEqual(jarvis.clean_query(norm), "minnale song")
        norm2 = jarvis.normalize("play Munbe Vaa song on YouTube")
        self.assertEqual(jarvis.clean_query(norm2), "munbe vaa song")

        fake_html_resp = MagicMock(status_code=200, text='{"videoId":"dQw4w9WgXcQ"}')
        with patch("jarvis.access_level", return_value="LOCKED"), \
             patch("jarvis.network_permission.request_network_access", return_value=True), \
             patch("jarvis.ensure_browser_autoplay", return_value={"browser": "firefox"}), \
             patch("jarvis._trigger_browser_play_fallback"), \
             patch("jarvis.requests.get", return_value=fake_html_resp), \
             patch("jarvis.open_url_in_slot", return_value=True) as slot_mock, \
             patch("jarvis.subprocess.Popen") as popen_mock:
            ok = jarvis.play_on_youtube("Minnale song in YouTube from the existing YouTube tab")
        self.assertTrue(ok)
        popen_mock.assert_not_called()
        slot_mock.assert_called_once_with("song", "https://www.youtube.com/watch?v=dQw4w9WgXcQ", new_tab=False)

        # Lookup failure falls back cleanly to search_query URL
        with patch("jarvis.access_level", return_value="LOCKED"), \
             patch("jarvis.network_permission.request_network_access", return_value=True), \
             patch("jarvis.ensure_browser_autoplay", return_value={"browser": "firefox"}), \
             patch("jarvis.requests.get", side_effect=RuntimeError("offline")), \
             patch("jarvis.open_url_in_slot", return_value=True) as slot_mock2:
            ok2 = jarvis.play_on_youtube("Minnale song")
        self.assertTrue(ok2)
        slot_mock2.assert_called_once_with("song", "https://www.youtube.com/results?search_query=minnale%20song", new_tab=False)

    def test_streaming_urls_and_standby_voice_response_not_dropped(self):
        import jarvis
        sp_intent = jarvis.fast_path_media_intent("Play lofi beats on Spotify")
        self.assertEqual(sp_intent["intent"], "open_url")
        self.assertEqual(sp_intent["url"], "https://open.spotify.com/search/lofi%20beats")

        url_intent = jarvis.fast_path_media_intent("open https://music.youtube.com")
        self.assertEqual(url_intent["intent"], "open_url")
        self.assertEqual(url_intent["url"], "https://music.youtube.com")

        # Conversational words like "Okay" must respond instead of dropping as NOISE_WORDS
        fake_win = MagicMock()
        with patch("jarvis.respond") as respond_mock:
            jarvis._process_command("Okay", fake_win)
        respond_mock.assert_called_once()

        # Ollama disconnect speaks + shows error instead of silent drop
        with patch("jarvis.ollama_service.decide_action", return_value={"mode": "chat", "tool": None, "args": {}, "reply": "", "fallback": True}), \
             patch("jarvis.chat_streaming", side_effect=ConnectionError("offline")), \
             patch("jarvis.respond") as respond_mock2:
            jarvis._process_command("Tell me something interesting about space", fake_win)
        respond_mock2.assert_called_once()

    def test_single_song_tab_and_reusable_search_tab_with_new_tab_override(self):
        import jarvis
        with jarvis._browser_slot_lock:
            jarvis._browser_tab_slots["song"] = {"url": None, "win_id": None}
            jarvis._browser_tab_slots["search"] = {"url": None, "win_id": None}

        # 1) Song slot: default opens a tab in existing browser (NOT a separate window), tracks win_id, and reuses in-place
        with patch.dict(os.environ, {"DISPLAY": ":0"}), \
             patch("jarvis.shutil.which", side_effect=lambda name: f"/usr/bin/{name}" if name in ("wmctrl", "firefox") else None), \
             patch("jarvis._list_browser_window_ids", side_effect=[[], ["0x0a00001"]]), \
             patch("jarvis._launch_browser_url", return_value=True) as launch_mock:
            ok1 = jarvis.open_url_in_slot("song", "https://www.youtube.com/watch?v=11111111111")
        self.assertTrue(ok1)
        launch_mock.assert_called_once_with("https://www.youtube.com/watch?v=11111111111", new_window=False, new_tab=True)
        self.assertEqual(jarvis._browser_tab_slots["song"]["win_id"], "0x0a00001")

        with patch("jarvis._navigate_existing_window", return_value=True) as nav_mock, \
             patch("jarvis._launch_browser_url") as launch_mock2:
            ok2 = jarvis.open_url_in_slot("song", "https://www.youtube.com/watch?v=22222222222")
        self.assertTrue(ok2)
        nav_mock.assert_called_once_with("0x0a00001", "https://www.youtube.com/watch?v=22222222222")
        launch_mock2.assert_not_called()

        # 2) Search slot: reuses search tab; 'new tab' stays in existing browser; 'new window' opens separate window
        fake_win = MagicMock()
        with patch("jarvis.respond"), \
             patch("jarvis.open_url_browser", return_value=True) as open_mock:
            jarvis.handle_web_search(fake_win, "search python decorators")
            jarvis.handle_web_search(fake_win, "search rust tutorials in a new tab")
            jarvis.handle_web_search(fake_win, "open new tab")
            jarvis.handle_web_search(fake_win, "open new window")
            jarvis.handle_app_command(fake_win, "open chatgpt in a new window")
        self.assertEqual(open_mock.call_args_list[0][1], {"slot": "search", "new_tab": False})
        self.assertIn("q=python%20decorators", open_mock.call_args_list[0][0][0])
        self.assertEqual(open_mock.call_args_list[1][1], {"slot": "search", "new_tab": True})
        self.assertIn("q=rust%20tutorials", open_mock.call_args_list[1][0][0])
        self.assertEqual(open_mock.call_args_list[2][0], ("",))
        self.assertEqual(open_mock.call_args_list[2][1], {"new_tab": True})
        self.assertEqual(open_mock.call_args_list[3][0], ("",))
        self.assertEqual(open_mock.call_args_list[3][1], {"new_window": True})
        self.assertEqual(open_mock.call_args_list[4][1], {"slot": "search", "new_tab": False, "new_window": True})

        # Verify Firefox uses --new-tab for tabs and --new-window ONLY when new_window=True
        with patch("jarvis.ensure_browser_autoplay", return_value={"browser": "firefox", "launch_flags": [], "executable": "/usr/bin/firefox"}), \
             patch("jarvis.shutil.which", side_effect=lambda n: "/usr/bin/firefox" if n == "firefox" else None), \
             patch("jarvis.subprocess.Popen") as ff_popen:
            jarvis._launch_browser_url("https://chatgpt.com", new_window=False, new_tab=True)
            jarvis._launch_browser_url("https://chatgpt.com", new_window=True, new_tab=False)
        self.assertEqual(ff_popen.call_args_list[0][0][0], ["firefox", "--new-tab", "https://chatgpt.com"])
        self.assertEqual(ff_popen.call_args_list[1][0][0], ["firefox", "--new-window", "https://chatgpt.com"])

    def test_tanglish_understanding_and_fluent_tts_pronunciation(self):
        import jarvis
        import voice_manager

        # Tanglish song playback fast-path
        intent = jarvis.fast_path_media_intent("Minnale paattu podu")
        self.assertEqual(intent, {"intent": "play_youtube", "query": "minnale song", "new_tab": False})

        # Tanglish SOV app command & web search
        self.assertEqual(jarvis.parse_app_command("firefox open pannu"), ("open", "firefox"))
        fake_win = MagicMock()
        with patch("jarvis.respond"), \
             patch("jarvis.open_url_browser", return_value=True) as open_mock:
            self.assertTrue(jarvis.handle_web_search(fake_win, "ar rahman search pannu"))
        open_mock.assert_called_once_with(
            "https://www.google.com/search?q=ar%20rahman", slot="search", new_tab=False
        )

        # Tanglish instant greetings & end-session
        self.assertIsNotNone(jarvis.fast_reply("vanakkam"))
        self.assertIsNotNone(jarvis.fast_reply("epdi irukka"))
        self.assertTrue(jarvis.is_end_session("stop pannu"))

        # Tamil Unicode transliteration + Tanglish phonetic smoothing for Piper TTS
        tts_ready = voice_manager.prepare_tts_text("வணக்கம்! Nalla irukken, paattu podu.")
        self.assertNotIn("வ", tts_ready)
        self.assertIn("irukkayn", tts_ready.lower())
        self.assertIn("paattoo podoo", tts_ready.lower())

    def test_portable_browser_autoplay_firefox_chromium_and_play_fallback(self):
        import tempfile
        import jarvis

        # 1) Firefox profile: creates backup when user.js exists and is idempotent on repeat
        with tempfile.TemporaryDirectory() as tmpdir:
            prof = os.path.join(tmpdir, "abcd1234.default-release")
            os.makedirs(prof)
            user_js = os.path.join(prof, "user.js")
            with open(user_js, "w", encoding="utf-8") as f:
                f.write('user_pref("browser.startup.homepage", "about:home");\n')

            res1 = jarvis.ensure_firefox_autoplay(firefox_dir=tmpdir)
            self.assertTrue(res1["configured"])
            self.assertEqual(len(res1["updated_profiles"]), 1)
            self.assertEqual(len(res1["backups"]), 1)
            self.assertTrue(os.path.exists(res1["backups"][0]))
            with open(user_js, "r", encoding="utf-8") as f:
                content = f.read()
            self.assertIn('user_pref("media.autoplay.default", 0);', content)

            # Second run should not duplicate or create another backup
            res2 = jarvis.ensure_firefox_autoplay(firefox_dir=tmpdir)
            self.assertEqual(res2["updated_profiles"], [])
            self.assertEqual(res2["backups"], [])

        # 2) Chromium / Chrome / Brave / Edge uses --autoplay-policy=no-user-gesture-required
        with patch("jarvis.detect_default_browser", return_value=("google-chrome", "/usr/bin/google-chrome")):
            info = jarvis.ensure_browser_autoplay(force=True)
            self.assertEqual(info["browser"], "google-chrome")
            self.assertIn("--autoplay-policy=no-user-gesture-required", info["launch_flags"])
            with patch("jarvis.subprocess.Popen") as popen_mock:
                ok = jarvis._launch_browser_url("https://www.youtube.com/watch?v=dQw4w9WgXcQ")
            self.assertTrue(ok)
            popen_mock.assert_called_once()
            cmd_used = popen_mock.call_args[0][0]
            self.assertEqual(
                cmd_used,
                ["/usr/bin/google-chrome", "--autoplay-policy=no-user-gesture-required", "https://www.youtube.com/watch?v=dQw4w9WgXcQ"],
            )

        # 3) Delayed playback fallback: skips toggle if already playing; uses playerctl or xdotool otherwise
        with patch("jarvis.shutil.which", side_effect=lambda n: "/usr/bin/playerctl" if n == "playerctl" else None), \
             patch("jarvis.subprocess.run", return_value=MagicMock(returncode=0, stdout="Playing\n")) as run_mock:
            out = jarvis._trigger_browser_play_fallback(win_id="0x1", delay=0)
        self.assertEqual(out, "already_playing")
        run_mock.assert_called_once()

        with patch("jarvis.shutil.which", side_effect=lambda n: "/usr/bin/playerctl" if n == "playerctl" else None), \
             patch("jarvis.subprocess.run", side_effect=[
                 MagicMock(returncode=0, stdout="Paused\n"),
                 MagicMock(returncode=0, stdout=""),
             ]) as run_mock2:
            out2 = jarvis._trigger_browser_play_fallback(win_id="0x1", delay=0)
        self.assertEqual(out2, "playerctl_play")
        self.assertEqual(run_mock2.call_args_list[1][0][0], ["playerctl", "play"])

        with patch.dict(os.environ, {"DISPLAY": ":0"}), \
             patch("jarvis.shutil.which", side_effect=lambda n: "/usr/bin/xdotool" if n == "xdotool" else None), \
             patch("jarvis.subprocess.run", return_value=MagicMock(returncode=0)) as xdo_mock:
            out3 = jarvis._trigger_browser_play_fallback(win_id="0x1", delay=0)
        self.assertEqual(out3, "xdotool_k")
        xdo_mock.assert_called_once_with(["xdotool", "key", "k"], capture_output=True, timeout=2)

    def test_fast_path_media_intent_skips_ollama_even_in_buddy_mode(self):
        import jarvis
        intent = jarvis.fast_path_media_intent("Play Minnale song in YouTube from the existing YouTube tab")
        self.assertEqual(intent, {"intent": "play_youtube", "query": "minnale song", "new_tab": False})

        fake_win = MagicMock()
        with patch("jarvis.current_personality", return_value="buddy"), \
             patch("jarvis.respond") as respond_mock, \
             patch("jarvis.play_on_youtube", return_value=True) as yt_mock, \
             patch("jarvis.ollama_service.decide_action") as llm_mock:
            jarvis._process_command("Play Minnale song in YouTube from the existing YouTube tab", fake_win)
        llm_mock.assert_not_called()
        yt_mock.assert_called_once_with("minnale song", new_tab=False)
        respond_mock.assert_called_once()

    def test_record_audio_fires_on_capture_stop_with_500ms_cutoff(self):
        import numpy as np
        import jarvis

        speech_chunk = (np.full(jarvis.CHUNK, 2500, dtype=np.int16)).tobytes()
        trailing_silence = (np.zeros(jarvis.CHUNK, dtype=np.int16)).tobytes()
        # 2 speech chunks + 7 trailing silence chunks (7 * 80ms = 560ms >= 500ms cutoff)
        chunks = [speech_chunk] * 2 + [trailing_silence] * 20

        class _FakeMic:
            def __init__(self, items):
                self._it = iter(items)
            def get_read_available(self):
                return 0
            def read(self, _n, exception_on_overflow=False):
                return next(self._it)

        events = []
        arr = jarvis.record_audio(
            _FakeMic(chunks),
            max_seconds=5,
            silence_seconds=0.5,
            start_timeout=4.0,
            return_array=True,
            pre_roll_ms=300,
            on_capture_stop=lambda: events.append("TRANSCRIBING"),
        )
        self.assertEqual(events, ["TRANSCRIBING"])
        # 2 speech + 7 silence = 9 chunks (720ms) — stopped early without waiting 5s
        self.assertEqual(len(arr), 9 * jarvis.CHUNK)

    def test_whisper_domain_hotwords_and_transcribe_priming(self):
        import numpy as np
        import jarvis

        for term in (
            "ChatGPT", "Firefox", "YouTube", "Google", "GitHub", "Gemini",
            "Spotify", "Venmadhiye", "Mudhal Nee Mudivum Nee", "Minnale",
            "browser", "login", "search",
        ):
            self.assertIn(term.lower(), jarvis.WHISPER_PROMPT.lower())
            self.assertIn(term.lower(), jarvis.WHISPER_HOTWORDS.lower())

        fake_seg = MagicMock(text=" open ChatGPT in Firefox ", no_speech_prob=0.1, avg_logprob=-0.2)
        fake_whisper = MagicMock()
        fake_whisper.transcribe.return_value = ([fake_seg], MagicMock())
        out = jarvis.transcribe_audio(fake_whisper, np.zeros(1600, dtype=np.float32), beam_size=2)
        self.assertEqual(out, "open ChatGPT in Firefox")
        kwargs = fake_whisper.transcribe.call_args[1]
        self.assertEqual(kwargs["initial_prompt"], jarvis.WHISPER_PROMPT)
        self.assertEqual(kwargs["hotwords"], jarvis.WHISPER_HOTWORDS)
        self.assertEqual(jarvis._strip_hallucination(jarvis.WHISPER_HOTWORDS), "")

    def test_website_aliases_browser_search_routing_and_firefox_login_note(self):
        import jarvis

        fake_win = MagicMock()
        # 1) Direct website aliases ("open chatgpt", "open chat gpt", "open chatgbt", "open github", "open gmail")
        for cmd, expected_url in (
            ("open chatgpt", "https://chatgpt.com"),
            ("open chat gpt", "https://chatgpt.com"),
            ("open chatgbt", "https://chatgpt.com"),
            ("open github", "https://github.com"),
            ("open gmail", "https://mail.google.com"),
            ("login to chatgpt", "https://chatgpt.com"),
        ):
            with patch("jarvis.find_app", return_value=None), \
                 patch("jarvis.respond") as respond_mock, \
                 patch("jarvis.open_url_browser", return_value=True) as open_mock:
                jarvis._process_command(cmd, fake_win)
            open_mock.assert_called_once_with(expected_url, slot="search", new_tab=False)
            spoken = respond_mock.call_args[0][1]
            self.assertNotIn("couldn't find an application", spoken.lower())
            self.assertIn("firefox", spoken.lower())
            self.assertIn("without storing passwords", spoken.lower())

        # 2) "open browser and search for <X>" stays unsplit and opens reusable search tab
        with patch("jarvis.respond") as respond_mock2, \
             patch("jarvis.open_url_browser", return_value=True) as open_mock2, \
             patch("jarvis.launch_app") as launch_mock2:
            jarvis._process_command("open browser and search for Mudhal Nee Mudivum Nee", fake_win)
        launch_mock2.assert_not_called()
        open_mock2.assert_called_once_with(
            "https://www.google.com/search?q=mudhal%20nee%20mudivum%20nee",
            slot="search",
            new_tab=False,
        )
        self.assertNotIn("couldn't find an application", respond_mock2.call_args[0][1].lower())

    def test_song_correction_noise_stripping(self):
        import jarvis

        cases = [
            ("Play Finale, not Finale, it's Venmadhiye", "venmadhiye"),
            ("Play Finale, actually it's Mudhal Nee Mudivum Nee", "mudhal nee mudivum nee"),
            ("Play Venmadhiye, not Finale", "venmadhiye"),
            ("actually it's Minnale, play it", "minnale"),
            ("actually it's Minnale, play the song", "minnale song"),
        ]
        for phrase, expected in cases:
            intent = jarvis.fast_path_media_intent(phrase)
            self.assertIsNotNone(intent, msg=f"No intent for {phrase!r}")
            self.assertEqual(intent["intent"], "play_youtube")
            self.assertEqual(intent["query"], expected, msg=f"Bad cleaned query for {phrase!r}")

        self.assertEqual(
            jarvis.clean_query(jarvis.normalize("not finale, it's Venmadhiye song")),
            "venmadhiye song",
        )
        self.assertEqual(
            jarvis.clean_query(jarvis.normalize("actually it's Mudhal Nee Mudivum Nee")),
            "mudhal nee mudivum nee",
        )

    def test_multilingual_transcribe_hallucination_filter_and_live_release_lookup(self):
        import datetime
        import numpy as np
        import jarvis

        # 1) Whisper transcribe params + segment noise suppression + YouTube hallucination filtering
        good_seg = MagicMock(text=" ippo enna padam release aayirukku", no_speech_prob=0.1, avg_logprob=-0.2)
        noisy_seg = MagicMock(text="you can see the link in the description below", no_speech_prob=0.65, avg_logprob=-1.2)
        fake_whisper = MagicMock()
        fake_whisper.transcribe.return_value = ([good_seg, noisy_seg], MagicMock())
        out = jarvis.transcribe_audio(fake_whisper, np.zeros(1600, dtype=np.float32))
        self.assertEqual(out, "ippo enna padam release aayirukku")
        kw = fake_whisper.transcribe.call_args[1]
        self.assertIsNone(kw["language"])
        self.assertEqual(kw["task"], "transcribe")
        self.assertFalse(kw["condition_on_previous_text"])
        self.assertTrue(kw["vad_filter"])
        self.assertEqual(kw["no_speech_threshold"], 0.6)
        self.assertEqual(kw["log_prob_threshold"], -1.0)

        for junk in (
            "You can see the link in the description below.",
            "Thanks for watching!",
            "Thank you for watching.",
            "Please like and subscribe.",
            "Subtitles by the Amara.org community",
        ):
            self.assertEqual(jarvis._strip_hallucination(junk), "", msg=f"Hallucination leaked: {junk!r}")

        # 2) Live release & theatrical movie query detection (Tanglish + English)
        curr_year = str(datetime.datetime.now().year)
        q_ta = jarvis.build_live_info_search_query("ippo enna padam release aayirukku")
        self.assertIsNotNone(q_ta)
        self.assertIn("tamil", q_ta.lower())
        self.assertIn(curr_year, q_ta)
        self.assertIsNone(jarvis.build_live_info_search_query("Tell me about Tamil films"))

        fake_win = MagicMock()
        # With live web summary when online -> speaks summary directly without Ollama guessing
        with patch("jarvis.access_level", return_value="FULL"), \
             patch("jarvis.tool_registry.execute_tool", return_value={"status": "success", "answer": "Amaran and Viduthalai 2 are currently running in theatres."}), \
             patch("jarvis.respond") as respond_mock, \
             patch("jarvis.ollama_service.decide_action") as llm_mock:
            jarvis._process_command("ippo enna padam release aayirukku", fake_win)
        llm_mock.assert_not_called()
        self.assertIn("Amaran", respond_mock.call_args[0][1])

        # Without instant summary -> opens reusable Firefox search tab instead of hallucinating
        with patch("jarvis.access_level", return_value="FULL"), \
             patch("jarvis.tool_registry.execute_tool", return_value={"status": "success", "answer": "", "abstract": "", "open_browser_url": f"https://www.google.com/search?q=movies%20{curr_year}"}), \
             patch("jarvis.open_url_browser", return_value=True) as open_mock, \
             patch("jarvis.respond") as respond_mock2, \
             patch("jarvis.ollama_service.decide_action") as llm_mock2:
            jarvis._process_command("what movies are running in theatres right now", fake_win)
        llm_mock2.assert_not_called()
        open_mock.assert_called_once()
        self.assertEqual(open_mock.call_args[1], {"slot": "search", "new_tab": False})
        self.assertIn(curr_year, respond_mock2.call_args[0][1])

    def test_screenshot_fixes_model_awareness_cli_terminal_typing_and_hud(self):
        import jarvis

        # 1) HUD CSS ensures #log-drawer never overlaps #bottom-dock and includes PERSONA/MODEL badges
        self.assertIn("bottom: 138px", jarvis.HTML_GUI)
        self.assertIn("#bottom-dock", jarvis.HTML_GUI)
        self.assertIn('id="b-persona"', jarvis.HTML_GUI)
        self.assertIn('id="b-model"', jarvis.HTML_GUI)

        # 2) 'what are you doing' does not collide with 'what are you'; model query returns real stack
        doing = jarvis.fast_reply("what are you doing")
        self.assertIsNotNone(doing)
        self.assertNotIn("desktop companion", doing.lower())

        model_ans = jarvis.fast_reply("which model are you currently using")
        self.assertIsNotNone(model_ans)
        self.assertIn(jarvis.OLLAMA_MODEL, model_ans)
        self.assertIn(jarvis.WHISPER_MODEL, model_ans)
        self.assertIn(jarvis.current_voice(), model_ans)

        # 3) CLI binary launch & 'open agy in terminal' / 'agy in the terminal'
        fake_win = MagicMock()
        for phrase in ("can you open agy in terminal", "agy in the terminal"):
            with patch("jarvis.access_level", return_value="FULL"), \
                 patch("jarvis.find_cli_app", return_value="/home/sabhari/.local/bin/agy"), \
                 patch("jarvis._launch_cli_in_terminal", return_value=(True, ["/usr/bin/gnome-terminal", "--", "bash", "-lc", "agy; exec bash"])) as term_mock, \
                 patch("jarvis.respond") as resp_mock, \
                 patch("jarvis.ollama_service.decide_action") as llm_mock:
                jarvis._process_command(phrase, fake_win)
            llm_mock.assert_not_called()
            term_mock.assert_called_once_with("agy")
            self.assertIn("opening agy in terminal", resp_mock.call_args[0][1].lower())

        # 'open agy' finds CLI binary via find_cli_app instead of 'App Not Found'
        with patch("jarvis.find_app", return_value=None), \
             patch("jarvis.find_cli_app", return_value="/home/sabhari/.local/bin/agy"), \
             patch("jarvis._launch_cli_in_terminal", return_value=(True, [])) as term_mock2, \
             patch("jarvis.respond") as resp_mock2:
            jarvis._process_command("open agy", fake_win)
        term_mock2.assert_called_once_with("/home/sabhari/.local/bin/agy")
        self.assertNotIn("couldn't find an application", resp_mock2.call_args[0][1].lower())

        # 4) 'type agy in the terminal' focuses terminal and types only 'agy'
        with patch("jarvis._focus_window_hint", return_value=True) as focus_mock, \
             patch("jarvis._type_text", return_value=True) as type_mock, \
             patch("jarvis.ui_message") as ui_msg_mock, \
             patch("jarvis.ui_status"):
            jarvis._process_command("type agy in the terminal", fake_win)
        focus_mock.assert_called_once_with("terminal")
        type_mock.assert_called_once_with("agy")
        self.assertEqual(ui_msg_mock.call_args[0][2], "[typed in terminal] agy")

    def test_universal_typing_terminal_model_queries_mic_toggle_and_audio_norm(self):
        import numpy as np
        import jarvis

        fake_win = MagicMock()
        # 1) Universal typing targets (arbitrary apps/open windows + leading 'in <app>, type ...' + press enter)
        with patch("jarvis._list_open_window_titles", return_value=["0x1 0 host my obsidian vault"]), \
             patch("jarvis._focus_window_hint", return_value=True) as focus_mock, \
             patch("jarvis._type_text", return_value=True) as type_mock, \
             patch("jarvis.shutil.which", return_value="/usr/bin/xdotool"), \
             patch("jarvis.subprocess.run") as run_mock, \
             patch("jarvis.ui_message"), \
             patch("jarvis.ui_status"):
            jarvis._process_command("type daily notes in obsidian and press enter", fake_win)
        focus_mock.assert_called_once_with("obsidian")
        type_mock.assert_called_once_with("daily notes")
        run_mock.assert_called_once_with(["xdotool", "key", "Return"], capture_output=True, timeout=2)

        with patch("jarvis._focus_window_hint", return_value=True) as focus_mock2, \
             patch("jarvis._type_text", return_value=True) as type_mock2, \
             patch("jarvis.ui_message"), \
             patch("jarvis.ui_status"):
            jarvis._process_command("in the terminal, type git status", fake_win)
        focus_mock2.assert_called_once_with("terminal")
        type_mock2.assert_called_once_with("git status")

        # Regular prose with 'in the ...' does not get stripped as a window target
        text_plain, tgt_plain, enter_plain = jarvis._parse_typing_payload("hello in the morning")
        self.assertEqual((text_plain, tgt_plain, enter_plain), ("hello in the morning", None, False))

        # 2) 'open terminal and run <cmd>' stays unified and launches inside terminal
        with patch("jarvis.access_level", return_value="FULL"), \
             patch("jarvis.find_cli_app", return_value="/usr/bin/htop"), \
             patch("jarvis._launch_cli_in_terminal", return_value=(True, [])) as term_mock, \
             patch("jarvis.respond") as resp_mock, \
             patch("jarvis.ollama_service.decide_action") as llm_mock:
            jarvis._process_command("open terminal and run htop", fake_win)
        llm_mock.assert_not_called()
        term_mock.assert_called_once_with("htop")
        self.assertIn("opening htop in terminal", resp_mock.call_args[0][1].lower())

        # 3) Universal natural model/stack phrasing
        for q in (
            "tell me what llm you are running",
            "which whisper model do you use",
            "what ai model is currently active",
        ):
            ans = jarvis.fast_reply(jarvis.normalize(q))
            self.assertIsNotNone(ans, msg=f"Missed model query: {q!r}")
            self.assertIn(jarvis.OLLAMA_MODEL, ans)

        # 4) Low-gain laptop mic audio normalization removes DC offset and boosts peak safely
        quiet = np.full(1600, 0.02, dtype=np.float32) + np.sin(np.linspace(0, 20, 1600, dtype=np.float32)) * np.float32(0.05)
        boosted = jarvis.normalize_audio_for_stt(quiet)
        self.assertLess(abs(float(np.mean(boosted))), 1e-4)
        self.assertGreater(float(np.max(np.abs(boosted))), 0.6)
        self.assertLessEqual(float(np.max(np.abs(boosted))), 1.0)

        # 5) Chat-first mic pause toggle in HUD & API
        self.assertIn('id="btn-mic"', jarvis.HTML_GUI)
        jarvis.set_mic_muted(False)
        self.assertFalse(jarvis.is_mic_muted())
        self.assertTrue(jarvis.Api().toggle_mic())
        self.assertTrue(jarvis.is_mic_muted())
        jarvis.set_mic_muted(False)

    def test_offline_human_speed_voice_to_type_plugin(self):
        import jarvis

        # 1) Dictation cue formatting (offline) & human-speed delay profile validation
        self.assertEqual(
            jarvis._format_dictation_text("hello comma world period new line second line question mark"),
            "hello, world.\nsecond line?",
        )
        d_low, gap_plain = jarvis.compute_human_typing_delay_ms("abc", speed="human")
        d_punct, gap_punct = jarvis.compute_human_typing_delay_ms("A.", speed="human")
        self.assertGreaterEqual(d_low, 42)
        self.assertLessEqual(d_low, 130)
        self.assertGreater(gap_punct, 0.1)

        # 2) _type_text uses xdotool bursts + human delays + Return for newlines (zero network calls)
        fake_win = MagicMock()
        with patch("jarvis.shutil.which", return_value="/usr/bin/xdotool"), \
             patch("jarvis.time.sleep"), \
             patch("jarvis.subprocess.run", return_value=MagicMock(returncode=0)) as run_mock:
            ok = jarvis._type_text("hi\nbye", speed="human")
        self.assertTrue(ok)
        calls = [c[0][0] for c in run_mock.call_args_list]
        self.assertTrue(any(c == ["xdotool", "key", "Return"] for c in calls))
        self.assertTrue(any(c[:4] == ["xdotool", "type", "--clearmodifiers", "--delay"] for c in calls))

        # 3) Live offline voice-to-type session: activate -> dictate multiple turns -> auto-space -> stop typing
        jarvis.set_typing_mode(False)
        self.assertIn('id="btn-type"', jarvis.HTML_GUI)
        try:
            with patch("jarvis.respond"):
                jarvis._process_command("voice to type", fake_win)
            self.assertTrue(jarvis.typing_mode_on())

            # First spoken sentence -> typed without leading space
            with patch("jarvis.time.sleep"), \
                 patch("jarvis._type_text", return_value=True) as t_mock1, \
                 patch("jarvis.ui_message"), \
                 patch("jarvis.ui_status"), \
                 patch("jarvis.ollama_service.decide_action") as llm_mock:
                jarvis._process_command("First line period new line", fake_win)
            llm_mock.assert_not_called()
            t_mock1.assert_called_once_with("First line.\n", add_leading_space=False)

            # Second spoken sentence after newline -> no extra space added
            with patch("jarvis.time.sleep"), \
                 patch("jarvis._type_text", return_value=True) as t_mock2, \
                 patch("jarvis.ui_message"), \
                 patch("jarvis.ui_status"):
                jarvis._process_command("Second sentence", fake_win)
            t_mock2.assert_called_once_with("Second sentence", add_leading_space=False)

            # Third spoken chunk without newline -> automatic space separation!
            with patch("jarvis.time.sleep"), \
                 patch("jarvis._type_text", return_value=True) as t_mock3, \
                 patch("jarvis.ui_message"), \
                 patch("jarvis.ui_status"):
                jarvis._process_command("continues smoothly", fake_win)
            t_mock3.assert_called_once_with("continues smoothly", add_leading_space=True)

            # HUD TYPE toggle while mic was paused unmutes mic for instant offline dictation
            jarvis.set_typing_mode(False)
            jarvis.set_mic_muted(True)
            self.assertTrue(jarvis.Api().toggle_typing_plugin())
            self.assertTrue(jarvis.typing_mode_on())
            self.assertFalse(jarvis.is_mic_muted())
            self.assertIn("cmd.blur()", jarvis.HTML_GUI)

            # Never types into JARVIS's own chat box when JARVIS window itself has focus
            with patch("jarvis._is_self_window_focused", return_value=True), \
                 patch("jarvis._type_text") as t_self_mock, \
                 patch("jarvis.ui_message") as ui_msg_self, \
                 patch("jarvis.ui_status"):
                jarvis._process_command("should not type inside chat", fake_win, source="voice")
            t_self_mock.assert_not_called()
            self.assertIn("click into an external window", ui_msg_self.call_args[0][2].lower())

            # Chat-box submissions while TYPE is ON behave as normal chat/commands, not dictation echo
            with patch("jarvis._type_text") as t_chat_mock, \
                 patch("jarvis.fast_reply", return_value="Hey! How can I help?"), \
                 patch("jarvis.respond") as resp_chat:
                jarvis._process_command("hello", fake_win, source="chat")
            t_chat_mock.assert_not_called()
            resp_chat.assert_called_once()

            # 'new terminal' & 'open new terminal' route cleanly to Terminal app instead of bash exit 127
            self.assertEqual(jarvis.parse_app_command("new terminal"), ("open", "terminal"))
            self.assertEqual(jarvis.parse_app_command("open new terminal"), ("open", "terminal"))

            with patch("jarvis.respond"):
                jarvis._process_command("stop typing", fake_win, source="chat")
            self.assertFalse(jarvis.typing_mode_on())
        finally:
            jarvis.set_typing_mode(False)
            jarvis.set_mic_muted(False)

    def test_screenshot2_caption_layout_clean_search_summary_and_followup_recall(self):
        import jarvis

        # 1) Caption box sits in flex #bottom-dock above #inputbar without slicing
        self.assertIn("#bottom-dock", jarvis.HTML_GUI)
        self.assertIn("bottom: 138px", jarvis.HTML_GUI)
        self.assertIn("max-height: 70px", jarvis.HTML_GUI)
        self.assertIn("-webkit-line-clamp: 3", jarvis.HTML_GUI)

        fake_win = MagicMock()
        orig_mem = list(jarvis.chat_memory)
        orig_last_search = dict(jarvis._last_browser_search)
        fake_results = {
            "status": "success",
            "results": [
                {"title": "Attack on Titan", "snippet": "Dark fantasy action series", "url": "https://example.com/aot"},
                {"title": "Demon Slayer", "snippet": "Supernatural sword-fighting anime", "url": "https://example.com/ds"},
            ],
            "message": "Attack on Titan — Dark fantasy action series",
        }
        try:
            jarvis.chat_memory.clear()
            jarvis._last_browser_search.update({"query": "", "url": "", "results": [], "summary": ""})

            # 2) Clean query extraction + browser open + live info summary + chat_memory recording
            with patch("jarvis.access_level", return_value="FULL"), \
                 patch("jarvis.open_url_browser", return_value=True) as open_mock, \
                 patch("jarvis.tool_registry.execute_tool", return_value=fake_results) as exec_mock, \
                 patch("jarvis.mem_add_turn"), \
                 patch("jarvis.ollama_service.summarize_tool_result", return_value="A summary that omits all result titles."), \
                 patch("jarvis.respond") as resp_mock:
                jarvis._process_command(
                    "can you search the popular anime in browser and list it and also i want some info",
                    fake_win,
                    source="chat",
                )
            open_mock.assert_called_once()
            opened_url = open_mock.call_args[0][0]
            self.assertIn("google.com/search?q=popular%20anime", opened_url)
            self.assertNotIn("also", opened_url.lower())
            exec_mock.assert_called_once_with(
                "jarvis",
                "web_search_permission",
                {"query": "popular anime"},
                confirm_cb=jarvis._ui_confirm_cb,
            )
            self.assertEqual(jarvis._last_browser_search.get("query"), "popular anime")
            spoken_texts = [c[0][1] for c in resp_mock.call_args_list]
            self.assertTrue(any("Attack on Titan" in t for t in spoken_texts))

            # 3) Follow-up phrases reuse _last_browser_search['query'] instead of asking for clarification
            for follow in (
                "list the info here with the list",
                "i mean the information i asked you from the browser",
            ):
                with patch("jarvis.access_level", return_value="FULL"), \
                     patch("jarvis.tool_registry.execute_tool", return_value=fake_results) as follow_exec, \
                     patch("jarvis.mem_add_turn"), \
                     patch("jarvis.ollama_service.summarize_tool_result", return_value="A summary that omits all result titles."), \
                     patch("jarvis.respond") as follow_resp:
                    jarvis._process_command(follow, fake_win, source="chat")
                follow_exec.assert_called_once_with(
                    "jarvis",
                    "web_search_permission",
                    {"query": "popular anime"},
                    confirm_cb=jarvis._ui_confirm_cb,
                )
                self.assertIn("Attack on Titan", follow_resp.call_args[0][1])

            # 4) Contextual 'yes' after a clarifying '?' reply must NOT be swallowed by fast_reply('Got it.')
            jarvis.chat_memory.append({"role": "assistant", "content": "What information are you looking for?"})
            with patch("jarvis.access_level", return_value="FULL"), \
                 patch("jarvis.ollama_service.decide_action", return_value={"mode": "chat", "reply": "Here are the anime details."}) as llm_mock, \
                 patch("jarvis.mem_add_turn"), \
                 patch("jarvis.ui_status"), \
                 patch("jarvis.respond") as yes_resp:
                jarvis._process_command("yes", fake_win, source="chat")
            llm_mock.assert_called_once()
            self.assertNotEqual(yes_resp.call_args[0][1], "Got it.")
        finally:
            jarvis.chat_memory[:] = orig_mem
            jarvis._last_browser_search.update(orig_last_search)

    def test_screenshot3_real_file_create_location_recall_orb_clear_and_type_focus(self):
        import os
        import shutil
        import tempfile
        import jarvis

        # 1) Orb spacing avoids colliding with #status and top title; send() keeps focus blurred when TYPE is ON
        self.assertIn("cy = H / 2 - 48", jarvis.HTML_GUI)
        self.assertIn("Math.min(W, H) * 0.225", jarvis.HTML_GUI)
        self.assertIn("H - m - 10", jarvis.HTML_GUI)
        self.assertNotIn("H - m - 150", jarvis.HTML_GUI)
        self.assertIn("if (typingOn) cmd.blur();", jarvis.HTML_GUI)

        fake_win = MagicMock()
        orig_mem = list(jarvis.chat_memory)
        orig_last_file = dict(jarvis._last_created_file)
        tmpdir = tempfile.mkdtemp(dir=os.path.dirname(jarvis.__file__))
        try:
            jarvis.chat_memory.clear()
            jarvis._last_created_file.update({"path": "", "folder": "", "content": ""})

            # 2) 'create the text document and write hello it is from jarvis' creates a real file on disk
            with patch("jarvis.access_level", return_value="FULL"), \
                 patch("jarvis.user_folder", return_value=tmpdir), \
                 patch("jarvis.mem_add_turn"), \
                 patch("jarvis.mem_log_action"), \
                 patch("jarvis.ollama_service.decide_action") as llm_mock, \
                 patch("jarvis.respond") as resp_mock:
                jarvis._process_command("create the text document and write hello it is from jarvis", fake_win, source="chat")

            llm_mock.assert_not_called()
            created_path = jarvis._last_created_file.get("path", "")
            self.assertTrue(created_path.startswith(tmpdir))
            self.assertTrue(os.path.exists(created_path))
            with open(created_path, "r", encoding="utf-8") as f:
                self.assertEqual(f.read(), "hello it is from jarvis")
            self.assertIn(created_path, resp_mock.call_args[0][1])

            # 3) Follow-up 'where the file is located' immediately answers with the exact created filepath
            with patch("jarvis.mem_add_turn"), \
                 patch("jarvis.ollama_service.decide_action") as llm_follow_mock, \
                 patch("jarvis.respond") as loc_resp:
                jarvis._process_command("where the file is located", fake_win, source="chat")
            llm_follow_mock.assert_not_called()
            self.assertIn(created_path, loc_resp.call_args[0][1])

            # 4) Explicit named file on Desktop works cleanly too
            with patch("jarvis.access_level", return_value="FULL"), \
                 patch("jarvis.user_folder", return_value=tmpdir), \
                 patch("jarvis.mem_add_turn"), \
                 patch("jarvis.mem_log_action"), \
                 patch("jarvis.respond") as named_resp:
                jarvis._process_command("create a text file named greeting.txt on desktop and write hello desktop", fake_win, source="chat")
            named_path = os.path.join(tmpdir, "greeting.txt")
            self.assertTrue(os.path.exists(named_path))
            with open(named_path, "r", encoding="utf-8") as f:
                self.assertEqual(f.read(), "hello desktop")
            self.assertIn(named_path, named_resp.call_args[0][1])
        finally:
            jarvis.chat_memory[:] = orig_mem
            jarvis._last_created_file.update(orig_last_file)
            shutil.rmtree(tmpdir, ignore_errors=True)

    def test_browser_answer_in_jarvis_persisted_and_wmctrl_tab_recovery(self):
        import jarvis

        fake_win = MagicMock()
        orig_mem = list(jarvis.chat_memory)
        orig_last = dict(jarvis._last_browser_search)
        fake_results = {
            "status": "success",
            "results": [
                {"title": "Top Anime - MyAnimeList", "snippet": "Attack on Titan, Death Note, Demon Slayer", "url": "https://myanimelist.net/topanime.php"}
            ],
            "message": "Top Anime - MyAnimeList: Attack on Titan, Death Note, Demon Slayer",
        }
        try:
            jarvis.chat_memory.clear()
            jarvis._last_browser_search.update({"query": "", "url": "", "results": [], "summary": ""})

            # 1) Direct 'search X using the browser and i want answer in the jarvis' answers cleanly in JARVIS
            with patch("jarvis.access_level", return_value="FULL"), \
                 patch("jarvis.open_url_browser", return_value=True) as open_mock, \
                 patch("jarvis.tool_registry.execute_tool", return_value=fake_results), \
                 patch("jarvis.mem_add_turn"), \
                 patch("jarvis.mem_meta_set") as meta_set_mock, \
                 patch("jarvis.ui_status"), \
                 patch("jarvis.respond") as resp_mock:
                jarvis._process_command(
                    "search popular anime using the browser and i want answer in the jarvis",
                    fake_win,
                    source="chat",
                )
            self.assertIn("google.com/search?q=popular%20anime", open_mock.call_args[0][0])
            self.assertIn("Attack on Titan", resp_mock.call_args[0][1])
            meta_set_mock.assert_called()

            # 2) Clear RAM _last_browser_search -> 'i search the info using the browser and i want answer in the jarvis'
            #    recovers active Firefox tab title via wmctrl -l instead of failing or staying idle
            jarvis._last_browser_search.update({"query": "", "url": "", "results": [], "summary": ""})
            wmctrl_out = MagicMock(returncode=0, stdout="0x02a00003  0 host popular anime - Google Search — Mozilla Firefox\n")
            with patch("jarvis.access_level", return_value="FULL"), \
                 patch("jarvis.mem_meta_get", return_value=None), \
                 patch("jarvis.shutil.which", side_effect=lambda cmd: "/usr/bin/wmctrl" if cmd == "wmctrl" else None), \
                 patch("jarvis.subprocess.run", return_value=wmctrl_out), \
                 patch("jarvis.tool_registry.execute_tool", return_value=fake_results) as exec_mock2, \
                 patch("jarvis.mem_add_turn"), \
                 patch("jarvis.mem_meta_set"), \
                 patch("jarvis.ui_status"), \
                 patch("jarvis.respond") as resp_mock2:
                jarvis._process_command(
                    "now i search the info using the browser and i want answer in the jarvis",
                    fake_win,
                    source="chat",
                )
            exec_mock2.assert_called_once_with(
                "jarvis",
                "web_search_permission",
                {"query": "popular anime"},
                confirm_cb=jarvis._ui_confirm_cb,
            )
            self.assertIn("Attack on Titan", resp_mock2.call_args[0][1])

            # 3) YouTube 'search bar' phrase strips cleanly and TTS self-echo guard rejects JARVIS's own prompt
            yt_intent = jarvis.fast_path_media_intent("in youtube search bar search for veezha veera")
            self.assertIsNotNone(yt_intent)
            self.assertEqual(yt_intent.get("query"), "veezha veera")

            jarvis._record_tts_spoken("What is the file name and what type of file is it?")
            with patch("jarvis.voice_manager.is_speaking", return_value=False):
                self.assertTrue(jarvis._is_tts_echo("What's the file name, and what type of file is it?"))
                self.assertFalse(jarvis._is_tts_echo("open youtube and play veezha veera"))
        finally:
            jarvis.chat_memory[:] = orig_mem
            jarvis._last_browser_search.update(orig_last)

    def test_screenshot4_wake_latency_trailing_trim_open_source_search_and_halfscreen_hud(self):
        import numpy as np
        import jarvis

        # 1) Responsive half-screen CSS prevents #title ('J.A.R.V.I.S') overlapping #controls ('MIC: ON')
        self.assertIn("@media (max-width: 1220px)", jarvis.HTML_GUI)
        self.assertLessEqual(jarvis.WAKE_THRESHOLD, 0.25)
        self.assertLessEqual(jarvis.WAKE_BEEP_MS, 80)

        # 2) Quiet laptop mic speech is smoothly boosted for openWakeWord via EMA without amplifying silence
        jarvis._VOICE_SESSION.reset_wake_envelope()
        quiet_speech = np.full(jarvis.CHUNK, 160, dtype=np.int16)
        boosted = quiet_speech
        for _ in range(8):
            boosted = jarvis._prepare_wake_chunk(quiet_speech)
        self.assertGreater(float(np.mean(boosted)), float(np.mean(quiet_speech)) * 2.0)

        pure_silence = np.full(jarvis.CHUNK, 10, dtype=np.int16)
        untouched = jarvis._prepare_wake_chunk(pure_silence)
        self.assertEqual(int(np.mean(untouched)), 10)
        jarvis._VOICE_SESSION.reset_wake_envelope()

        # 3) record_audio trims excessive dead trailing silence beyond 2 pad chunks to speed up Whisper
        quiet = (np.full(jarvis.CHUNK, 40, dtype=np.int16)).tobytes()
        speech = (np.full(jarvis.CHUNK, 950, dtype=np.int16)).tobytes()
        stream_chunks = [quiet] * 5 + [speech] * 4 + [quiet] * 10

        class _FakeMic:
            def __init__(self, chunks):
                self._it = iter(chunks)
            def get_read_available(self):
                return 0
            def read(self, _n, exception_on_overflow=False):
                return next(self._it)

        arr = jarvis.record_audio(
            _FakeMic(stream_chunks),
            max_seconds=5,
            silence_seconds=0.6,
            start_timeout=4.0,
            return_array=True,
            pre_roll_ms=240,
        )
        self.assertIsNotNone(arr)
        # 3 pre-roll + 4 speech + 2 trailing pad = 9 chunks (dead 0.6s trailing silence trimmed)
        self.assertLessEqual(len(arr), 10 * jarvis.CHUNK)

        # 4) 'open source Jarvis' + 'can you open it on GitHub?' preserves topic words & opens top GitHub repo
        fake_win = MagicMock()
        orig_mem = list(jarvis.chat_memory)
        orig_last = dict(jarvis._last_browser_search)
        gh_results = {
            "status": "success",
            "results": [
                {"title": "awesome-jarvis", "snippet": "Open source AI Jarvis companion on GitHub", "url": "https://github.com/example/open-source-jarvis"}
            ],
            "message": "awesome-jarvis: Open source AI Jarvis companion",
        }
        try:
            jarvis.chat_memory.clear()
            with patch("jarvis.access_level", return_value="FULL"), \
                 patch("jarvis.tool_registry.execute_tool", return_value=gh_results) as exec_mock, \
                 patch("jarvis.open_url_browser", return_value=True) as open_mock, \
                 patch("jarvis.mem_add_turn"), \
                 patch("jarvis.mem_meta_set"), \
                 patch("jarvis.ui_status"), \
                 patch("jarvis.respond") as resp_mock:
                jarvis._process_command(
                    "search for open source Jarvis that is currently using in the highest repo, can you open it on GitHub?",
                    fake_win,
                    source="chat",
                )
            asked_query = exec_mock.call_args[0][2]["query"]
            self.assertIn("open", asked_query)
            self.assertIn("source", asked_query)
            self.assertIn("jarvis", asked_query)
            self.assertIn("github", asked_query)
            self.assertEqual(open_mock.call_args[0][0], "https://github.com/example/open-source-jarvis")
            self.assertIn("github.com/example/open-source-jarvis", resp_mock.call_args[0][1])
        finally:
            jarvis.chat_memory[:] = orig_mem
            jarvis._last_browser_search.update(orig_last)

    def test_openjarvis_voice_session_fast_reply_and_continuous_wake_seed(self):
        import os
        import numpy as np
        import jarvis
        import voice_session

        # 1) OpenJarvis VoiceSession guardrail tuning picks fast multilingual 'base' + beam=1 on elevated pressure
        vs = voice_session.VoiceSession(guardrail_fn=lambda: {"pressure": "elevated", "allow_gpu_whisper": False, "whisper_profile": {"cpu_threads": 4}})
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("JARVIS_WHISPER_MODEL", None)
            os.environ.pop("JARVIS_WHISPER_BEAM", None)
            prof = vs.resolve_runtime_stt_profile("small", "cpu", "int8", 6, 2)
        self.assertEqual(prof["model"], "base")
        self.assertEqual(prof["beam_size"], 1)

        with patch.dict(os.environ, {"JARVIS_WHISPER_MODEL": "small", "JARVIS_WHISPER_BEAM": "2"}):
            prof_ovr = vs.resolve_runtime_stt_profile("small", "cpu", "int8", 6, 2)
        self.assertEqual(prof_ovr["model"], "small")
        self.assertEqual(prof_ovr["beam_size"], 2)

        # CTranslate2 compute type fallback matches OpenJarvis pattern
        backend = voice_session.FasterWhisperBackend(model_size="base", device="cpu", compute_type="float16")
        with patch.object(voice_session.ctranslate2, "get_supported_compute_types", return_value={"int8", "float32"}):
            self.assertEqual(backend._resolve_compute_type(), "int8")

        # WakeEnvelopeTracker skips silence & gently scales quiet speech without harsh spikes
        tracker = voice_session.WakeEnvelopeTracker()
        self.assertEqual(int(np.mean(tracker.process(np.full(1280, 12, dtype=np.int16)))), 12)
        scaled = tracker.process(np.full(1280, 300, dtype=np.int16))
        self.assertGreater(float(np.mean(scaled)), 300.0)

        # 2) Screenshot 23-22-03 fast_reply bug fixes: 'okay...' never hijacks real questions/tasks
        how_reply = jarvis.fast_reply(jarvis.normalize("Okay, so, how are you doing?"))
        self.assertIsNotNone(how_reply)
        self.assertNotEqual(how_reply, "Sounds good.")
        self.assertIn("smoothly", how_reply.lower())

        doing_reply = jarvis.fast_reply(jarvis.normalize("What are you currently doing now?"))
        self.assertIsNotNone(doing_reply)
        self.assertNotIn("desktop companion", doing_reply.lower())

        multi_task = jarvis.fast_reply(
            jarvis.normalize("Okay Jarvis, so what are you doing right now I asked, and then can you also do some task for me?")
        )
        self.assertIsNone(multi_task)
        self.assertEqual(jarvis.fast_reply("okay"), "Sounds good.")
        self.assertEqual(jarvis.fast_reply("okay jarvis"), "Sounds good.")

        # 3) Single-breath continuous wake -> command seed_frames preserves initial speech in record_audio
        speech = (np.full(jarvis.CHUNK, 900, dtype=np.int16)).tobytes()
        quiet = (np.full(jarvis.CHUNK, 40, dtype=np.int16)).tobytes()

        class _FakeMicSeed:
            def __init__(self, chunks):
                self._it = iter(chunks)
            def get_read_available(self):
                return 0
            def read(self, _n, exception_on_overflow=False):
                return next(self._it)

        arr = jarvis.record_audio(
            _FakeMicSeed([speech] * 2 + [quiet] * 8),
            max_seconds=4,
            silence_seconds=0.35,
            start_timeout=3.0,
            return_array=True,
            pre_roll_ms=240,
            initial_frames=[speech, speech],
        )
        self.assertIsNotNone(arr)
        self.assertGreaterEqual(len(arr), 4 * jarvis.CHUNK)

    def test_whisper_backend_dc_click_guard_and_hallucination_filtering(self):
        """Verify FasterWhisperBackend removes DMIC DC offset/clicks, drops hallucinated segments,
        and falls back to English when auto-detect drifts into low-confidence non-English."""
        import numpy as np
        import voice_session
        from types import SimpleNamespace

        # 1) DC offset (+0.30) + initial switch-click spike (1.45) + quiet 440Hz speech (0.04)
        t = np.arange(16000, dtype=np.float32) / 16000.0
        sig = 0.30 + 0.04 * np.sin(2.0 * np.pi * 440.0 * t)
        sig[:12] = 1.45
        norm = voice_session._highpass_and_normalize_stt_audio(sig.astype(np.float32))
        self.assertLess(abs(float(np.mean(norm))), 0.02)
        self.assertGreater(float(np.sqrt(np.mean(norm[1600:] ** 2))), 0.15)

        # 2) Low-confidence auto-detected non-English retries in English & filters hallucinations
        calls = []

        class _FakeModel:
            def transcribe(self, audio, **kwargs):
                calls.append(kwargs.get("language"))
                if kwargs.get("language") is None:
                    segs = [
                        SimpleNamespace(text=" My testing", no_speech_prob=0.1, avg_logprob=-0.4),
                        SimpleNamespace(text=" phantom tamil", no_speech_prob=0.72, avg_logprob=-0.5),
                    ]
                    return segs, SimpleNamespace(language="ta", language_probability=0.35)
                segs = [
                    SimpleNamespace(text=" My testing 1 2 3", no_speech_prob=0.08, avg_logprob=-0.45),
                    SimpleNamespace(text=" hallucinated tail", no_speech_prob=0.20, avg_logprob=-1.05),
                ]
                return segs, SimpleNamespace(language="en", language_probability=0.98)

        backend = voice_session.FasterWhisperBackend(model_size="small", device="cpu", compute_type="int8")
        backend._model = _FakeModel()
        out = backend.transcribe(np.zeros(8000, dtype=np.float32), beam_size=2)
        self.assertEqual(calls, [None, "en"])
        self.assertEqual(backend.last_language, "en")
        self.assertEqual([s.text for s in out], [" My testing 1 2 3"])

        # 3) High-confidence genuine Tamil (prob=0.93) stays Tamil without English retry
        calls.clear()

        class _FakeTamilModel:
            def transcribe(self, audio, **kwargs):
                calls.append(kwargs.get("language"))
                return [SimpleNamespace(text=" வணக்கம்", no_speech_prob=0.05, avg_logprob=-0.30)], SimpleNamespace(
                    language="ta", language_probability=0.93
                )

        backend._model = _FakeTamilModel()
        out_ta = backend.transcribe(np.zeros(8000, dtype=np.float32), beam_size=2)
        self.assertEqual(calls, [None])
        self.assertEqual(backend.last_language, "ta")
        self.assertEqual([s.text for s in out_ta], [" வணக்கம்"])


if __name__ == "__main__":
    unittest.main()

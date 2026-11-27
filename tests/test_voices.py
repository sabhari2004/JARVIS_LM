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

        # 1) Song slot: first play opens dedicated window; second play reuses same window in-place
        with patch.dict(os.environ, {"DISPLAY": ":0"}), \
             patch("jarvis.shutil.which", side_effect=lambda name: f"/usr/bin/{name}" if name in ("wmctrl", "firefox") else None), \
             patch("jarvis._list_browser_window_ids", side_effect=[[], ["0x0a00001"]]), \
             patch("jarvis._launch_browser_url", return_value=True) as launch_mock:
            ok1 = jarvis.open_url_in_slot("song", "https://www.youtube.com/watch?v=11111111111")
        self.assertTrue(ok1)
        launch_mock.assert_called_once_with("https://www.youtube.com/watch?v=11111111111", new_window=True)
        self.assertEqual(jarvis._browser_tab_slots["song"]["win_id"], "0x0a00001")

        with patch("jarvis._navigate_existing_window", return_value=True) as nav_mock, \
             patch("jarvis._launch_browser_url") as launch_mock2:
            ok2 = jarvis.open_url_in_slot("song", "https://www.youtube.com/watch?v=22222222222")
        self.assertTrue(ok2)
        nav_mock.assert_called_once_with("0x0a00001", "https://www.youtube.com/watch?v=22222222222")
        launch_mock2.assert_not_called()

        # 2) Search slot: reuses search tab until user explicitly asks for a new tab
        fake_win = MagicMock()
        with patch("jarvis.respond"), \
             patch("jarvis.open_url_browser", return_value=True) as open_mock:
            jarvis.handle_web_search(fake_win, "search python decorators")
            jarvis.handle_web_search(fake_win, "search rust tutorials in a new tab")
        self.assertEqual(open_mock.call_args_list[0][1], {"slot": "search", "new_tab": False})
        self.assertIn("search_query" if False else "q=python%20decorators", open_mock.call_args_list[0][0][0])
        self.assertEqual(open_mock.call_args_list[1][1], {"slot": "search", "new_tab": True})
        self.assertIn("q=rust%20tutorials", open_mock.call_args_list[1][0][0])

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


if __name__ == "__main__":
    unittest.main()

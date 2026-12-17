import os
import sys
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import jarvis
import network_permission
import ollama_service
import persona_manager
import security_redaction
import tool_registry
import voice_id


class TestOpenUltronUpgrades(unittest.TestCase):
    def test_voice_id_fbank_and_owner_enrollment_cycle(self):
        orig_dir = voice_id.VOICEID_DIR
        orig_model = voice_id.MODEL_PATH
        orig_print = voice_id.VOICEPRINT_PATH
        tmp = Path(tempfile.mkdtemp())
        try:
            voice_id.VOICEID_DIR = tmp
            voice_id.MODEL_PATH = tmp / "voxceleb_resnet34_LM.onnx"
            voice_id.VOICEPRINT_PATH = tmp / "owner.npy"
            voice_id._owner.cache_clear()

            # 1) Kaldi 80-band filterbank geometry + normalized fbank frames
            bank = voice_id._mel_bank()
            self.assertEqual(bank.shape, (80, 256))
            self.assertGreaterEqual(float(bank.min()), 0.0)

            clip = np.sin(np.linspace(0, 80, voice_id.SR, dtype=np.float32)) * 0.25
            feats = voice_id.fbank(clip)
            self.assertEqual(feats.ndim, 2)
            self.assertEqual(feats.shape[1], 80)

            # 2) Unenrolled -> fail-open (everyone is allowed until enrolled)
            self.assertFalse(voice_id.active())
            self.assertTrue(voice_id.is_owner(clip))

            # 3) Enroll with mocked WeSpeaker ONNX -> accepts owner, rejects stranger
            voice_id.MODEL_PATH.write_bytes(b"fake-onnx")
            owner_emb = np.zeros(256, dtype=np.float32)
            owner_emb[0] = 1.0
            stranger_emb = np.zeros(256, dtype=np.float32)
            stranger_emb[1] = 1.0

            def _fake_embed(arr):
                return stranger_emb if float(np.mean(arr)) < 0 else owner_emb

            with patch("voice_id.embed", side_effect=_fake_embed):
                self.assertTrue(voice_id.enroll([np.full(voice_id.SR, 0.2, dtype=np.float32)]))
                self.assertTrue(voice_id.active())
                self.assertTrue(voice_id.is_owner(np.full(voice_id.SR, 0.2, dtype=np.float32)))
                self.assertFalse(voice_id.is_owner(np.full(voice_id.SR, -0.2, dtype=np.float32)))

            # 4) Forget restores open access
            self.assertTrue(voice_id.forget())
            self.assertFalse(voice_id.active())
            self.assertTrue(voice_id.is_owner(np.full(voice_id.SR, -0.2, dtype=np.float32)))
        finally:
            voice_id.VOICEID_DIR = orig_dir
            voice_id.MODEL_PATH = orig_model
            voice_id.VOICEPRINT_PATH = orig_print
            voice_id._owner.cache_clear()
            shutil.rmtree(tmp, ignore_errors=True)

    def test_security_redaction_and_cloud_router_fallback(self):
        # Secret, OTP, key, and Luhn credit card redaction
        sample = (
            "nvapi-1234567890abcdef1234567890 and ghp_abcdefghijklmnopqrstuvwxyz123456 "
            "password: supersecret99 Your OTP is 482913 "
            "card 4111-1111-1111-1111 safe 4111-1111-1111-1112"
        )
        scrubbed = security_redaction.redact(sample)
        self.assertNotIn("nvapi-1234567890abcdef1234567890", scrubbed)
        self.assertNotIn("ghp_abcdefghijklmnopqrstuvwxyz123456", scrubbed)
        self.assertNotIn("supersecret99", scrubbed)
        self.assertNotIn("482913", scrubbed)
        self.assertNotIn("4111-1111-1111-1111", scrubbed)
        self.assertIn("4111-1111-1111-1112", scrubbed)

        # Offline lock blocks remote cloud router URLs cleanly
        msgs = [{"role": "user", "content": "My key is sk-proj12345678901234567890"}]
        with patch("network_permission.is_offline_mode", return_value=True), \
             patch.dict(os.environ, {"JARVIS_CLOUD_URL": "https://integrate.api.nvidia.com/v1", "JARVIS_CLOUD_MODEL": "nvidia/nemotron"}), \
             patch("ollama_service.requests.post") as post_mock:
            out_blocked = ollama_service.try_cloud_chat_completion(msgs)
        self.assertIsNone(out_blocked)
        post_mock.assert_not_called()

        # When unlocked, cloud router redacts secrets before sending & falls back cleanly on HTTP error
        cloud_ok = MagicMock(status_code=200)
        cloud_ok.json.return_value = {"choices": [{"message": {"content": "Cloud reply ok"}}]}
        with patch("network_permission.is_offline_mode", return_value=False), \
             patch.dict(os.environ, {"JARVIS_CLOUD_URL": "https://integrate.api.nvidia.com/v1", "JARVIS_CLOUD_MODEL": "nvidia/nemotron", "JARVIS_CLOUD_API_KEY": "nvapi-secret"}), \
             patch("ollama_service.requests.post", return_value=cloud_ok) as cloud_post:
            res = ollama_service.try_cloud_chat_completion(msgs)
        self.assertEqual(res, "Cloud reply ok")
        sent_text = cloud_post.call_args[1]["json"]["messages"][0]["content"]
        self.assertNotIn("sk-proj12345678901234567890", sent_text)

    def test_screen_vision_tool_and_routing(self):
        p = persona_manager.get_persona("jarvis")
        self.assertIn("screen_vision", p.permitted_tools)

        # Offline confirmation gate fail-closed when no callback is passed
        with patch("tool_registry.network_permission.is_offline_mode", return_value=True):
            denied = tool_registry.execute_tool("jarvis", "screen_vision", {"prompt": "What's on screen?"})
        self.assertEqual(denied.get("error_code"), "CONFIRMATION_REQUIRED")

        # Allowed run captures image via scrot and sends base64 frame only to local Ollama
        fake_win = MagicMock()
        orig_mem = list(jarvis.chat_memory)
        try:
            jarvis.chat_memory.clear()
            with patch("jarvis.access_level", return_value="FULL"), \
                 patch("jarvis.tool_registry.execute_tool", return_value={"status": "success", "message": "Firefox is open on your screen."}) as vis_mock, \
                 patch("jarvis.mem_add_turn"), \
                 patch("jarvis.ui_status"), \
                 patch("jarvis.respond") as resp_mock:
                jarvis._process_command("what's on my screen", fake_win, source="chat")
            vis_mock.assert_called_once()
            self.assertEqual(vis_mock.call_args[0][1], "screen_vision")
            self.assertIn("Firefox is open on your screen.", resp_mock.call_args[0][1])
        finally:
            jarvis.chat_memory[:] = orig_mem

    def test_openultron_wake_strip_word_overlap_echo_and_orb_states(self):
        # Single-breath wake strip & phonetic detection
        self.assertTrue(jarvis.is_wake_phrase("Okay Jarvis, open Firefox"))
        self.assertTrue(jarvis.is_wake_phrase("Hey Jervis what time is it"))
        self.assertEqual(jarvis.strip_wake_prefix("Okay Jarvis, open Firefox!"), "open Firefox")
        self.assertEqual(jarvis.strip_wake_prefix("Hey Jarvis"), "")

        # Word-overlap TTS echo detection (OpenUltron >=70% content word overlap within 20s)
        jarvis._record_tts_spoken("Standing by right here and ready whenever you need me.")
        with patch("jarvis.voice_manager.is_speaking", return_value=False):
            self.assertTrue(jarvis._is_tts_echo("right here and ready whenever you need me"))
            self.assertFalse(jarvis._is_tts_echo("open youtube and play a new song please"))

        # Neural orb HUD contains OpenUltron reactive states
        for state_tok in ("mode === 'wake'", "mode === 'tool'", "mode === 'success'", "mode === 'error'"):
            self.assertIn(state_tok, jarvis.HTML_GUI)

        # Voiceprint forget command executes cleanly
        fake_win = MagicMock()
        with patch("jarvis.voice_id.forget", return_value=True), \
             patch("jarvis.respond") as fresp:
            jarvis._process_command("forget my voice", fake_win, source="chat")
        self.assertIn("cleared your voiceprint", fresp.call_args[0][1].lower())

    def test_gpu_whisper_cuda_preload_and_runtime_llm_selection(self):
        import ollama_service
        import voice_session

        # Elevated tier unlocks GPU Whisper at >=1700 MB free VRAM, stays False at 1400 MB
        guard_ok = ollama_service.compute_resource_guardrails(
            {"ram_percent": 78.0, "ram_available_gb": 1.5, "vram_free_mb": 1880.0}
        )
        self.assertTrue(guard_ok["allow_gpu_whisper"])

        guard_low = ollama_service.compute_resource_guardrails(
            {"ram_percent": 78.0, "ram_available_gb": 1.5, "vram_free_mb": 1400.0}
        )
        self.assertFalse(guard_low["allow_gpu_whisper"])

        # VoiceSession resolves CUDA int8_float16 when allow_gpu_whisper is True
        with patch.dict("os.environ", {}, clear=False):
            os.environ.pop("JARVIS_DEVICE", None)
            os.environ.pop("JARVIS_WHISPER_COMPUTE", None)
            os.environ.pop("JARVIS_WHISPER_BEAM", None)
            vs = voice_session.VoiceSession(guardrail_fn=lambda: guard_ok)
            prof = vs.resolve_runtime_stt_profile("base", "cpu", "int8", 6, 2)
        self.assertEqual(prof["device"], "cuda")
        self.assertEqual(prof["compute_type"], "int8_float16")
        self.assertEqual(prof["beam_size"], 1)

        # FasterWhisperBackend normalizes "int8" on CUDA -> "int8_float16"
        backend = voice_session.FasterWhisperBackend(model_size="base", device="cuda", compute_type="int8")
        self.assertEqual(backend._resolve_compute_type(), "int8_float16")

        # select_runtime_llm_model picks llama3.2:1b when fast_call=True and Ollama lists it
        fake_resp = MagicMock()
        fake_resp.status_code = 200
        fake_resp.json.return_value = {
            "models": [{"name": "llama3.2:3b"}, {"name": "llama3.2:1b"}]
        }
        with patch("ollama_service.requests.get", return_value=fake_resp):
            chosen = ollama_service.select_runtime_llm_model("llama3.2:3b", guard_ok, fast_call=True)
        self.assertEqual(chosen, "llama3.2:1b")

        opts = ollama_service._gpu_ollama_options(guard_ok, {"num_predict": 80})
        self.assertEqual(opts.get("num_gpu"), 99)

    def test_mail_handler_weak_search_guard_call_mode_and_barge_in(self):
        import jarvis
        import numpy as np
        import time

        fake_win = MagicMock()

        # Weak search phrase should prompt for a topic instead of googling "new updated"
        with patch("jarvis.open_url_browser") as open_tab, \
             patch("jarvis.respond") as resp:
            jarvis._process_command("search for the new and updated me", fake_win, source="voice")
        open_tab.assert_not_called()
        self.assertIn("search", resp.call_args[0][1].lower())

        # Mail update query routes directly to handle_mail_command & opens Gmail, no LLM dump
        with patch.dict("os.environ", {"JARVIS_EMAIL": "", "JARVIS_EMAIL_APP_PASSWORD": ""}, clear=False), \
             patch("jarvis.open_url_browser", return_value=True) as open_tab, \
             patch("jarvis.ollama_service.decide_action") as decide, \
             patch("jarvis.respond") as resp:
            jarvis._process_command(
                "i asked you for like, check for an update in the mail, i mean what are the new messages",
                fake_win,
                source="voice",
            )
        decide.assert_not_called()
        open_tab.assert_called()
        self.assertIn("mail.google.com", open_tab.call_args[0][0])
        self.assertTrue(resp.called)

        # Pure conversational query skips decide_action via _might_need_tool() == False
        self.assertFalse(jarvis._might_need_tool("explain quantum tunneling simply"))
        with patch("jarvis.ollama_service.decide_action") as decide, \
             patch("jarvis.chat_streaming") as chat_s:
            jarvis._process_command("explain quantum tunneling simply", fake_win, source="voice")
        decide.assert_not_called()
        chat_s.assert_called_once()

        # Call mode HUD toggle + voice commands
        self.assertIn("btn-call", jarvis.HTML_GUI)
        api = jarvis.Api()
        jarvis.set_call_mode(False)
        try:
            self.assertTrue(api.toggle_call_mode())
            self.assertTrue(jarvis.call_mode_on())
            with patch("jarvis.respond"):
                jarvis._process_command("end call", fake_win, source="voice")
            self.assertFalse(jarvis.call_mode_on())
            with patch("jarvis.respond"):
                jarvis._process_command("start call", fake_win, source="voice")
            self.assertTrue(jarvis.call_mode_on())
        finally:
            jarvis.set_call_mode(False)

        # Barge-in watcher stops speech on 2 consecutive loud mic frames & captures frames
        loud = (np.ones(jarvis.CHUNK, dtype=np.int16) * 8000).tobytes()
        class FakeMic:
            def get_read_available(self):
                return jarvis.CHUNK
            def read(self, nframes, exception_on_overflow=False):
                return loud

        with patch("jarvis.voice_manager.is_speaking", return_value=True), \
             patch("jarvis.voice_manager.stop_speech") as stop_tts:
            stop_ev, th, res = jarvis._start_barge_in_watcher(FakeMic(), 50.0)
            th.join(timeout=2.0)
            stop_ev.set()
        stop_tts.assert_called()
        self.assertIsNotNone(res["frames"])
        self.assertGreaterEqual(len(res["frames"]), 1)

    def test_reliable_barge_in_multilingual_tts_and_companion_call_defaults(self):
        import json
        import time
        import tempfile
        import numpy as np
        import jarvis
        import ollama_service
        import voice_manager

        fake_win = MagicMock()

        # 1) Call-based mode is ON by default; companion uses full llama3.2:3b unless fast_call=True
        guard_ok = ollama_service.compute_resource_guardrails(
            {"ram_percent": 75.0, "ram_available_gb": 1.8, "vram_free_mb": 1880.0}
        )
        fake_resp = MagicMock(status_code=200)
        fake_resp.json.return_value = {"models": [{"name": "llama3.2:3b"}, {"name": "llama3.2:1b"}]}
        with patch("ollama_service.requests.get", return_value=fake_resp):
            self.assertEqual(ollama_service.select_runtime_llm_model("llama3.2:3b", guard_ok, fast_call=False), "llama3.2:3b")
            self.assertEqual(ollama_service.select_runtime_llm_model("llama3.2:3b", guard_ok, fast_call=True), "llama3.2:1b")

        # Creative/explanatory prompts bypass decide_action tool check and stream at full companion pace
        self.assertFalse(jarvis._might_need_tool("write a short poem about stars"))
        self.assertFalse(jarvis._might_need_tool("explain how async works in python"))
        self.assertTrue(jarvis._might_need_tool("write a text file named notes.txt"))

        # 2) SpeechStreamer keeps is_speaking() False while waiting for LLM tokens (prevents premature
        #    barge-in abort), then True once sentences begin streaming/playing;
        #    _start_barge_in_watcher survives silent LLM startup wait before TTS begins
        import threading
        started_ev = threading.Event()
        release_ev = threading.Event()
        def _hold_synth(_txt, **_kw):
            started_ev.set()
            release_ev.wait(timeout=2.0)
            return True

        with patch("voice_manager.synthesize_and_play", side_effect=_hold_synth):
            streamer = voice_manager.SpeechStreamer(persona_id="jarvis", voice_id="libritts")
            try:
                self.assertFalse(voice_manager.is_speaking())
                streamer.feed("Hello there.")
                self.assertTrue(started_ev.wait(timeout=1.5))
                self.assertTrue(voice_manager.is_speaking())
            finally:
                release_ev.set()
                streamer.stop()

        state = {"speaking": False}
        speech_chunk = (np.ones(jarvis.CHUNK, dtype=np.int16) * 1200).tobytes()
        class DelayedFakeMic:
            def get_read_available(self):
                return jarvis.CHUNK
            def read(self, nframes, exception_on_overflow=False):
                return speech_chunk

        with patch("jarvis.voice_manager.is_speaking", side_effect=lambda: state["speaking"]), \
             patch("jarvis.voice_manager.stop_speech") as stop_tts:
            stop_ev, th, res = jarvis._start_barge_in_watcher(DelayedFakeMic(), 60.0)
            try:
                time.sleep(0.25)
                state["speaking"] = True
                th.join(timeout=2.0)
            finally:
                stop_ev.set()
                th.join(timeout=0.5)
        stop_tts.assert_called()
        self.assertIsNotNone(res["frames"])

        # Interrupted speech isn't dropped as TTS echo
        jarvis._record_tts_spoken("Sure, here is the full explanation of black holes.")
        with patch("jarvis.voice_manager.is_speaking", return_value=False):
            self.assertFalse(jarvis._is_tts_echo("black holes wait explain simpler", interrupted=True))

        # 3) Multilingual: Hindi Devanagari transliteration & Piper fallback when espeak-ng is absent,
        #    plus STT language switch command
        latin_hi = voice_manager.transliterate_devanagari_to_hinglish("नमस्ते दोस्त")
        self.assertNotIn("न", latin_hi)
        self.assertIn("namast", latin_hi.lower())

        with tempfile.TemporaryDirectory() as tmpdir:
            wav_out = os.path.join(tmpdir, "hi.wav")
            def _fake_popen(cmd, **_kwargs):
                if "piper" in os.path.basename(cmd[0]):
                    with open(wav_out, "wb") as wf:
                        wf.write(b"RIFF" + b"\x00" * 100)
                return MagicMock(returncode=0)

            with patch("voice_manager.find_piper_binary", return_value="/usr/bin/piper"), \
                 patch("voice_manager.shutil.which", side_effect=lambda n: "/usr/bin/aplay" if n == "aplay" else None), \
                 patch("voice_manager.resolve_multilingual_voice_paths", return_value=(None, None)), \
                 patch("voice_manager.resolve_voice_paths", return_value=("/tmp/en_US-libritts_r-medium.onnx", None)), \
                 patch("voice_manager.subprocess.Popen", side_effect=_fake_popen) as popen_mock:
                ok_hi = voice_manager.synthesize_and_play("नमस्ते दोस्त", persona_id="jarvis", wav_path=wav_out, blocking=True)
            self.assertTrue(ok_hi)
            self.assertEqual(popen_mock.call_args_list[0][0][0][0], "/usr/bin/piper")

        orig_lang = jarvis._runtime_stt_language["lang"]
        try:
            with patch("jarvis.respond"):
                self.assertTrue(jarvis.handle_language_command(fake_win, "switch language to hindi"))
                self.assertEqual(jarvis._runtime_stt_language["lang"], "hi")
                self.assertTrue(jarvis.handle_language_command(fake_win, "use auto language"))
                self.assertIsNone(jarvis._runtime_stt_language["lang"])
        finally:
            jarvis._runtime_stt_language["lang"] = orig_lang

        # Chat streaming in Call Mode does not force fast_call=True or chop at 85 tokens
        stream_resp = MagicMock()
        stream_resp.__enter__ = lambda s: s
        stream_resp.__exit__ = lambda s, *a: None
        stream_resp.iter_lines.return_value = [
            json.dumps({"message": {"content": "Certainly. Gravity curves spacetime around mass."}, "done": True}).encode()
        ]
        orig_cm = jarvis.call_mode_on()
        try:
            jarvis.set_call_mode(True)
            with patch("jarvis.ollama_service.compute_resource_guardrails", return_value=guard_ok), \
                 patch("jarvis.ollama_service.select_runtime_llm_model", return_value="llama3.2:3b") as sel_mock, \
                 patch("jarvis.voice_manager.SpeechStreamer") as strm_cls, \
                 patch("jarvis.requests.post", return_value=stream_resp) as post_mock:
                strm_cls.return_value.interrupted = False
                out = jarvis.chat_streaming(fake_win, fast_mode=False)
            self.assertIn("Gravity curves spacetime", out)
            sel_mock.assert_called_once()
            self.assertFalse(sel_mock.call_args[1]["fast_call"])
            sent_opts = post_mock.call_args[1]["json"]["options"]
            self.assertGreaterEqual(sent_opts["num_predict"], 150)
        finally:
            jarvis.set_call_mode(orig_cm)

    def test_live_screenshot_fixes_fast_now_hallucinations_and_vram_budget(self):
        import numpy as np
        import jarvis
        import ollama_service
        import voice_session

        # 1) "So what are you doing now" answers instantly via fast_reply (not stalled in LLM)
        ans_now = jarvis.fast_reply(jarvis.normalize("So what are you doing now"))
        self.assertIsNotNone(ans_now)
        self.assertIn("ready", ans_now.lower())

        # Normal sentences containing "now" do not trigger fast_mode stripping
        with patch("jarvis.chat_streaming", return_value="Checking now.") as cs_mock, \
             patch("jarvis.mem_add_turn"):
            jarvis._process_command("how does gravity work right now", MagicMock(), source="voice")
        cs_mock.assert_called_once()
        self.assertFalse(cs_mock.call_args[1]["fast_mode"])

        # 2) Sub-threshold ambient noise isn't amplified 12x; hallucinated loops & phrases are dropped
        ambient = np.full(1600, 0.006, dtype=np.float32) * np.sin(np.linspace(0, 30, 1600, dtype=np.float32))
        unboosted = jarvis.normalize_audio_for_stt(ambient)
        self.assertLess(float(np.max(np.abs(unboosted))), 0.05)

        for junk in (
            "ndra, ndra, ndra, ndra, ndna, ndra. ndra, ndra, ndra, nandri l wichtig, at the bottom of ndra, ndra, nandri l",
            "Hey Joe",
            "ndi.gov, and then we'll have a chat with some other",
            "Nice. I have thought about it for a long time",
        ):
            self.assertEqual(jarvis._strip_hallucination(junk), "", msg=f"Should reject hallucination: {junk!r}")

        # Single click / marginal sub-peak bump doesn't capture empty audio into Whisper
        click = (np.full(jarvis.CHUNK, 310, dtype=np.int16)).tobytes()
        quiet = (np.full(jarvis.CHUNK, 40, dtype=np.int16)).tobytes()
        class ClickMic:
            def __init__(self, items):
                self._it = iter(items)
            def get_read_available(self):
                return 0
            def read(self, _n, exception_on_overflow=False):
                return next(self._it)
        self.assertIsNone(jarvis.record_audio(ClickMic([quiet] * 3 + [click] + [quiet] * 10), max_seconds=3, silence_seconds=0.3, start_timeout=0.8))

        # 3) Live tight 4GB GPU budget (~1025 MB free VRAM) picks lightweight 'base' STT + 'llama3.2:1b'
        guard_tight = ollama_service.compute_resource_guardrails(
            {"ram_percent": 75.0, "ram_available_gb": 1.8, "vram_free_mb": 1025.0}
        )
        vs = voice_session.VoiceSession(guardrail_fn=lambda: guard_tight)
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("JARVIS_WHISPER_MODEL", None)
            os.environ.pop("JARVIS_DEVICE", None)
            prof = vs.resolve_runtime_stt_profile("small", "cpu", "int8", 6, 2)
        self.assertEqual(prof["model"], "base")
        self.assertEqual(prof["device"], "cpu")

        fake_resp = MagicMock(status_code=200)
        fake_resp.json.return_value = {"models": [{"name": "llama3.2:3b"}, {"name": "llama3.2:1b"}]}
        with patch("ollama_service.requests.get", return_value=fake_resp):
            self.assertEqual(ollama_service.select_runtime_llm_model("llama3.2:3b", guard_tight, fast_call=False), "llama3.2:1b")

    def test_complete_answer_continuation_list_tts_and_merged_fast_reply(self):
        import json
        import jarvis
        import ollama_service
        import voice_manager

        # 1) Elevated tier allows generous explanation length (>= 340 tokens) so answers don't stall at "3. Mark"
        elev = ollama_service.compute_resource_guardrails(
            {"ram_percent": 82.0, "ram_available_gb": 1.5, "vram_free_mb": 1400.0}
        )
        self.assertGreaterEqual(elev["max_predict"], 340)

        # 2) Whisper merged-word repair catches "what areyou doing" instantaneously
        ans = jarvis.fast_reply("what areyou doing")
        self.assertIsNotNone(ans)
        self.assertIn("standing by", ans.lower())

        # 3) Stream display strips bold ** and ### headings
        self.assertEqual(jarvis._clean_stream_display("**BFS**\n### Overview\nPlain text."), "BFS\nOverview\nPlain text.")

        # 4) SpeechStreamer does NOT split numbered list prefixes like "1." into separate Piper runs
        played = []
        with patch("voice_manager.synthesize_and_play", side_effect=lambda txt, **_kw: played.append(txt) or True):
            st = voice_manager.SpeechStreamer(persona_id="jarvis", voice_id="libritts")
            st.feed("1. Start at a node. 2. Explore neighbors.")
            st.flush()
            self.assertTrue(st.wait(timeout=3.0))
        self.assertEqual(played, ["Start at a node.", "Explore neighbors."])

        # 5) chat_streaming requests >= 300 tokens and seamlessly finishes mid-sentence length cuts
        first_resp = MagicMock()
        first_resp.__enter__ = lambda s: s
        first_resp.__exit__ = lambda s, *a: None
        first_resp.iter_lines.return_value = [
            json.dumps({"message": {"content": "BFS explores level by level. 3. Mark"}, "done": True, "done_reason": "length"}).encode()
        ]
        cont_resp = MagicMock()
        cont_resp.__enter__ = lambda s: s
        cont_resp.__exit__ = lambda s, *a: None
        cont_resp.iter_lines.return_value = [
            json.dumps({"message": {"content": "visited nodes, while DFS goes deep first."}, "done": True}).encode()
        ]
        guard_norm = ollama_service.compute_resource_guardrails(
            {"ram_percent": 50.0, "ram_available_gb": 4.0, "vram_free_mb": 2600.0}
        )
        fake_win = MagicMock()
        with patch("jarvis.ollama_service.compute_resource_guardrails", return_value=guard_norm), \
             patch("jarvis.ollama_service.select_runtime_llm_model", return_value="llama3.2:3b"), \
             patch("jarvis.voice_manager.SpeechStreamer") as strm_cls, \
             patch("jarvis.requests.post", side_effect=[first_resp, cont_resp]) as post_mock:
            strm_cls.return_value.interrupted = False
            out = jarvis.chat_streaming(fake_win, fast_mode=False)
        self.assertIn("DFS goes deep first.", out)
        self.assertGreaterEqual(post_mock.call_args_list[0][1]["json"]["options"]["num_predict"], 300)

    def test_theme_default_and_negated_voice_not_hijacked(self):
        import jarvis

        fake_win = MagicMock()
        # "change UI colour to Blue" -> "change it into default" applies "gold" without changing voice
        with patch("jarvis.apply_theme") as theme_mock, \
             patch("jarvis.set_voice") as voice_mock, \
             patch("jarvis.respond") as resp_mock:
            jarvis._process_command("change UI colour to Blue", fake_win, source="chat")
            jarvis._process_command("change it into default", fake_win, source="chat")
            jarvis._process_command("i mean don't chage the Voice model i asked colour default", fake_win, source="chat")
        voice_mock.assert_not_called()
        self.assertEqual([c[0][0] for c in theme_mock.call_args_list], ["blue", "gold", "gold"])
        self.assertIn("Color changed to gold.", resp_mock.call_args_list[-1][0][1])

        # Explicit voice switches still work cleanly
        with patch("jarvis.apply_theme") as theme_mock2, \
             patch("jarvis.set_voice", return_value=(True, "Voice changed to Joe.")) as voice_mock2, \
             patch("jarvis.respond"):
            jarvis._process_command("change voice to joe", fake_win, source="chat")
            jarvis._process_command("change voice to default", fake_win, source="chat")
        theme_mock2.assert_not_called()
        self.assertEqual([c[0][0] for c in voice_mock2.call_args_list], ["joe", "ryan"])

    def test_quiet_laptop_voice_pickup_recognize_voice_regex_and_empty_http_guard(self):
        import numpy as np
        import jarvis

        # 1) Normal softer laptop voice (~240 RMS) is captured cleanly instead of silently dropped
        quiet_room = (np.full(jarvis.CHUNK, 35, dtype=np.int16)).tobytes()
        soft_voice = (np.full(jarvis.CHUNK, 240, dtype=np.int16)).tobytes()
        class SoftVoiceMic:
            def __init__(self, items):
                self._it = iter(items)
            def get_read_available(self):
                return 0
            def read(self, _n, exception_on_overflow=False):
                return next(self._it)

        arr = jarvis.record_audio(
            SoftVoiceMic([quiet_room] * 4 + [soft_voice] * 3 + [quiet_room] * 10),
            max_seconds=4,
            silence_seconds=0.4,
            start_timeout=2.0,
            return_array=True,
        )
        self.assertIsNotNone(arr)

        # 2) "recognize my voice first" matches enrollment regex & runs voice_id.enroll cleanly
        fake_win = MagicMock()
        fake_clip = np.ones(jarvis.RATE, dtype=np.float32) * 0.2
        with patch.dict(jarvis._ACTIVE_MIC_REF, {"stream": MagicMock()}), \
             patch("jarvis.voice_id.ensure_model", return_value=True), \
             patch("jarvis.record_audio", return_value=fake_clip), \
             patch("jarvis.voice_id.enroll", return_value=True) as enroll_mock, \
             patch("jarvis.respond") as resp_mock:
            handled = jarvis.handle_voice_id_command(fake_win, "recognize my voice first", "recognize my voice first")
        self.assertTrue(handled)
        enroll_mock.assert_called_once()
        self.assertIn("recognize your voice", resp_mock.call_args[0][1].lower())

        # 3) chat_streaming raises cleanly when Ollama returns empty non-interrupted stream
        empty_resp = MagicMock()
        empty_resp.__enter__ = lambda s: s
        empty_resp.__exit__ = lambda s, *a: None
        empty_resp.iter_lines.return_value = []
        with patch("jarvis.ollama_service.compute_resource_guardrails", return_value={"pressure": "normal", "num_ctx": 1024, "keep_alive": "5m", "max_predict": 200, "snapshot": {}}), \
             patch("jarvis.ollama_service.select_runtime_llm_model", return_value="llama3.2:3b"), \
             patch("jarvis.voice_manager.SpeechStreamer") as strm_cls, \
             patch("jarvis.requests.post", return_value=empty_resp):
            strm_cls.return_value.interrupted = False
            with self.assertRaises(RuntimeError):
                jarvis.chat_streaming(fake_win, fast_mode=False)

    def test_amd_dmic_dc_offset_and_rumble_filtered_across_vad_and_barge_in(self):
        import numpy as np
        import jarvis

        t = np.arange(jarvis.CHUNK, dtype=np.float32) / float(jarvis.RATE)
        # Silence with +7000 DC bias + small 100-RMS noise
        dc_silence = np.clip(7000.0 + 40.0 * np.sin(2 * np.pi * 6.0 * t) + 30.0 * np.sin(2 * np.pi * 1200.0 * t), -32768, 32767).astype(np.int16).tobytes()
        # Real voice (450 Hz + 900 Hz, amplitude ~2800) riding on the same +7000 DC bias
        dc_speech = np.clip(7000.0 + 2800.0 * np.sin(2 * np.pi * 450.0 * t), -32768, 32767).astype(np.int16).tobytes()

        sil_rms, st = jarvis._chunk_rms_filtered(dc_silence, None)
        sp_rms, _ = jarvis._chunk_rms_filtered(dc_speech, st)
        self.assertLess(sil_rms, 150.0)
        self.assertGreater(sp_rms, 1400.0)

        class DcMic:
            def __init__(self, items):
                self._it = iter(items)
            def get_read_available(self):
                return 0
            def read(self, _n, exception_on_overflow=False):
                return next(self._it)

        # record_audio catches the speech and cuts off cleanly on DC-biased trailing silence
        arr = jarvis.record_audio(
            DcMic([dc_silence] * 4 + [dc_speech] * 4 + [dc_silence] * 25),
            max_seconds=5,
            silence_seconds=0.4,
            start_timeout=3.0,
            return_array=True,
        )
        self.assertIsNotNone(arr)
        self.assertLess(len(arr), 16 * jarvis.CHUNK)

        # Barge-in watcher does NOT false-trigger on +7000 DC-biased silence
        class DcSilentStream:
            def get_read_available(self):
                return jarvis.CHUNK
            def read(self, _n, exception_on_overflow=False):
                return dc_silence

        with patch("jarvis.voice_manager.is_speaking", return_value=True), \
             patch("jarvis.voice_manager.stop_speech") as stop_tts:
            stop_ev, th, res = jarvis._start_barge_in_watcher(DcSilentStream(), 120.0)
            import time
            time.sleep(0.2)
            stop_ev.set()
            th.join(timeout=1.0)
        stop_tts.assert_not_called()
        self.assertIsNone(res["frames"])

    def test_skydive_all_four_desktop_control_watch_overlay_and_hotkeys(self):
        import jarvis
        import persona_manager
        import skydive_engine
        import tool_registry

        # 1) Safety override: physical mouse movement >28px & double-Esc abort immediately
        guard = skydive_engine.SkydiveSafetyGuard(move_tolerance_px=28.0, esc_window_sec=0.7)
        guard.begin_action()
        guard.set_programmatic_pos(200, 200)
        self.assertFalse(guard.check_pointer_override((210, 210)))
        self.assertTrue(guard.check_pointer_override((260, 200)))
        self.assertTrue(guard.is_aborted())

        guard.begin_action()
        self.assertFalse(guard.register_escape_press(10.0))
        self.assertFalse(guard.register_escape_press(11.0))
        self.assertTrue(guard.register_escape_press(11.35))
        self.assertTrue(guard.is_aborted())

        # 2) AT-SPI element matching, transparent guide overlay, and permission gate
        fake_elems = [
            skydive_engine.UIElement("Close", "push button", "firefox", 10, 10, 20, 20),
            skydive_engine.UIElement("Save Document", "push button", "gedit", 400, 120, 90, 32),
            skydive_engine.UIElement("Settings", "menu item", "gedit", 50, 40, 70, 24),
        ]
        ranked = skydive_engine.find_ui_elements("save document", elements=fake_elems)
        self.assertEqual(ranked[0].name, "Save Document")

        with patch("skydive_engine.find_ui_elements", return_value=[fake_elems[1]]), \
             patch.object(skydive_engine.guide_overlay, "show_target", return_value=True) as ov_mock:
            guide_res = tool_registry.execute_tool("jarvis", "desktop_guide", {"target": "save document"})
        self.assertEqual(guide_res["status"], "success")
        self.assertTrue(guide_res["overlay_shown"])
        ov_mock.assert_called_once()

        with patch("tool_registry.network_permission.is_offline_mode", return_value=True):
            denied = tool_registry.execute_tool("jarvis", "desktop_control", {"action": "click", "target": "Save"})
        self.assertEqual(denied.get("error_code"), "CONFIRMATION_REQUIRED")

        # 3) ScreenContextWatcher caches active window + controls & skips identical frames
        watcher = skydive_engine.ScreenContextWatcher(interval_sec=2.0)
        with patch("skydive_engine.get_active_window_info", return_value={"title": "main.py - VS Code", "app": "code"}), \
             patch.dict(os.environ, {"DISPLAY": ":0"}), \
             patch("skydive_engine.collect_atspi_elements", return_value=fake_elems) as at_mock, \
             patch("PIL.ImageGrab.grab", side_effect=RuntimeError("headless")):
            snap1 = watcher.sample_once()
            snap2 = watcher.sample_once()
        self.assertIn("main.py - VS Code", snap1["summary"])
        self.assertIn("Save Document", snap1["summary"])
        self.assertEqual(at_mock.call_count, 1)
        self.assertEqual(snap2["summary"], snap1["summary"])

        # 4) Fast-path Skydive commands, HUD button, and persona permissions
        p = persona_manager.get_persona("jarvis")
        self.assertIn("desktop_control", p.permitted_tools)
        self.assertIn("desktop_guide", p.permitted_tools)
        self.assertIn("btn-skydive", jarvis.HTML_GUI)
        self.assertIn("setSkydiveState", jarvis.HTML_GUI)

        self.assertEqual(jarvis.fast_path_skydive_intent("guide me to Settings button"), {"tool": "desktop_guide", "args": {"target": "Settings"}})
        self.assertEqual(jarvis.fast_path_skydive_intent("click on Save Document"), {"tool": "desktop_control", "args": {"action": "click", "target": "Save Document"}})
        self.assertEqual(jarvis.fast_path_skydive_intent("scroll down 6"), {"tool": "desktop_control", "args": {"action": "scroll", "direction": "down", "amount": 6}})
        self.assertEqual(jarvis.fast_path_skydive_intent("press ctrl and t"), {"tool": "desktop_control", "args": {"action": "hotkey", "keys": "ctrl+t"}})

        fake_win = MagicMock()
        with patch("jarvis.tool_registry.execute_tool", return_value={"status": "success", "message": "Highlighted 'Settings' on screen for you."}) as exec_m, \
             patch("jarvis.ollama_service.decide_action") as decide_m, \
             patch("jarvis.respond") as resp_m:
            jarvis._process_command("show me where Settings is", fake_win, source="voice")
        decide_m.assert_not_called()
        exec_m.assert_called_once()
        self.assertIn("Highlighted", resp_m.call_args[0][1])

    def test_20_55_fixes_small_cuda_beam2_gibberish_search_type_barge_threshold_and_gtk_safety(self):
        import time
        import numpy as np
        import jarvis
        import skydive_engine
        from voice_session import VoiceSession

        # 1) Runtime STT keeps multilingual 'small' & beam_size=2 on CUDA GPU when allow_gpu_whisper=True,
        #    while still stepping down to 'base' on CPU/low-VRAM
        def _guard_cuda():
            return {
                "pressure": "normal",
                "allow_gpu_whisper": True,
                "snapshot": {"vram_free_mb": 2000.0},
                "whisper_profile": {"cpu_threads": 6},
            }

        def _guard_low_vram():
            return {
                "pressure": "elevated",
                "allow_gpu_whisper": False,
                "snapshot": {"vram_free_mb": 1025.0},
                "whisper_profile": {"cpu_threads": 4},
            }

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("JARVIS_WHISPER_MODEL", None)
            os.environ.pop("JARVIS_WHISPER_BEAM", None)
            os.environ.pop("JARVIS_DEVICE", None)
            os.environ.pop("JARVIS_WHISPER_COMPUTE", None)
            prof_gpu = VoiceSession(guardrail_fn=_guard_cuda).resolve_runtime_stt_profile("small", "cpu", "int8", 6, 2)
            self.assertEqual(prof_gpu["model"], "small")
            self.assertEqual(prof_gpu["device"], "cuda")
            self.assertEqual(prof_gpu["beam_size"], 2)

            prof_cpu = VoiceSession(guardrail_fn=_guard_low_vram).resolve_runtime_stt_profile("small", "cpu", "int8", 6, 2)
            self.assertEqual(prof_cpu["model"], "base")
            self.assertEqual(prof_cpu["device"], "cpu")
            self.assertEqual(prof_cpu["beam_size"], 1)

        # 2) Char-stretch & short consonant-cluster gibberish filtered out
        self.assertEqual(jarvis._strip_hallucination("nama, naanwetjberry animaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"), "")
        self.assertEqual(jarvis._strip_hallucination("spurpotp"), "")
        self.assertEqual(jarvis._strip_hallucination("Hey Jarvis open GitHub"), "Hey Jarvis open GitHub")

        # 3) "type ... so search it in the browser" routes to web search instead of blind typing
        fake_win = MagicMock()
        jarvis.set_typing_mode(False)
        with patch("jarvis.handle_web_search", return_value=True) as ws_mock, \
             patch("jarvis._type_text") as type_mock:
            handled = jarvis.handle_typing_command(
                fake_win,
                jarvis.normalize("type the new upcoming 2026 movies so search it in the browser"),
                "type the new upcoming 2026 movies so search it in the browser",
            )
        self.assertTrue(handled)
        ws_mock.assert_called_once()
        type_mock.assert_not_called()
        self.assertIn("search", ws_mock.call_args[0][1])

        # 4) Barge-in watcher ignores 650-RMS speaker leakage, triggers cleanly on real 1400-RMS speech
        leak_chunk = (np.ones(jarvis.CHUNK, dtype=np.int16) * 650).tobytes()
        real_chunk = (np.ones(jarvis.CHUNK, dtype=np.int16) * 1400).tobytes()

        class LeakMic:
            def get_read_available(self):
                return jarvis.CHUNK
            def read(self, _n, exception_on_overflow=False):
                return leak_chunk

        class RealMic:
            def get_read_available(self):
                return jarvis.CHUNK
            def read(self, _n, exception_on_overflow=False):
                return real_chunk

        with patch("jarvis.voice_manager.is_speaking", return_value=True), \
             patch("jarvis.voice_manager.stop_speech") as stop_leak:
            stop_ev, th, res = jarvis._start_barge_in_watcher(LeakMic(), 150.0)
            time.sleep(0.2)
            stop_ev.set()
            th.join(timeout=1.0)
        stop_leak.assert_not_called()
        self.assertIsNone(res["frames"])

        with patch("jarvis.voice_manager.is_speaking", return_value=True), \
             patch("jarvis.voice_manager.stop_speech") as stop_real:
            stop_ev, th, res = jarvis._start_barge_in_watcher(RealMic(), 150.0)
            th.join(timeout=2.0)
            stop_ev.set()
        stop_real.assert_called()
        self.assertIsNotNone(res["frames"])

        # 5) ScreenContextWatcher background sampling disables Atspi/ImageGrab thread calls
        watcher = skydive_engine.ScreenContextWatcher(interval_sec=0.05)
        calls = []
        def _fake_sample(*, inspect_controls=True):
            calls.append(inspect_controls)
            watcher.stop()
            return {"title": "Test", "app": "firefox", "summary": ""}
        watcher._enabled = True
        with patch.dict(os.environ, {"DISPLAY": ":0"}), \
             patch.object(watcher, "sample_once", side_effect=_fake_sample):
            watcher._run()
        self.assertEqual(calls, [False])

    def test_multilingual_talkback_memory_scrub_and_live_tabs_answers(self):
        import json
        import tempfile
        import jarvis
        import ollama_service
        import voice_manager

        # 1) Language detection across scripts & European Latin languages
        self.assertEqual(voice_manager.detect_spoken_language("வணக்கம் நண்பா"), "ta")
        self.assertEqual(voice_manager.detect_spoken_language("नमस्ते दोस्त"), "hi")
        self.assertEqual(voice_manager.detect_spoken_language("നമസ്കാരം"), "ml")
        self.assertEqual(voice_manager.detect_spoken_language("Hola, ¿cómo estás hoy?"), "es")
        self.assertEqual(voice_manager.detect_spoken_language("Bonjour, comment allez-vous?"), "fr")
        self.assertIsNone(voice_manager.detect_spoken_language("Tell me about Tamil films"))

        # 2) Multilingual TTS stays local and uses Piper when no native language model is installed.
        with tempfile.TemporaryDirectory() as tmpdir:
            wav_out = os.path.join(tmpdir, "ta.wav")

            def _fake_local_popen(cmd, **_kwargs):
                proc = MagicMock(returncode=0)
                if cmd[0] == "/usr/bin/piper":
                    def _write_wav(*_args, **_inner_kwargs):
                        with open(wav_out, "wb") as wf:
                            wf.write(b"RIFF" + b"\x00" * 100)
                    proc.communicate.side_effect = _write_wav
                else:
                    proc.wait.return_value = 0
                return proc

            with patch.dict(os.environ, {"JARVIS_TAMIL_SPEECH": "1"}), \
                 patch("voice_manager.find_piper_binary", return_value="/usr/bin/piper"), \
                 patch("voice_manager.resolve_multilingual_voice_paths", return_value=(None, None)), \
                 patch("voice_manager.resolve_voice_paths", return_value=("/tmp/en_US-ryan-low.onnx", None)), \
                 patch("voice_manager.shutil.which", side_effect=lambda n: "/usr/bin/aplay" if n == "aplay" else None), \
                 patch("voice_manager.subprocess.Popen", side_effect=_fake_local_popen) as popen_mock, \
                 patch("requests.get") as network_get:
                ok_local = voice_manager.synthesize_and_play(
                    "வணக்கம் நண்பா", persona_id="jarvis", wav_path=wav_out, blocking=True
                )
            self.assertTrue(ok_local)
            self.assertEqual(popen_mock.call_args_list[0][0][0][0], "/usr/bin/piper")
            network_get.assert_not_called()

        # Switching to an uninstalled voice must not initiate a network download.
        with patch("jarvis.voice_available", return_value=False), \
             patch("jarvis._download_voice") as download_mock, \
             patch("jarvis.respond"):
            self.assertTrue(jarvis.handle_voice_command(MagicMock(), "change voice to joe", "change voice to joe"))
        download_mock.assert_not_called()

        # Playback fallback: if aplay returns 1, paplay is invoked automatically
        with tempfile.TemporaryDirectory() as tmpdir:
            wav_p = os.path.join(tmpdir, "t.wav")
            with open(wav_p, "wb") as wf:
                wf.write(b"RIFF" + b"\x00" * 100)
            aplay_proc = MagicMock()
            aplay_proc.wait.return_value = 1
            paplay_proc = MagicMock()
            paplay_proc.wait.return_value = 0
            with patch(
                "voice_manager.shutil.which",
                side_effect=lambda n: f"/usr/bin/{n}" if n in ("aplay", "paplay") else None,
            ), \
                 patch("voice_manager.subprocess.Popen", side_effect=[aplay_proc, paplay_proc]) as fb_popen:
                ok_fb = voice_manager._play_wav_with_fallback(wav_p, active_gen=voice_manager.current_speech_generation(), blocking=True)
        self.assertTrue(ok_fb)
        self.assertEqual(fb_popen.call_args_list[0][0][0][0], "aplay")
        self.assertEqual(fb_popen.call_args_list[1][0][0][0], "paplay")

        # 3) Ollama stays on 3B around 1500MB free VRAM and scrubs corrupted/mixed-script turns
        guard_mid = ollama_service.compute_resource_guardrails(
            {"ram_percent": 70.0, "ram_available_gb": 2.2, "vram_free_mb": 1520.0}
        )
        fake_tags = MagicMock(status_code=200)
        fake_tags.json.return_value = {"models": [{"name": "llama3.2:3b"}, {"name": "llama3.2:1b"}]}
        with patch("ollama_service.requests.get", return_value=fake_tags):
            self.assertEqual(ollama_service.select_runtime_llm_model("llama3.2:3b", guard_mid, fast_call=False), "llama3.2:3b")

        self.assertTrue(ollama_service.is_corrupt_memory_text("Woodstruck (Sartam Mani, Sabya)"))
        self.assertTrue(ollama_service.is_corrupt_memory_text("மெட்மி அதுもう"))
        self.assertFalse(ollama_service.is_corrupt_memory_text("How does async await work in Python?"))

        self.assertEqual(ollama_service.detect_prompt_language("Tell me about Tamil movies"), "en")
        self.assertEqual(ollama_service.detect_prompt_language("Hola, ¿cómo estás?"), "es")
        self.assertEqual(ollama_service.detect_prompt_language("आप कैसे हैं?"), "hi")
        self.assertEqual(ollama_service.detect_prompt_language("Speak in French about gravity"), "fr")

        # Scrub foreign Tamil turns when asking in English
        poisoned_turns = [
            {"role": "user", "content": "Okay"},
            {"role": "assistant", "content": "நான் செய்ய முடியும் விஷயங்கள்"},
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello, how can I help?"},
        ]
        with patch("ollama_service.memory_manager.get_facts", return_value=[]), \
             patch("ollama_service.memory_manager.get_shared_facts", return_value=[]), \
             patch("ollama_service.memory_manager.get_recent_turns", return_value=poisoned_turns):
            msgs = ollama_service.build_messages("jarvis", "What is Python?", max_history=6)
        contents = [m["content"] for m in msgs]
        self.assertNotIn("நான் செய்ய முடியும் விஷயங்கள்", contents)
        self.assertIn("Hello, how can I help?", contents)

        # 4) Desktop active window/tabs question uses live X11 state instead of Ollama guess
        fake_win = MagicMock()
        orig_mem = list(jarvis.chat_memory)
        try:
            with patch("jarvis._collect_open_desktop_windows", return_value=("GitHub - Mozilla Firefox", ["GitHub - Mozilla Firefox", "Terminal"])), \
                 patch("jarvis.mem_add_turn"), \
                 patch("jarvis.ollama_service.decide_action") as dec_mock, \
                 patch("jarvis.respond") as resp_mock:
                jarvis._process_command(
                    "I want you to know what are the current tabs that we're currently using right now in Linux Mint",
                    fake_win,
                    source="voice",
                )
            dec_mock.assert_not_called()
            reply_txt = resp_mock.call_args[0][1]
            self.assertIn("GitHub - Mozilla Firefox", reply_txt)
            self.assertIn("Terminal", reply_txt)

            # 5) Foreign-language speech activates target TTS language & passes lang_code to SpeechStreamer
            jarvis.chat_memory[:] = [{"role": "system", "content": "System"}]
            es_resp = MagicMock()
            es_resp.__enter__ = lambda s: s
            es_resp.__exit__ = lambda s, *a: None
            es_resp.iter_lines.return_value = [
                json.dumps({"message": {"content": "Hola, estoy muy bien y listo para ayudarte."}, "done": True}).encode()
            ]
            observed_tts_langs = []
            def _fake_stream(win, *, fast_mode=False, target_lang=None):
                observed_tts_langs.append((target_lang, voice_manager.get_active_tts_language()))
                return "Hola, estoy muy bien."

            with patch("jarvis.refresh_system_prompt"), \
                 patch("jarvis.maybe_summarize"), \
                 patch("jarvis.mem_add_turn"), \
                 patch("jarvis.chat_streaming", side_effect=_fake_stream):
                jarvis._process_command("Hola, cómo estás?", fake_win, source="chat")
            self.assertEqual(observed_tts_langs, [("es", "es")])
            self.assertIsNone(voice_manager.get_active_tts_language())
        finally:
            jarvis.chat_memory[:] = orig_mem

    def test_desktop_context_natural_queries_gtk_owner_and_hotkey_lifecycle(self):
        import time
        import types
        import jarvis
        import skydive_engine

        fake_win = MagicMock()
        orig_mem = list(jarvis.chat_memory)
        try:
            with patch("jarvis._collect_open_desktop_windows", return_value=("Terminal", ["Terminal", "Firefox"])), \
                 patch("jarvis.mem_add_turn"), \
                 patch("jarvis.respond") as resp_mock:
                for q in (
                    "what tabs are open right now?",
                    "which windows are open?",
                    "what apps are currently running?",
                ):
                    self.assertTrue(jarvis.handle_desktop_context_question(fake_win, q, jarvis.normalize(q)), q)
                self.assertEqual(resp_mock.call_count, 3)
                # Non-status capability query should not be hijacked
                self.assertFalse(
                    jarvis.handle_desktop_context_question(fake_win, "what apps open pdf files?", "what apps open pdf files")
                )
        finally:
            jarvis.chat_memory[:] = orig_mem

        # DesktopGuideOverlay main-thread ownership check avoids GLib.idle_add self-deadlock
        ov = skydive_engine.DesktopGuideOverlay()
        fake_gtk = MagicMock()
        fake_gtk.main_level.return_value = 1
        fake_win_obj = MagicMock()
        fake_win_obj.get_screen.return_value.get_rgba_visual.return_value = None
        fake_gtk.Window.return_value = fake_win_obj
        fake_glib = MagicMock()
        fake_glib.MainContext.default.return_value.is_owner.return_value = True
        fake_gi = types.SimpleNamespace(
            require_version=lambda *_a, **_kw: None,
            repository=types.SimpleNamespace(Gtk=fake_gtk, Gdk=MagicMock(), GLib=fake_glib),
        )
        with patch.dict(os.environ, {"DISPLAY": ":0"}), \
             patch.dict(sys.modules, {"gi": fake_gi, "gi.repository": fake_gi.repository, "cairo": MagicMock()}):
            self.assertTrue(ov._ensure_loop())
            fake_gtk.main.assert_not_called()
            fake_glib.idle_add.assert_not_called()

        # GlobalHotkeyWatcher start/stop lifecycle, Ctrl+Space, double-Esc, and short-keymap safety
        hotkey_hits = []
        esc_hits = []
        sg = skydive_engine.SkydiveSafetyGuard(esc_window_sec=0.7)
        keycodes = {"space": 65, "Escape": 9, "Control_L": 37, "Control_R": 105}
        # Sequence: empty keymap -> Ctrl+Space -> idle -> Esc -> idle -> Esc
        km_ctrl_space = [0] * 32
        km_ctrl_space[37 >> 3] |= 1 << (37 & 7)
        km_ctrl_space[65 >> 3] |= 1 << (65 & 7)
        km_esc = [0] * 32
        km_esc[9 >> 3] |= 1 << (9 & 7)
        frames = iter([[], km_ctrl_space, km_ctrl_space, [0] * 32, km_esc, [0] * 32, km_esc])

        class MockXDisplay:
            def keysym_to_keycode(self, ks):
                # XK.string_to_keysym returns ints; map by last query order or lookup
                return self._map.get(ks, 0)
            def query_keymap(self):
                return next(frames, [0] * 32)
            def close(self):
                pass

        from Xlib import XK
        disp = MockXDisplay()
        disp._map = {XK.string_to_keysym(k): v for k, v in keycodes.items()}
        with patch.dict(os.environ, {"DISPLAY": ":0"}), \
             patch("skydive_engine._x11_display", return_value=disp):
            ghw = skydive_engine.GlobalHotkeyWatcher(
                sg,
                on_hotkey=lambda: hotkey_hits.append(1),
                on_double_esc=lambda: esc_hits.append(1),
            )
            self.assertTrue(ghw.start())
            deadline = time.monotonic() + 2.0
            while (not hotkey_hits or not esc_hits) and time.monotonic() < deadline:
                time.sleep(0.05)
            ghw.stop()
            self.assertFalse(ghw._thread.is_alive())
            self.assertEqual(len(hotkey_hits), 1)
            self.assertGreaterEqual(len(esc_hits), 1)
            self.assertTrue(sg.is_aborted())
            # Restart cleanly after stop()
            self.assertTrue(ghw.start())
            ghw.stop()
            self.assertFalse(ghw._thread.is_alive())

    def test_stt_p995_clip_low_conf_en_retry_voice_command_intent_and_ui_guards(self):
        from collections import deque
        import numpy as np
        import jarvis

        # 1) normalize_audio_for_stt strips +0.30 DC offset, ignores 1ms 1.50 switch-click spike via p99.5,
        #    boosts quiet 0.04 speech, and always clips to [-1.0, 1.0].
        t = np.arange(8000, dtype=np.float32) / 16000.0
        sig = 0.30 + 0.05 * np.sin(2 * np.pi * 500.0 * t)
        sig[10:14] = 1.50
        norm = jarvis.normalize_audio_for_stt(sig)
        self.assertLessEqual(float(np.max(np.abs(norm))), 1.0)
        self.assertGreater(float(np.sqrt(np.mean(norm[800:] ** 2))), 0.10)

        # 2) Low-confidence non-English auto-detect (e.g. ta 0.65) retries with language='en'
        #    and strips phantom non-Latin tail segments after English speech.
        class _Info:
            def __init__(self, lang, prob):
                self.language = lang
                self.language_probability = prob

        calls = []
        def _fake_transcribe(_audio, **kw):
            calls.append(kw.get("language"))
            if kw.get("language") is None:
                return [
                    MagicMock(text=" My testing 123.", no_speech_prob=0.1, avg_logprob=-0.4),
                    MagicMock(text=" எல்லாதியும்", no_speech_prob=0.2, avg_logprob=-0.5),
                ], _Info("ta", 0.65)
            return [MagicMock(text=" My testing 123, hello my testing.", no_speech_prob=0.1, avg_logprob=-0.4)], _Info("en", 1.0)

        fake_whisper = MagicMock()
        fake_whisper.transcribe.side_effect = _fake_transcribe
        with patch.dict(jarvis._runtime_stt_language, {"lang": None}):
            txt = jarvis.transcribe_audio(fake_whisper, np.zeros(3200, dtype=np.float32), beam_size=2)
        self.assertEqual(calls, [None, "en"])
        self.assertEqual(txt, "My testing 123, hello my testing.")

        # High-confidence genuine Tamil (prob=0.93) stays Tamil without English retry
        calls.clear()
        def _fake_ta_real(_audio, **kw):
            calls.append(kw.get("language"))
            return [MagicMock(text="வணக்கம் நண்பா", no_speech_prob=0.05, avg_logprob=-0.25)], _Info("ta", 0.93)
        fake_whisper.transcribe.side_effect = _fake_ta_real
        with patch.dict(jarvis._runtime_stt_language, {"lang": None}):
            ta_txt = jarvis.transcribe_audio(fake_whisper, np.zeros(3200, dtype=np.float32), beam_size=2)
        self.assertEqual(calls, [None])
        self.assertEqual(ta_txt, "வணக்கம் நண்பா")

        # Partial prompt echo dropped; valid short phrase kept
        self.assertEqual(jarvis._strip_hallucination("Voice commands for Jarvis: end conversation, stop listening"), "")
        self.assertEqual(jarvis._strip_hallucination("end conversation"), "end conversation")

        # 3) handle_voice_command does not hijack conversational/diagnostic mentions of voice/sound/talk
        fake_win = MagicMock()
        with patch("jarvis.respond") as resp_mock, patch("jarvis.set_voice") as sv_mock:
            for q in (
                "why is your voice not working properly",
                "turn the sound up",
                "can we talk about Python",
                "your voice sounds weird",
            ):
                self.assertFalse(jarvis.handle_voice_command(fake_win, jarvis.normalize(q), q), q)
            sv_mock.assert_not_called()
            resp_mock.assert_not_called()

            # Explicit voice switches & list still succeed
            sv_mock.return_value = (True, "Voice changed to Ryan.")
            self.assertTrue(jarvis.handle_voice_command(fake_win, "change voice to ryan", "change voice to ryan"))
            sv_mock.assert_called_once_with("ryan", download_if_missing=False, window=fake_win)

        # 4) UI JS helpers guard missing functions across persona HTML templates
        jarvis.ui_status(fake_win, "Standby")
        jarvis.ui_message(fake_win, "jarvis", "Ready")
        jarvis.ui_stream(fake_win, "Hi")
        jarvis.ui_stream_end(fake_win)
        for call in fake_win.evaluate_js.call_args_list:
            self.assertIn("typeof ", call[0][0])

        # 5) record_audio accepts a deque initial_frames without slice TypeError
        quiet = (np.zeros(jarvis.CHUNK, dtype=np.int16)).tobytes()
        speech = (np.ones(jarvis.CHUNK, dtype=np.int16) * 900).tobytes()
        class _SeqMic:
            def __init__(self, seq):
                self._it = iter(seq)
            def get_read_available(self):
                return 0
            def read(self, _n, exception_on_overflow=False):
                return next(self._it)

        arr = jarvis.record_audio(
            _SeqMic([speech] * 2 + [quiet] * 10),
            max_seconds=3,
            silence_seconds=0.3,
            start_timeout=2.0,
            return_array=True,
            initial_frames=deque([speech] * 4, maxlen=5),
        )
        self.assertIsNotNone(arr)


if __name__ == "__main__":
    unittest.main()

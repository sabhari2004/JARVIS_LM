import json
import os
import sqlite3
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import numpy as np


class TestDailyChatsModesAndScreenshotFixes(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.tmpdir.name, "memory.db")
        self.cfg_path = os.path.join(self.tmpdir.name, "config.json")
        self.perms_path = os.path.join(self.tmpdir.name, "permissions.json")

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_legacy_clear_daily_sessions_continue_and_create_new_chat(self):
        import jarvis

        # Seed a legacy DB without daily_chat_reset_v1
        con = sqlite3.connect(self.db_path)
        con.executescript(
            """
            CREATE TABLE turns (id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, role TEXT, content TEXT);
            CREATE TABLE actions (id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, command TEXT, result TEXT);
            CREATE TABLE facts (id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, text TEXT);
            CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);
            INSERT INTO turns(ts, role, content) VALUES (1.0, 'user', 'old noisy message');
            INSERT INTO actions(ts, command, result) VALUES (1.0, 'old', 'old action');
            """
        )
        con.commit()
        con.close()

        orig_db = jarvis._db
        orig_sid = jarvis._active_session_id["id"]
        orig_mem = list(jarvis.chat_memory)
        try:
            with patch.object(jarvis, "JARVIS_DIR", self.tmpdir.name), \
                 patch.object(jarvis, "DB_PATH", self.db_path), \
                 patch.object(jarvis, "CONFIG_PATH", self.cfg_path), \
                 patch("jarvis.memory_manager.clear_persona_turns"), \
                 patch("jarvis.memory_manager.clear_persona_facts"), \
                 patch("jarvis.memory_manager.add_turn"):
                jarvis.bootstrap_memory()

                # Legacy cluttered turns/actions must be completely cleared first
                self.assertEqual(jarvis.mem_count(), 0)
                first_sid = jarvis.current_chat_session_id()
                self.assertEqual(first_sid, jarvis._today_key())

                # Add today's turns and reopen -> continues today's chat automatically
                jarvis.mem_add_turn("user", "explain BFS")
                jarvis.mem_add_turn("assistant", "BFS explores level by level.")
                jarvis._active_session_id["id"] = ""
                jarvis.chat_memory.clear()
                jarvis.bootstrap_memory()

                self.assertEqual(jarvis.current_chat_session_id(), first_sid)
                recent = jarvis.mem_recent_turns(8)
                self.assertEqual(len(recent), 2)
                self.assertEqual(recent[0]["content"], "explain BFS")

                # Voice/text "create new chat" creates a second session for today and keeps the first
                fake_win = MagicMock()
                with patch("jarvis.respond") as resp_mock, patch("jarvis.ui_eval"):
                    handled = jarvis.handle_chat_session_command(fake_win, "create new chat", "create new chat")
                self.assertTrue(handled)
                second_sid = jarvis.current_chat_session_id()
                self.assertNotEqual(second_sid, first_sid)
                self.assertTrue(second_sid.startswith(jarvis._today_key() + "_"))
                self.assertEqual(len(jarvis.mem_recent_turns(8)), 0)
                self.assertIn("new chat", resp_mock.call_args[0][1].lower())

                sessions = jarvis.list_chat_sessions()
                self.assertEqual(len(sessions), 2)
        finally:
            jarvis._db = orig_db
            jarvis._active_session_id["id"] = orig_sid
            jarvis.chat_memory[:] = orig_mem

    def test_export_chat_to_document_writes_real_file(self):
        import jarvis

        orig_db = jarvis._db
        orig_sid = jarvis._active_session_id["id"]
        orig_mem = list(jarvis.chat_memory)
        orig_last_file = dict(jarvis._last_created_file)
        docs_dir = os.path.join(self.tmpdir.name, "Documents")
        os.makedirs(docs_dir, exist_ok=True)
        try:
            with patch.object(jarvis, "JARVIS_DIR", self.tmpdir.name), \
                 patch.object(jarvis, "DB_PATH", self.db_path), \
                 patch.object(jarvis, "CONFIG_PATH", self.cfg_path), \
                 patch("jarvis.memory_manager.clear_persona_turns"), \
                 patch("jarvis.memory_manager.clear_persona_facts"), \
                 patch("jarvis.memory_manager.add_turn"), \
                 patch("jarvis.user_folder", return_value=docs_dir), \
                 patch("jarvis.access_level", return_value="FULL"):
                jarvis.bootstrap_memory()
                jarvis.mem_add_turn("user", "Hello Jarvis")
                jarvis.mem_add_turn("assistant", "Hello, ready to assist.")

                fake_win = MagicMock()
                with patch("jarvis.respond") as resp_mock, patch("jarvis.ui_eval"):
                    handled = jarvis.handle_chat_session_command(
                        fake_win,
                        "can you store the entire chat as a text file in a document",
                        "Can you store the entire chat as a text file in a document",
                    )
                self.assertTrue(handled)
                saved_path = jarvis._last_created_file["path"]
                self.assertTrue(os.path.isfile(saved_path))
                with open(saved_path, encoding="utf-8") as f:
                    body = f.read()
                self.assertIn("You: Hello Jarvis", body)
                self.assertIn("JARVIS: Hello, ready to assist.", body)
                self.assertIn(saved_path, resp_mock.call_args[0][1])
        finally:
            jarvis._db = orig_db
            jarvis._active_session_id["id"] = orig_sid
            jarvis.chat_memory[:] = orig_mem
            jarvis._last_created_file.update(orig_last_file)

    def test_new_modes_quiet_compact_coder_study_fast(self):
        import jarvis

        orig_mode = jarvis.current_personality()
        orig_quiet = jarvis.quiet_mode_on()
        orig_compact = jarvis.compact_mode_on()
        try:
            with patch.object(jarvis, "CONFIG_PATH", self.cfg_path), \
                 patch("jarvis.ui_eval"), \
                 patch("jarvis.respond") as resp_mock:
                for phrase, expected in (
                    ("switch to coder mode", "coder"),
                    ("switch to study mode", "study"),
                    ("switch to fast mode", "fast"),
                ):
                    self.assertTrue(jarvis.handle_personality_command(MagicMock(), phrase))
                    self.assertEqual(jarvis.current_personality(), expected)

                self.assertTrue(jarvis.handle_mode_command(MagicMock(), "quiet mode"))
                self.assertTrue(jarvis.quiet_mode_on())
                with patch("jarvis.voice_manager.synthesize_and_play") as tts_mock:
                    self.assertTrue(jarvis.speak("Should stay silent"))
                    tts_mock.assert_not_called()

                self.assertTrue(jarvis.handle_mode_command(MagicMock(), "compact mode"))
                self.assertTrue(jarvis.compact_mode_on())
                self.assertTrue(jarvis.handle_mode_command(MagicMock(), "compact mode off"))
                self.assertFalse(jarvis.compact_mode_on())
                self.assertTrue(jarvis.handle_mode_command(MagicMock(), "quiet mode off"))
                self.assertFalse(jarvis.quiet_mode_on())
                self.assertTrue(resp_mock.called)
        finally:
            jarvis.set_personality(orig_mode, persist=False)
            jarvis.set_quiet_mode(orig_quiet, persist=False)
            jarvis.set_compact_mode(orig_compact, persist=False)

    def test_compact_hud_elements_and_controls(self):
        import jarvis

        for token in (
            'id="hud-header"',
            'id="modes-drawer"',
            'id="log-drawer"',
            'id="chat-sessions"',
            'id="bottom-dock"',
            'id="btn-quiet"',
            'id="btn-compact"',
            'id="btn-new-chat"',
            'id="btn-save-chat"',
            'id="btn-clear-chat"',
            "body.compact-hud",
            "setQuietState",
            "setCompactState",
            "setModeState",
            "loadChatLog",
            "setChatSessions",
        ):
            self.assertIn(token, jarvis.HTML_GUI)

    def test_screenshot_regressions_voice_theme_stt_and_audio_diag(self):
        import jarvis
        import ollama_service

        fake_win = MagicMock()
        # 1) "change it into default" and "colour default" must change theme color to gold, not voice
        with patch("jarvis.apply_theme") as theme_mock, \
             patch("jarvis.set_voice") as voice_mock, \
             patch("jarvis.respond"):
            jarvis._process_command("change UI colour to red", fake_win, source="chat")
            jarvis._process_command("change it into default", fake_win, source="chat")
            jarvis._process_command("i mean don't chage the Voice model i asked colour default", fake_win, source="chat")
        voice_mock.assert_not_called()
        self.assertEqual([c[0][0] for c in theme_mock.call_args_list], ["red", "gold", "gold"])

        # 2) Diagnostic phrase mentioning voice manager must not hijack voice switcher
        self.assertFalse(
            jarvis.handle_voice_command(
                fake_win,
                jarvis.normalize("So the issue is, like, voice manager, Piper synthesis test successful"),
                "So the issue is, like, voice manager, Piper synthesis test successful",
            )
        )

        # 3) "i can't hear you" triggers real audio diagnostic instead of LLM "text-based AI"
        with patch("jarvis.respond") as diag_resp:
            self.assertTrue(jarvis.handle_audio_diagnostic(fake_win, "i cant hear you can you"))
        self.assertNotIn("text-based", diag_resp.call_args[0][1].lower())

        # 4) Unicode repetition & filler hallucinations dropped; unexpected Arabic burst retries English
        self.assertEqual(jarvis._strip_hallucination("وانا كم! وانا كم"), "")
        self.assertEqual(jarvis._strip_hallucination("Oh."), "")

        class _Info:
            def __init__(self, lang, prob):
                self.language = lang
                self.language_probability = prob

        calls = []
        def _fake_transcribe(_audio, **kw):
            calls.append(kw.get("language"))
            if kw.get("language") is None:
                return [MagicMock(text="وانا كم", no_speech_prob=0.2, avg_logprob=-0.6)], _Info("ar", 0.80)
            return [MagicMock(text="open the browser", no_speech_prob=0.05, avg_logprob=-0.25)], _Info("en", 0.99)

        fake_whisper = MagicMock()
        fake_whisper.transcribe.side_effect = _fake_transcribe
        with patch.dict(jarvis._runtime_stt_language, {"lang": None}):
            txt = jarvis.transcribe_audio(fake_whisper, np.zeros(3200, dtype=np.float32), beam_size=2)
        self.assertEqual(calls, [None, "en"])
        self.assertEqual(txt, "open the browser")

        # 5) Truncated decide_action chat reply falls back so chat_streaming finishes cleanly
        trunc_resp = MagicMock(status_code=200)
        trunc_resp.json.return_value = {
            "message": {"content": '{"mode": "chat", "tool": null, "args": {}, "reply": "Can you please try again or would you like me"}'}
        }
        with patch("ollama_service.requests.post", return_value=trunc_resp):
            dec = ollama_service.decide_action("jarvis", "hello")
        self.assertTrue(dec["fallback"])
        self.assertEqual(dec["reply"], "")


if __name__ == "__main__":
    unittest.main()

"""
tests/test_isolation.py
Automated Context and Memory Isolation Test Suite for JARVIS Multi-Persona Platform.
"""

import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import memory_manager
import persona_manager
import ollama_service


class TestMemoryIsolation(unittest.TestCase):
    def setUp(self):
        # Create isolated temporary database for test run
        self.tmp_dir = tempfile.mkdtemp()
        self.db_path = os.path.join(self.tmp_dir, "test_memory.db")
        memory_manager.init_db(self.db_path)

    def tearDown(self):
        if os.path.exists(self.db_path):
            try:
                os.remove(self.db_path)
            except Exception:
                pass

    def test_strict_turn_isolation(self):
        """Verify that conversation turns cannot leak between personas."""
        # Add turns for each persona
        memory_manager.add_turn("jarvis", "user", "JARVIS_CONFIDENTIAL_KEY_123")
        memory_manager.add_turn("jarvis", "assistant", "Yes, sir. Key recorded.")

        memory_manager.add_turn("friday", "user", "FRIDAY_TASK_SCHEDULE_456")
        memory_manager.add_turn("friday", "assistant", "On it, boss! Task scheduled.")

        memory_manager.add_turn("karen", "user", "KAREN_DEBUG_TRACE_789")
        memory_manager.add_turn("karen", "assistant", "Syntax analysis complete.")

        memory_manager.add_turn("edith", "user", "EDITH_THREAT_CODE_999")
        memory_manager.add_turn("edith", "assistant", "Tactical lockdown verified.")

        # Query turns for FRIDAY
        friday_turns = memory_manager.get_recent_turns("friday", limit=10)
        friday_texts = [t["content"] for t in friday_turns]

        self.assertIn("FRIDAY_TASK_SCHEDULE_456", friday_texts)
        self.assertNotIn("JARVIS_CONFIDENTIAL_KEY_123", friday_texts)
        self.assertNotIn("KAREN_DEBUG_TRACE_789", friday_texts)
        self.assertNotIn("EDITH_THREAT_CODE_999", friday_texts)

        # Query turns for JARVIS
        jarvis_turns = memory_manager.get_recent_turns("jarvis", limit=10)
        jarvis_texts = [t["content"] for t in jarvis_turns]

        self.assertIn("JARVIS_CONFIDENTIAL_KEY_123", jarvis_texts)
        self.assertNotIn("FRIDAY_TASK_SCHEDULE_456", jarvis_texts)
        self.assertNotIn("KAREN_DEBUG_TRACE_789", jarvis_texts)
        self.assertNotIn("EDITH_THREAT_CODE_999", jarvis_texts)

    def test_strict_fact_isolation(self):
        """Verify private facts are isolated per persona."""
        memory_manager.add_fact("jarvis", "User likes gold theme")
        memory_manager.add_fact("friday", "User has a meeting at 4 PM")
        memory_manager.add_fact("karen", "User uses Python 3.12")
        memory_manager.add_fact("edith", "Firewall strict mode enabled")

        karen_facts = memory_manager.get_facts("karen")
        self.assertIn("User uses Python 3.12", karen_facts)
        self.assertNotIn("User likes gold theme", karen_facts)
        self.assertNotIn("User has a meeting at 4 PM", karen_facts)
        self.assertNotIn("Firewall strict mode enabled", karen_facts)

    def test_isolated_memory_deletion(self):
        """Verify clearing one persona does not wipe others."""
        memory_manager.add_turn("friday", "user", "FRIDAY_MESSAGE")
        memory_manager.add_turn("edith", "user", "EDITH_MESSAGE")

        # Clear Friday
        deleted = memory_manager.clear_persona_turns("friday")
        self.assertGreaterEqual(deleted, 1)

        friday_after = memory_manager.get_recent_turns("friday")
        edith_after = memory_manager.get_recent_turns("edith")

        self.assertEqual(len(friday_after), 0)
        self.assertEqual(len(edith_after), 1)
        self.assertEqual(edith_after[0]["content"], "EDITH_MESSAGE")

    def test_prompt_builder_isolation(self):
        """Verify ollama_service.build_messages produces isolated context."""
        memory_manager.add_turn("jarvis", "user", "JARVIS_TOKEN_XYZ")
        memory_manager.add_fact("jarvis", "JARVIS_FACT_XYZ")

        messages = ollama_service.build_messages("karen", "Analyze this code")

        # All message contents serialized
        all_text = " ".join([m["content"] for m in messages])
        self.assertNotIn("JARVIS_TOKEN_XYZ", all_text)
        self.assertNotIn("JARVIS_FACT_XYZ", all_text)
        self.assertIn("KAREN", messages[0]["content"])


if __name__ == "__main__":
    unittest.main()

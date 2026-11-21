"""
tests/test_tools.py
Automated Role-Based Tool Permission and Execution Test Suite.
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import tool_registry
import persona_manager


class TestToolPermissions(unittest.TestCase):
    def test_karen_can_run_check_syntax(self):
        """KAREN has permission to check syntax."""
        res = tool_registry.execute_tool("karen", "check_syntax", {"filepath": "jarvis.py"})
        self.assertEqual(res.get("status"), "success")
        self.assertTrue(res.get("valid"))

    def test_friday_cannot_run_check_syntax(self):
        """FRIDAY does not have permission to run raw developer tools."""
        res = tool_registry.execute_tool("friday", "check_syntax", {"filepath": "jarvis.py"})
        self.assertEqual(res.get("status"), "error")
        self.assertEqual(res.get("error_code"), "PERMISSION_DENIED")

    def test_friday_can_manage_tasks(self):
        """FRIDAY has permission to manage productivity tasks."""
        res = tool_registry.execute_tool("friday", "task_manager", {"action": "list"})
        self.assertEqual(res.get("status"), "success")
        self.assertIn("tasks", res)

    def test_edith_cannot_manage_tasks(self):
        """EDITH does not have permission for productivity task manager."""
        res = tool_registry.execute_tool("edith", "task_manager", {"action": "list"})
        self.assertEqual(res.get("status"), "error")
        self.assertEqual(res.get("error_code"), "PERMISSION_DENIED")

    def test_edith_can_read_system_vitals(self):
        """EDITH can read genuine system hardware vitals."""
        res = tool_registry.execute_tool("edith", "system_vitals", {})
        self.assertEqual(res.get("status"), "success")
        self.assertIn("cpu_percent", res)
        self.assertIn("ram_percent", res)
        self.assertIn("disk_percent", res)
        self.assertGreaterEqual(res["cpu_count"], 1)


if __name__ == "__main__":
    unittest.main()

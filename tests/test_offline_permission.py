"""
tests/test_offline_permission.py
Automated Offline-First Internet Permission Enforcement Test Suite.
"""

import os
import sys
import threading
import time
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import network_permission


class TestOfflinePermission(unittest.TestCase):
    def test_default_offline_mode(self):
        """Verify the platform defaults to offline lock enabled."""
        self.assertTrue(network_permission.is_offline_mode())

    def test_unapproved_request_times_out_and_denies(self):
        """Verify requests without approval are blocked."""
        # Short timeout test
        t0 = time.time()
        allowed = network_permission.request_network_access(
            action="TEST_EXTERNAL_SEARCH",
            destination="https://example.com/api",
            data_summary="Test search term",
            timeout_sec=0.2
        )
        self.assertFalse(allowed)
        self.assertLess(time.time() - t0, 1.0)

    def test_explicit_approval_workflow(self):
        """Verify explicit approval allows the specific operation."""
        req_allowed_result = [None]

        def _request_thread():
            req_allowed_result[0] = network_permission.request_network_access(
                action="TEST_URL_FETCH",
                destination="https://example.org",
                data_summary="Inspection test",
                timeout_sec=3.0
            )

        t = threading.Thread(target=_request_thread)
        t.start()

        # Wait briefly for request to queue
        time.sleep(0.1)
        pending = network_permission.get_pending_requests()
        self.assertGreaterEqual(len(pending), 1)

        req_id = pending[0]["id"]
        # Explicitly resolve as allowed
        resolved = network_permission.resolve_permission_request(req_id, allowed=True)
        self.assertTrue(resolved)

        t.join(timeout=2.0)
        self.assertTrue(req_allowed_result[0])

    def test_session_network_approval_avoids_repeated_prompts(self):
        """Verify Allow for Session remembers host approval across repeated requests."""
        network_permission.clear_session_approvals()
        result = [None]

        def _req():
            result[0] = network_permission.request_network_access(
                action="OPEN_BROWSER_URL",
                destination="https://www.youtube.com/results?search_query=minnale",
                data_summary="YouTube playback",
                timeout_sec=3.0,
            )

        t = threading.Thread(target=_req)
        t.start()
        time.sleep(0.1)
        pending = network_permission.get_pending_requests()
        self.assertGreaterEqual(len(pending), 1)
        req_id = pending[-1]["id"]
        self.assertTrue(network_permission.resolve_permission_request(req_id, allowed=True, remember_session=True))
        t.join(timeout=2.0)
        self.assertTrue(result[0])

        # Second request to same host succeeds immediately with zero wait/prompt
        t0 = time.time()
        allowed_again = network_permission.request_network_access(
            action="OPEN_BROWSER_URL",
            destination="https://www.youtube.com/watch?v=dQw4w9WgXcQ",
            data_summary="YouTube watch",
            timeout_sec=0.1,
        )
        self.assertTrue(allowed_again)
        self.assertLess(time.time() - t0, 0.08)
        network_permission.clear_session_approvals()

    def test_action_session_approval_remembers_identical_action(self):
        """Verify jarvis.ask_permission / ask_command_permission remembers Allow for Session."""
        from unittest.mock import MagicMock, patch
        import jarvis

        jarvis.clear_action_session_approvals()
        api = jarvis.Api()
        fake_win = MagicMock()
        res = [None]

        def _ask():
            res[0] = jarvis.ask_command_permission(fake_win, "CONFIRM COMMAND?", "Check", initial_command="git commit -m test", timeout=3.0)

        with patch("jarvis.access_level", return_value="FILES"), patch("jarvis.speak"), patch("jarvis.ui_eval"), patch("jarvis.ui_status"):
            t = threading.Thread(target=_ask)
            t.start()
            time.sleep(0.1)
            pending_ids = list(jarvis._perm_pending.keys())
            self.assertGreaterEqual(len(pending_ids), 1)
            api.permission_response(pending_ids[-1], True, "git commit -m test", True)
            t.join(timeout=2.0)
            self.assertEqual(res[0], (True, "git commit -m test"))

            # Identical command is immediately approved for the session without blocking
            res2 = jarvis.ask_command_permission(fake_win, "CONFIRM COMMAND?", "Check", initial_command="git commit -m test", timeout=0.05)
            self.assertEqual(res2, (True, "git commit -m test"))

        jarvis.clear_action_session_approvals()

    def test_full_access_bypasses_normal_permissions_but_protects_sensitive_targets(self):
        """Verify FULL mode skips repetitive popups for normal actions while guarding sensitive paths/risky ops."""
        from unittest.mock import MagicMock, patch
        import jarvis

        fake_win = MagicMock()
        with patch("jarvis.access_level", return_value="FULL"):
            # Normal URL / browser / command / user-mutating tool bypasses popup
            self.assertTrue(jarvis.should_bypass_permission(title="OPEN_BROWSER_URL", detail="https://www.youtube.com"))
            self.assertTrue(jarvis.should_bypass_permission(command="pip install requests", risk={"tier": "user_mutating"}))

            with patch("jarvis.network_permission.request_network_access") as net_req_mock, \
                 patch("jarvis._launch_browser_url", return_value=True) as launch_mock:
                ok = jarvis.open_url_browser("https://www.google.com/search?q=python")
            self.assertTrue(ok)
            net_req_mock.assert_not_called()
            launch_mock.assert_called_once()

            # Sensitive paths, memory erase, blocked & system-risky commands STILL require confirmation
            self.assertFalse(jarvis.should_bypass_permission(command="cat ~/.ssh/id_rsa"))
            self.assertFalse(jarvis.should_bypass_permission(command="ls /etc/shadow"))
            self.assertFalse(jarvis.should_bypass_permission(title="ERASE JARVIS MEMORY?"))
            self.assertFalse(jarvis.should_bypass_permission(command="apt install htop", risk={"tier": "system_risky"}))
            self.assertFalse(jarvis.should_bypass_permission(command="sudo rm -rf /", risk={"tier": "blocked"}))

        with patch("jarvis.access_level", return_value="FILES"):
            self.assertFalse(jarvis.should_bypass_permission(title="OPEN_BROWSER_URL", detail="https://www.youtube.com"))
            self.assertFalse(jarvis.should_bypass_permission(command="ls -la"))

    def test_web_search_allowed_when_full_access_unlocks_offline_mode(self):
        """Verify web_search_permission runs cleanly when offline lock is unlocked (e.g. ACCESS: FULL)."""
        from unittest.mock import MagicMock, patch
        import tool_registry
        prev = network_permission.is_offline_mode()
        try:
            network_permission.set_offline_lock(True)
            blocked = tool_registry.execute_tool("jarvis", "web_search_permission", {"query": "Python 3.12"})
            self.assertEqual(blocked.get("error_code"), "CONFIRMATION_REQUIRED")

            network_permission.set_offline_lock(False)
            fake_resp = MagicMock(status_code=200)
            fake_resp.json.return_value = {"AbstractText": "Python 3.12 is a programming language release.", "Answer": "", "Heading": "Python"}
            with patch("tool_registry.requests.get", return_value=fake_resp):
                ok = tool_registry.execute_tool("jarvis", "web_search_permission", {"query": "Python 3.12"})
            self.assertEqual(ok.get("status"), "success")
            self.assertIn("Python 3.12", ok.get("message", ""))
        finally:
            network_permission.set_offline_lock(prev)


if __name__ == "__main__":
    unittest.main()

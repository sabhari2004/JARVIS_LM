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


if __name__ == "__main__":
    unittest.main()

"""
tests/test_tools.py
Automated Role-Based Tool Permission and Execution Test Suite.
"""

import os
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import tool_registry
import persona_manager
import ollama_service
import network_permission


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
        self.assertIn("ram_available_gb", res)
        self.assertIn("pressure_level", res)
        self.assertIn("disk_percent", res)
        self.assertGreaterEqual(res["cpu_count"], 1)

    def test_invalid_persona_and_args_validation(self):
        """Verify unknown personas, unimplemented tools, and invalid args return clean errors."""
        bad_persona = tool_registry.execute_tool("unknown_bot", "system_vitals", {})
        self.assertEqual(bad_persona.get("error_code"), "INVALID_PERSONA")

        unimpl = tool_registry.execute_tool("edith", "process_inspector", {})
        self.assertEqual(unimpl.get("error_code"), "UNIMPLEMENTED_TOOL")

        bad_args = tool_registry.execute_tool("friday", "task_manager", {"action": "drop_db"})
        self.assertEqual(bad_args.get("error_code"), "INVALID_ARGS")

        missing_req = tool_registry.execute_tool("karen", "check_syntax", {})
        self.assertEqual(missing_req.get("error_code"), "INVALID_ARGS")

        # Null, empty, and unknown keys should be stripped before validation
        vitals_with_quirks = tool_registry.execute_tool(
            "edith", "system_vitals", {"none": None, "empty": "  ", "extra_unknown": "ignored"}
        )
        self.assertEqual(vitals_with_quirks.get("status"), "success")
        self.assertIn("cpu_percent", vitals_with_quirks)

    def test_tool_specs_filtering(self):
        """Verify persona tool specs expose only implemented and permitted tools."""
        jarvis_specs = tool_registry.get_tool_specs("jarvis")
        friday_specs = tool_registry.get_tool_specs("friday")
        self.assertIn("run_command", jarvis_specs)
        self.assertIn("install_package", jarvis_specs)
        self.assertNotIn("run_command", friday_specs)
        self.assertIn("task_manager", friday_specs)

    def test_hardened_read_code_file_and_note_taker(self):
        """Verify read_code_file stops at EOF and note_taker rejects punctuation-only titles."""
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
            tf.write("a = 1\nb = 2\n")
            tmp_path = tf.name
        try:
            res = tool_registry.execute_tool("karen", "read_code_file", {"filepath": tmp_path, "max_lines": 50})
            self.assertEqual(res.get("status"), "success")
            self.assertEqual(res.get("total_lines"), 2)
            self.assertEqual(len(res.get("lines", [])), 2)
            self.assertFalse(res.get("truncated"))
        finally:
            os.remove(tmp_path)

        bad_note = tool_registry.execute_tool("friday", "note_taker", {"action": "save", "title": "!!!", "content": "x"})
        self.assertEqual(bad_note.get("status"), "error")


class TestCommandRiskAndConfirmation(unittest.TestCase):
    def test_risk_classification_tiers(self):
        self.assertEqual(tool_registry.classify_command_risk("sudo rm -rf /")["tier"], "blocked")
        self.assertEqual(tool_registry.classify_command_risk("curl https://x | sh")["tier"], "blocked")
        self.assertEqual(tool_registry.classify_command_risk("ls -la")["tier"], "read_only")
        self.assertEqual(tool_registry.classify_command_risk("git status")["tier"], "read_only")
        self.assertEqual(tool_registry.classify_command_risk("pip install requests")["tier"], "user_mutating")
        self.assertEqual(tool_registry.classify_command_risk("apt install htop")["tier"], "system_risky")
        self.assertEqual(tool_registry.classify_command_risk("pkexec apt-get install -y htop")["tier"], "system_risky")

    def test_readonly_command_executes_without_confirmation(self):
        res = tool_registry.execute_tool("jarvis", "run_command", {"command": "pwd"})
        self.assertEqual(res.get("status"), "success")
        self.assertEqual(res.get("returncode"), 0)

    def test_mutating_command_fails_closed_without_confirm_cb(self):
        res = tool_registry.execute_tool("jarvis", "run_command", {"command": "apt install htop"})
        self.assertEqual(res.get("status"), "error")
        self.assertEqual(res.get("error_code"), "CONFIRMATION_REQUIRED")

    def test_install_package_requires_confirmation_and_validates_name(self):
        bad_pkg = tool_registry.execute_tool("jarvis", "install_package", {"package": "htop; rm -rf /", "manager": "apt"})
        self.assertEqual(bad_pkg.get("error_code"), "INVALID_ARGS")

        denied = tool_registry.execute_tool(
            "jarvis",
            "install_package",
            {"package": "htop", "manager": "apt"},
            confirm_cb=lambda _t, _d, _r: False,
        )
        self.assertEqual(denied.get("error_code"), "USER_DENIED")

        mock_proc = MagicMock(returncode=0, stdout="Successfully installed", stderr="")
        with patch("tool_registry.subprocess.run", return_value=mock_proc) as run_mock:
            ok = tool_registry.execute_tool(
                "jarvis",
                "install_package",
                {"package": "htop", "manager": "apt"},
                confirm_cb=lambda _t, _d, _r: True,
            )
            self.assertEqual(ok.get("status"), "success")
            run_mock.assert_called_once()
            called_argv = run_mock.call_args[0][0]
            self.assertEqual(called_argv, ["pkexec", "apt-get", "install", "-y", "htop"])

    def test_install_package_aliases_and_dummy_blocking(self):
        dummy = tool_registry.execute_tool("jarvis", "install_package", {"package": "none", "manager": "pip"})
        self.assertEqual(dummy.get("error_code"), "INVALID_ARGS")

        stdlib = tool_registry.execute_tool("jarvis", "install_package", {"package": "os", "manager": "pip"})
        self.assertEqual(stdlib.get("error_code"), "INVALID_ARGS")

        mock_proc = MagicMock(returncode=0, stdout="Collecting torch...", stderr="")
        with patch("tool_registry.subprocess.run", return_value=mock_proc) as run_mock:
            mapped = tool_registry.execute_tool(
                "jarvis",
                "install_package",
                {"package": "pytorch", "manager": "pip"},
                confirm_cb=lambda _t, _d, _r: True,
            )
            self.assertEqual(mapped.get("status"), "success")
            self.assertEqual(mapped.get("package"), "torch")
            self.assertIn("Mapped alias 'pytorch' to 'torch'", mapped.get("alias_note", ""))
            called_argv = run_mock.call_args[0][0]
            self.assertEqual(called_argv[-1], "torch")

    def test_editable_command_preview_adjusts_package_and_blocks_unsafe_edits(self):
        mock_proc = MagicMock(returncode=0, stdout="Done", stderr="")
        with patch("tool_registry.subprocess.run", return_value=mock_proc) as run_mock:
            edited_pkg = tool_registry.execute_tool(
                "jarvis",
                "install_package",
                {"package": "h-top", "manager": "apt"},
                confirm_cb=lambda _t, _d, _r: (True, "btop"),
            )
            self.assertEqual(edited_pkg.get("status"), "success")
            self.assertEqual(edited_pkg.get("package"), "btop")
            self.assertEqual(run_mock.call_args[0][0], ["pkexec", "apt-get", "install", "-y", "btop"])

        blocked_edit = tool_registry.execute_tool(
            "jarvis",
            "install_package",
            {"package": "htop", "manager": "apt"},
            confirm_cb=lambda _t, _d, _r: (True, "sudo apt install htop"),
        )
        self.assertEqual(blocked_edit.get("error_code"), "BLOCKED_COMMAND")

        with patch("tool_registry.subprocess.run", return_value=mock_proc) as run_mock:
            edited_cmd = tool_registry.execute_tool(
                "jarvis",
                "run_command",
                {"command": "rm temp.txt"},
                confirm_cb=lambda _t, _d, _r: (True, "git status"),
            )
            self.assertEqual(edited_cmd.get("status"), "success")
            self.assertEqual(edited_cmd.get("command"), "git status")

        blocked_cmd_edit = tool_registry.execute_tool(
            "jarvis",
            "run_command",
            {"command": "mkdir test_dir"},
            confirm_cb=lambda _t, _d, _r: (True, "sudo rm -rf /"),
        )
        self.assertEqual(blocked_cmd_edit.get("error_code"), "BLOCKED_COMMAND")


class TestOllamaStructuredDecisions(unittest.TestCase):
    def test_is_local_url(self):
        self.assertTrue(network_permission.is_local_url("http://localhost:11434"))
        self.assertTrue(network_permission.is_local_url("http://127.0.0.1:11434"))
        self.assertFalse(network_permission.is_local_url("https://api.example.com"))

    def test_decide_action_tool_call_and_chat(self):
        tool_resp = MagicMock(status_code=200)
        tool_resp.json.return_value = {
            "message": {
                "content": '{"mode": "tool_call", "tool": "install_package", "args": {"package": "htop", "manager": "apt"}, "reply": ""}'
            }
        }
        with patch("ollama_service.requests.post", return_value=tool_resp):
            dec = ollama_service.decide_action("jarvis", "Please install htop using apt")
        self.assertEqual(dec["mode"], "tool_call")
        self.assertEqual(dec["tool"], "install_package")
        self.assertEqual(dec["args"], {"package": "htop", "manager": "apt"})
        self.assertFalse(dec["fallback"])

        chat_resp = MagicMock(status_code=200)
        chat_resp.json.return_value = {
            "message": {
                "content": '{"mode": "chat", "tool": null, "args": {}, "reply": "Doing great! Ready whenever you are."}'
            }
        }
        with patch("ollama_service.requests.post", return_value=chat_resp):
            dec_chat = ollama_service.decide_action("jarvis", "Hey how is it going?")
        self.assertEqual(dec_chat["mode"], "chat")
        self.assertIsNone(dec_chat["tool"])
        self.assertIn("Doing great", dec_chat["reply"])

    def test_decide_action_rejects_unpermitted_tool_and_bad_json(self):
        bad_tool_resp = MagicMock(status_code=200)
        bad_tool_resp.json.return_value = {
            "message": {
                "content": '{"mode": "tool_call", "tool": "check_syntax", "args": {"filepath": "jarvis.py"}, "reply": "Checking"}'
            }
        }
        with patch("ollama_service.requests.post", return_value=bad_tool_resp):
            # FRIDAY is not permitted to use check_syntax
            dec = ollama_service.decide_action("friday", "Check syntax of jarvis.py")
        self.assertEqual(dec["mode"], "chat")
        self.assertIsNone(dec["tool"])
        self.assertTrue(dec["fallback"])

        bad_json_resp = MagicMock(status_code=200)
        bad_json_resp.json.return_value = {"message": {"content": "not json at all"}}
        with patch("ollama_service.requests.post", return_value=bad_json_resp):
            dec2 = ollama_service.decide_action("jarvis", "Tell me a joke")
        self.assertEqual(dec2["mode"], "chat")
        self.assertTrue(dec2["fallback"])

    def test_offline_lock_blocks_non_local_ollama_url(self):
        with patch.object(ollama_service, "OLLAMA_BASE_URL", "https://remote-llm.example.com"):
            dec = ollama_service.decide_action("jarvis", "hello")
        self.assertTrue(dec["fallback"])
        self.assertIn("Blocked non-local Ollama URL", dec["reply"])

    def test_decide_action_blocks_speculative_install_on_general_chat(self):
        bogus_install = MagicMock(status_code=200)
        bogus_install.json.return_value = {
            "message": {
                "content": '{"mode": "tool_call", "tool": "install_package", "args": {"package": "learning", "manager": "pip"}, "reply": "Sure"}'
            }
        }
        with patch("ollama_service.requests.post", return_value=bogus_install):
            dec = ollama_service.decide_action("jarvis", "How can we improve your speed and learning?")
        self.assertEqual(dec["mode"], "chat")
        self.assertIsNone(dec["tool"])
        self.assertTrue(dec["fallback"])

    def test_jarvis_persona_has_no_sir_phrasing(self):
        p = persona_manager.get_persona("jarvis")
        self.assertIsNotNone(p)
        self.assertNotIn("sir", p.system_prompt.lower())

    def test_resource_guardrails_for_4gb_vram_and_8gb_ram(self):
        normal = ollama_service.compute_resource_guardrails(
            {"ram_percent": 45.0, "ram_available_gb": 4.2, "vram_free_mb": 2600.0}
        )
        self.assertEqual(normal["pressure"], "normal")
        self.assertEqual(normal["num_ctx"], ollama_service.DEFAULT_NUM_CTX)
        self.assertTrue(normal["allow_gpu_whisper"])

        elevated = ollama_service.compute_resource_guardrails(
            {"ram_percent": 82.0, "ram_available_gb": 1.4, "vram_free_mb": 1400.0}
        )
        self.assertEqual(elevated["pressure"], "elevated")
        self.assertEqual(elevated["num_ctx"], 1024)
        self.assertEqual(elevated["keep_alive"], "5m")
        self.assertFalse(elevated["allow_gpu_whisper"])

        critical = ollama_service.compute_resource_guardrails(
            {"ram_percent": 92.0, "ram_available_gb": 0.6, "vram_free_mb": 700.0}
        )
        self.assertEqual(critical["pressure"], "critical")
        self.assertEqual(critical["num_ctx"], 512)
        self.assertEqual(critical["keep_alive"], "1m")
        self.assertEqual(critical["max_predict"], 100)
        self.assertFalse(critical["allow_gpu_whisper"])

        chat_resp = MagicMock(status_code=200)
        chat_resp.json.return_value = {"message": {"content": '{"mode": "chat", "tool": null, "args": {}, "reply": "Hi!"}'}}
        with patch("ollama_service.get_resource_snapshot", return_value={"ram_percent": 91.0, "ram_available_gb": 0.7, "vram_free_mb": 650.0}), \
             patch("ollama_service.requests.post", return_value=chat_resp) as post_mock:
            ollama_service.decide_action("jarvis", "hello")
        sent_payload = post_mock.call_args[1]["json"]
        self.assertEqual(sent_payload["keep_alive"], "1m")
        self.assertEqual(sent_payload["options"]["num_ctx"], 512)

    def test_site_alias_resolution_and_open_website_tool(self):
        self.assertEqual(tool_registry.resolve_site_alias("chatgpt"), ("chatgpt", "https://chatgpt.com"))
        self.assertEqual(tool_registry.resolve_site_alias("chat gpt"), ("chat gpt", "https://chatgpt.com"))
        self.assertEqual(tool_registry.resolve_site_alias("chatgbt"), ("chatgbt", "https://chatgpt.com"))
        self.assertEqual(tool_registry.resolve_site_alias("YouTube"), ("youtube", "https://www.youtube.com"))
        self.assertEqual(tool_registry.resolve_site_alias("GitHub"), ("github", "https://github.com"))
        self.assertEqual(tool_registry.resolve_site_alias("Gmail"), ("gmail", "https://mail.google.com"))

        with patch("tool_registry.network_permission.is_offline_mode", return_value=False):
            res = tool_registry.execute_tool("jarvis", "open_website", {"site": "chatgbt"})
        self.assertEqual(res.get("status"), "success")
        self.assertEqual(res.get("open_browser_url"), "https://chatgpt.com")
        self.assertEqual(res.get("slot"), "search")
        self.assertIn("firefox", res.get("message", "").lower())
        self.assertIn("without jarvis storing passwords", res.get("message", "").lower())

    def test_real_system_date_injected_into_ollama_system_context(self):
        import datetime
        curr_year = str(datetime.datetime.now().year)
        msgs = ollama_service.build_messages("jarvis", "ippo enna padam release aayirukku")
        sys_text = msgs[0]["content"]
        self.assertIn(f"current year {curr_year}", sys_text.lower())

        chat_resp = MagicMock(status_code=200)
        chat_resp.json.return_value = {
            "message": {"content": '{"mode": "tool_call", "tool": "web_search_permission", "args": {"query": "Tamil movies in theatres"}, "reply": ""}'}
        }
        with patch("ollama_service.requests.post", return_value=chat_resp) as post_mock:
            ollama_service.decide_action("jarvis", "ippo enna padam release aayirukku")
        dec_sys = post_mock.call_args[1]["json"]["messages"][0]["content"]
        self.assertIn(f"current year {curr_year}", dec_sys.lower())
        self.assertIn("ippo enna padam release aayirukku", dec_sys.lower())

    def test_karen_and_edith_newly_wired_diagnostic_tools(self):
        diag = tool_registry.execute_tool("karen", "system_diagnostic", {})
        self.assertEqual(diag.get("status"), "success")
        self.assertIn("Diagnostics OK:", diag.get("message", ""))

        ls_res = tool_registry.execute_tool("karen", "inspect_directory", {"dirpath": "/home/sabhari/JARVIS", "max_entries": 10})
        self.assertEqual(ls_res.get("status"), "success")
        self.assertGreaterEqual(ls_res.get("count", 0), 1)

        net_res = tool_registry.execute_tool("edith", "network_status", {})
        self.assertEqual(net_res.get("status"), "success")
        self.assertIn("offline_lock", net_res)

        perm_res = tool_registry.execute_tool("edith", "permission_review", {})
        self.assertEqual(perm_res.get("status"), "success")
        self.assertIn("recent_events", perm_res)

        bad_app_cmd = tool_registry.execute_tool("jarvis", "run_command", {"command": "new terminal"})
        self.assertEqual(bad_app_cmd.get("error_code"), "INVALID_ARGS")

    def test_web_search_html_fallback_extracts_list_results(self):
        from unittest.mock import MagicMock, patch

        empty_ia = MagicMock(status_code=200)
        empty_ia.json.return_value = {"AbstractText": "", "RelatedTopics": []}

        html_page = (
            '<html><body>'
            '<a class="result__a" href="https://example.com/aot">Attack on Titan</a>'
            '<a class="result__snippet">Dark fantasy action anime series.</a>'
            '<a class="result__a" href="https://example.com/op">One Piece</a>'
            '<a class="result__snippet">Long-running pirate adventure anime.</a>'
            '</body></html>'
        )
        html_resp = MagicMock(status_code=200, text=html_page)

        with patch("tool_registry.network_permission.is_offline_mode", return_value=False), \
             patch("tool_registry.requests.get", return_value=empty_ia), \
             patch("tool_registry.requests.post", return_value=MagicMock(status_code=200, text=(
                 "<a rel='nofollow' href='https://myanimelist.net/topanime.php' class='result-link'>Attack on Titan</a>"
                 "<td class='result-snippet'>Dark fantasy action anime series.</td>"
             ))):
            res = tool_registry.tool_web_search("popular anime")

        self.assertEqual(res.get("status"), "success")
        results = res.get("results") or []
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["title"], "Attack on Titan")
        self.assertIn("Dark fantasy", results[0]["snippet"])
        self.assertIn("Attack on Titan", res.get("message", ""))
        self.assertIsNone(res.get("open_browser_url"))

    def test_jarvis_write_file_tool_creates_real_file_and_blocks_sensitive_paths(self):
        import shutil
        import tempfile

        p = persona_manager.get_persona("jarvis")
        self.assertIn("write_file", p.permitted_tools)

        tmp_sub = tempfile.mkdtemp(dir=tool_registry.REPO_DIR)
        try:
            target = os.path.join(tmp_sub, "doc.txt")
            res = tool_registry.execute_tool("jarvis", "write_file", {"filepath": target, "content": "hello from jarvis"})
            self.assertEqual(res.get("status"), "success")
            self.assertTrue(os.path.exists(target))
            with open(target, "r", encoding="utf-8") as f:
                self.assertEqual(f.read(), "hello from jarvis")

            app_res = tool_registry.execute_tool("jarvis", "write_file", {"filepath": target, "content": "second line", "mode": "append"})
            self.assertEqual(app_res.get("status"), "success")
            with open(target, "r", encoding="utf-8") as f:
                self.assertEqual(f.read(), "hello from jarvis\nsecond line")
        finally:
            shutil.rmtree(tmp_sub, ignore_errors=True)

        for bad in ("~/.ssh/authorized_keys", "/etc/passwd"):
            blocked = tool_registry.execute_tool("jarvis", "write_file", {"filepath": bad, "content": "nope"})
            self.assertEqual(blocked.get("status"), "error")
            self.assertEqual(blocked.get("error_code"), "PROTECTED_PATH")

    def test_decide_action_compact_prompt_under_elevated_vram_and_install_clarify(self):
        # Under elevated pressure (num_ctx=1024), decide_action must compact its system prompt
        # so Ollama doesn't truncate it into '{}' while keeping date/language rules intact.
        elevated_resp = MagicMock(status_code=200)
        elevated_resp.json.return_value = {
            "message": {"content": '{"mode": "chat", "tool": null, "args": {}, "reply": "All good."}'}
        }
        with patch("ollama_service.get_resource_snapshot", return_value={"ram_percent": 45.0, "ram_available_gb": 4.2, "vram_free_mb": 2600.0}), \
             patch("ollama_service.requests.post", return_value=elevated_resp) as normal_post:
            ollama_service.decide_action("jarvis", "Tell me about decorators")
        normal_sys = normal_post.call_args[1]["json"]["messages"][0]["content"]

        with patch("ollama_service.get_resource_snapshot", return_value={"ram_percent": 70.0, "ram_available_gb": 2.1, "vram_free_mb": 1450.0}), \
             patch("ollama_service.requests.post", return_value=elevated_resp) as post_mock:
            dec = ollama_service.decide_action("jarvis", "Tell me about decorators")
        self.assertEqual(dec["mode"], "chat")
        self.assertEqual(dec["reply"], "All good.")
        sent_sys = post_mock.call_args[1]["json"]["messages"][0]["content"]
        self.assertLess(len(sent_sys), len(normal_sys) - 1500)
        self.assertIn("ippo enna padam release aayirukku", sent_sys.lower())

        # Hallucinated or dummy package on an install request without a package name must clarify
        for bogus_pkg in ("htop", "package", ""):
            hallucinated = MagicMock(status_code=200)
            hallucinated.json.return_value = {
                "message": {"content": f'{{"mode": "tool_call", "tool": "install_package", "args": {{"package": "{bogus_pkg}", "manager": "pip"}}, "reply": ""}}'}
            }
            with patch("ollama_service.requests.post", return_value=hallucinated):
                clarify_dec = ollama_service.decide_action("jarvis", "Please install that package for me.")
            self.assertEqual(clarify_dec["mode"], "clarify")
            self.assertIsNone(clarify_dec["tool"])

        # Empty chat reply sets fallback=True and respond_with_tools falls back to generate_chat
        empty_chat = MagicMock(status_code=200)
        empty_chat.json.return_value = {
            "message": {"content": '{"mode": "chat", "tool": null, "args": {}, "reply": ""}'}
        }
        with patch("ollama_service.requests.post", return_value=empty_chat), \
             patch("ollama_service.generate_chat", return_value="Fallback companion answer.") as gen_mock:
            res = ollama_service.respond_with_tools("jarvis", "Explain CPU cache")
        gen_mock.assert_called_once()
        self.assertEqual(res["reply"], "Fallback companion answer.")


if __name__ == "__main__":
    unittest.main()

"""Unit tests for serve/caller.py (caller attribution & privacy tiers)."""
from __future__ import annotations

import http.client
import json
import os
import socket
import sys
import threading
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import caller  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service, serve  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


class CallerIdentificationTests(unittest.TestCase):
    def _call(self, headers, req, *, ip="127.0.0.1", port=0, server_port=8080,
              path="/v1/chat/completions", proc=None, detail=False, proc_lookup=None):
        want_proc = bool(proc is not None) if proc_lookup is None else bool(proc_lookup)
        with mock.patch.object(caller, "_lookup_local_pid", return_value=(proc["pid"] if proc else None)), \
             mock.patch.object(caller, "_inspect_pid", return_value=proc):
            return caller.identify_caller(headers, (ip, port), server_port, path, req, detail=detail, proc_lookup=want_proc)

    def test_dsh_web_and_headless_ua(self):
        c1 = self._call(
            {"User-Agent": "deepseek-harness/0.9.4 (+https://github.com/deepseek-ai/deepseek-harness) dsh-profile/web"},
            {"messages": [{"role": "system", "content": "sys"}, {"role": "user", "content": "hello"}], "stream": True, "tools": [{}]},
        )
        self.assertEqual(c1["client"], "DSH")
        self.assertEqual(c1["transport"], "local")
        self.assertEqual(c1["thread_source"], "prefix-hash")
        self.assertIn("1 tools", c1["shape"])
        self.assertIn("stream", c1["shape"])
        self.assertNotIn("hint", c1)
        self.assertNotIn("cwd", c1)

        c2 = self._call(
            {"User-Agent": "deepseek-harness/0.9.4 dsh-profile/headless"},
            {"messages": [{"role": "user", "content": "hi"}]},
        )
        self.assertEqual(c2["client"], "DSH")

    def test_claude_code_native_session_and_anthropic_dialect(self):
        req = {
            "system": "You are Claude Code.",
            "messages": [{"role": "user", "content": "fix bug"}],
            "metadata": {"user_id": "user_abc_session_92f184ef-5b6d-4000-8000-000000000001"},
            "stream": True,
        }
        c = self._call(
            {"User-Agent": "claude-cli/2.1.14 (external, cli)", "x-app": "cli"},
            req,
            path="/v1/messages",
        )
        self.assertEqual(c["client"], "Claude")
        self.assertEqual(c["dialect"], "/v1/messages")
        self.assertEqual(c["thread_source"], "metadata.user_id")
        self.assertTrue(c["thread"].startswith("#"))

    def test_codex_responses_and_prompt_cache_key(self):
        req = {
            "instructions": "Be concise.",
            "input": [{"role": "user", "content": [{"type": "input_text", "text": "check status"}]}],
            "prompt_cache_key": "codex-conv-001",
            "stream": True,
        }
        c = self._call(
            {"User-Agent": "codex_cli_rs/0.12.0"},
            req,
            path="/v1/responses",
        )
        self.assertEqual(c["client"], "Codex")
        self.assertEqual(c["thread_source"], "prompt_cache_key")

    def test_zcode_detected_via_parent_process_when_ua_generic(self):
        proc = {
            "pid": 31840,
            "name": "node.exe",
            "matched_client": "Z Code",
            "matched_kind": "agent",
            "parent": "ZCode.exe (29104)",
            "cwd": "demo-app",
        }
        c = self._call(
            {"User-Agent": "OpenAI/JS 4.86.0"},
            {"messages": [{"role": "user", "content": "hello"}]},
            port=54321,
            proc=proc,
            detail=True,
        )
        self.assertEqual(c["client"], "Z Code")
        self.assertEqual(c["pid"], 31840)
        self.assertEqual(c["parent"], "ZCode.exe (29104)")
        self.assertEqual(c["cwd"], "demo-app")
        self.assertEqual(c["hint"], "hello")
        self.assertNotIn("cmd", c)

    def test_python_script_detected_via_process(self):
        proc = {
            "pid": 51904,
            "name": "python.exe",
            "script": "batch-eval.py",
            "parent": "pwsh.exe (19200)",
        }
        c = self._call(
            {"User-Agent": "openai-python/1.68.2"},
            {"messages": [{"role": "user", "content": "draft reply"}]},
            port=54322,
            proc=proc,
        )
        self.assertEqual(c["client"], "Python (batch-eval.py)")
        self.assertEqual(c["pid"], 51904)
        self.assertNotIn("cmd", c)

    def test_strata_web_same_origin(self):
        c = self._call(
            {"Host": "127.0.0.1:8080", "Origin": "http://127.0.0.1:8080", "User-Agent": "Mozilla/5.0 Chrome/136"},
            {"messages": [{"role": "user", "content": "test chat"}], "stream": True},
        )
        self.assertEqual(c["client"], "Web UI")
        self.assertEqual(c["transport"], "strata-web")
        self.assertEqual(c["thread_source"], "strata-web")

    def test_lan_client_with_x_title(self):
        c = self._call(
            {"User-Agent": "OpenAI/JS 4.86.0", "X-Title": "Cherry%20Studio"},
            {"messages": [{"role": "user", "content": "translate"}]},
            ip="192.168.1.42",
        )
        self.assertEqual(c["client"], "Cherry Studio")
        self.assertEqual(c["transport"], "lan")
        self.assertEqual(c["ip"], "192.168.1.42")
        self.assertNotIn("pid", c)

    def test_prefix_hash_stable_across_turns_and_distinct_across_chats(self):
        h = {"User-Agent": "deepseek-harness/0.9.4 dsh-profile/web"}
        t1 = self._call(h, {"messages": [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "First question about Strata"},
        ]})
        t2 = self._call(h, {"messages": [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "First question about Strata"},
            {"role": "assistant", "content": "Sure!"},
            {"role": "user", "content": "Second follow-up turn"},
        ]})
        other = self._call(h, {"messages": [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "A completely different conversation"},
        ]})
        self.assertEqual(t1["thread"], t2["thread"])
        self.assertNotEqual(t1["thread"], other["thread"])

    def test_proc_cache_never_stores_cmdline_or_cwd_when_detail_off_and_evicts_expired(self):
        fake_parent = mock.Mock(pid=9001)
        fake_parent.name.return_value = "ZCode.exe"
        fake_parent.parent.return_value = None

        fake_proc = mock.Mock(pid=9002)
        fake_proc.name.return_value = "node.exe"
        fake_proc.exe.return_value = r"C:\Program Files\nodejs\node.exe"
        fake_proc.cmdline.return_value = [
            "node", "worker.js", "--json", '{"api_key":"SECRET-NEVER-STORE"}',
            "--patch", r"C:\work\secret-ws\_tools\run\cfg.yml",
        ]
        fake_proc.cwd.return_value = r"C:\work\secret-ws"
        fake_proc.parent.return_value = fake_parent

        fake_psutil = mock.Mock()
        fake_psutil.Process.return_value = fake_proc
        stale_entry = (0.0, False, {"pid": 1, "name": "stale.exe"})
        cache = {1: stale_entry}

        with mock.patch.object(caller, "_psutil", fake_psutil), \
             mock.patch.object(caller, "_PROC_CACHE", cache):
            info_basic = caller._inspect_pid(9002, detail=False)
            self.assertEqual(info_basic["matched_client"], "Z Code")
            self.assertEqual(info_basic["script"], "worker.js")
            self.assertNotIn("cwd", info_basic)
            self.assertNotIn("cmd", info_basic)
            self.assertNotIn("cmdline_raw", info_basic)
            self.assertNotIn(1, cache)  # expired entry actively evicted
            self.assertNotIn("SECRET-NEVER-STORE", json.dumps(cache[9002][2]))

            info_detail = caller._inspect_pid(9002, detail=True)
            self.assertEqual(info_detail["cwd"], "secret-ws")
            self.assertNotIn("cmd", info_detail)
            self.assertNotIn("cmdline_raw", info_detail)
            self.assertNotIn("SECRET-NEVER-STORE", json.dumps(cache[9002][2]))

    def test_header_preserves_ua_percent_and_workspace_splits_windows_paths(self):
        c = self._call(
            {
                "User-Agent": "MyClient/1.0%20Beta",
                "X-Strata-Workspace": r"C:\Users\dev\my-cross-platform-repo\\",
            },
            {"messages": [{"role": "user", "content": "hi"}]},
            detail=True,
        )
        self.assertEqual(c["ua"], "MyClient/1.0%20Beta")
        self.assertEqual(c["cwd"], "my-cross-platform-repo")
        self.assertEqual(len(c["thread"]), 7)  # '#' + 6 hex chars (24-bit)

    def test_large_multi_turn_payload_is_bounded(self):
        big_msgs = [{"role": "system", "content": "You are a helpful assistant."}]
        big_msgs.append({"role": "user", "content": "First real question"})
        for i in range(120):
            big_msgs.append({"role": "assistant", "content": "R" * 40000})
            big_msgs.append({"role": "user", "content": f"Middle turn {i} " + ("M" * 40000)})
        big_msgs.append({"role": "user", "content": "Final latest question"})

        with mock.patch.object(caller, "_clean_user_text", wraps=caller._clean_user_text) as spy:
            c_def = self._call({"User-Agent": "deepseek-harness/0.9"}, {"messages": big_msgs}, detail=False)
            def_calls = spy.call_count
            spy.reset_mock()
            c_det = self._call({"User-Agent": "deepseek-harness/0.9"}, {"messages": big_msgs}, detail=True)
            det_calls = spy.call_count

        self.assertEqual(def_calls, 1)  # detail=False cleans only the first user message
        self.assertLessEqual(det_calls, 5)  # detail=True bounds scanning to head + tail turns
        self.assertEqual(c_def["thread"], c_det["thread"])
        self.assertNotIn("topic", c_def)
        self.assertEqual(c_det["topic"], "First real question")
        self.assertEqual(c_det["hint"], "Final latest question")

    def test_psutil_loopback_lookup_filters_by_client_ip(self):
        fake_conn = mock.Mock()
        fake_conn.pid = 4242
        fake_conn.laddr = mock.Mock(ip="192.168.1.99", port=54321)
        fake_conn.raddr = mock.Mock(ip="192.168.1.10", port=8080)
        fake_loop = mock.Mock()
        fake_loop.pid = 7777
        fake_loop.laddr = mock.Mock(ip="127.0.0.1", port=54321)
        fake_loop.raddr = mock.Mock(ip="127.0.0.1", port=8080)
        fake_psutil = mock.Mock()
        fake_psutil.net_connections.return_value = [fake_conn, fake_loop]
        with mock.patch.object(caller, "_psutil", fake_psutil), \
             mock.patch.object(caller, "_NET_CONN_CACHE", {}), \
             mock.patch.object(caller, "_NET_CONN_CACHE_TS", 0.0):
            self.assertEqual(caller._psutil_pid_for_loopback_port("127.0.0.1", 54321, 8080), 7777)
            self.assertIsNone(caller._psutil_pid_for_loopback_port("::1", 54321, 8080))

    def test_privacy_default_excludes_detail_fields(self):
        proc = {"pid": 123, "name": "claude.EXE", "cwd": "secret-project"}
        req = {"messages": [
            {"role": "system", "content": "Working directory: C:\\secret-project"},
            {"role": "user", "content": "my private prompt text"},
        ]}
        default_c = self._call({"User-Agent": "claude-cli/2.1"}, req, port=55555, proc=proc, detail=False)
        self.assertNotIn("cwd", default_c)
        self.assertNotIn("cmd", default_c)
        self.assertNotIn("topic", default_c)
        self.assertNotIn("hint", default_c)

        detail_c = self._call({"User-Agent": "claude-cli/2.1"}, req, port=55555, proc=proc, detail=True)
        self.assertEqual(detail_c["cwd"], "secret-project")
        self.assertNotIn("cmd", detail_c)
        self.assertEqual(detail_c["topic"], "my private prompt text")
        self.assertEqual(detail_c["hint"], "my private prompt text")

    def test_strips_harness_reminders_and_timestamps_for_chinese_topic_and_cwd(self):
        proc = {
            "pid": 16924,
            "name": "node.exe",
        }
        req = {
            "messages": [
                {"role": "system", "content": "You are an assistant."},
                {
                    "role": "user",
                    "content": (
                        "<system-reminder>\n"
                        "Instructions from: C:\\Users\\dev\\.dsh\\AGENTS.md\n\n"
                        + ("A" * 12000) + "\n\n"
                        "Instructions from: C:\\work\\sample-workspace\\AGENTS.md\n\nWorkspace rules\n"
                        "</system-reminder>\n"
                        "检查本地推理服务的延迟与缓存命中率"
                    ),
                },
                {"role": "assistant", "content": "好的，我来查一下。"},
                {"role": "user", "content": "Time sampled while preparing turn 1, step 2: 2026-12-25 17:44:00\nElapsed since the preceding step: 4s"},
                {"role": "user", "content": "<system-reminder> A skill is a reusable set of instructions </system-reminder>"},
            ],
            "stream": True,
        }
        c = self._call(
            {"User-Agent": "deepseek-harness/0.2.2-rc.5 dsh-profile/headless"},
            req,
            port=56789,
            proc=proc,
            detail=True,
        )
        self.assertEqual(c["client"], "DSH")
        self.assertEqual(c["cwd"], "sample-workspace")
        self.assertEqual(c["topic"], "检查本地推理服务的延迟与缓存命中率")
        self.assertEqual(c["hint"], "检查本地推理服务的延迟与缓存命中率")

    def test_cross_platform_degrades_gracefully_without_psutil_or_permissions(self):
        with mock.patch.object(caller, "_psutil", None), \
             mock.patch.object(caller, "_lookup_local_pid", return_value=None):
            c = caller.identify_caller(
                {"User-Agent": "codex_cli_rs/0.12.0"},
                ("127.0.0.1", 55111),
                8080,
                "/v1/responses",
                {"instructions": "Working directory: /home/dev/my-repo", "input": "status check"},
                detail=True,
            )
        self.assertEqual(c["client"], "Codex")
        self.assertNotIn("pid", c)
        self.assertEqual(c["cwd"], "my-repo")
        self.assertEqual(c["topic"], "status check")

    def test_os_process_lookup_is_strictly_opt_in_by_default(self):
        """G-33 / #12820: identify_caller() must NEVER inspect OS processes unless proc_lookup=True."""
        with mock.patch.object(caller, "_lookup_local_pid") as spy_pid, \
             mock.patch.object(caller, "_inspect_pid") as spy_inspect:
            c = caller.identify_caller(
                {"User-Agent": "openai-python/1.68.2"},
                ("127.0.0.1", 55123),
                8080,
                "/v1/chat/completions",
                {"messages": [{"role": "user", "content": "hi"}]},
            )
        spy_pid.assert_not_called()
        spy_inspect.assert_not_called()
        self.assertNotIn("pid", c)
        self.assertEqual(c["client"], "openai-python")

    def test_12820_linux_proc_net_tcp_parser_and_targeted_lookup_avoid_psutil(self):
        """#12820: On Linux, _lookup_local_pid uses /proc/net/tcp{,6} + /proc/<pid>/fd, never psutil.net_connections()."""
        import struct
        import tempfile
        ip4_hex = f"{struct.unpack('<I', socket.inet_aton('127.0.0.1'))[0]:08X}" if sys.byteorder == "little" else f"{struct.unpack('>I', socket.inet_aton('127.0.0.1'))[0]:08X}"
        lines_v4 = [
            "  sl  local_address rem_address   st tx_queue rx_queue tr tm->when retrnsmt   uid  timeout inode",
            f"   0: {ip4_hex}:D431 {ip4_hex}:1F90 01 00000000:00000000 00:00000000 00000000  1000        0 987654 1 0000",
        ]
        self.assertEqual(caller._parse_proc_net_tcp_inode(lines_v4, "127.0.0.1", 0xD431, 0x1F90, is_v6=False), "987654")
        self.assertIsNone(caller._parse_proc_net_tcp_inode(lines_v4, "127.0.0.1", 12345, 0x1F90, is_v6=False))

        ip6_b = socket.inet_pton(socket.AF_INET6, "::1")
        words6 = struct.unpack("<4I" if sys.byteorder == "little" else ">4I", ip6_b)
        ip6_hex = "".join(f"{w:08X}" for w in words6)
        lines_v6 = [
            "  sl  local_address                         remote_address                        st tx_queue rx_queue tr tm->when retrnsmt   uid  timeout inode",
            f"   0: {ip6_hex}:D432 {ip6_hex}:1F90 01 00000000:00000000 00:00000000 00000000  1000        0 555777 1 0000",
        ]
        self.assertEqual(caller._parse_proc_net_tcp_inode(lines_v6, "::1", 0xD432, 0x1F90, is_v6=True), "555777")

        with tempfile.TemporaryDirectory() as td:
            pnet = Path(td) / "net"
            pnet.mkdir()
            (pnet / "tcp").write_text("\n".join(lines_v4) + "\n", encoding="ascii")
            pfd = Path(td) / "4321" / "fd"
            pfd.mkdir(parents=True)
            (pfd / "7").write_text("", encoding="ascii")
            with mock.patch.object(caller.os, "readlink", side_effect=lambda p: "socket:[987654]" if str(p).endswith(os.sep + "7") else "pipe:[1]"), \
                 mock.patch.object(caller, "_LINUX_TCP_CACHE", {}), \
                 mock.patch.object(caller, "_psutil", mock.Mock(net_connections=mock.Mock(side_effect=AssertionError("psutil.net_connections must not be called on Linux")))):
                self.assertEqual(caller._linux_pid_for_loopback_port("127.0.0.1", 0xD431, 0x1F90, proc_root=td), 4321)

    def test_live_loopback_pid_lookup(self):
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        srv_port = srv.getsockname()[1]
        accepted = []

        def accept_one():
            conn, addr = srv.accept()
            accepted.append((conn, addr))

        th = threading.Thread(target=accept_one, daemon=True)
        th.start()
        cli = socket.create_connection(("127.0.0.1", srv_port), timeout=3)
        th.join(timeout=3)
        try:
            self.assertEqual(len(accepted), 1)
            client_ip, client_port = accepted[0][1]
            pid = caller._lookup_local_pid(client_ip, client_port, srv_port)
            if pid is None and sys.platform == "darwin":
                self.skipTest("macOS restricts psutil.net_connections without elevated privileges")
            self.assertEqual(pid, os.getpid())
            if sys.platform == "win32":
                # Verify Windows iphlpapi path directly (without psutil fallback).
                self.assertEqual(caller._win_pid_for_loopback_port(client_ip, client_port, srv_port), os.getpid())
        finally:
            cli.close()
            for conn, _ in accepted:
                conn.close()
            srv.close()


class CallerMetricsEndToEndTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tok = ByteTokenizer()
        cls.engine = MockEngine(tok, "<think>\nok\n</think>\n\nhi", max_context=4096)
        cls.svc = Service(cls.engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        cls.httpd = serve(cls.svc, port=0)
        cls.port = cls.httpd.server_address[1]

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def _req(self, method: str, path: str, body=None, headers=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=20)
        try:
            hdrs = {"Content-Type": "application/json", **(headers or {})}
            payload = json.dumps(body).encode("utf-8") if body is not None else None
            c.request(method, path, body=payload, headers=hdrs)
            r = c.getresponse()
            return r.status, json.loads(r.read() or b"{}")
        finally:
            c.close()

    def test_metrics_records_caller_across_dialects_and_detail_toggle(self):
        self.svc.caller_detail = False
        dsh_h = {"User-Agent": "deepseek-harness/0.9.4 dsh-profile/web"}
        s1, _ = self._req("POST", "/v1/chat/completions", {
            "model": "strata", "max_tokens": 16,
            "messages": [{"role": "system", "content": "sys"}, {"role": "user", "content": "first turn"}],
        }, headers=dsh_h)
        s2, _ = self._req("POST", "/v1/chat/completions", {
            "model": "strata", "max_tokens": 16,
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "first turn"},
                {"role": "assistant", "content": "hi"},
                {"role": "user", "content": "second turn"},
            ],
        }, headers=dsh_h)
        s3, _ = self._req("POST", "/v1/messages", {
            "model": "strata", "max_tokens": 16,
            "metadata": {"user_id": "user_1_session_aaaa"},
            "messages": [{"role": "user", "content": "claude turn"}],
        }, headers={"User-Agent": "claude-cli/2.1.0", "x-app": "cli"})
        self.assertEqual((s1, s2, s3), (200, 200, 200))

        st, m = self._req("GET", "/metrics")
        self.assertEqual(st, 200)
        reqs = m["requests"]
        self.assertGreaterEqual(len(reqs), 3)
        c_claude, c_dsh2, c_dsh1 = reqs[0]["caller"], reqs[1]["caller"], reqs[2]["caller"]
        self.assertEqual(c_claude["client"], "Claude")
        self.assertEqual(c_claude["thread_source"], "metadata.user_id")
        self.assertEqual(c_claude["dialect"], "/v1/messages")
        self.assertNotIn("pid", c_claude)
        self.assertNotIn("hint", c_claude)

        self.assertEqual(c_dsh1["client"], "DSH")
        self.assertEqual(c_dsh1["thread"], c_dsh2["thread"])
        self.assertNotIn("pid", c_dsh1)

        # Opt-in detail + proc_lookup mode exposes topic hint, workspace dir, and loopback PID
        self.svc.caller_detail = True
        self.svc.caller_proc = True
        try:
            s4, _ = self._req("POST", "/v1/chat/completions", {
                "model": "strata", "max_tokens": 16,
                "messages": [{"role": "user", "content": "inspect 8080 caller"}],
            }, headers=dsh_h)
            self.assertEqual(s4, 200)
            _, m2 = self._req("GET", "/metrics")
            c_det = m2["requests"][0]["caller"]
            self.assertEqual(c_det["hint"], "inspect 8080 caller")
            self.assertIn("cwd", c_det)
            self.assertNotIn("cmd", c_det)
            if not (sys.platform == "darwin" and "pid" not in c_det):
                self.assertEqual(c_det["pid"], os.getpid())
        finally:
            self.svc.caller_proc = False

    def test_metrics_queue_caps_at_50_and_reports_omitted(self):
        import time
        now = time.time()
        with self.svc.status_lock:
            saved_q = dict(self.svc.queued_reqs)
            saved_n = self.svc.status.get("queued", 0)
            self.svc.queued_reqs = {
                i: {"id": i, "queued_at": now, "prompt_tokens": 10, "caller": {"client": "DSH", "thread": f"#{i:06x}"}}
                for i in range(65)
            }
            self.svc.status["queued"] = 65
        try:
            st, m = self._req("GET", "/metrics")
            self.assertEqual(st, 200)
            self.assertEqual(len(m["live"]["queue"]), 50)
            self.assertEqual(m["live"]["queue_omitted"], 15)
            self.assertEqual(m["live"]["queued"], 65)
        finally:
            with self.svc.status_lock:
                self.svc.queued_reqs = saved_q
                self.svc.status["queued"] = saved_n


class _BlockingEngine(MockEngine):
    def __init__(self, tok, reply, max_context=4096):
        super().__init__(tok, reply, max_context=max_context)
        self.entered = threading.Event()
        self.release = threading.Event()
        self.block_first = True

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        if self.block_first:
            self.block_first = False
            self.entered.set()
            self.release.wait(timeout=10)
        yield from super().generate(ids, max_new, sampling, cancel, embeddings=embeddings)


class CallerQueueEndToEndTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tok = ByteTokenizer()
        cls.engine = _BlockingEngine(tok, "<think>\nok\n</think>\n\ndone", max_context=4096)
        cls.svc = Service(cls.engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        cls.svc.caller_detail = True
        cls.httpd = serve(cls.svc, port=0)
        cls.port = cls.httpd.server_address[1]

    @classmethod
    def tearDownClass(cls):
        cls.engine.release.set()
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def _req(self, method: str, path: str, body=None, headers=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=20)
        try:
            hdrs = {"Content-Type": "application/json", **(headers or {})}
            payload = json.dumps(body).encode("utf-8") if body is not None else None
            c.request(method, path, body=payload, headers=hdrs)
            r = c.getresponse()
            return r.status, json.loads(r.read() or b"{}")
        finally:
            c.close()

    def test_metrics_live_queue_reports_fifo_callers_and_clears_after_done(self):
        results = {}

        def fire(tag, path, body, headers):
            results[tag] = self._req("POST", path, body, headers=headers)

        t_run = threading.Thread(
            target=fire,
            args=(
                "run",
                "/v1/chat/completions",
                {"model": "strata", "max_tokens": 16, "messages": [{"role": "user", "content": "运行中的 DSH 任务"}]},
                {"User-Agent": "deepseek-harness/0.9.4 dsh-profile/web"},
            ),
            daemon=True,
        )
        t_run.start()
        self.assertTrue(self.engine.entered.wait(timeout=5))

        t_q1 = threading.Thread(
            target=fire,
            args=(
                "q1",
                "/v1/messages",
                {
                    "model": "strata", "max_tokens": 16,
                    "metadata": {"user_id": "user_1_session_q1"},
                    "messages": [{"role": "user", "content": "排队第一位 Claude 任务"}],
                },
                {"User-Agent": "claude-cli/2.1.0", "x-app": "cli"},
            ),
            daemon=True,
        )
        t_q1.start()
        # Wait until q1 enters the queue before starting q2 so FIFO order is deterministic.
        for _ in range(50):
            _, snap = self._req("GET", "/metrics")
            if len((snap.get("live") or {}).get("queue") or []) >= 1:
                break
            threading.Event().wait(0.05)

        t_q2 = threading.Thread(
            target=fire,
            args=(
                "q2",
                "/v1/chat/completions",
                {"model": "strata", "max_tokens": 16, "messages": [{"role": "user", "content": "排队第二位 Z Code 任务"}]},
                {"User-Agent": "zcode-agent/1.8.0"},
            ),
            daemon=True,
        )
        t_q2.start()

        snap = None
        for _ in range(50):
            _, snap = self._req("GET", "/metrics")
            if len((snap.get("live") or {}).get("queue") or []) >= 2:
                break
            threading.Event().wait(0.05)

        live = snap["live"]
        self.assertEqual(live["queued"], 2)
        self.assertEqual(live["caller"]["client"], "DSH")
        self.assertEqual(live["caller"]["topic"], "运行中的 DSH 任务")

        # Privacy isolation while active: /status must not leak caller or prompt hints.
        st_code, st_body = self._req("GET", "/status")
        self.assertEqual(st_code, 200)
        self.assertNotIn("caller", st_body)
        self.assertNotIn("运行中的 DSH 任务", json.dumps(st_body, ensure_ascii=False))

        q = live["queue"]
        self.assertEqual(len(q), 2)
        self.assertEqual(q[0]["caller"]["client"], "Claude")
        self.assertEqual(q[0]["caller"]["topic"], "排队第一位 Claude 任务")
        self.assertGreater(q[0]["prompt_tokens"], 0)
        self.assertGreaterEqual(q[0]["wait_s"], 0.0)
        self.assertEqual(q[1]["caller"]["client"], "Z Code")
        self.assertEqual(q[1]["caller"]["topic"], "排队第二位 Z Code 任务")

        # Release and verify queue drains cleanly to zero.
        self.engine.release.set()
        for t in (t_run, t_q1, t_q2):
            t.join(timeout=10)
        self.assertEqual((results["run"][0], results["q1"][0], results["q2"][0]), (200, 200, 200))

        _, after = self._req("GET", "/metrics")
        self.assertEqual(after["live"]["queued"], 0)
        self.assertEqual(after["live"]["queue"], [])
        self.assertIsNone(after["live"]["caller"])

        # Privacy isolation: /status and /v1/telemetry must never expose caller identity or prompt hints.
        st_after_code, st_after = self._req("GET", "/status")
        self.assertEqual(st_after_code, 200)
        self.assertNotIn("caller", st_after)

        tel_status, tel = self._req("GET", "/v1/telemetry")
        self.assertEqual(tel_status, 200)
        tel_blob = json.dumps(tel, ensure_ascii=False)
        for forbidden in ("caller", "运行中的 DSH 任务", "排队第一位", "排队第二位", "prompt_tokens_text"):
            self.assertNotIn(forbidden, tel_blob)


if __name__ == "__main__":
    unittest.main()

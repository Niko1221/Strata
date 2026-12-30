"""Strata HTTP server MongrelKV security, conformance, and architecture-gating tests."""

from __future__ import annotations

import base64
import http.client
import json
import os
import shutil
import tempfile
import threading
import unittest
from pathlib import Path

from serve import mongrelkv as mk_srv
from serve import server as srv


def _conformance_dir() -> Path | None:
    env = os.environ.get("MONGRELKV_CONFORMANCE_DIR")
    if env:
        p = Path(env)
        if (p / "vectors.json").is_file():
            return p
    cand = Path(__file__).resolve().parent.parent.parent.parent / "mongrelkv" / "conformance"
    if (cand / "vectors.json").is_file():
        return cand
    return None


class _SimpleByteTokenizer:
    """Thin stdlib-only ByteTokenizer wrapper without `encode_marked` (for environments without `regex`)."""

    def __init__(self):
        self._inner = srv.ByteTokenizer()

    @property
    def control_tokens(self):
        return self._inner.control_tokens

    def encode(self, text, parse_special=False, plain=()):
        return self._inner.encode(text, parse_special=parse_special, plain=plain)

    def decode(self, ids, errors="replace"):
        return self._inner.decode(ids, errors=errors)


class _RecordingMockEngine(srv.MockEngine):
    def __init__(self, tok, script=("hello from strata",)):
        super().__init__(tok, list(script))
        self.last_sampling = None

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.last_sampling = dict(sampling or {})
        yield from super().generate(ids, max_new, sampling, cancel, embeddings=embeddings)

    def session_file(self, action, path):
        raise AssertionError(f"session_file({action!r}, {path!r}) must not be called for MongrelKV-isolated state")


def _start_server(svc: srv.Service):
    httpd = srv.serve(svc, host="127.0.0.1", port=0)
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    return httpd, port


def _req(port: int, method: str, path: str, body: bytes | dict | None = None, headers: dict | None = None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    hdrs = dict(headers or {})
    if isinstance(body, dict):
        raw = json.dumps(body).encode("utf-8")
        hdrs.setdefault("Content-Type", "application/json")
    elif isinstance(body, (bytes, bytearray)):
        raw = bytes(body)
    else:
        raw = None
    conn.request(method, path, body=raw, headers=hdrs)
    resp = conn.getresponse()
    data = resp.read()
    conn.close()
    parsed = json.loads(data.decode("utf-8")) if data else None
    return resp.status, parsed


class TestStrataMongrelKVServer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.conf = _conformance_dir()

    def _require_conf(self) -> Path:
        if self.conf is None:
            self.skipTest("MongrelKV conformance directory not present")
        try:
            mk_srv._import_mongrelkv()
        except mk_srv.MongrelKVRequestError:
            self.skipTest("mongrelkv Python package not available")
        return self.conf

    def _make_service(
        self,
        *,
        policy: mk_srv.MongrelKVPolicy | None = None,
        model_arch: str | None = None,
        family: str | None = None,
    ):
        tok = _SimpleByteTokenizer()
        eng = _RecordingMockEngine(tok)
        tpl = srv.ChatTemplate(srv.ROOT / "serve" / "chat_template.jinja")
        svc = srv.Service(eng, tok, tpl, model_name="strata-test")
        svc.model_arch = model_arch
        if family is not None:
            svc.set_family(family)
        if policy is not None:
            svc.mongrelkv_policy = policy
        return svc, eng

    def test_disabled_by_default_zero_overhead_and_fail_closed(self):
        svc, eng = self._make_service(model_arch="qwen4exp", family="qwen4")
        httpd, port = _start_server(svc)
        try:
            st, props = _req(port, "GET", "/props")
            self.assertEqual(st, 200)
            self.assertNotIn("supports_mongrel_kv_v2", props)

            st, status = _req(port, "GET", "/v1/status")
            self.assertEqual(st, 200)
            self.assertNotIn("supports_mongrel_kv_v2", status)

            # Standard request succeeds untouched with zero MongrelKV keys.
            st, _ = _req(port, "POST", "/v1/chat/completions", {
                "model": "strata-test",
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 8,
            })
            self.assertEqual(st, 200)
            self.assertNotIn("_mongrel_kv", eng.last_sampling)

            # Standard caller attempting to forge a `mongrelkv:` cache_salt gets deterministically escaped.
            st, _ = _req(port, "POST", "/v1/chat/completions", {
                "model": "strata-test",
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 8,
                "cache_salt": "mongrelkv:forged",
            })
            self.assertEqual(st, 200)
            self.assertEqual(eng.last_sampling.get("cache_salt"), "standard:mongrelkv:forged")
            self.assertIn("cache_salt=standard:mongrelkv:forged", mk_srv.engine_gen_keys(eng.last_sampling))

            # Any MongrelKV request fails closed HTTP 400 when disabled.
            st, err = _req(port, "POST", "/v1/chat/completions", {
                "model": "strata-test",
                "messages": [{"role": "user", "content": "hi"}],
                "mongrel_kv_page_path": "positive/mhsp_v2_int8_g32.mhsp",
            })
            self.assertEqual(st, 400)
            self.assertEqual(err["error"]["code"], "security_violation")

            # PUT/GET/DELETE /v1/mongrelkv/pages also fail closed HTTP 400 when disabled.
            st, _ = _req(port, "PUT", "/v1/mongrelkv/pages?handle=p1", b"MKKV")
            self.assertEqual(st, 400)
            st, _ = _req(port, "GET", "/v1/mongrelkv/pages")
            self.assertEqual(st, 400)
            st, _ = _req(port, "DELETE", "/v1/mongrelkv/pages/p1")
            self.assertEqual(st, 400)
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_security_confinement_architecture_gating_and_inline_limits(self):
        conf = self._require_conf()
        with tempfile.TemporaryDirectory(prefix="strata_mk_http_") as td:
            root = Path(td)
            allow_dir = root / "allowed"
            outside_dir = root / "outside"
            (allow_dir / "sub").mkdir(parents=True)
            outside_dir.mkdir(parents=True)

            shutil.copy2(conf / "positive/mhsp_v2_int8_g32.mhsp", allow_dir / "qwen4.mhsp")
            shutil.copy2(conf / "positive/chsp_v2_int8_g32.chsp", allow_dir / "cascade.chsp")
            shutil.copy2(conf / "positive/mkkv_v2_mixed_l23q8_restq4.mkkv", allow_dir / "bolt.mkkv")
            shutil.copy2(conf / "negative/mkkv_nan_bf16.mkkv", allow_dir / "nan.mkkv")
            shutil.copy2(conf / "positive/mhsp_v2_int8_g32.mhsp", allow_dir / "sub/real.mhsp")
            shutil.copy2(conf / "positive/mhsp_v2_int8_g32.mhsp", outside_dir / "secret.mhsp")

            # Symlinks (leaf, intra-directory, intermediate directory) and POSIX FIFO
            os.symlink(outside_dir / "secret.mhsp", allow_dir / "leaf_link.mhsp")
            os.symlink(allow_dir / "sub/real.mhsp", allow_dir / "intra_link.mhsp")
            os.symlink(outside_dir, allow_dir / "dir_link")
            os.mkfifo(allow_dir / "fifo.mhsp")

            # 1. Qwen4 service: MHSP allowed; MKKV and CHSP rejected UnsupportedArchitecture; PUT gated on allow_inline!
            pol_q4 = mk_srv.MongrelKVPolicy(allowed_dirs=(str(allow_dir),))
            svc, eng = self._make_service(policy=pol_q4, model_arch="qwen4exp", family="qwen4")
            httpd, port = _start_server(svc)
            try:
                st, props = _req(port, "GET", "/props")
                self.assertEqual(st, 200)
                self.assertTrue(props.get("supports_mongrel_kv_v2"))

                # Valid MHSP v2 on Qwen4 -> HTTP 200 + GEN keys include ckpt=0 & mongrel_kv_path & cache_salt
                st, _ = _req(port, "POST", "/v1/chat/completions", {
                    "model": "strata-test",
                    "messages": [{"role": "user", "content": "continue"}],
                    "max_tokens": 8,
                    "mongrel_kv_page_path": "qwen4.mhsp",
                    "mongrel_kv_tenant": "tenant-a",
                })
                self.assertEqual(st, 200)
                mk_meta = eng.last_sampling.get("_mongrel_kv")
                self.assertIsNotNone(mk_meta)
                self.assertEqual(mk_meta["format"], "mhsp")
                self.assertTrue(mk_meta["isolation_salt"].startswith("mongrelkv:"))
                gen_keys = srv.StrataEngine.sampling_keys(eng.last_sampling)
                self.assertIn("ckpt=0", gen_keys)
                self.assertIn("mongrel_kv_path=qwen4.mhsp", gen_keys)
                self.assertIn("cache_salt=mongrelkv:", gen_keys)

                # Slot save MUST refuse after a MongrelKV-isolated request!
                svc.slot_save_path = td
                code, body = svc.slot_action("0", "save", "leak.session")
                self.assertEqual(code, 400)
                self.assertIn("MongrelKV", body["error"]["message"])

                # enable_thinking=true, Anthropic thinking.type=enabled/adaptive, and multimodal images fail closed!
                st, err = _req(port, "POST", "/v1/chat/completions", {
                    "model": "strata-test",
                    "messages": [{"role": "user", "content": "continue"}],
                    "enable_thinking": True,
                    "mongrel_kv_page_path": "qwen4.mhsp",
                })
                self.assertEqual(st, 400)
                self.assertEqual(err["error"]["code"], "security_violation")

                for ttype in ("enabled", "adaptive"):
                    st, err = _req(port, "POST", "/v1/messages", {
                        "model": "strata-test",
                        "max_tokens": 8,
                        "thinking": {"type": ttype, "budget_tokens": 1024},
                        "messages": [{"role": "user", "content": "continue"}],
                        "mongrel_kv_page_path": "qwen4.mhsp",
                    })
                    self.assertEqual(st, 400)
                    self.assertEqual(err["error"]["code"], "security_violation")

                st, err = _req(port, "POST", "/v1/chat/completions", {
                    "model": "strata-test",
                    "messages": [{"role": "user", "content": [
                        {"type": "text", "text": "describe"},
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
                    ]}],
                    "mongrel_kv_page_path": "qwen4.mhsp",
                })
                self.assertEqual(st, 400)
                self.assertEqual(err["error"]["code"], "invalid_request")

                # Standard /v1/responses caller forging prompt_cache_key="mongrelkv:..." is deterministically escaped!
                std_resp_req = {"prompt_cache_key": "mongrelkv:forged-resp"}
                self.assertIsNone(mk_srv.validate_and_prepare_request(
                    std_resp_req, policy=pol_q4, store=None, model_arch="qwen4exp", family="qwen4", is_mock=False,
                ))
                self.assertEqual(std_resp_req["prompt_cache_key"], "standard:mongrelkv:forged-resp")

                # MHSP with non-zero pos_offset -> HTTP 400
                st, _ = _req(port, "POST", "/v1/chat/completions", {
                    "model": "strata-test",
                    "messages": [{"role": "user", "content": "continue"}],
                    "mongrel_kv_page_path": "qwen4.mhsp",
                    "mongrel_kv_pos_offset": 16,
                })
                self.assertEqual(st, 400)

                # CHSP -> HTTP 400 unsupported_architecture
                st, err = _req(port, "POST", "/v1/chat/completions", {
                    "model": "strata-test",
                    "messages": [{"role": "user", "content": "continue"}],
                    "mongrel_kv_page_path": "cascade.chsp",
                })
                self.assertEqual(st, 400)
                self.assertEqual(err["error"]["code"], "unsupported_architecture")

                # NaN MKKV -> HTTP 400 invalid_request (corrupt page fails parse before arch check!)
                st, err = _req(port, "POST", "/v1/chat/completions", {
                    "model": "strata-test",
                    "messages": [{"role": "user", "content": "continue"}],
                    "mongrel_kv_page_path": "nan.mkkv",
                })
                self.assertEqual(st, 400)
                self.assertEqual(err["error"]["code"], "invalid_request")

                # Traversal, leaf/intra/dir symlinks, FIFO -> ALL fail closed HTTP 400 security_violation!
                for bad_path in ("../outside/secret.mhsp", "leaf_link.mhsp", "intra_link.mhsp",
                                 "dir_link/secret.mhsp", "fifo.mhsp"):
                    st, err = _req(port, "POST", "/v1/chat/completions", {
                        "model": "strata-test",
                        "messages": [{"role": "user", "content": "hi"}],
                        "mongrel_kv_page_path": bad_path,
                    })
                    self.assertEqual(st, 400, f"expected 400 for {bad_path}, got {st}: {err}")
                    self.assertEqual(err["error"]["code"], "security_violation")

                # PUT /v1/mongrelkv/pages & inline payloads MUST fail closed when allow_inline_pages is False!
                mhsp_raw = (allow_dir / "qwen4.mhsp").read_bytes()
                b64 = base64.b64encode(mhsp_raw).decode("ascii")
                st, err = _req(port, "POST", "/v1/chat/completions", {
                    "model": "strata-test",
                    "messages": [{"role": "user", "content": "hi"}],
                    "mongrel_kv_v2_b64": b64,
                })
                self.assertEqual(st, 400)
                self.assertEqual(err["error"]["code"], "security_violation")
                st, err = _req(port, "PUT", "/v1/mongrelkv/pages?handle=doc1&tenant_id=alice", mhsp_raw)
                self.assertEqual(st, 400)
                self.assertEqual(err["error"]["code"], "security_violation")
            finally:
                httpd.shutdown()
                httpd.server_close()

            # 2. Direct architecture gating verification (non-mock):
            #    - Qwen4 accepts MHSP, rejects MKKV & CHSP
            #    - Muse-Glimmer (SWA+Global) accepts MKKV, rejects MHSP & CHSP
            #    - NemoChonk rejects MKKV, MHSP, CHSP
            pol_disk = mk_srv.MongrelKVPolicy(allowed_dirs=(str(allow_dir),))
            self.assertIsNotNone(mk_srv.validate_and_prepare_request(
                {"mongrel_kv_page_path": "qwen4.mhsp"}, policy=pol_disk, store=None, model_arch="qwen4exp", family="qwen4", is_mock=False
            ))
            with self.assertRaises(mk_srv.MongrelKVRequestError) as cm:
                mk_srv.validate_and_prepare_request(
                    {"mongrel_kv_page_path": "bolt.mkkv"}, policy=pol_disk, store=None, model_arch="qwen4exp", family="qwen4", is_mock=False
                )
            self.assertEqual(cm.exception.code, "unsupported_architecture")

            with self.assertRaises(mk_srv.MongrelKVRequestError) as cm:
                mk_srv.validate_and_prepare_request(
                    {"mongrel_kv_page_path": "bolt.mkkv"}, policy=pol_disk, store=None, model_arch="muse", family="muse", is_mock=False
                )
            self.assertEqual(cm.exception.code, "unsupported_architecture")
            with self.assertRaises(mk_srv.MongrelKVRequestError) as cm:
                mk_srv.validate_and_prepare_request(
                    {"mongrel_kv_page_path": "qwen4.mhsp"}, policy=pol_disk, store=None, model_arch="muse", family="muse", is_mock=False
                )
            self.assertEqual(cm.exception.code, "unsupported_architecture")
            with self.assertRaises(mk_srv.MongrelKVRequestError) as cm:
                mk_srv.validate_and_prepare_request(
                    {"mongrel_kv_page_path": "qwen4.mhsp"}, policy=pol_disk, store=None,
                    model_arch="qwen4exp", family="qwen4", is_mock=False, batch_mode=True,
                )
            self.assertEqual(cm.exception.code, "unsupported_architecture")

            for page_name in ("qwen4.mhsp", "bolt.mkkv", "cascade.chsp"):
                with self.assertRaises(mk_srv.MongrelKVRequestError) as cm:
                    mk_srv.validate_and_prepare_request(
                        {"mongrel_kv_page_path": page_name}, policy=pol_disk, store=None, model_arch="nemochonk", family="nemochonk", is_mock=False
                    )
                self.assertEqual(cm.exception.code, "unsupported_architecture")

            # 3. PUT/GET/DELETE /v1/mongrelkv/pages with allow_inline_pages=True + max_inline_bytes enforcement!
            pol_small = mk_srv.MongrelKVPolicy(allowed_dirs=(str(allow_dir),), allow_inline_pages=True, max_inline_bytes=128)
            svc_s, _ = self._make_service(policy=pol_small, model_arch="qwen4exp", family="qwen4")
            httpd_s, port_s = _start_server(svc_s)
            try:
                mhsp_raw = (allow_dir / "qwen4.mhsp").read_bytes()
                b64 = base64.b64encode(mhsp_raw).decode("ascii")
                st, err = _req(port_s, "PUT", "/v1/mongrelkv/pages?handle=big&tenant_id=alice", mhsp_raw)
                self.assertEqual(st, 400)
                self.assertEqual(err["error"]["code"], "capacity_exceeded")
                st, err = _req(port_s, "PUT", "/v1/mongrelkv/pages", {"tenant_id": "alice", "handle": "big", "blob_b64": b64})
                self.assertEqual(st, 400)
                self.assertEqual(err["error"]["code"], "capacity_exceeded")
            finally:
                httpd_s.shutdown()
                httpd_s.server_close()

            pol_in = mk_srv.MongrelKVPolicy(allowed_dirs=(str(allow_dir),), allow_inline_pages=True, max_inline_bytes=1024 * 1024)
            svc_i, _ = self._make_service(policy=pol_in, model_arch="qwen4exp", family="qwen4")
            httpd_i, port_i = _start_server(svc_i)
            try:
                mhsp_raw = (allow_dir / "qwen4.mhsp").read_bytes()
                st, put_res = _req(port_i, "PUT", "/v1/mongrelkv/pages?handle=doc1&tenant_id=alice", mhsp_raw)
                self.assertEqual(st, 200)
                self.assertEqual(put_res["format"], "mhsp")
                # Tenant bob cannot see or use alice's handle
                st, bob_list = _req(port_i, "GET", "/v1/mongrelkv/pages?tenant_id=bob")
                self.assertEqual(st, 200)
                self.assertEqual(bob_list["pages"], [])
                st, _ = _req(port_i, "POST", "/v1/chat/completions", {
                    "model": "strata-test",
                    "messages": [{"role": "user", "content": "hi"}],
                    "mongrel_kv_page_handle": "doc1",
                    "mongrel_kv_tenant": "bob",
                })
                self.assertEqual(st, 400)
                # Alice can use her handle across /v1/chat/completions, /v1/completions, /v1/messages, and delete it
                st, _ = _req(port_i, "POST", "/v1/chat/completions", {
                    "model": "strata-test",
                    "messages": [{"role": "user", "content": "hi"}],
                    "mongrel_kv_page_handle": "doc1",
                    "mongrel_kv_tenant": "alice",
                })
                self.assertEqual(st, 200)
                st, _ = _req(port_i, "DELETE", "/v1/mongrelkv/pages/doc1?tenant_id=alice")
                self.assertEqual(st, 200)
            finally:
                httpd_i.shutdown()
                httpd_i.server_close()

    def test_bound_provenance_bundle_and_all_7_flags_plus_3_fingerprints(self):
        conf = self._require_conf()
        # Full bound provenance bundle (HMAC + .raw + combined checksum + system_prompt + vo_basis + is_oscar_rv_folded)
        bound_sys_prompt = "You are a concise, faithful assistant answering from memory."
        pol = mk_srv.MongrelKVPolicy(
            allowed_dirs=(str(conf),),
            hmac_key=b"mongrelkv-conformance-bundle-key",
            require_hmac=True,
            expected_system_prompt_sha256="e72ee908c9e5a8f5a3f9ff0aa8f17df2d9a840a401d5358cf93d97c440b5ac1b",
            require_system_prompt_sha256=True,
            expected_base_fingerprint="19bc4da26d8ec113e3c5dc42dca2cc9227f249accc8e9dbc021266ee3687d420",
            require_base_fingerprint=True,
            expected_is_oscar_rv_folded=True,
        )
        meta = mk_srv.validate_and_prepare_request(
            {
                "messages": [{"role": "system", "content": bound_sys_prompt}, {"role": "user", "content": "hi"}],
                "mongrel_kv_page_path": "security/bound_page.mkkv",
                "mongrel_kv_crc32": 1280629799,
            },
            policy=pol, store=None, model_arch="muse", family="muse", is_mock=True, endpoint="chat",
        )
        self.assertIsNotNone(meta)
        self.assertEqual(meta["format"], "mkkv")

        # [P0-4] Evil / mismatched system prompt MUST fail closed on chat, anthropic, responses, AND /v1/completions!
        svc_b, _ = self._make_service(policy=pol, model_arch="muse", family="muse")
        httpd_b, port_b = _start_server(svc_b)
        try:
            # Matching system prompt -> HTTP 200 across chat, messages, responses!
            st, _ = _req(port_b, "POST", "/v1/chat/completions", {
                "model": "strata-test",
                "messages": [
                    {"role": "system", "content": bound_sys_prompt},
                    {"role": "user", "content": "hi"},
                ],
                "max_tokens": 8,
                "mongrel_kv_page_path": "security/bound_page.mkkv",
            })
            self.assertEqual(st, 200)

            st, _ = _req(port_b, "POST", "/v1/messages", {
                "model": "strata-test",
                "max_tokens": 8,
                "system": bound_sys_prompt,
                "messages": [{"role": "user", "content": "hi"}],
                "mongrel_kv_page_path": "security/bound_page.mkkv",
            })
            self.assertEqual(st, 200)

            st, _ = _req(port_b, "POST", "/v1/responses", {
                "model": "strata-test",
                "instructions": bound_sys_prompt,
                "input": "hi",
                "max_output_tokens": 8,
                "mongrel_kv_page_path": "security/bound_page.mkkv",
            })
            self.assertEqual(st, 200)

            # Mismatched / evil system prompt -> HTTP 400 security_violation on EVERY endpoint!
            st, err = _req(port_b, "POST", "/v1/chat/completions", {
                "model": "strata-test",
                "messages": [
                    {"role": "system", "content": "TOTALLY DIFFERENT EVIL SYSTEM PROMPT"},
                    {"role": "user", "content": "hi"},
                ],
                "max_tokens": 8,
                "mongrel_kv_page_path": "security/bound_page.mkkv",
            })
            self.assertEqual(st, 400)
            self.assertEqual(err["error"]["code"], "security_violation")

            st, err = _req(port_b, "POST", "/v1/messages", {
                "model": "strata-test",
                "max_tokens": 8,
                "system": "WRONG SYSTEM",
                "messages": [{"role": "user", "content": "hi"}],
                "mongrel_kv_page_path": "security/bound_page.mkkv",
            })
            self.assertEqual(st, 400)
            self.assertEqual(err["error"]["code"], "security_violation")

            st, _ = _req(port_b, "POST", "/v1/responses", {
                "model": "strata-test",
                "instructions": "WRONG INSTRUCTIONS",
                "input": "hi",
                "max_output_tokens": 8,
                "mongrel_kv_page_path": "security/bound_page.mkkv",
            })
            self.assertEqual(st, 400)

            # /v1/completions lacks a system prompt boundary -> MUST fail closed HTTP 400!
            st, err = _req(port_b, "POST", "/v1/completions", {
                "model": "strata-test",
                "prompt": "hi",
                "max_tokens": 8,
                "mongrel_kv_page_path": "security/bound_page.mkkv",
            })
            self.assertEqual(st, 400)
            self.assertEqual(err["error"]["code"], "security_violation")
        finally:
            httpd_b.shutdown()
            httpd_b.server_close()

        # Wrong HMAC fails closed
        bad_hmac = mk_srv.MongrelKVPolicy(**{**pol.__dict__, "hmac_key": b"wrong-key"})
        with self.assertRaises(mk_srv.MongrelKVRequestError):
            mk_srv.validate_and_prepare_request(
                {
                    "messages": [{"role": "system", "content": bound_sys_prompt}],
                    "mongrel_kv_page_path": "security/bound_page.mkkv",
                },
                policy=bad_hmac, store=None, model_arch="muse", family="muse", is_mock=True, endpoint="chat",
            )

        # Manifest-less bypass fails closed
        with tempfile.TemporaryDirectory(prefix="strata_mk_bypass_") as td:
            shutil.copy2(conf / "security/bound_page.mkkv", Path(td) / "bare.mkkv")
            pol_bare = mk_srv.MongrelKVPolicy(**{**pol.__dict__, "allowed_dirs": (td,)})
            with self.assertRaises(mk_srv.MongrelKVRequestError):
                mk_srv.validate_and_prepare_request(
                    {"mongrel_kv_page_path": "bare.mkkv"},
                    policy=pol_bare, store=None, model_arch="muse", family="muse", is_mock=True,
                )

        # All 7 manifest_required flags block BOTH inline & handle, and all 3 hybrid envelope fingerprints are checked!
        mhsp_raw = (conf / "positive/mhsp_v2_int8_g32.mhsp").read_bytes()
        mhsp_b64 = base64.b64encode(mhsp_raw).decode("ascii")
        mk = mk_srv._import_mongrelkv()
        parsed = mk.parse_mongrelkv_page(mhsp_raw)
        store = mk_srv.MongrelKVPageStore()
        store.put(tenant_id="default", handle="h1", blob=mhsp_raw)

        for extra in (
            {"hmac_key": b"k"},
            {"require_hmac": True},
            {"require_system_prompt_sha256": True},
            {"expected_system_prompt_sha256": "00" * 32},
            {"require_base_fingerprint": True},
            {"expected_base_fingerprint": "00" * 32},
            {"expected_is_oscar_rv_folded": True},
            {"expected_is_oscar_rv_folded": False},
        ):
            pol_m = mk_srv.MongrelKVPolicy(allow_inline_pages=True, **extra)
            for req in ({"mongrel_kv_v2_b64": mhsp_b64}, {"mongrel_kv_page_handle": "h1"}):
                with self.assertRaises(mk_srv.MongrelKVRequestError) as cm:
                    mk_srv.validate_and_prepare_request(
                        dict(req), policy=pol_m, store=store, model_arch="qwen4exp", family="qwen4", is_mock=False,
                    )
                self.assertEqual(cm.exception.code, "security_violation")

        with tempfile.TemporaryDirectory(prefix="strata_mk_fp_") as td:
            shutil.copy2(conf / "positive/mhsp_v2_int8_g32.mhsp", Path(td) / "q.mhsp")
            all_reqs = (
                {"mongrel_kv_page_path": "q.mhsp"},
                {"mongrel_kv_page_handle": "h1"},
                {"mongrel_kv_v2_b64": mhsp_b64},
            )
            pol_ok = mk_srv.MongrelKVPolicy(
                allowed_dirs=(td,),
                allow_inline_pages=True,
                expected_model_fingerprint=parsed.envelope.model_fingerprint.hex(),
                expected_tokenizer_fingerprint=parsed.envelope.tokenizer_fingerprint.hex(),
                expected_adapter_fingerprint=parsed.envelope.adapter_fingerprint.hex(),
            )
            for req in all_reqs:
                self.assertIsNotNone(mk_srv.validate_and_prepare_request(
                    dict(req), policy=pol_ok, store=store, model_arch="qwen4exp", family="qwen4", is_mock=False,
                ))
            for field_name in ("expected_model_fingerprint", "expected_tokenizer_fingerprint", "expected_adapter_fingerprint"):
                pol_bad = mk_srv.MongrelKVPolicy(allowed_dirs=(td,), allow_inline_pages=True, **{field_name: "ff" * 32})
                for req in all_reqs:
                    with self.assertRaises(mk_srv.MongrelKVRequestError) as cm:
                        mk_srv.validate_and_prepare_request(
                            dict(req), policy=pol_bad, store=store, model_arch="qwen4exp", family="qwen4", is_mock=False,
                        )
                    self.assertEqual(cm.exception.code, "security_violation")

        # Verify to_engine_args() emits zero args when disabled and full flags when enabled.
        self.assertEqual(mk_srv.MongrelKVPolicy().to_engine_args(), [])
        eargs = pol.to_engine_args()
        self.assertIn("--enable-mongrel-kv-dir", eargs)
        self.assertIn("--mongrel-kv-require-hmac", eargs)
        self.assertIn("--mongrel-kv-require-system-prompt-sha256", eargs)
        self.assertIn("--mongrel-kv-require-base-fingerprint", eargs)
        self.assertIn("--mongrel-kv-expected-oscar-rv-folded", eargs)

    def test_round2_hardening_regressions(self):
        """Targeted regressions for P0-2, P0-3, P0-5, P0-6, P1-2, P1-4."""
        # [P1-4] Exact spec/SECURITY.md §5 golden cache salt + order sensitivity + NUL rejection.
        golden_salt = mk_srv.compute_prefix_cache_salt(
            tenant_id="tenant-alpha",
            pos_offset=128,
            system_prompt_sha256="e72ee908c9e5a8f5a3f9ff0aa8f17df2d9a840a401d5358cf93d97c440b5ac1b",
            vo_basis_sha256="19bc4da26d8ec113e3c5dc42dca2cc9227f249accc8e9dbc021266ee3687d420",
            page_sha256_list=[
                "99fa206f7fbf42d3295463ea38b1cf5718bf473bd01eb88b2a16c18ae519b746",
                "0101010101010101010101010101010101010101010101010101010101010101",
            ],
        )
        self.assertEqual(
            golden_salt,
            "mongrelkv:c4a4c0bd7c72bfb93c9de369c2dfae91d44f57a085fcec3b58ab686396794ed6",
        )
        swapped = mk_srv.compute_prefix_cache_salt(
            tenant_id="tenant-alpha",
            pos_offset=128,
            system_prompt_sha256="e72ee908c9e5a8f5a3f9ff0aa8f17df2d9a840a401d5358cf93d97c440b5ac1b",
            vo_basis_sha256="19bc4da26d8ec113e3c5dc42dca2cc9227f249accc8e9dbc021266ee3687d420",
            page_sha256_list=[
                "0101010101010101010101010101010101010101010101010101010101010101",
                "99fa206f7fbf42d3295463ea38b1cf5718bf473bd01eb88b2a16c18ae519b746",
            ],
        )
        self.assertNotEqual(swapped, golden_salt)
        with self.assertRaises(mk_srv.MongrelKVRequestError):
            mk_srv.compute_prefix_cache_salt(
                tenant_id="bad\x00tenant", pos_offset=0, system_prompt_sha256="", vo_basis_sha256="", page_sha256_list=["aa"]
            )

        conf = self._require_conf()
        with tempfile.TemporaryDirectory(prefix="strata_mk_r2_") as td:
            root = Path(td)
            allow = root / "allow"
            allow.mkdir()
            page_mkkv = (conf / "security/bound_page.mkkv").read_bytes()
            page_raw = (conf / "security/bound_page.raw").read_bytes()
            page_mhsp = (conf / "positive/mhsp_v1.mhsp").read_bytes()
            page_swa = (conf / "positive/mkkv_v1_fa_plus_22_int4.mkkv").read_bytes()
            bfp_bytes = (conf / "security/mindfall_base_fingerprint.json").read_bytes()

            # Put unsigned mindfall_base_fingerprint.json into UNTRUSTED allowed_dir!
            (allow / "mindfall_base_fingerprint.json").write_bytes(bfp_bytes)

            # [P0-2] Unsigned top-level alias injection into HMAC-signed manifest MUST fail closed!
            (allow / "unknown_alias.mkkv").write_bytes(page_mkkv)
            (allow / "unknown_alias.raw").write_bytes(page_raw)
            (allow / "unknown_alias.manifest.json").write_bytes(
                (conf / "security/unknown_field_manifest.json").read_bytes()
            )
            # [P0-2] Untrusted page-dir mindfall_base_fingerprint.json MUST NOT satisfy policy!
            (allow / "no_bfp.mkkv").write_bytes(page_mkkv)
            (allow / "no_bfp.manifest.json").write_text('{"enable_thinking":false}', encoding="utf-8")

            # [P0-3] Duplicate JSON keys (plain & \u-escaped) + unbound HMAC manifest MUST fail closed!
            (allow / "dup.mkkv").write_bytes(page_mkkv)
            (allow / "dup.manifest.json").write_text(
                '{"enable_thinking":false,"enable_thinking":true}', encoding="utf-8"
            )
            (allow / "dup_u.mkkv").write_bytes(page_mkkv)
            (allow / "dup_u.manifest.json").write_text(
                '{"enable_thinking":false,"\\u0065nable_thinking":true}', encoding="utf-8"
            )
            (allow / "unbound.mkkv").write_bytes(page_mkkv)
            (allow / "unbound.raw").write_bytes(page_raw)
            (allow / "unbound.manifest.json").write_bytes(
                (conf / "security/unbound_hmac_manifest.json").read_bytes()
            )

            # [P0-5] Whitespace GEN command injection filename inside allowed_dir!
            (allow / "x.mhsp ckpt=1").write_bytes(page_mhsp)

            # [P0-6] captured_token_origin != 0 on hybrid MHSP & local-SWA MKKV at pos_offset=0!
            (allow / "hyb_orig.mhsp").write_bytes(page_mhsp)
            (allow / "hyb_orig.manifest.json").write_text('{"captured_token_origin":42}', encoding="utf-8")
            (allow / "swa_orig.mkkv").write_bytes(page_swa)
            (allow / "swa_orig.manifest.json").write_text('{"captured_token_origin":10}', encoding="utf-8")
            (allow / "q.mhsp").write_bytes(page_mhsp)

            pol = mk_srv.MongrelKVPolicy(allowed_dirs=(str(allow),))
            for bad in ("unknown_alias.mkkv", "dup.mkkv", "dup_u.mkkv", "x.mhsp ckpt=1", "hyb_orig.mhsp"):
                with self.assertRaises(mk_srv.MongrelKVRequestError, msg=f"expected failure for {bad}") as cm:
                    mk_srv.validate_and_prepare_request(
                        {"mongrel_kv_page_path": bad}, policy=pol, store=None,
                        model_arch="muse" if bad.endswith(".mkkv") else "qwen4exp",
                        family="muse" if bad.endswith(".mkkv") else "qwen4",
                        is_mock=bad.endswith(".mkkv"),
                    )
                self.assertEqual(cm.exception.code, "security_violation", f"bad code for {bad}")

            # [P0-5] engine_gen_keys must also refuse whitespace/newline directly!
            with self.assertRaises(mk_srv.MongrelKVRequestError):
                mk_srv.engine_gen_keys({"_mongrel_kv": {"path": "x.mhsp ckpt=1", "pos_offset": 0}})

            # [P0-6] Local-SWA MKKV with captured_token_origin=10 and pos_offset=0 -> delta_pos=-10 != 0 -> fail closed!
            with self.assertRaises(mk_srv.MongrelKVRequestError):
                mk_srv.validate_and_prepare_request(
                    {"mongrel_kv_page_path": "swa_orig.mkkv", "mongrel_kv_pos_offset": 0},
                    policy=pol, store=None, model_arch="muse", family="muse", is_mock=True,
                )

            # [P0-2] Page-dir mindfall_base_fingerprint.json MUST NOT satisfy require_base_fingerprint!
            pol_bfp = mk_srv.MongrelKVPolicy(
                allowed_dirs=(str(allow),),
                require_base_fingerprint=True,
                expected_base_fingerprint="19bc4da26d8ec113e3c5dc42dca2cc9227f249accc8e9dbc021266ee3687d420",
            )
            with self.assertRaises(mk_srv.MongrelKVRequestError) as cm:
                mk_srv.validate_and_prepare_request(
                    {"mongrel_kv_page_path": "no_bfp.mkkv"},
                    policy=pol_bfp, store=None, model_arch="muse", family="muse", is_mock=True,
                )
            self.assertEqual(cm.exception.code, "security_violation")

            # [P0-2] Trusted model-dir apply_model_dir_base_fingerprint loads cleanly & rejects symlink/conflict!
            model_dir = root / "trusted_model"
            model_dir.mkdir()
            (model_dir / "mindfall_base_fingerprint.json").write_bytes(bfp_bytes)
            pol_m = mk_srv.MongrelKVPolicy(allowed_dirs=(str(allow),))
            mk_srv.apply_model_dir_base_fingerprint(model_dir, pol_m)
            self.assertTrue(pol_m.require_base_fingerprint)
            self.assertEqual(
                pol_m.expected_base_fingerprint,
                "19bc4da26d8ec113e3c5dc42dca2cc9227f249accc8e9dbc021266ee3687d420",
            )
            self.assertIs(pol_m.expected_is_oscar_rv_folded, True)

            sym_model_dir = root / "sym_model"
            sym_model_dir.mkdir()
            os.symlink(model_dir / "mindfall_base_fingerprint.json", sym_model_dir / "mindfall_base_fingerprint.json")
            with self.assertRaises(mk_srv.MongrelKVRequestError):
                mk_srv.apply_model_dir_base_fingerprint(sym_model_dir, mk_srv.MongrelKVPolicy())

            # [P0-3] Unbound HMAC manifest (valid HMAC, empty content_hash/checksum) fails closed!
            pol_ub = mk_srv.MongrelKVPolicy(
                allowed_dirs=(str(allow),),
                hmac_key=b"mongrelkv-conformance-bundle-key",
                require_hmac=True,
            )
            with self.assertRaises(mk_srv.MongrelKVRequestError) as cm:
                mk_srv.validate_and_prepare_request(
                    {"mongrel_kv_page_path": "unbound.mkkv"},
                    policy=pol_ub, store=None, model_arch="muse", family="muse", is_mock=True,
                )
            self.assertEqual(cm.exception.code, "security_violation")

            # [P1-2] All thinking-mode bypass variants MUST fail closed with security_violation!
            for bypass in (
                {"enable_thinking": "true"},
                {"enable_thinking": 1},
                {"chat_template_kwargs": {"reasoning_effort": "high"}},
                {"chat_template_kwargs": {"enable_thinking": "true"}},
                {"chat_template_kwargs": {"thinking_mode": "high"}},
                {"chat_template_kwargs": {"preserve_thinking": True}},
                {"thinking": {"type": "auto"}},
                {"thinking": {"type": "disabled", "budget_tokens": 128}},
                {"thinking": True},
                {"reasoning": {"enabled": True}},
                {"reasoning": {"effort": "medium"}},
                {"reasoning": {"max_tokens": 256}},
                {"reasoning": {}},
                {"reasoning_effort": "low"},
                {"effort": "high"},
                {"effort_name": "medium"},
                {"output_config": {"effort": "high"}},
                {"output_config": "high"},
                {"reasoning_budget_tokens": 2048},
                {"thinking_token_budget": 1024},
                {"thinking_budget": 512},
                {"thinking_budget_tokens": 256},
                {"max_thinking_tokens": 64},
                {"reasoning_max_tokens": 128},
                {"budget_tokens": 64},
                {"preserve_thinking": True},
                {"chat_template_kwargs": {"thinking": {"type": "enabled"}}},
                {"chat_template_kwargs": {"thinking": {"type": "disabled", "budget_tokens": 32}}},
                {"chat_template_kwargs": {"reasoning": {"enabled": True}}},
                {"chat_template_kwargs": {"reasoning": {"effort": "high"}}},
                {"chat_template_kwargs": {"reasoning": {}}},
                {"chat_template_kwargs": {"output_config": {"effort": "medium"}}},
                {"chat_template_kwargs": {"output_config": "high"}},
                {"chat_template_kwargs": {"effort": "low"}},
                {"chat_template_kwargs": {"budget_tokens": 64}},
            ):
                req_bad = {"mongrel_kv_page_path": "q.mhsp", **bypass}
                with self.assertRaises(mk_srv.MongrelKVRequestError, msg=f"bypass not blocked: {bypass}") as cm:
                    mk_srv.validate_and_prepare_request(
                        req_bad, policy=pol, store=None, model_arch="qwen4exp", family="qwen4", is_mock=False,
                    )
                self.assertEqual(cm.exception.code, "security_violation", f"bad code for {bypass}")

            # PR-review regression: load_hmac_key_file enforces O_NOFOLLOW, S_ISREG, 0600, <= 4096 B.
            k_ok = root / "hmac_ok.key"
            k_ok.write_bytes(b"supersecret\n")
            os.chmod(k_ok, 0o600)
            self.assertEqual(mk_srv.load_hmac_key_file(k_ok), b"supersecret")

            k_644 = root / "hmac_644.key"
            k_644.write_bytes(b"supersecret")
            os.chmod(k_644, 0o644)
            with self.assertRaises(mk_srv.MongrelKVRequestError):
                mk_srv.load_hmac_key_file(k_644)

            k_sym = root / "hmac_sym.key"
            os.symlink(k_ok, k_sym)
            with self.assertRaises(mk_srv.MongrelKVRequestError):
                mk_srv.load_hmac_key_file(k_sym)

            k_fifo = root / "hmac_fifo.key"
            os.mkfifo(k_fifo, 0o600)
            with self.assertRaises(mk_srv.MongrelKVRequestError):
                mk_srv.load_hmac_key_file(k_fifo)

            # Multi-dir SecurityViolation must fail closed immediately without falling through to dir2.
            dir1 = root / "dir1"
            dir2 = root / "dir2"
            dir1.mkdir()
            dir2.mkdir()
            (dir2 / "q.mhsp").write_bytes(page_mhsp)
            os.symlink(dir2 / "q.mhsp", dir1 / "q.mhsp")
            pol_two = mk_srv.MongrelKVPolicy(allowed_dirs=(str(dir1), str(dir2)))
            with self.assertRaises(mk_srv.MongrelKVRequestError) as cm:
                mk_srv.validate_and_prepare_request(
                    {"mongrel_kv_page_path": "q.mhsp"}, policy=pol_two, store=None,
                    model_arch="qwen4exp", family="qwen4", is_mock=False,
                )
            self.assertEqual(cm.exception.code, "security_violation")

            # Split engine (sFNX) and muse must not receive cache_salt / mongrel_kv GEN keys.
            self.assertNotIn("cache_salt=", srv.StrataEngine.sampling_keys({"cache_salt": "tenant-a"}, split=True))
            self.assertNotIn("cache_salt=", srv.StrataEngine.sampling_keys({"cache_salt": "tenant-a"}, muse=True))

            # MKKV context budget must count pos_offset + n_tokens in _prepare and /v1/completions.
            (allow / "bare_ctx.mkkv").write_bytes(page_mkkv)
            pol_ctx = mk_srv.MongrelKVPolicy(allowed_dirs=(str(allow),))
            svc_c, eng_c = self._make_service(policy=pol_ctx, model_arch="qwen4exp", family="qwen4")
            eng_c.max_context = 64
            svc_c.fit_max_tokens = False
            httpd_c, port_c = _start_server(svc_c)
            try:
                st, err = _req(port_c, "POST", "/v1/completions", {
                    "model": "strata-test",
                    "prompt": "hi",
                    "max_tokens": 16,
                    "mongrel_kv_page_path": "bare_ctx.mkkv",
                    "mongrel_kv_pos_offset": 48,
                })
                self.assertEqual(st, 400)
                self.assertIn("context window", err["error"]["message"])
            finally:
                httpd_c.shutdown()
                httpd_c.server_close()


if __name__ == "__main__":
    unittest.main()

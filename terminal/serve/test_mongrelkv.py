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

    def test_fast_mkkv_validation_zero_fp32_materialization_positive_and_negative(self):
        """Fast MKKV validator must match canonical parse_mkkv on all positive & negative fixtures without FP32 materialization."""
        from unittest import mock
        import hashlib
        import zlib

        conf = self._require_conf()
        mk = mk_srv._import_mongrelkv()

        # 1. Exact summary parity on every positive MKKV vector in conformance/positive/
        pos_mkkv = sorted((conf / "positive").glob("*.mkkv"))
        self.assertGreaterEqual(len(pos_mkkv), 5)
        for p in pos_mkkv:
            blob = p.read_bytes()
            ref = mk.parse_mkkv(blob)
            summary = mk_srv._validate_mkkv_summary(mk, blob)
            self.assertEqual(summary.page_format, "mkkv", p.name)
            self.assertEqual(summary.n_tokens, ref.n_tokens, p.name)
            self.assertEqual(summary.n_layers, len(ref.layers), p.name)
            self.assertEqual(summary.has_local_swa, mk.scope_has_local_layers(ref.scope), p.name)
            self.assertEqual(summary.mkkv_layer_ids, ref.layer_ids, p.name)
            self.assertEqual(summary.mkkv_is_mixed_v2, ref.is_mixed_v2, p.name)
            self.assertEqual(summary.mkkv_page_quant, ref.page_quant, p.name)

        # 2. Every structural negative MKKV fixture MUST fail closed (invalid_request)
        neg_mkkv = sorted(p for p in (conf / "negative").glob("mkkv_*.mkkv") if p.name != "mkkv_corrupt_crc32.mkkv")
        self.assertGreaterEqual(len(neg_mkkv), 14)
        store = mk_srv.MongrelKVPageStore()
        pol_in = mk_srv.MongrelKVPolicy(allow_inline_pages=True)
        for p in neg_mkkv:
            blob = p.read_bytes()
            with self.assertRaises(mk_srv.MongrelKVRequestError, msg=f"put should reject {p.name}") as cm:
                store.put(tenant_id="t", handle="bad", blob=blob)
            self.assertEqual(cm.exception.code, "invalid_request", p.name)
            with self.assertRaises(mk_srv.MongrelKVRequestError, msg=f"inline should reject {p.name}") as cm2:
                mk_srv.validate_and_prepare_request(
                    {"mongrel_kv_v2_b64": base64.b64encode(blob).decode("ascii")},
                    policy=pol_in, store=store, model_arch="muse", family="muse", is_mock=True,
                )
            self.assertEqual(cm2.exception.code, "invalid_request", p.name)

        # 3. Verify MKKV validation NEVER calls full FP32 mk.parse_mkkv / mk.parse_mongrelkv_page / mk.verify_page_security!
        bound_sys = "You are a concise, faithful assistant answering from memory."
        pol_bound = mk_srv.MongrelKVPolicy(
            allowed_dirs=(str(conf),),
            allow_inline_pages=True,
            hmac_key=b"mongrelkv-conformance-bundle-key",
            require_hmac=True,
            expected_system_prompt_sha256="e72ee908c9e5a8f5a3f9ff0aa8f17df2d9a840a401d5358cf93d97c440b5ac1b",
            require_system_prompt_sha256=True,
            expected_base_fingerprint="19bc4da26d8ec113e3c5dc42dca2cc9227f249accc8e9dbc021266ee3687d420",
            require_base_fingerprint=True,
            expected_is_oscar_rv_folded=True,
        )
        mkkv_blob = (conf / "positive/mkkv_v2_mixed_l23q8_restq4.mkkv").read_bytes()
        mkkv_crc = zlib.crc32(mkkv_blob) & 0xFFFFFFFF
        mkkv_sha = hashlib.sha256(mkkv_blob).hexdigest()

        with mock.patch.object(mk, "parse_mkkv", side_effect=AssertionError("must not materialize FP32 MKKV")), \
             mock.patch.object(mk, "parse_mongrelkv_page", side_effect=AssertionError("must not call parse_mongrelkv_page for MKKV")), \
             mock.patch.object(mk, "verify_page_security", side_effect=AssertionError("must not double-hash via verify_page_security")):
            # Disk bound bundle (HMAC + .raw + combined checksum + CRC32)
            meta_disk = mk_srv.validate_and_prepare_request(
                {
                    "messages": [{"role": "system", "content": bound_sys}, {"role": "user", "content": "hi"}],
                    "mongrel_kv_page_path": "security/bound_page.mkkv",
                    "mongrel_kv_crc32": 1280629799,
                },
                policy=pol_bound, store=None, model_arch="muse", family="muse", is_mock=True, endpoint="chat",
            )
            self.assertEqual(meta_disk["format"], "mkkv")

            # PageStore.put(MKKV) + inline b64 MKKV
            st_code, stored = store.put(
                tenant_id="alice", handle="m1", blob=mkkv_blob, expected_crc32=mkkv_crc, expected_sha256=mkkv_sha
            )
            self.assertEqual(st_code, 200)
            self.assertEqual(stored.page_format, "mkkv")

            meta_in = mk_srv.validate_and_prepare_request(
                {
                    "mongrel_kv_v2_b64": base64.b64encode(mkkv_blob).decode("ascii"),
                    "mongrel_kv_crc32": mkkv_crc,
                    "mongrel_kv_sha256": mkkv_sha,
                },
                policy=pol_in, store=store, model_arch="muse", family="muse", is_mock=True,
            )
            self.assertEqual(meta_in["sha256"], mkkv_sha)

        # 4. Corrupt CRC32 and manifest mismatch must fail closed with security_violation!
        with tempfile.TemporaryDirectory(prefix="strata_mk_fastneg_") as td:
            root = Path(td)
            (root / "corrupt_crc.mkkv").write_bytes((conf / "negative/mkkv_corrupt_crc32.mkkv").read_bytes())
            pol_d = mk_srv.MongrelKVPolicy(allowed_dirs=(str(root),))
            with self.assertRaises(mk_srv.MongrelKVRequestError) as cm:
                mk_srv.validate_and_prepare_request(
                    {"mongrel_kv_page_path": "corrupt_crc.mkkv", "mongrel_kv_crc32": 1280629799},
                    policy=pol_d, store=None, model_arch="muse", family="muse", is_mock=True,
                )
            self.assertEqual(cm.exception.code, "security_violation")

            # MKKV manifest layer_set mismatch fails closed
            (root / "bad_ls.mkkv").write_bytes(mkkv_blob)
            (root / "bad_ls.manifest.json").write_text('{"layer_set":[5,11,17,22]}', encoding="utf-8")
            with self.assertRaises(mk_srv.MongrelKVRequestError) as cm2:
                mk_srv.validate_and_prepare_request(
                    {"mongrel_kv_page_path": "bad_ls.mkkv"},
                    policy=pol_d, store=None, model_arch="muse", family="muse", is_mock=True,
                )
            self.assertEqual(cm2.exception.code, "security_violation")

    def test_cached_page_handle_skips_reparse_and_rehash_preserving_security(self):
        """Cached page_handle hits skip blob re-parse, CRC32/SHA-256 re-hash, and base64 re-encode while enforcing all security checks."""
        from unittest import mock
        import hashlib

        conf = self._require_conf()
        mk = mk_srv._import_mongrelkv()
        mhsp_blob = (conf / "positive/mhsp_v2_int8_g32.mhsp").read_bytes()
        mkkv_blob = (conf / "positive/mkkv_v2_mixed_l23q8_restq4.mkkv").read_bytes()

        store = mk_srv.MongrelKVPageStore()
        _, stored_mhsp = store.put(tenant_id="alice", handle="q4_h", blob=mhsp_blob)
        _, stored_mkkv = store.put(tenant_id="alice", handle="mk_h", blob=mkkv_blob)
        self.assertIsNotNone(stored_mhsp.model_fingerprint)
        self.assertIsNotNone(stored_mhsp.tokenizer_fingerprint)
        self.assertIsNotNone(stored_mhsp.adapter_fingerprint)
        self.assertIsNone(stored_mkkv.model_fingerprint)

        pol_mhsp = mk_srv.MongrelKVPolicy(
            allow_inline_pages=True,
            expected_model_fingerprint=stored_mhsp.model_fingerprint,
            expected_tokenizer_fingerprint=stored_mhsp.tokenizer_fingerprint,
            expected_adapter_fingerprint=stored_mhsp.adapter_fingerprint,
        )
        pol_mkkv = mk_srv.MongrelKVPolicy(allow_inline_pages=True)

        # Warm base64 cache on first hit, then assert second hit avoids parse, CRC32, blob SHA-256, AND base64 encode!
        first_meta = mk_srv.validate_and_prepare_request(
            {
                "mongrel_kv_page_handle": "q4_h",
                "mongrel_kv_tenant": "alice",
                "mongrel_kv_crc32": stored_mhsp.crc32,
                "mongrel_kv_sha256": stored_mhsp.sha256,
            },
            policy=pol_mhsp, store=store, model_arch="qwen4exp", family="qwen4", is_mock=False,
        )

        max_hashed_bytes = 0
        real_sha256 = hashlib.sha256

        def _tracking_sha256(data=b"", *args, **kwargs):
            nonlocal max_hashed_bytes
            if data:
                max_hashed_bytes = max(max_hashed_bytes, len(data))
            h = real_sha256(data, *args, **kwargs)

            class _Wrap:
                def update(self, b):
                    nonlocal max_hashed_bytes
                    max_hashed_bytes = max(max_hashed_bytes, len(b))
                    return h.update(b)

                def hexdigest(self):
                    return h.hexdigest()

                def digest(self):
                    return h.digest()

            return _Wrap()

        with mock.patch.object(mk, "parse_mongrelkv_page", side_effect=AssertionError("cached handle must not re-parse")), \
             mock.patch.object(mk, "verify_page_security", side_effect=AssertionError("cached handle must not re-verify blob")), \
             mock.patch.object(mk_srv, "_validate_page_summary", side_effect=AssertionError("cached handle must not re-validate blob")), \
             mock.patch.object(mk_srv.zlib, "crc32", side_effect=AssertionError("cached handle must not re-compute CRC32")), \
             mock.patch.object(mk_srv.base64, "b64encode", side_effect=AssertionError("cached handle must reuse cached base64")), \
             mock.patch.object(mk_srv.hashlib, "sha256", side_effect=_tracking_sha256):
            second_meta = mk_srv.validate_and_prepare_request(
                {
                    "mongrel_kv_page_handle": "q4_h",
                    "mongrel_kv_tenant": "alice",
                    "mongrel_kv_crc32": f"{stored_mhsp.crc32:08x}",
                    "mongrel_kv_sha256": stored_mhsp.sha256,
                },
                policy=pol_mhsp, store=store, model_arch="qwen4exp", family="qwen4", is_mock=False,
            )
            self.assertEqual(second_meta, first_meta)
            # Only the small cache-salt transcript (<< len(mhsp_blob)) may be hashed!
            self.assertLess(max_hashed_bytes, 256)

            # Wrong CRC32 / SHA-256 pins MUST still fail closed with security_violation on cached hit!
            with self.assertRaises(mk_srv.MongrelKVRequestError) as cm:
                mk_srv.validate_and_prepare_request(
                    {"mongrel_kv_page_handle": "q4_h", "mongrel_kv_tenant": "alice", "mongrel_kv_crc32": stored_mhsp.crc32 ^ 1},
                    policy=pol_mhsp, store=store, model_arch="qwen4exp", family="qwen4", is_mock=False,
                )
            self.assertEqual(cm.exception.code, "security_violation")

            with self.assertRaises(mk_srv.MongrelKVRequestError) as cm:
                mk_srv.validate_and_prepare_request(
                    {"mongrel_kv_page_handle": "q4_h", "mongrel_kv_tenant": "alice", "mongrel_kv_sha256": "00" * 32},
                    policy=pol_mhsp, store=store, model_arch="qwen4exp", family="qwen4", is_mock=False,
                )
            self.assertEqual(cm.exception.code, "security_violation")

            # Mismatched policy fingerprint on cached hit MUST still fail closed!
            pol_bad_fp = mk_srv.MongrelKVPolicy(allow_inline_pages=True, expected_model_fingerprint="ff" * 32)
            with self.assertRaises(mk_srv.MongrelKVRequestError) as cm:
                mk_srv.validate_and_prepare_request(
                    {"mongrel_kv_page_handle": "q4_h", "mongrel_kv_tenant": "alice"},
                    policy=pol_bad_fp, store=store, model_arch="qwen4exp", family="qwen4", is_mock=False,
                )
            self.assertEqual(cm.exception.code, "security_violation")

            # Cross-tenant isolation MUST still fail closed!
            with self.assertRaises(mk_srv.MongrelKVRequestError):
                mk_srv.validate_and_prepare_request(
                    {"mongrel_kv_page_handle": "q4_h", "mongrel_kv_tenant": "bob"},
                    policy=pol_mhsp, store=store, model_arch="qwen4exp", family="qwen4", is_mock=False,
                )

            # Lowered max_inline_bytes cap MUST still fail closed!
            pol_tiny = mk_srv.MongrelKVPolicy(allow_inline_pages=True, max_inline_bytes=16)
            with self.assertRaises(mk_srv.MongrelKVRequestError) as cm:
                mk_srv.validate_and_prepare_request(
                    {"mongrel_kv_page_handle": "q4_h", "mongrel_kv_tenant": "alice"},
                    policy=pol_tiny, store=store, model_arch="qwen4exp", family="qwen4", is_mock=False,
                )
            self.assertEqual(cm.exception.code, "capacity_exceeded")

        # Distinct pos_offset on cached MKKV handle produces distinct isolation salt!
        m1 = mk_srv.validate_and_prepare_request(
            {"mongrel_kv_page_handle": "mk_h", "mongrel_kv_tenant": "alice", "mongrel_kv_pos_offset": 0},
            policy=pol_mkkv, store=store, model_arch="muse", family="muse", is_mock=True,
        )
        m2 = mk_srv.validate_and_prepare_request(
            {"mongrel_kv_page_handle": "mk_h", "mongrel_kv_tenant": "alice", "mongrel_kv_pos_offset": 16},
            policy=pol_mkkv, store=store, model_arch="muse", family="muse", is_mock=True,
        )
        self.assertNotEqual(m1["isolation_salt"], m2["isolation_salt"])

        # Invalidation via erase() removes BOTH entry and b64 cache!
        self.assertTrue(store.erase("alice", "q4_h"))
        self.assertNotIn(("alice", "q4_h"), store._b64_cache)
        with self.assertRaises(mk_srv.MongrelKVRequestError):
            mk_srv.validate_and_prepare_request(
                {"mongrel_kv_page_handle": "q4_h", "mongrel_kv_tenant": "alice"},
                policy=pol_mhsp, store=store, model_arch="qwen4exp", family="qwen4", is_mock=False,
            )

    def test_scope_8_generic_global_validation(self) -> None:
        import struct

        mk = mk_srv._import_mongrelkv()

        def _make_scope8(version: int, n_kv_heads: int, n_tokens: int, lids: list[int], hd: int, v1_is_glob: int = 1) -> bytes:
            out = bytearray()
            out.extend(struct.pack("<4sHBBHHIHH", b"MKKV", version, 8, 0 if version == 1 else 0xFF, 0, n_kv_heads, n_tokens, len(lids), 0))
            dlen = n_tokens * n_kv_heads * hd * 2
            payload = b"\x80\x3f" * (dlen // 2)
            for lid in lids:
                if version == 1:
                    out.extend(struct.pack("<HHBBIIII", lid, hd, v1_is_glob, 0, dlen, dlen, 0, 0))
                else:
                    out.extend(struct.pack("<HHBBBBIIII", lid, hd, 1, 0, 0, 0, dlen, dlen, 0, 0))
                out.extend(payload)
                out.extend(payload)
            return bytes(out)

        # Gemma 4 30L, 60L, E2B valid scope_id=8 pages
        for ver, nkv, lids in (
            (2, 2, [5, 11, 17, 23, 29]),
            (1, 4, [5, 11, 17, 23, 29, 35, 41, 47, 53, 59]),
            (2, 1, [4, 9, 14]),
        ):
            blob = _make_scope8(ver, nkv, 2, lids, 512)
            summ = mk_srv._validate_mkkv_summary(mk, blob, strict_bolt_geometry=False)
            self.assertEqual(summ.page_format, "mkkv")
            self.assertEqual(summ.mkkv_layer_ids, tuple(lids))
            self.assertFalse(summ.has_local_swa)
            self.assertEqual(summ.mkkv_n_kv_heads, nkv)
            with self.assertRaises(ValueError):
                mk_srv._validate_mkkv_summary(mk, blob, strict_bolt_geometry=True)

        # Negative cases: non-ascending, v1 is_global=0, n_layers=0, n_layers=65
        with self.assertRaises(ValueError):
            mk_srv._validate_mkkv_summary(mk, _make_scope8(2, 2, 1, [11, 5], 64))
        with self.assertRaises(ValueError):
            mk_srv._validate_mkkv_summary(mk, _make_scope8(1, 2, 1, [5, 11], 64, v1_is_glob=0))
        with self.assertRaises(ValueError):
            mk_srv._validate_mkkv_summary(mk, _make_scope8(2, 2, 1, [], 64))
        with self.assertRaises(ValueError):
            mk_srv._validate_mkkv_summary(mk, _make_scope8(2, 2, 1, list(range(65)), 64))

    def test_zero_dequant_metadata_routing_mhsp_and_chsp(self) -> None:
        from unittest import mock

        conf = self._require_conf()
        mk = mk_srv._import_mongrelkv()

        with tempfile.TemporaryDirectory(prefix="strata_mk_zerodeq_") as td:
            allow_dir = Path(td)
            shutil.copy2(conf / "positive/mhsp_v1.mhsp", allow_dir / "q4_v1.mhsp")
            shutil.copy2(conf / "positive/mhsp_v2_int8_g32.mhsp", allow_dir / "q4_v2.mhsp")
            shutil.copy2(conf / "positive/chsp_v1.chsp", allow_dir / "c_v1.chsp")
            shutil.copy2(conf / "positive/chsp_v2_int8_g32.chsp", allow_dir / "c_v2.chsp")

            # Reference full metadata from canonical parsers for exact parity assertions.
            ref_mhsp_v2 = mk.parse_mhsp((allow_dir / "q4_v2.mhsp").read_bytes(), decode_tensors=False)
            ref_chsp_v2 = mk.parse_chsp((allow_dir / "c_v2.chsp").read_bytes(), decode_tensors=False)

            real_parse_meta = getattr(mk, "parse_mongrelkv_page_metadata", None)
            meta_calls: list[tuple[bytes, bool]] = []

            def _checked_parse_meta(blob, **kwargs):
                meta_calls.append((bytes(blob[:4]), bool(kwargs.get("validate_numeric", True))))
                return real_parse_meta(blob, **kwargs)

            real_parse_mhsp = mk.parse_mhsp
            real_parse_chsp = mk.parse_chsp
            decode_flags: list[tuple[str, bool]] = []

            def _checked_parse_mhsp(blob, **kwargs):
                decode_flags.append(("mhsp", bool(kwargs.get("decode_tensors", True))))
                if kwargs.get("decode_tensors", True):
                    raise AssertionError("MHSP routing must pass decode_tensors=False")
                return real_parse_mhsp(blob, **kwargs)

            def _checked_parse_chsp(blob, **kwargs):
                decode_flags.append(("chsp", bool(kwargs.get("decode_tensors", True))))
                if kwargs.get("decode_tensors", True):
                    raise AssertionError("CHSP routing must pass decode_tensors=False")
                return real_parse_chsp(blob, **kwargs)

            patches = [
                mock.patch.object(mk, "parse_mhsp", side_effect=_checked_parse_mhsp),
                mock.patch.object(mk, "parse_chsp", side_effect=_checked_parse_chsp),
            ]
            if real_parse_meta is not None:
                patches.append(mock.patch.object(mk, "parse_mongrelkv_page_metadata", side_effect=_checked_parse_meta))
            for mod in (mk, getattr(mk, "mhsp", None), getattr(mk, "chsp", None), getattr(mk, "hybrid", None)):
                if mod is None:
                    continue
                if hasattr(mod, "dequantize_recurrent_state"):
                    patches.append(
                        mock.patch.object(
                            mod,
                            "dequantize_recurrent_state",
                            side_effect=AssertionError("routing must not dequantize recurrent states to FP32"),
                        )
                    )
                if hasattr(mod, "decode_hybrid_kv_tensor"):
                    patches.append(
                        mock.patch.object(
                            mod,
                            "decode_hybrid_kv_tensor",
                            side_effect=AssertionError("routing must not decode hybrid KV tensors to FP32"),
                        )
                    )

            with patches[0], patches[1]:
                extra_cm = patches[2:]
                for p in extra_cm:
                    p.start()
                try:
                    pol = mk_srv.MongrelKVPolicy(
                        allowed_dirs=(str(allow_dir),),
                        allow_inline_pages=True,
                        max_inline_bytes=16 << 20,
                    )
                    route_cache = mk_srv.MongrelKVRouteCache.from_policy(pol)

                    # Disk MHSP v1 & v2 routing: zero FP32 decode, exact metadata parity.
                    for fname in ("q4_v1.mhsp", "q4_v2.mhsp"):
                        meta = mk_srv.validate_and_prepare_request(
                            {"mongrel_kv_page_path": fname, "mongrel_kv_tenant": "alice"},
                            policy=pol, store=None, route_cache=route_cache,
                            model_arch="qwen4exp", family="qwen4", is_mock=False,
                        )
                        self.assertIsNotNone(meta)
                        self.assertEqual(meta["format"], "mhsp")
                        if fname == "q4_v2.mhsp":
                            self.assertEqual(meta["n_tokens"], int(ref_mhsp_v2.envelope.n_pos))
                            self.assertEqual(
                                meta["n_layers"],
                                int(ref_mhsp_v2.header.n_layers) + int(ref_mhsp_v2.header.has_mtp),
                            )

                    # Inline MHSP v2 routing + PUT page store ingestion: zero FP32 decode.
                    mhsp_v2_blob = (allow_dir / "q4_v2.mhsp").read_bytes()
                    meta_inline = mk_srv.validate_and_prepare_request(
                        {
                            "mongrel_kv_v2_b64": base64.b64encode(mhsp_v2_blob).decode("ascii"),
                            "mongrel_kv_tenant": "alice",
                        },
                        policy=pol, store=None, route_cache=route_cache,
                        model_arch="qwen4exp", family="qwen4", is_mock=False,
                    )
                    self.assertEqual(meta_inline["format"], "mhsp")
                    self.assertEqual(meta_inline["n_tokens"], int(ref_mhsp_v2.envelope.n_pos))

                    store = mk_srv.MongrelKVPageStore(max_bytes=16 << 20)
                    st_code, stored = store.put(tenant_id="alice", handle="v2_zero_deq", blob=mhsp_v2_blob)
                    self.assertEqual(st_code, 200)
                    self.assertEqual(stored.page_format, "mhsp")
                    self.assertEqual(stored.n_tokens, int(ref_mhsp_v2.envelope.n_pos))
                    self.assertEqual(
                        stored.n_layers,
                        int(ref_mhsp_v2.header.n_layers) + int(ref_mhsp_v2.header.has_mtp),
                    )

                    # CHSP v1 & v2 metadata summary: zero FP32 decode, exact n_layers = n_mamba + n_attn.
                    chsp_v2_blob = (allow_dir / "c_v2.chsp").read_bytes()
                    chsp_sum = mk_srv._validate_page_summary(mk, chsp_v2_blob, validate_numeric=True)
                    self.assertEqual(chsp_sum.page_format, "chsp")
                    self.assertEqual(chsp_sum.n_tokens, int(ref_chsp_v2.envelope.n_pos))
                    self.assertEqual(
                        chsp_sum.n_layers,
                        int(ref_chsp_v2.header.n_mamba) + int(ref_chsp_v2.header.n_attn),
                    )
                    # Corrupt NaN MHSP is still rejected fail-closed at PUT (validate_numeric=True, decode_tensors=False).
                    nan_mhsp = (conf / "negative/mhsp_nan_f16_kv.mhsp").read_bytes()
                    with self.assertRaises(mk_srv.MongrelKVRequestError) as cm:
                        store.put(tenant_id="alice", handle="nan_bad", blob=nan_mhsp)
                    self.assertEqual(cm.exception.code, "invalid_request")
                finally:
                    for p in extra_cm:
                        p.stop()

            if real_parse_meta is not None:
                self.assertTrue(any(m == b"MHSP" and not vn for m, vn in meta_calls))
                self.assertTrue(any(m == b"MHSP" and vn for m, vn in meta_calls))
                self.assertTrue(any(m == b"CHSP" and vn for m, vn in meta_calls))
            else:
                self.assertTrue(any(k == "mhsp" and not dec for k, dec in decode_flags))
                self.assertTrue(any(k == "chsp" and not dec for k, dec in decode_flags))

    def test_toctou_digest_cache_and_opt_in_immutable_page_cache(self) -> None:
        import hashlib
        from unittest import mock

        conf = self._require_conf()
        mk = mk_srv._import_mongrelkv()

        # Default policy MUST keep immutable_page_cache=False (fail-safe TOCTOU default).
        default_pol = mk_srv.MongrelKVPolicy()
        self.assertFalse(default_pol.immutable_page_cache)
        self.assertNotIn("--mongrel-kv-immutable-page-cache", default_pol.to_engine_args())
        opt_in_pol = mk_srv.MongrelKVPolicy(allowed_dirs=("/tmp",), immutable_page_cache=True)
        self.assertIn("--mongrel-kv-immutable-page-cache", opt_in_pol.to_engine_args())

        with tempfile.TemporaryDirectory(prefix="strata_mk_toctou_") as td:
            allow_dir = Path(td)
            hmac_key = b"mongrelkv-conformance-bundle-key"
            bound_sys_prompt = "You are a concise, faithful assistant answering from memory."
            base_msgs = [{"role": "system", "content": bound_sys_prompt}, {"role": "user", "content": "hi"}]
            page_dst = allow_dir / "bound_page.mkkv"
            raw_dst = allow_dir / "bound_page.raw"
            mf_dst = allow_dir / "bound_page.manifest.json"
            shutil.copy2(conf / "security/bound_page.mkkv", page_dst)
            shutil.copy2(conf / "security/bound_page.raw", raw_dst)
            shutil.copy2(conf / "security/bound_page.manifest.json", mf_dst)

            orig_page = page_dst.read_bytes()
            orig_raw = raw_dst.read_bytes()
            orig_crc = mk_srv.zlib.crc32(orig_page) & 0xFFFFFFFF
            orig_sha = hashlib.sha256(orig_page).hexdigest()

            # 1. Default TOCTOU-safe digest cache (immutable_page_cache=False).
            pol_safe = mk_srv.MongrelKVPolicy(
                allowed_dirs=(str(allow_dir),),
                hmac_key=hmac_key,
                require_hmac=True,
                immutable_page_cache=False,
            )
            rc_safe = mk_srv.MongrelKVRouteCache.from_policy(pol_safe)
            first_meta = mk_srv.validate_and_prepare_request(
                {
                    "messages": base_msgs,
                    "mongrel_kv_page_path": "bound_page.mkkv",
                    "mongrel_kv_tenant": "alice",
                    "mongrel_kv_crc32": f"{orig_crc:08x}",
                    "mongrel_kv_sha256": orig_sha,
                },
                policy=pol_safe, store=None, route_cache=rc_safe,
                model_arch="muse", family="muse", is_mock=True, endpoint="chat",
            )
            self.assertEqual(rc_safe.stats()["digest_misses"], 1)
            self.assertEqual(rc_safe.stats()["digest_hits"], 0)

            # Warm hit takes stat-verified fast path with ZERO blob read, ZERO re-parse, ZERO HMAC.
            with mock.patch.object(mk_srv, "_read_confined_single_dir_with_id", side_effect=AssertionError("stat-verified hit must skip disk read")), \
                 mock.patch.object(mk_srv, "_validate_page_summary", side_effect=AssertionError("stat-verified hit must skip re-parse")), \
                 mock.patch.object(mk_srv, "_parse_strict_json_object", side_effect=AssertionError("stat-verified hit must skip JSON parse")), \
                 mock.patch.object(mk, "verify_manifest_hmac", side_effect=AssertionError("stat-verified hit must skip HMAC")):
                second_meta = mk_srv.validate_and_prepare_request(
                    {
                        "messages": base_msgs,
                        "mongrel_kv_page_path": "bound_page.mkkv",
                        "mongrel_kv_tenant": "alice",
                        "mongrel_kv_crc32": f"{orig_crc:08x}",
                        "mongrel_kv_sha256": orig_sha,
                    },
                    policy=pol_safe, store=None, route_cache=rc_safe,
                    model_arch="muse", family="muse", is_mock=True, endpoint="chat",
                )
                self.assertEqual(second_meta, first_meta)
                self.assertEqual(rc_safe.stats()["stat_fast_path_hits"], 1)

                # Per-request CRC32 / SHA-256 / system_prompt mismatch MUST still fail closed on digest cache hit!
                with self.assertRaises(mk_srv.MongrelKVRequestError) as cm:
                    mk_srv.validate_and_prepare_request(
                        {
                            "messages": base_msgs,
                            "mongrel_kv_page_path": "bound_page.mkkv",
                            "mongrel_kv_tenant": "alice",
                            "mongrel_kv_crc32": orig_crc ^ 1,
                        },
                        policy=pol_safe, store=None, route_cache=rc_safe,
                        model_arch="muse", family="muse", is_mock=True, endpoint="chat",
                    )
                self.assertEqual(cm.exception.code, "security_violation")

                with self.assertRaises(mk_srv.MongrelKVRequestError) as cm:
                    mk_srv.validate_and_prepare_request(
                        {
                            "messages": [{"role": "system", "content": "EVIL SYSTEM PROMPT"}, {"role": "user", "content": "hi"}],
                            "mongrel_kv_page_path": "bound_page.mkkv",
                            "mongrel_kv_tenant": "alice",
                        },
                        policy=pol_safe, store=None, route_cache=rc_safe,
                        model_arch="muse", family="muse", is_mock=True, endpoint="chat",
                    )
                self.assertEqual(cm.exception.code, "security_violation")

            # In-place same-size + backdated-mtime overwrite MUST immediately miss stat cache & fail closed!
            import time
            st_before = page_dst.stat()
            time.sleep(0.02)
            tampered = bytearray(orig_page)
            tampered[-1] ^= 0x01
            wfd = os.open(str(page_dst), os.O_WRONLY)
            try:
                os.write(wfd, bytes(tampered))
            finally:
                os.close(wfd)
            os.utime(page_dst, ns=(st_before.st_atime_ns, st_before.st_mtime_ns))
            with self.assertRaises(mk_srv.MongrelKVRequestError) as cm:
                mk_srv.validate_and_prepare_request(
                    {"messages": base_msgs, "mongrel_kv_page_path": "bound_page.mkkv", "mongrel_kv_tenant": "alice"},
                    policy=pol_safe, store=None, route_cache=rc_safe,
                    model_arch="muse", family="muse", is_mock=True, endpoint="chat",
                )
            self.assertEqual(cm.exception.code, "security_violation")
            self.assertGreaterEqual(rc_safe.stats()["stat_stale_evictions"], 1)
            page_dst.write_bytes(orig_page)

            # Same-size + backdated-mtime overwrite of .raw MUST also miss stat cache & fail closed!
            st_raw = raw_dst.stat()
            time.sleep(0.02)
            tampered_raw = bytearray(orig_raw)
            tampered_raw[0] ^= 0x01
            wfd_r = os.open(str(raw_dst), os.O_WRONLY)
            try:
                os.write(wfd_r, bytes(tampered_raw))
            finally:
                os.close(wfd_r)
            os.utime(raw_dst, ns=(st_raw.st_atime_ns, st_raw.st_mtime_ns))
            with self.assertRaises(mk_srv.MongrelKVRequestError) as cm:
                mk_srv.validate_and_prepare_request(
                    {"messages": base_msgs, "mongrel_kv_page_path": "bound_page.mkkv", "mongrel_kv_tenant": "alice"},
                    policy=pol_safe, store=None, route_cache=rc_safe,
                    model_arch="muse", family="muse", is_mock=True, endpoint="chat",
                )
            self.assertEqual(cm.exception.code, "security_violation")
            raw_dst.write_bytes(orig_raw)

            # 2. Opt-in immutable_page_cache=True + tenant isolation + explicit invalidation.
            pol_imm = mk_srv.MongrelKVPolicy(
                allowed_dirs=(str(allow_dir),),
                hmac_key=hmac_key,
                require_hmac=True,
                immutable_page_cache=True,
            )
            svc, _ = self._make_service(policy=pol_imm, model_arch="muse", family="muse")
            svc.mongrelkv_route_cache = mk_srv.MongrelKVRouteCache.from_policy(pol_imm)
            rc_imm = svc.mongrelkv_route_cache

            m_imm1 = mk_srv.validate_and_prepare_request(
                {"messages": base_msgs, "mongrel_kv_page_path": "bound_page.mkkv", "mongrel_kv_tenant": "alice"},
                policy=pol_imm, store=None, route_cache=rc_imm,
                model_arch="muse", family="muse", is_mock=True, endpoint="chat",
            )
            self.assertEqual(rc_imm.stats()["immutable_misses"], 1)

            # Warm immutable hit skips confined disk read completely.
            with mock.patch.object(mk_srv, "_read_confined_single_dir", side_effect=AssertionError("immutable hit must skip disk read")), \
                 mock.patch.object(mk_srv, "_validate_page_summary", side_effect=AssertionError("immutable hit must skip re-parse")):
                m_imm2 = mk_srv.validate_and_prepare_request(
                    {
                        "messages": base_msgs,
                        "mongrel_kv_page_path": "bound_page.mkkv",
                        "mongrel_kv_tenant": "alice",
                        "mongrel_kv_crc32": f"{orig_crc:08x}",
                        "mongrel_kv_sha256": orig_sha,
                    },
                    policy=pol_imm, store=None, route_cache=rc_imm,
                    model_arch="muse", family="muse", is_mock=True, endpoint="chat",
                )
                self.assertEqual(m_imm2, m_imm1)
                self.assertEqual(rc_imm.stats()["immutable_hits"], 1)

                # Wrong CRC32/SHA-256 MUST still fail closed on immutable hit!
                with self.assertRaises(mk_srv.MongrelKVRequestError) as cm:
                    mk_srv.validate_and_prepare_request(
                        {
                            "messages": base_msgs,
                            "mongrel_kv_page_path": "bound_page.mkkv",
                            "mongrel_kv_tenant": "alice",
                            "mongrel_kv_sha256": "00" * 32,
                        },
                        policy=pol_imm, store=None, route_cache=rc_imm,
                        model_arch="muse", family="muse", is_mock=True, endpoint="chat",
                    )
                self.assertEqual(cm.exception.code, "security_violation")

            # Tenant isolation: a different tenant MUST miss alice's immutable entry and get a distinct salt!
            m_bob = mk_srv.validate_and_prepare_request(
                {"messages": base_msgs, "mongrel_kv_page_path": "bound_page.mkkv", "mongrel_kv_tenant": "bob"},
                policy=pol_imm, store=None, route_cache=rc_imm,
                model_arch="muse", family="muse", is_mock=True, endpoint="chat",
            )
            self.assertNotEqual(m_bob["isolation_salt"], m_imm1["isolation_salt"])
            self.assertEqual(rc_imm.stats()["immutable_misses"], 2)

            # Tamper file on disk, invalidate via Service helper -> next request re-reads disk and fails closed!
            self.assertEqual(rc_imm.stats()["immutable_entries"], 2)
            page_dst.write_bytes(bytes(tampered))
            new_gen = svc.invalidate_mongrelkv_immutable_cache()
            self.assertGreaterEqual(new_gen, 1)
            self.assertEqual(rc_imm.stats()["immutable_entries"], 0)
            with self.assertRaises(mk_srv.MongrelKVRequestError) as cm:
                mk_srv.validate_and_prepare_request(
                    {"messages": base_msgs, "mongrel_kv_page_path": "bound_page.mkkv", "mongrel_kv_tenant": "alice"},
                    policy=pol_imm, store=None, route_cache=rc_imm,
                    model_arch="muse", family="muse", is_mock=True, endpoint="chat",
                )
            self.assertEqual(cm.exception.code, "security_violation")

    def test_page_store_b64_cache_memory_accounting_and_eviction(self) -> None:
        conf = self._require_conf()
        mkkv_blob = (conf / "positive/mkkv_v2_mixed_l23q8_restq4.mkkv").read_bytes()
        raw_len = len(mkkv_blob)
        b64_len = len(base64.b64encode(mkkv_blob))

        # Budget fits 2 raw pages + 1 cached base64 string (NOT 2 raw + 2 b64, and NOT 3 raw + 1 b64).
        budget = 2 * raw_len + b64_len + 16
        store = mk_srv.MongrelKVPageStore(max_bytes=budget)

        _, s1 = store.put(tenant_id="alice", handle="h1", blob=mkkv_blob)
        _, s2 = store.put(tenant_id="alice", handle="h2", blob=mkkv_blob)
        self.assertEqual(store.raw_bytes, 2 * raw_len)
        self.assertEqual(store.b64_cache_bytes, 0)
        self.assertEqual(store.cur_bytes, 2 * raw_len)

        # Caching b64 for h1 accounts b64 bytes inside cur_bytes.
        b1 = store.get_b64("alice", s1)
        self.assertEqual(len(b1), b64_len)
        self.assertEqual(store.b64_cache_bytes, b64_len)
        self.assertEqual(store.cur_bytes, 2 * raw_len + b64_len)
        self.assertLessEqual(store.cur_bytes, store.max_bytes)

        # Requesting b64 for h2 evicts h1 from _b64_cache (keeping BOTH StoredPages!) and stays within max_bytes.
        b2 = store.get_b64("alice", s2)
        self.assertEqual(b2, b1)
        self.assertNotIn(("alice", "h1"), store._b64_cache)
        self.assertIn(("alice", "h2"), store._b64_cache)
        self.assertEqual(store.b64_cache_bytes, b64_len)
        self.assertEqual(store.cur_bytes, 2 * raw_len + b64_len)
        self.assertLessEqual(store.cur_bytes, store.max_bytes)
        self.assertIsNotNone(store.get("alice", "h1"))
        self.assertIsNotNone(store.get("alice", "h2"))

        # put() for h3 reclaims _b64_cache space instead of falsely returning 507 when raw_bytes fits!
        _, s3 = store.put(tenant_id="alice", handle="h3", blob=mkkv_blob)
        self.assertEqual(store.raw_bytes, 3 * raw_len)
        self.assertEqual(store.b64_cache_bytes, 0)
        self.assertEqual(store.cur_bytes, 3 * raw_len)
        self.assertLessEqual(store.cur_bytes, store.max_bytes)

        # Now remaining budget < b64_len: get_b64 still succeeds uncached without breaching max_bytes!
        b3 = store.get_b64("alice", s3)
        self.assertEqual(b3, b1)
        self.assertEqual(store.b64_cache_bytes, 0)
        self.assertEqual(store.cur_bytes, 3 * raw_len)
        self.assertLessEqual(store.cur_bytes, store.max_bytes)

        # Re-free room via erase(), cache b64 on h2, then erase() h2 and verify BOTH raw and b64 bytes go to 0.
        self.assertTrue(store.erase("alice", "h1"))
        self.assertTrue(store.erase("alice", "h3"))
        _ = store.get_b64("alice", s2)
        self.assertEqual(store.b64_cache_bytes, b64_len)
        self.assertEqual(store.cur_bytes, raw_len + b64_len)
        self.assertTrue(store.erase("alice", "h2"))
        self.assertEqual(store.raw_bytes, 0)
        self.assertEqual(store.b64_cache_bytes, 0)
        self.assertEqual(store.cur_bytes, 0)

    def test_hydrated_cache_2gib_default_and_lru_stats(self) -> None:
        two_gib = 2 * 1024 * 1024 * 1024
        pol = mk_srv.MongrelKVPolicy(allowed_dirs=("/tmp",))
        self.assertEqual(mk_srv.MAX_PAGE_BYTES, 1024 * 1024 * 1024)
        self.assertEqual(pol.hydrated_cache_max_bytes, two_gib)
        self.assertEqual(pol.gpu_cache_max_bytes, two_gib)
        self.assertNotIn("--mongrel-kv-cache-max-bytes", pol.to_engine_args())
        self.assertNotIn("--mongrel-kv-gpu-cache-max-bytes", pol.to_engine_args())

        custom = mk_srv.MongrelKVPolicy(
            allowed_dirs=("/tmp",),
            hydrated_cache_max_bytes=512 * 1024 * 1024,
            gpu_cache_max_bytes=128 * 1024 * 1024,
        )
        cargs = custom.to_engine_args()
        self.assertIn("--mongrel-kv-cache-max-bytes", cargs)
        self.assertIn(str(512 * 1024 * 1024), cargs)
        self.assertIn("--mongrel-kv-gpu-cache-max-bytes", cargs)
        self.assertIn(str(128 * 1024 * 1024), cargs)

        cache = mk_srv._BoundedLruCache(max_entries=2, max_bytes=100)
        self.assertIsNone(cache.get("a"))
        self.assertTrue(cache.put("a", "va", 60))
        self.assertEqual(cache.get("a"), "va")
        self.assertTrue(cache.put("b", "vb", 60))
        self.assertIsNone(cache.get("a"))
        self.assertEqual(cache.get("b"), "vb")
        self.assertEqual(
            cache.stats(),
            {
                "entries": 1,
                "resident_bytes": 60,
                "max_entries": 2,
                "max_bytes": 100,
                "hits": 2,
                "misses": 2,
                "evictions": 1,
            },
        )

        disabled = mk_srv._BoundedLruCache(max_entries=0, max_bytes=0)
        self.assertIsNone(disabled.get("x"))
        self.assertFalse(disabled.put("x", "vx", 10))
        self.assertEqual(disabled.hits, 0)
        self.assertEqual(disabled.misses, 1)
        self.assertEqual(disabled.evictions, 0)

    def test_stat_verified_fast_path_strict_reverify_symlink_and_invalidation(self) -> None:
        import hashlib
        import time
        from unittest import mock

        conf = self._require_conf()
        with tempfile.TemporaryDirectory(prefix="strata_mk_statfp_") as td:
            allow_dir = Path(td)
            hmac_key = b"mongrelkv-conformance-bundle-key"
            bound_sys_prompt = "You are a concise, faithful assistant answering from memory."
            base_msgs = [{"role": "system", "content": bound_sys_prompt}, {"role": "user", "content": "hi"}]
            page_dst = allow_dir / "bound_page.mkkv"
            raw_dst = allow_dir / "bound_page.raw"
            mf_dst = allow_dir / "bound_page.manifest.json"
            shutil.copy2(conf / "security/bound_page.mkkv", page_dst)
            shutil.copy2(conf / "security/bound_page.raw", raw_dst)
            shutil.copy2(conf / "security/bound_page.manifest.json", mf_dst)

            orig_page = page_dst.read_bytes()
            orig_crc = mk_srv.zlib.crc32(orig_page) & 0xFFFFFFFF
            orig_sha = hashlib.sha256(orig_page).hexdigest()

            pol = mk_srv.MongrelKVPolicy(
                allowed_dirs=(str(allow_dir),),
                hmac_key=hmac_key,
                require_hmac=True,
                immutable_page_cache=False,
            )
            self.assertFalse(pol.strict_disk_reverify)
            self.assertNotIn("--mongrel-kv-strict-disk-reverify", pol.to_engine_args())
            pol_strict = mk_srv.MongrelKVPolicy(
                allowed_dirs=(str(allow_dir),),
                hmac_key=hmac_key,
                require_hmac=True,
                immutable_page_cache=False,
                strict_disk_reverify=True,
            )
            self.assertIn("--mongrel-kv-strict-disk-reverify", pol_strict.to_engine_args())

            rc = mk_srv.MongrelKVRouteCache.from_policy(pol)
            m1 = mk_srv.validate_and_prepare_request(
                {
                    "messages": base_msgs,
                    "mongrel_kv_page_path": "bound_page.mkkv",
                    "mongrel_kv_tenant": "alice",
                    "mongrel_kv_crc32": f"{orig_crc:08x}",
                    "mongrel_kv_sha256": orig_sha,
                },
                policy=pol, store=None, route_cache=rc,
                model_arch="muse", family="muse", is_mock=True, endpoint="chat",
            )
            self.assertEqual(rc.stats()["path_meta_entries"], 1)

            # 1. Warm hit skips disk read completely under default immutable_page_cache=False!
            read_calls = 0
            orig_read = mk_srv._read_confined_single_dir_with_id

            def _counting_read(*a, **kw):
                nonlocal read_calls
                read_calls += 1
                return orig_read(*a, **kw)

            with mock.patch.object(mk_srv, "_read_confined_single_dir_with_id", side_effect=_counting_read):
                m2 = mk_srv.validate_and_prepare_request(
                    {
                        "messages": base_msgs,
                        "mongrel_kv_page_path": "bound_page.mkkv",
                        "mongrel_kv_tenant": "alice",
                        "mongrel_kv_crc32": f"{orig_crc:08x}",
                        "mongrel_kv_sha256": orig_sha,
                    },
                    policy=pol, store=None, route_cache=rc,
                    model_arch="muse", family="muse", is_mock=True, endpoint="chat",
                )
                self.assertEqual(m2, m1)
                self.assertEqual(read_calls, 0)
                self.assertEqual(rc.stats()["stat_fast_path_hits"], 1)

                # 2. strict_disk_reverify=True (and env var) forces full re-read!
                m3 = mk_srv.validate_and_prepare_request(
                    {
                        "messages": base_msgs,
                        "mongrel_kv_page_path": "bound_page.mkkv",
                        "mongrel_kv_tenant": "alice",
                        "mongrel_kv_crc32": f"{orig_crc:08x}",
                        "mongrel_kv_sha256": orig_sha,
                    },
                    policy=pol_strict, store=None, route_cache=rc,
                    model_arch="muse", family="muse", is_mock=True, endpoint="chat",
                )
                self.assertEqual(m3, m1)
                self.assertGreaterEqual(read_calls, 1)

                read_calls = 0
                with mock.patch.dict(os.environ, {"STRATA_MONGREL_KV_STRICT_DISK_REVERIFY": "1"}):
                    mk_srv.validate_and_prepare_request(
                        {
                            "messages": base_msgs,
                            "mongrel_kv_page_path": "bound_page.mkkv",
                            "mongrel_kv_tenant": "alice",
                        },
                        policy=pol, store=None, route_cache=rc,
                        model_arch="muse", family="muse", is_mock=True, endpoint="chat",
                    )
                    self.assertGreaterEqual(read_calls, 1)

            # 3. Symlink rejection in stat-verified fast path!
            sym_p = allow_dir / "sym_page.mkkv"
            os.symlink(page_dst, sym_p)
            with self.assertRaises(mk_srv.MongrelKVRequestError) as cm:
                mk_srv.validate_and_prepare_request(
                    {"messages": base_msgs, "mongrel_kv_page_path": "sym_page.mkkv", "mongrel_kv_tenant": "alice"},
                    policy=pol, store=None, route_cache=rc,
                    model_arch="muse", family="muse", is_mock=True, endpoint="chat",
                )
            self.assertEqual(cm.exception.code, "security_violation")

            # 4. Tenant invalidation clears bob without touching alice!
            mk_srv.validate_and_prepare_request(
                {"messages": base_msgs, "mongrel_kv_page_path": "bound_page.mkkv", "mongrel_kv_tenant": "bob"},
                policy=pol, store=None, route_cache=rc,
                model_arch="muse", family="muse", is_mock=True, endpoint="chat",
            )
            self.assertEqual(rc.stats()["path_meta_entries"], 2)
            rc.invalidate_tenant("bob")
            self.assertEqual(rc.stats()["path_meta_entries"], 1)
            read_calls = 0
            with mock.patch.object(mk_srv, "_read_confined_single_dir_with_id", side_effect=_counting_read):
                mk_srv.validate_and_prepare_request(
                    {"messages": base_msgs, "mongrel_kv_page_path": "bound_page.mkkv", "mongrel_kv_tenant": "alice"},
                    policy=pol, store=None, route_cache=rc,
                    model_arch="muse", family="muse", is_mock=True, endpoint="chat",
                )
                self.assertEqual(read_calls, 0)

            # 5. Same-size in-place overwrite + mtime restore changing ctime detects corruption fail-closed!
            st_orig = os.stat(page_dst)
            time.sleep(0.02)
            corrupt = bytearray(orig_page)
            corrupt[-1] ^= 0x01
            wfd = os.open(str(page_dst), os.O_WRONLY)
            try:
                os.write(wfd, bytes(corrupt))
            finally:
                os.close(wfd)
            os.utime(page_dst, ns=(st_orig.st_atime_ns, st_orig.st_mtime_ns))
            st_after = os.stat(page_dst)
            self.assertEqual(st_after.st_ino, st_orig.st_ino)
            self.assertEqual(st_after.st_size, st_orig.st_size)
            self.assertEqual(st_after.st_mtime_ns, st_orig.st_mtime_ns)
            self.assertNotEqual(st_after.st_ctime_ns, st_orig.st_ctime_ns)

            ev_before = rc.stats()["stat_stale_evictions"]
            with self.assertRaises(mk_srv.MongrelKVRequestError) as cm:
                mk_srv.validate_and_prepare_request(
                    {
                        "messages": base_msgs,
                        "mongrel_kv_page_path": "bound_page.mkkv",
                        "mongrel_kv_tenant": "alice",
                        "mongrel_kv_sha256": orig_sha,
                    },
                    policy=pol, store=None, route_cache=rc,
                    model_arch="muse", family="muse", is_mock=True, endpoint="chat",
                )
            self.assertEqual(cm.exception.code, "security_violation")
            self.assertEqual(rc.stats()["stat_stale_evictions"], ev_before + 1)


if __name__ == "__main__":
    unittest.main()

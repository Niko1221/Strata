"""The signed feed and its checks: a bad signature, a bad hash and a downgrade are all refused, and the choice of engine package
follows the hardware. No network and no engine here (the end-to-end flow is test_updater.py)."""

import base64
import datetime as dt
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from strata_control import feed as feedmod, signing, transfer
from tests.terminal import update_fixture as fx

SEED1 = bytes.fromhex("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60")
PUB1 = bytes.fromhex("d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a")
SIG1 = bytes.fromhex("e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e065224901555fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b")
SEED2 = bytes.fromhex("4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb")
PUB2 = bytes.fromhex("3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c")
SIG2 = bytes.fromhex("92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00")


class Ed25519(unittest.TestCase):
    def test_rfc8032_vectors(self):
        self.assertEqual(signing.public_from_seed(SEED1), PUB1)
        self.assertEqual(signing.sign_raw(SEED1, b""), SIG1)
        self.assertTrue(signing.verify_raw(PUB1, b"", SIG1))
        self.assertEqual(signing.public_from_seed(SEED2), PUB2)
        self.assertEqual(signing.sign_raw(SEED2, b"\x72"), SIG2)
        self.assertTrue(signing.verify_raw(PUB2, b"\x72", SIG2))

    def test_tampering_is_refused(self):
        self.assertFalse(signing.verify_raw(PUB2, b"\x73", SIG2))
        self.assertFalse(signing.verify_raw(PUB1, b"\x72", SIG2))
        bad = bytearray(SIG2)
        bad[10] ^= 1
        self.assertFalse(signing.verify_raw(PUB2, b"\x72", bytes(bad)))
        self.assertFalse(signing.verify_raw(PUB2, b"\x72", SIG2[:63]))
        high_s = SIG2[:32] + (int.from_bytes(SIG2[32:], "little") + signing._L).to_bytes(32, "little")
        self.assertFalse(signing.verify_raw(PUB2, b"\x72", high_s), "a non-canonical s must be refused")

    def test_documents_and_key_ids(self):
        key = signing.generate_key()
        trusted = fx.trusted_of(key)
        signature = signing.sign_bytes(key, b"hello")
        self.assertEqual(signing.verify_bytes(trusted, b"hello", signature), key["key_id"])
        with self.assertRaises(signing.SignatureError):
            signing.verify_bytes(trusted, b"hellO", signature)
        other = signing.generate_key()
        with self.assertRaisesRegex(signing.SignatureError, "does not trust"):
            signing.verify_bytes(fx.trusted_of(other), b"hello", signature)
        entry = signing.public_part(key)
        entry["key_id"] = "0" * 16
        with self.assertRaises(signing.SignatureError):
            signing.parse_public(entry)

    def test_minisign_app_signature(self):
        public, secret = fx.minisign_pair()
        blob = os.urandom(5000)
        sig = fx.minisign_sign(blob, secret)
        signing.minisign_verify(public, sig, [blob[:1000], blob[1000:]])
        with self.assertRaises(signing.SignatureError):
            signing.minisign_verify(public, sig, [blob + b"x"])
        other_public, _ = fx.minisign_pair()
        with self.assertRaisesRegex(signing.SignatureError, "different key"):
            signing.minisign_verify(other_public, sig, [blob])
        text = base64.b64decode(sig).decode().replace("timestamp:1", "timestamp:2")
        with self.assertRaisesRegex(signing.SignatureError, "comment was changed"):
            signing.minisign_verify(public, base64.b64encode(text.encode()).decode(), [blob])


def entry(version="0.1.46", backend="cuda", variant="cuda13", archs=("sm_86", "compute_89"), driver="580.65", **extra):
    base = {"version": version, "platform": "linux-x86_64", "backend": backend, "variant": variant, "archs": list(archs),
            "min_driver": {"nvidia": driver} if backend == "cuda" else {}, "min_runtime": None, "build_id": f"b-{version}-{variant}",
            "format": "tar.gz", "url": f"engine/e-{version}-{variant}.tar.gz", "size": 1000, "sha256": "a" * 64,
            "manifest_sha256": "b" * 64, "installed_bytes": 2000, "notes": ""}
    base.update(extra)
    return base


def document(**over):
    doc = {"schema_version": 1, "feed": "strata-updates", "channel": "stable", "sequence": 5,
           "generated_at": "2026-10-15T00:00:00Z", "expires_at": None, "engine": {"packages": [entry()]}}
    doc.update(over)
    return doc


def signed(doc, key):
    payload = (json.dumps(doc, indent=1, sort_keys=True) + "\n").encode()
    return payload, json.dumps(signing.sign_bytes(key, payload)).encode()


class FeedChecks(unittest.TestCase):
    def setUp(self):
        self.key = signing.generate_key()
        self.trusted = fx.trusted_of(self.key)

    def load(self, payload, sig, **guards):
        return feedmod.verify_and_parse(payload, sig, source="/feeds/strata-feed.json", trusted=self.trusted, **guards)

    def test_a_good_feed_loads(self):
        feed = self.load(*signed(document(), self.key))
        self.assertEqual((feed.sequence, feed.channel, feed.key_id), (5, "stable", self.key["key_id"]))
        self.assertEqual(feed.engine[0].label, "0.1.46 linux-x86_64-cuda-cuda13")

    def test_a_bad_signature_is_refused(self):
        payload, sig = signed(document(), self.key)
        forged = json.loads(sig)
        raw = bytearray(base64.b64decode(forged["value"]))
        raw[3] ^= 0x40
        forged["value"] = base64.b64encode(bytes(raw)).decode()
        with self.assertRaisesRegex(feedmod.FeedError, "not trusted"):
            self.load(payload, json.dumps(forged).encode())

    def test_a_feed_changed_after_signing_is_refused(self):
        payload, sig = signed(document(), self.key)
        with self.assertRaisesRegex(feedmod.FeedError, "does not match the signed content"):
            self.load(payload.replace(b'"sequence": 5', b'"sequence": 6'), sig)

    def test_a_feed_signed_by_an_unknown_key_is_refused(self):
        payload, sig = signed(document(), signing.generate_key())
        with self.assertRaisesRegex(feedmod.FeedError, "does not trust"):
            self.load(payload, sig)

    def test_no_trusted_keys_means_no_update(self):
        payload, sig = signed(document(), self.key)
        with self.assertRaisesRegex(feedmod.FeedError, "trusts no update key"):
            feedmod.verify_and_parse(payload, sig, source="x/strata-feed.json", trusted={})

    def test_an_older_feed_is_a_downgrade(self):
        payload, sig = signed(document(sequence=4), self.key)
        with self.assertRaises(feedmod.FeedDowngrade):
            self.load(payload, sig, last_sequence=5)
        self.assertEqual(self.load(*signed(document(sequence=5), self.key), last_sequence=5).sequence, 5)
        self.assertEqual(self.load(*signed(document(sequence=9), self.key), last_sequence=5).sequence, 9)

    def test_an_expired_feed_and_another_channel_are_refused(self):
        payload, sig = signed(document(expires_at="2026-01-01T00:00:00Z"), self.key)
        with self.assertRaisesRegex(feedmod.FeedError, "expired"):
            self.load(payload, sig, now=dt.datetime(2026, 10, 15, tzinfo=dt.timezone.utc))
        with self.assertRaisesRegex(feedmod.FeedError, "channel"):
            self.load(*signed(document(channel="beta"), self.key), channel="stable")

    def test_malformed_entries_are_errors_not_defaults(self):
        for change in ({"sha256": "nothex"}, {"size": 0}, {"version": "latest"}, {"archs": []}, {"manifest_sha256": None}, {"size": True}):
            with self.subTest(change=change):
                with self.assertRaises(feedmod.FeedError):
                    self.load(*signed(document(engine={"packages": [entry(**change)]}), self.key))
        for change in ({"format": "rar"}, {"platform": "plan9"}, {"backend": "tpu"}):       # a kind this Control does not know: left out with a line, not an error (0.1.53)
            with self.subTest(unknown=change):
                feed = self.load(*signed(document(engine={"packages": [entry(), entry(**change, url="other.tar.gz")]}), self.key))
                self.assertEqual(len(feed.engine), 1)
                self.assertEqual(len(feed.skipped), 1)
        with self.assertRaisesRegex(feedmod.FeedError, "twice"):
            self.load(*signed(document(engine={"packages": [entry(), entry()]}), self.key))
        with self.assertRaises(feedmod.FeedError):
            self.load(b"not json", signed(document(), self.key)[1])

    def test_versions_are_strict_and_ordered(self):
        self.assertLess(feedmod.version_key("0.1.9"), feedmod.version_key("0.1.10"))
        self.assertLess(feedmod.version_key("0.1.45"), feedmod.version_key("0.1.45.1"))
        with self.assertRaises(feedmod.FeedError):
            feedmod.version_key("0.1.x")


class Selection(unittest.TestCase):
    HW = {"platform": "linux-x86_64", "backend": "cuda", "runtime": "0.1.45", "nvidia_driver": "615.71", "cuda_archs": ["sm_86"], "gfx": []}

    def pick(self, packages, **hw):
        parsed = [feedmod._engine_package(p) for p in packages]
        return feedmod.select_engine(parsed, {**self.HW, **hw})

    def test_cuda_13_when_the_driver_is_new_enough_else_12(self):
        both = [entry(variant="cuda12", driver="575.51", archs=("sm_60", "sm_86", "compute_89")), entry(variant="cuda13")]
        self.assertEqual(self.pick(both)[0].variant, "cuda13")
        old = self.pick(both, nvidia_driver="576.02")
        self.assertEqual(old[0].variant, "cuda12")
        self.assertTrue(any("580.65" in r for r in old[1]))
        self.assertIsNone(self.pick(both, nvidia_driver="500.00")[0])

    def test_an_update_keeps_the_cuda_build_that_runs_here(self):                       # #3835
        both = [entry(variant="cuda12", driver="575.51", archs=("sm_60", "sm_61", "sm_86", "compute_89")), entry(variant="cuda13")]
        two_cards = {"cuda_archs": ["sm_61", "sm_86"], "nvidia_driver": "615.71"}
        picked, said = self.pick(both, **two_cards)
        self.assertEqual(picked.variant, "cuda12")                                     # nothing installed and no card named for the model: the build with code for EVERY card (#8520; it was cuda13, which cannot start on the sm_61 card)
        self.assertTrue(any("no code for sm_61" in r for r in said), said)
        kept, reasons = self.pick(both, installed_variant="cuda12", **two_cards)
        self.assertEqual(kept.variant, "cuda12")
        self.assertTrue(any("is kept" in r for r in reasons))
        only13 = [entry(variant="cuda13")]
        self.assertEqual(self.pick(only13, installed_variant="cuda12")[0].variant, "cuda13")   # the feed has no 12: the best fit

    def test_an_update_never_switches_the_variant_of_strata_that_is_installed(self):
        # the fork's engine (q4u32) must not be replaced by an upstream build by an update that only
        # meant to bring a newer version of the same thing
        q4u32 = [entry(flavor="q4u32", version="0.1.60")]
        upstream = [entry(version="0.1.63")]
        self.assertEqual(self.pick(q4u32)[0].flavor, "q4u32")                       # nothing installed: as offered
        kept, reasons = self.pick(upstream, installed_flavor="q4u32")
        self.assertIsNone(kept, "the q4u32 build is kept")
        self.assertTrue(any("never switches the variant" in r for r in reasons), reasons)
        # a newer build of the SAME variant is taken
        both = [entry(flavor="q4u32", version="0.1.60"), entry(flavor="q4u32", version="0.1.62")]
        same, reasons = self.pick(both, installed_flavor="q4u32")
        self.assertEqual(same.version, "0.1.62")
        # the feed has no build of the same variant at that version: the installed one stays
        mixed = [entry(flavor="q4u32", version="0.1.60"), entry(version="0.1.62")]
        same, reasons = self.pick(mixed, installed_flavor="q4u32")
        self.assertEqual(same.version, "0.1.60")
        self.assertTrue(any("is kept" in r for r in reasons), reasons)
    def test_a_pc_with_a_v100_and_an_rtx_3070_gets_the_build_that_runs_on_both(self):             # #8520, #8209
        feed = [entry(variant="cuda12", driver="575.51", archs=("sm_60", "sm_61", "sm_70", "sm_86", "compute_89")), entry(variant="cuda13", archs=("sm_75", "sm_80", "sm_86", "sm_120"))]
        two = {"cuda_archs": ["sm_70", "sm_86"], "nvidia_driver": "580.196"}
        picked, said = self.pick(feed, **two)
        self.assertEqual(picked.variant, "cuda12")
        self.assertTrue(any("cuda13 build has no code for sm_70" in r for r in said), said)
        # the V100 alone, and the other order of the feed: the same
        self.assertEqual(self.pick(feed, cuda_archs=["sm_70"], nvidia_driver="580.196")[0].variant, "cuda12")
        self.assertEqual(self.pick(list(reversed(feed)), **two)[0].variant, "cuda12")
        # the card that CUDA 13 does hold: as before, CUDA 13 (the newer driver's build)
        self.assertEqual(self.pick(feed, cuda_archs=["sm_86"], nvidia_driver="580.196")[0].variant, "cuda13")
        self.assertEqual(self.pick(feed, cuda_archs=["sm_86", "sm_120"], nvidia_driver="580.196")[0].variant, "cuda13")
        # no card list: nothing is judged, as before
        self.assertEqual(self.pick(feed, cuda_archs=[], nvidia_driver="580.196")[0].variant, "cuda13")
        # a newer version still wins over a build that covers more cards
        newer = [entry("0.1.47", variant="cuda13", archs=("sm_75", "sm_86", "sm_120")), *[dict(f, version="0.1.46") for f in feed[:1]]]
        self.assertEqual(self.pick(newer, **two)[0].version, "0.1.47")
        # when neither build holds code for every card, the choice is the one it was: the newer driver's build, which holds more of the cards
        neither = [entry(variant="cuda12", driver="575.51", archs=("sm_60", "sm_61", "sm_86")), entry(variant="cuda13")]
        self.assertEqual(self.pick(neither, cuda_archs=["sm_61", "sm_75", "sm_86"], nvidia_driver="580.196")[0].variant, "cuda13")

    def test_the_cards_that_run_the_model_decide_when_they_are_known(self):                   # #8520: the rule of the owner (2026-12-07)
        cuda12 = entry(variant="cuda12", driver="575.51", archs=("sm_60", "sm_61", "sm_70", "sm_86", "sm_120", "compute_89"))
        cuda13 = entry(variant="cuda13", archs=("sm_75", "sm_80", "sm_86", "sm_120"))
        feed = [cuda12, cuda13]
        pc = {"nvidia_driver": "590.10"}                                   # a V100 (card 0) and a Blackwell card (card 1)
        # the model's cards are not known: every card counts, so the build with code for all of them
        self.assertEqual(self.pick(feed, cuda_archs=["sm_70", "sm_120"], **pc)[0].variant, "cuda12")
        # the model runs on the Blackwell card and the V100 sits idle: CUDA 13
        picked, said = self.pick(feed, cuda_archs=["sm_120"], cuda_devices=[1], **pc)
        self.assertEqual(picked.variant, "cuda13")
        self.assertFalse(any("no code for" in r for r in said), said)
        # the model runs on the V100, alone or in a layer split with the Blackwell card: CUDA 12
        self.assertEqual(self.pick(feed, cuda_archs=["sm_70"], cuda_devices=[0], **pc)[0].variant, "cuda12")
        split, said = self.pick(feed, cuda_archs=["sm_70", "sm_120"], cuda_devices=[0, 1], **pc)
        self.assertEqual(split.variant, "cuda12")
        self.assertTrue(any("no code for sm_70" in r and "the model runs on" in r for r in said), said)

    def test_the_cards_come_from_the_installed_models_run_config(self):
        import json
        import tempfile
        from pathlib import Path
        from unittest import mock
        from strata_control import engine_component as ec, updater
        with tempfile.TemporaryDirectory() as d:
            cfg = Path(d) / "strata-model.json"
            cfg.write_text(json.dumps({"gpu": [1]}), encoding="utf-8")
            patches = (mock.patch.object(ec, "detect_backend", lambda environ=None: ("cuda", "test")), mock.patch.object(ec, "gpu_makes_present", return_value={"cuda"}),
                       mock.patch.object(ec, "runtime_version", return_value=None), mock.patch.object(ec, "nvidia_driver_version", return_value="590.10"),
                       mock.patch.object(ec, "cuda_archs_present", return_value=["sm_70", "sm_120"]))
            for p in patches:
                p.start()
                self.addCleanup(p.stop)
            with mock.patch.object(updater, "discover_run_config", return_value=cfg):
                hw = updater.detect_hardware({})
                self.assertEqual((hw["cuda_archs"], hw["cuda_devices"]), (["sm_120"], [1]))
                cfg.write_text(json.dumps({"gpu": [0, 1]}), encoding="utf-8")
                self.assertEqual(updater.detect_hardware({})["cuda_archs"], ["sm_70", "sm_120"])
                cfg.write_text(json.dumps({"model_name": "x"}), encoding="utf-8")                  # names no card: every card counts
                hw = updater.detect_hardware({})
                self.assertEqual(hw["cuda_archs"], ["sm_70", "sm_120"])
                self.assertNotIn("cuda_devices", hw)
            with mock.patch.object(updater, "discover_run_config", return_value=None):             # no model installed yet: every card counts
                self.assertEqual(updater.detect_hardware({})["cuda_archs"], ["sm_70", "sm_120"])
            with mock.patch.object(ec, "cuda_archs_present", return_value=["sm_86"]), mock.patch.object(updater, "discover_run_config", side_effect=AssertionError("one card: nothing to narrow")):
                self.assertEqual(updater.detect_hardware({})["cuda_archs"], ["sm_86"])

    def test_the_kept_cuda_12_build_moves_to_13_once_every_card_has_code_in_it(self):
        # the first install got CUDA 12 (an old driver); the driver is new now and CUDA 13 holds code for every card of this PC: the update gives it
        both = [entry(variant="cuda12", driver="575.51", archs=("sm_60", "sm_61", "sm_86", "compute_89")), entry(variant="cuda13")]
        one_card = {"cuda_archs": ["sm_86"], "nvidia_driver": "615.71"}
        picked, _reasons = self.pick(both, installed_variant="cuda12", **one_card)
        self.assertEqual(picked.variant, "cuda13")
        picked, reasons = self.pick(both, installed_variant="cuda12", cuda_archs=["sm_61", "sm_86"], nvidia_driver="615.71")
        self.assertEqual(picked.variant, "cuda12", "a card CUDA 13 has no code for keeps the build that runs there (#3835)")
        self.assertTrue(any("is kept" in r for r in reasons))
        picked, _reasons = self.pick(both, installed_variant="cuda12", cuda_archs=[], nvidia_driver="615.71")
        self.assertEqual(picked.variant, "cuda12", "no card list: nothing is judged, the installed build is kept")

    def test_the_newest_version_wins_and_the_card_must_be_covered(self):
        newer = [entry("0.1.45"), entry("0.1.46")]
        self.assertEqual(self.pick(newer)[0].version, "0.1.46")
        pascal = self.pick([entry(archs=("sm_75", "sm_86", "compute_86"))], cuda_archs=["sm_61"])
        self.assertIsNone(pascal[0])
        self.assertIn("this PC's GPU is sm_61", pascal[1][0])
        self.assertIsNotNone(self.pick([entry(archs=("sm_75", "compute_75"))], cuda_archs=["sm_120"])[0], "PTX covers a newer card")

    def test_hip_by_gfx_sycl_and_metal_by_platform(self):
        hip = [entry(backend="hip", variant="", archs=("gfx1200", "gfx1201"))]
        self.assertIsNotNone(self.pick(hip, backend="hip", gfx=["gfx1201"])[0])
        self.assertIsNone(self.pick(hip, backend="hip", gfx=["gfx1100"])[0])
        self.assertIsNotNone(self.pick(hip, backend="hip", gfx=[])[0], "an unreadable gfx is not a refusal")
        self.assertIsNone(self.pick(hip, backend="cuda")[0], "a HIP package is not offered to an NVIDIA PC")
        sycl = [entry(backend="sycl", variant="", archs=("intel-arc",))]
        self.assertIsNotNone(self.pick(sycl, backend="sycl")[0])
        metal = dict(entry(backend="metal", variant="", archs=("apple-gpu",)), platform="macos-arm64")
        self.assertIsNone(self.pick([metal])[0], "wrong platform")
        self.assertIsNotNone(self.pick([metal], platform="macos-arm64", backend="metal")[0])

    def test_min_runtime(self):
        got = self.pick([entry(min_runtime="0.1.50")])
        self.assertIsNone(got[0])
        self.assertIn("needs control 0.1.50", got[1][0])


class References(unittest.TestCase):
    def test_references_stay_inside_the_feed(self):
        base = "http://127.0.0.1:9/feed/"
        self.assertEqual(transfer.resolve_ref(base, "engine/a.tar.gz"), "http://127.0.0.1:9/feed/engine/a.tar.gz")
        for bad in ("../x", "/etc/passwd", "a/../../b", "file:///etc/passwd", "ftp://example.com/x", "a\\b", "http://example.com/x"):
            with self.subTest(bad=bad), self.assertRaises(transfer.TransferError):
                transfer.resolve_ref(base, bad)
        self.assertEqual(transfer.resolve_ref("https://example.com/f/", "https://cdn.example.com/x"), "https://cdn.example.com/x")

    def test_a_local_feed_cannot_name_a_remote_address(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(transfer.TransferError):
                transfer.resolve_ref(folder, "https://evil.example.com/x")
            with self.assertRaises(transfer.TransferError):
                transfer.resolve_ref(folder, "../outside")
            self.assertTrue(transfer.resolve_ref(folder, "engine/a").startswith(str(Path(folder).resolve())))


class Downloads(unittest.TestCase):
    def test_a_partial_file_resumes_and_a_bad_hash_is_deleted(self):
        import hashlib
        with tempfile.TemporaryDirectory() as folder:
            data = os.urandom(300_000)
            source = Path(folder) / "a.bin"
            source.write_bytes(data)
            partial = Path(folder) / "x.part"
            partial.write_bytes(data[:100_000])
            seen = []
            done = transfer.download(str(source), partial, size=len(data), sha256=hashlib.sha256(data).hexdigest(),
                                     progress=lambda d, t: seen.append(d))
            self.assertEqual(done.read_bytes(), data)
            self.assertEqual(seen[0] > 100_000, True, "it continued from the partial file instead of starting over")
            partial.write_bytes(data[:50_000])
            with self.assertRaises(transfer.ChecksumMismatch):
                transfer.download(str(source), partial, size=len(data), sha256="0" * 64)
            self.assertFalse(partial.exists(), "bytes that fail the signed hash are not kept")
            partial.write_bytes(b"x" * (len(data) + 5))
            transfer.download(str(source), partial, size=len(data), sha256=hashlib.sha256(data).hexdigest())
            self.assertEqual(partial.read_bytes(), data, "an oversized stale partial is discarded, not appended to")


class FeedTool(unittest.TestCase):
    """The owner's release tool: keys are made outside git, never printed, never overwritten; what it writes verifies."""

    def test_keygen_refuses_a_git_checkout_and_an_existing_key_and_never_prints_the_secret(self):
        import contextlib
        import io
        from feed_tool import keygen, main
        with tempfile.TemporaryDirectory() as folder:
            repo = Path(folder) / "checkout"
            (repo / ".git").mkdir(parents=True)
            with self.assertRaises(SystemExit):
                keygen(repo / "keys")
            keys = Path(folder) / "keys"
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                main(["keygen", "--out", str(keys)])
            secret = json.loads((keys / "feed-key.json").read_text())
            self.assertNotIn(secret["seed"], out.getvalue())
            self.assertIn(secret["key_id"], out.getvalue())
            public = json.loads((keys / "feed-key.pub.json").read_text())
            self.assertNotIn("seed", json.dumps(public))
            self.assertEqual(public["keys"][0]["key_id"], secret["key_id"])
            with self.assertRaises(SystemExit):
                keygen(keys)
            if os.name != "nt":
                self.assertEqual((keys / "feed-key.json").stat().st_mode & 0o077, 0, "the secret is readable by its owner only")
            self.assertTrue(json.loads((keys / "feed-key.json").read_text())["seed"])

    def test_a_feed_the_tool_writes_verifies_with_the_public_file_and_a_changed_byte_does_not(self):
        import contextlib
        import io
        from feed_tool import build_feed, keygen, main
        with tempfile.TemporaryDirectory() as folder:
            keygen(Path(folder) / "keys")
            key = json.loads((Path(folder) / "keys" / "feed-key.json").read_text())
            release = Path(folder) / "release"
            build_feed(release, key=key, sequence=3)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                main(["verify-feed", str(release), "--pub", str(Path(folder) / "keys" / "feed-key.pub.json")])
            self.assertIn("sequence 3", out.getvalue())
            feed = release / "strata-feed.json"
            feed.write_bytes(feed.read_bytes().replace(b'"sequence": 3', b'"sequence": 4'))
            with self.assertRaises(feedmod.FeedError):
                main(["verify-feed", str(release), "--pub", str(Path(folder) / "keys" / "feed-key.pub.json")])


class DeepSeekEnginePackages(FeedChecks):
    """The ``dsv41`` feed member stays in the feed, frozen, for Strata 0.2.13 and earlier (their DeepSeek engine); this Control runs no
    DeepSeek model and does not read it (strata_control/retired.py)."""

    def test_the_member_is_ignored_and_is_never_an_engine_package(self):
        ds = entry(version="0.1.49", variant="cuda13", url="dsv41/strata-dsv41-0.1.49-linux-x86_64-cuda-cuda13.tar.gz")
        feed = self.load(*signed(document(dsv41={"packages": [ds]}), self.key))
        self.assertFalse(hasattr(feed, "dsv41"))
        self.assertEqual([p.version for p in feed.engine], ["0.1.46"], "a DeepSeek package is not an engine package")
        self.assertEqual(feed.skipped, ())

class AppPlatform(unittest.TestCase):
    """`feed_tool.py set-app-platform`: the signed Mac archive goes into the Tauri updater json, and only if it verifies."""

    def setUp(self):
        import io
        import tarfile
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.public, self.secret = fx.minisign_pair()
        self.archive = self.root / "Strata.app.tar.gz"
        with tarfile.open(self.archive, "w:gz") as tar:
            for name, data in (("Strata.app/Contents/Info.plist", b"<plist/>"), ("Strata.app/Contents/MacOS/strata-desktop", b"bin")):
                info = tarfile.TarInfo(name)
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
        self.sig = self.root / "Strata.app.tar.gz.sig"
        self.sig.write_text(fx.minisign_sign(self.archive.read_bytes(), self.secret) + "\n")
        self.app_json = self.root / "latest.json"

    def run_tool(self, **extra):
        from feed_tool import set_app_platform
        args = dict(target="darwin-aarch64", archive=self.archive, signature_file=self.sig, url="https://example.invalid/Strata.app.tar.gz",
                    version="0.2.0", pubkey=self.public)
        args.update(extra)
        return set_app_platform(self.app_json, **args)

    def test_a_signed_mac_archive_is_added_with_its_hash_and_size(self):
        import hashlib
        entry = self.run_tool()
        document = json.loads(self.app_json.read_text())
        self.assertEqual(document["version"], "0.2.0")
        self.assertEqual(document["platforms"]["darwin-aarch64"], entry)
        self.assertEqual(entry["sha256"], hashlib.sha256(self.archive.read_bytes()).hexdigest())
        self.assertEqual(entry["size"], self.archive.stat().st_size)
        self.assertEqual(entry["signature"], self.sig.read_text().strip())

    def test_the_result_is_a_feed_app_member_control_accepts(self):
        from feed_tool import build_feed, keygen
        self.run_tool()
        keygen(self.root / "keys")
        key = json.loads((self.root / "keys" / "feed-key.json").read_text())
        document = build_feed(self.root / "release", key=key, sequence=1, app_json=self.app_json)
        self.assertIn("darwin-aarch64", document["app"]["platforms"])
        self.assertTrue((self.root / "release" / "app" / "latest.json").exists())

    def test_a_second_platform_is_added_beside_the_first(self):
        self.run_tool()
        self.run_tool(target="windows-x86_64")
        self.assertEqual(sorted(json.loads(self.app_json.read_text())["platforms"]), ["darwin-aarch64", "windows-x86_64"])

    def test_a_signature_of_a_different_file_is_refused_and_nothing_is_written(self):
        """What `tauri build` left behind (the unsigned app) signs different bytes than the notarised archive we upload."""
        self.archive.write_bytes(self.archive.read_bytes() + b"x")
        with self.assertRaises(SystemExit) as caught:
            self.run_tool()
        self.assertIn("does not verify", str(caught.exception))
        self.assertFalse(self.app_json.exists())

    def test_a_signature_from_another_key_is_refused(self):
        other_public, _ = fx.minisign_pair()
        with self.assertRaises(SystemExit):
            self.run_tool(pubkey=other_public)

    def test_a_mac_archive_must_hold_the_app_at_its_root(self):
        import io
        import tarfile
        with tarfile.open(self.archive, "w:gz") as tar:
            info = tarfile.TarInfo("build/Strata.app/Contents/Info.plist")
            info.size = 1
            tar.addfile(info, io.BytesIO(b"x"))
        self.sig.write_text(fx.minisign_sign(self.archive.read_bytes(), self.secret))
        with self.assertRaises(SystemExit) as caught:
            self.run_tool()
        self.assertIn("root", str(caught.exception))

    def test_the_default_key_is_the_one_in_tauri_conf(self):
        from feed_tool import _default_app_pubkey
        self.assertEqual(_default_app_pubkey(), json.loads((fx.ROOT.parent / "app" / "desktop" / "src-tauri" / "tauri.conf.json").read_text())["plugins"]["updater"]["pubkey"])

    def test_a_version_mismatch_is_refused(self):
        self.run_tool()
        with self.assertRaises(SystemExit):
            self.run_tool(version="0.2.1")


if __name__ == "__main__":
    unittest.main()

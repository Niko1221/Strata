"""#3722: HTTPS downloads check the server against the operating system's certificates (strata-fetch; the Python that is left: truststore, then
certifi), and a certificate that still fails gives a plain explanation, never the raw error text and never a way to skip the check."""

import shutil
import ssl
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from strata_control import fetch, tls  # noqa: E402
from tests.terminal.test_net_rule import ok_body, refused_port, untrusted  # noqa: E402


class Install(unittest.TestCase):
    def setUp(self):
        self.mode = tls.mode
        self.context = ssl._create_default_https_context
        tls.mode = None
        self.addCleanup(self.restore)

    def restore(self):
        tls.mode = self.mode
        ssl._create_default_https_context = self.context

    def test_truststore_is_used_when_present(self):
        fake = types.SimpleNamespace(calls=0)
        fake.inject_into_ssl = lambda: setattr(fake, "calls", fake.calls + 1)
        with mock.patch.dict(sys.modules, {"truststore": fake}):
            self.assertEqual(tls.install(), "truststore")
            self.assertEqual(tls.install(), "truststore")          # again: nothing more happens
        self.assertEqual(fake.calls, 1)

    def test_certifi_is_the_fallback_when_truststore_is_missing(self):
        seen = {}
        fake_certifi = types.SimpleNamespace(where=lambda: "bundle.pem")
        with mock.patch.dict(sys.modules, {"truststore": None, "certifi": fake_certifi}), \
                mock.patch.object(ssl, "create_default_context", lambda cafile=None, **k: seen.setdefault("cafile", cafile)):
            self.assertEqual(tls.install(), "certifi")
            ssl._create_default_https_context()
        self.assertEqual(seen["cafile"], "bundle.pem")

    def test_python_default_stays_when_neither_exists(self):
        with mock.patch.dict(sys.modules, {"truststore": None, "certifi": None}):
            self.assertEqual(tls.install(), "default")
        self.assertIs(ssl._create_default_https_context, self.context)

    def test_the_pins_name_truststore_in_requirements_and_every_lock(self):
        self.assertIn("truststore==", (ROOT / "requirements.txt").read_text())
        for lock in (ROOT.parent / "tools" / "packaging" / "locks").glob("runtime-*-cp312.txt"):
            text = lock.read_text()
            self.assertRegex(text, r"truststore==\S+ \\r?\n\s+--hash=sha256:[0-9a-f]{64}", lock.name)
            self.assertIn("certifi==", text)                       # the fallback stays


class Plain(unittest.TestCase):
    def test_the_message_is_plain_and_never_offers_to_skip_the_check(self):
        text = tls.explain("github.com")
        for word in ("github.com", "antivirus", "proxy", "date and time", "Windows Update"):
            self.assertIn(word, text)
        for raw in ("urlopen", "CERTIFICATE_VERIFY_FAILED", "_ssl.c", "issuer"):
            self.assertNotIn(raw, text)
        self.assertRegex(text, r"will not skip the check")
        self.assertNotRegex(text.lower(), r"verify\s*=\s*false|insecure|disable (the )?verification|turn off (the )?(certificate|verification)")


@unittest.skipUnless(shutil.which("openssl"), "needs openssl to make a certificate")
class RefusedCertificate(unittest.TestCase):
    """A server whose certificate is not trusted (strata-fetch checks it against the system's store): the plain problem, never the raw text."""

    def setUp(self):
        self.srv = untrusted(ok_body(b"{}"))
        self.addCleanup(self.srv.close)
        self.url = f"https://127.0.0.1:{self.srv.port}/strata-feed.json"
        fetch.GIVEN_UP.clear()

    def test_setup_raises_the_plain_problem(self):
        import setup
        with mock.patch.object(setup.acquisition, "require", lambda *a, **k: None):
            with self.assertRaises(tls.CertificateProblem) as cm:
                setup._request(self.url)
        self.assertIn(f"127.0.0.1:{self.srv.port}", str(cm.exception))
        self.assertNotIn("UnknownIssuer", str(cm.exception))

    def test_setup_leaves_other_errors_alone(self):
        import setup
        with mock.patch.object(setup.acquisition, "require", lambda *a, **k: None):
            with self.assertRaises(fetch.NetFailure):
                setup._request(f"http://127.0.0.1:{refused_port()}/x")

    def test_the_update_reader_gives_the_plain_message(self):
        from strata_control import transfer
        with self.assertRaises(transfer.TransferError) as cm:
            transfer.read_small(self.url)
        self.assertIn("antivirus", str(cm.exception))
        self.assertNotIn("UnknownIssuer", str(cm.exception))


if __name__ == "__main__":
    unittest.main()

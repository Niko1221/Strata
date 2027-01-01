"""The served web UI accepts an explicitly supplied fragment key and removes it from the address."""
import json
from pathlib import Path
import shutil
import subprocess
import unittest

APP = Path(__file__).with_name("web") / "app.js"


@unittest.skipUnless(shutil.which("node"), "node is not installed")
class WebFragmentKey(unittest.TestCase):
    def run_fragment(self, hash_value):
        src = APP.read_text(encoding="utf-8")
        normalize = src[src.index("function normalizeApiKey"):src.index("let apiKey =")]
        try:
            start = src.index("function acceptApiKeyFragment()")
        except ValueError:
            self.fail("acceptApiKeyFragment is missing")
        end = src.index("\n}\n", start) + 3
        fragment = src[start:end]
        js = f"""
let cleared = null;
let stored = null;
const location = {{hash: {json.dumps(hash_value)}, pathname: "/", search: ""}};
const history = {{replaceState(...args) {{ cleared = args[2]; }}}};
const field = {{value: ""}};
const $ = (id) => field;
let apiKey = "";
const store = {{set(k, v) {{ stored = [k, v]; }}}};
{normalize}
function saveApiKey() {{ apiKey = normalizeApiKey(field.value); store.set("apikey", apiKey); }}
{fragment}
acceptApiKeyFragment();
console.log(JSON.stringify({{apiKey, cleared, stored, field: field.value}}));
"""
        result = subprocess.run(["node", "-e", js], capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)

    def test_encoded_fragment_key_is_accepted_and_removed(self):
        got = self.run_fragment("#key=Bearer%20sk-strata-test")
        self.assertEqual(got, {
            "apiKey": "sk-strata-test",
            "cleared": "/",
            "stored": ["apikey", "sk-strata-test"],
            "field": "sk-strata-test",
        })


if __name__ == "__main__":
    unittest.main()

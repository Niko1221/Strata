"""The proxy's metadata tags are removed from message text before the prompt is rendered (prompt-cache resets)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from serve.frontend import strip_proxy_markers  # noqa: E402

TAG = '<acp tokens="16" type="tool:bash" time="2026-10-30 09:02:11">m00175</acp>'


def test_tag_removed_from_assistant_text():
    msgs = [{"role": "assistant", "content": f"Hi\n{TAG}\nthere"}]
    assert strip_proxy_markers(msgs)[0]["content"] == "Hi\nthere"


def test_no_tag_returns_same_objects():
    msgs = [{"role": "user", "content": "plain"}]
    assert strip_proxy_markers(msgs) is msgs

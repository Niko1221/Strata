from types import SimpleNamespace

import pytest

from strata_cli import update_cmd as cmd
from strata_control import engine_component as engine, feed, updater


OLD = "https://github.com/Niko1221/Strata/releases/latest/download/"
NEW = "https://github.com/zapabob/Strata/releases"


def test_release_link():
    assert engine.RELEASES_URL == NEW


@pytest.mark.parametrize("name", [feed.FEED_NAME, feed.AARCH64_FEED_NAME])
def test_routes(monkeypatch, tmp_path, name):
    monkeypatch.delenv(cmd.ENV_FEED, raising=False)
    monkeypatch.setattr(feed, "feed_name", lambda: name)
    state = {"source": OLD + name}
    monkeypatch.setattr(updater, "State", lambda root: SimpleNamespace(data={"feed": state}))
    args = SimpleNamespace(feed=None)
    assert cmd._feed_source(args, tmp_path) == NEW + "/latest/download/" + name
    assert state["source"] == OLD + name
    state["source"] += "?channel=custom"
    assert cmd._feed_source(args, tmp_path) == state["source"]
    monkeypatch.setenv(cmd.ENV_FEED, OLD + name)
    assert cmd._feed_source(args, tmp_path) == OLD + name
    args.feed = "https://mirror.example/custom.json"
    assert cmd._feed_source(args, tmp_path) == args.feed


def test_unsigned_component_refused(tmp_path):
    with pytest.raises(engine.IntegrityProblem):
        engine.verify_signature(engine.EngineComponent("test", "1", "linux", "cpu", "test", (), tmp_path),
                                {"STRATA_REQUIRE_SIGNED_COMPONENTS": "1"})

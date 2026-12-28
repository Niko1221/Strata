"""serve/test_web_sampling.py - the web page sends no sampling of its own until the user changes it (0.1.45, #2685).

The page used to send temperature 0.6 / top_p 0.95 / top_k 20 with every request, so the server's model-card defaults
(thinking 1.0, not thinking 0.7 + presence penalty) never applied to it.  Pins, with node, the page's own functions:
untouched (the shown defaults, or the old stored 0.6) sends nothing, a changed value is sent whole, 0 is greedy.
Skipped without node.

    python -m unittest serve.test_web_sampling -v
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import unittest
from pathlib import Path

APP = Path(__file__).resolve().parent / "web" / "app.js"


def slice_between(src: str, start: str, end: str) -> str:
    a = src.index(start)
    return src[a:src.index(end, a)]


@unittest.skipUnless(shutil.which("node"), "node is not installed")
class WebSampling(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        src = APP.read_text(encoding="utf-8")
        cls.page = "\n".join((
            slice_between(src, "const store =", "// #10010"),
            slice_between(src, "const unknownModel =", "// the texts that depend"),
            slice_between(src, "async function loadHealth()", "// ------------------------------------------------------------------ Monitor"),
            slice_between(src, "const DEFAULTS", "let messages ="),
            slice_between(src, "let drawerVersion =", "function cycleFocus("),
            slice_between(src, "const checked =", '$("scrim").onclick'),
            slice_between(src, "const readingFiles =", "// #5508: Stop stays"),
            "function request(finishing = false) {",
            slice_between(src, "  const body = {model: health.model, messages: finishing", "  const cacheKey = qwen4CacheKey"),
            "  return body;\n}",
        ))

    def run_page(self, checks, stored=None):
        # A new page gets only the serialized storage of its predecessor. Run the real
        # radio, Reset, Apply, close, /health and /settings handlers, including their async tails.
        js = r"""
const assert = require("node:assert/strict");
function page(seed) {
  let raw = JSON.stringify(seed), next, retry, posts = [], connections = 0;
  const localStorage = {
    getItem: k => k === "strata.sampling" ? raw ?? null : null,
    setItem(k, v) { assert.equal(k, "strata.sampling"); raw = v; },
  };
  const els = {};
  const $ = id => els[id] ??= {
    children: [], dataset: {}, attrs: {}, value: "", classList: {toggle() {}},
    getAttribute(k) { return this.attrs[k]; }, setAttribute(k, v) { this.attrs[k] = String(v); },
    focus() {}, querySelector() { return {}; }, querySelectorAll() { return []; }, reportValidity() { return true; },
  };
  $("scrim").hidden = true;
  const buttons = $("s-thinking").children = ["none", "low", "medium", "high", "max"].map(v => {
    const b = $("radio-" + v);
    b.dataset.v = v;
    b.setAttribute("role", "radio");
    return b;
  });
  const document = {querySelector: () => ({}), querySelectorAll: sel => sel === ".seg button" ? buttons : []};
  let healthEpoch = 0, mcpVersion = 0, healthRetry, mcpRetry, mcpInfo = {}, engineName = "";
  let pending, busy, panel, lastMetrics, expertReady, requestedView, imageMode, chatsLoading, authBlocked, tab;
  const attachments = [], m = {}, apiMessages = () => [], finishMessages = () => ["finish"];
  const tr = (_, fallback) => fallback, noop = () => {}, headers = noop, timeStr = noop;
  const renderMcp = noop, renderEmptyChat = noop, fitHeader = noop, setImageMode = noop, loadMcp = noop;
  const StrataExperts = {init: noop}, connectExperts = () => connections++, setBusy = noop, toast = noop;
  const clearTimeout = () => { retry = undefined; }, setTimeout = fn => (retry = fn);
  const metadata = async endpoint => endpoint === "settings"
    ? {ok:true, json:async () => ({shared:sharedOn})} : {ok:!!next, json:async () => next};
  const fetch = async (url, opts) => {
    posts.push([url, opts.method, JSON.parse(opts.body)]);
    return {ok:true, json:async () => ({shared:!!posts.at(-1)[2].defaults})};
  };
""" + self.page + r"""
  return {
    $, posts, request, shared: () => sharedDefaults(settings), saved: () => raw && JSON.parse(raw),
    async open() { $("sampling-btn").onclick(); await new Promise(resolve => setImmediate(resolve)); },
    close: () => $("drawer-close").onclick(), reset: () => $("s-reset").onclick(),
    apply: () => $("s-apply").onclick(), disconnect: resetModelInfo, send,
    async fail() { next = null; await loadHealth(); assert.equal(retry, loadHealth); },
    async load(family) {
      const before = connections;
      next = {model: family || "qwen", family};
      await (retry || loadHealth)();
      assert.equal(retry, undefined, "unexpected /health retry");
      assert.equal(connections, before + 1);
    },
    async change(family) { resetModelInfo(); await this.load(family); },
    pick(v) {
      const target = buttons.find(b => b.dataset.v === v && !b.hidden);
      assert.ok(target && !$("s-thinking").inert);
      $("s-thinking").onclick({target});
    },
    check(radio, effort = radio, shared = effort) {
      assert.equal(segValue("s-thinking"), radio);
      assert.deepEqual(buttons.filter(b => !b.hidden && b.tabIndex === 0).map(b => b.dataset.v), [radio]);
      assert.equal(request().reasoning_effort, effort);
      assert.equal(sharedDefaults(settings).reasoning_effort, shared);
    },
    visible: () => buttons.filter(b => !b.hidden).map(b => b.dataset.v),
  };
}
(async () => {
  const p = page(""" + json.dumps(stored) + ");\n" + checks + """
})().catch(e => {console.error(e); process.exitCode = 1;});
"""
        out = subprocess.run(["node", "-"], input=js, capture_output=True, encoding="utf-8", timeout=30)
        self.assertEqual(out.returncode, 0, out.stderr)
        return json.loads(out.stdout) if out.stdout else None

    def sampling(self, **kw):
        return self.run_page("""
await p.load(null);
const {model, messages, stream, reasoning_effort, ...sampling} = p.request();
console.log(JSON.stringify([sampling, p.shared()]));
""", {"samplingVersion": 1, **kw})

    def test_untouched_sends_nothing(self):
        body, shared = self.sampling(temperature=1.0)
        self.assertEqual(body, {})
        self.assertEqual(shared, {"reasoning_effort": "high"})

    def test_changed_values_are_sent_whole(self):
        body, shared = self.sampling(temperature=0.3)
        self.assertEqual(body, {"temperature": 0.3, "top_p": 0.95, "top_k": 20})
        self.assertEqual(shared["temperature"], 0.3)
        body, _ = self.sampling(top_k=40)
        self.assertEqual(body, {"temperature": 1.0, "top_p": 0.95, "top_k": 40})
        body, _ = self.sampling(temperature=0.6, top_p=0.9)
        self.assertEqual(body["temperature"], 0.6)
        body, _ = self.sampling(temperature=0.6)  # explicit user choice of 0.6 is preserved
        self.assertEqual(body, {"temperature": 0.6, "top_p": 0.95, "top_k": 20})

    def test_zero_is_greedy(self):
        body, shared = self.sampling(temperature=0)
        self.assertEqual(body, {"temperature": 0})
        self.assertEqual(shared["temperature"], 0)

    def test_the_old_default_is_shown_as_the_new_one(self):
        src = APP.read_text(encoding="utf-8")
        self.assertIn("OLD_DEFAULT_TEMPERATURE = 0.6", src)
        self.assertRegex(src, r"if \(!settings\.samplingVersion && \+settings\.temperature === OLD_DEFAULT_TEMPERATURE")
        self.assertIsNone(re.search(r"temperature: 0\.6", src))

    def test_unversioned_sampling_migration(self):
        self.run_page("""
await p.load("muse");
assert.deepEqual(p.shared(), {reasoning_effort:"high"});
assert.ok(!("temperature" in p.request()));
const custom = page({temperature:0.6, top_k:13});
await custom.load("muse");
assert.equal(custom.request().temperature, 0.6);
assert.equal(custom.shared().top_k, 13);
""", {"temperature": 0.6})

    def test_muse_legacy_and_corrupt_storage(self):
        self.run_page("""
for (const [stored, radio] of [
  [{}, "high"], [null, "high"], [42, "high"], ["bad", "high"], [[1], "high"],
  ...["none","off","no_think","low"," low "].map(thinking => [{thinking}, "low"]),
  ...["medium","high"].map(thinking => [{thinking}, thinking]),
  ...["max","xhigh"].map(thinking => [{thinking}, "max"]),
  ...["","   ","bogus",123,[],null].map(thinking => [{thinking}, "high"]),
  [{thinking:"low", museThinking:"   "}, "low"],
  [{thinking:"medium", museThinking:"invalid"}, "medium"],
  [{thinking:"medium", museThinking:" low "}, "low"],
  [{thinking:"high", museThinkingExplicit:true}, "high"],
  [{thinking:"max", museThinkingExplicit:true}, "max"],
]) {
  const tab = page(stored);
  await tab.load("muse");
  await tab.open();
  tab.check(radio, radio === "max" ? "xhigh" : radio);
  assert.deepEqual(tab.saved(), stored);
  await tab.apply();
  assert.ok(!("museThinkingExplicit" in tab.saved()));
}
""")

    def test_muse_max_share_reload_reset_cancel_and_finish(self):
        self.run_page("""
await p.load("muse");
await p.open();
assert.deepEqual(p.visible(), ["low", "medium", "high", "max"]);
p.check("high");
p.pick("max");
assert.equal(p.$("o-thinking").textContent, "maximum");
p.$("s-share").onclick();
await p.apply();
assert.deepEqual(p.posts, [["settings","POST",{defaults:{reasoning_effort:"xhigh"}}]]);
assert.deepEqual(p.request(), {model:"muse", messages:[], stream:true, reasoning_effort:"xhigh"});
assert.deepEqual(p.request(true), {model:"muse", messages:["finish"], stream:true, reasoning_effort:"none", temperature:0.2});
const tab = page(p.saved());
await tab.load("muse");
await tab.open();
tab.check("max", "xhigh");
tab.reset();
tab.check("high", "xhigh");
tab.close();
await tab.open();
tab.check("max", "xhigh");
tab.reset();
await tab.apply();
tab.check("high");
""")

    def test_health_retry_before_and_during_edit(self):
        self.run_page("""
await p.open();
await p.fail();
assert.ok(p.$("s-apply").disabled && p.$("s-reset").disabled && p.$("s-thinking").inert);
p.$("input").value = "draft";
await p.send();
assert.equal(p.$("input").value, "draft");
await p.apply();
assert.equal(p.saved().thinking, "medium");
assert.deepEqual(p.posts, []);
await p.load("muse");
p.check("high");
p.pick("low");
p.disconnect();
await p.fail();
assert.ok(p.$("s-apply").disabled);
p.reset();
await p.apply();
assert.deepEqual(p.saved(), {thinking:"medium", museThinking:"high"});
await p.load("muse");
p.check("low", "high");
assert.ok(!p.$("s-apply").disabled);
await p.apply();
assert.equal(p.saved().museThinking, "low");
assert.equal(p.saved().thinking, "medium");
""", {"thinking": "medium", "museThinking": "high"})

    def test_open_drawer_reloads_destination_not_clamped_radio(self):
        self.run_page("""
await p.open();
await p.load("muse");
p.check("low");
p.pick("max");
await p.change(null);
p.check("medium");
assert.deepEqual(p.visible(), ["none","low","medium","high"]);
await p.change("muse");
p.check("low");
await p.change("hy4");
assert.deepEqual(p.visible(), ["none","high","max"]);
p.check("high");
await p.change("inkling2");
p.check("medium");
await p.apply();
assert.equal(p.saved().thinking, "medium");
""", {"thinking": "medium", "museThinking": "low"})

    def test_applied_efforts_are_independent_in_both_directions(self):
        self.run_page("""
for (const first of ["muse", null]) {
  const tab = page();
  for (const family of [first, first === null ? "muse" : null]) {
    await tab.change(family);
    await tab.open();
    tab.check("high");
    tab.pick(family === "muse" ? "low" : "medium");
    await tab.apply();
  }
  for (const t of [tab, page(tab.saved())]) {
    await t.change("muse");
    await t.open();
    t.check("low");
    t.reset();
    await t.apply();
    await t.change(null);
    await t.open();
    t.check("medium");
    t.reset();
    await t.apply();
    await t.change("muse");
    await t.open();
    t.check("high");
  }
}
""")

    def test_unsaved_family_defaults_in_same_tab_and_after_reload(self):
        self.run_page("""
await p.load("muse");
await p.open();
p.pick("low");
await p.apply();
assert.ok(!("thinking" in p.saved()));
for (const t of [p, page(p.saved())]) {
  await t.open();
  await t.change("inkling2");
  t.check("low");
  t.pick("high");
  t.reset();
  t.check("low");
  await t.change(null);
  t.check("high");
  await t.change("inkling2");
  t.close();
  await t.change("muse");
  await t.open();
  t.check("low");
  await t.apply();
  assert.ok(!("thinking" in t.saved()));
  await t.change(null);
  assert.equal(t.request().reasoning_effort, "high");
}
""")

    def test_reset_clears_shared_override_without_leaking_an_inkling_default(self):
        self.run_page("""
await p.load("inkling2");
await p.open();
p.check("medium");
p.reset();
await p.apply();
p.check("low");
await p.change(null);
await p.open();
p.check("high");
await p.change("muse");
p.check("max", "xhigh");
""", {"thinking": "medium", "museThinking": "max"})

    def test_family_mapping_and_legacy_xhigh(self):
        self.run_page("""
for (const family of [null,"qwen","hy4","inkling2","qwen4","hy4-flash","nemochonk","deepseek41","ling32"]) {
  const tab = page();
  await tab.load(family);
  await tab.open();
  tab.check(family === "inkling2" ? "low" : "high");
  for (const v of tab.visible()) {
    tab.pick(v);
    await tab.apply();
    await tab.open();
    tab.check(v);
  }
}
for (const [family, radio, effort, shared] of [
  ["qwen4","high","xhigh","high"], ["deepseek41","high","xhigh","high"],
  ["hy4-flash","high","xhigh","high"], ["nemochonk","high","xhigh","xhigh"],
  ["hy4","max","max","max"], [null,"high","high","high"], ["inkling2","high","high","high"],
]) {
  const tab = page({thinking:"xhigh"});
  await tab.load(family);
  await tab.open();
  tab.check(radio, effort, shared);
  await tab.apply();
  assert.equal(tab.saved().thinking, "xhigh");
  await tab.open();
  tab.pick("high");
  await tab.apply();
  tab.check("high");
}
""")


if __name__ == "__main__":
    unittest.main()

// The page's Markdown (inline, codeBlock, blocks, markdown in serve/web/app.js), run in Node.
//   node serve/test_web_markdown.js      (serve/test_web_markdown.py runs it too and skips when node is missing)
"use strict";
const assert = require("node:assert/strict");
const fs = require("fs");
const path = require("node:path");
const vm = require("node:vm");

const web = path.join(__dirname, "web");
const app = fs.readFileSync(path.join(web, "app.js"), "utf8");
const slice = (a, b) => app.slice(app.indexOf(a), app.indexOf(b));
const page = vm.createContext({
  esc: (s) => String(s).replace(/[&<>"']/g, (c) => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c])),
  icon: () => "", tr: (k, d) => d, StrataPreview: require(path.join(web, "preview.js")),
});
vm.runInContext(slice("function referenceKey(", "// An ```svg") + slice("function codeBlock(", "// ------------------------------------------------------------------ Chat"), page);
const md = (text) => page.markdown(text);
const code = (text) => [...md(text).matchAll(/<pre[^>]*><code>([\s\S]*?)<\/code><\/pre>/g)].map((m) => m[1]);
const lists = (text) => md(text).match(/<[ou]l[^>]*>/g);

const cases = {
  a_code_block_on_the_list_line() {
    for (const [first, shown] of [["- ```bash", ""], ["1. ```", ""], ["1. Install: ```bash", "Install: "], ["* **Install:** ```", "<strong>Install:</strong> "],
      ["1. 安装：```bash", "安装："], ["- Use `npm`: ```bash", 'Use <code class="inline">npm</code>: ']]) {
      const text = first + "\n   cd app   # go\n     npm i\n   ```\n\nNow **open** it.";
      assert.deepEqual(code(text), ["cd app   # go\n  npm i"], first);
      assert.ok(md(text).includes("<li>" + shown + '<div class="st-code">'), md(text));
      assert.match(md(text), /<\/div><\/li><\/[ou]l><p>Now <strong>open<\/strong> it\.<\/p>$/, first);
    }
    assert.deepEqual(code("1. a\n   - Run: ```sh\n     ls\n     ```\n   - b\n2. c"), ["ls"], "in a list in a list");
    assert.ok(!/<img/.test(md("- ```<img>\n  x\n  ```")));
  },
  backticks_that_open_nothing() {
    for (const text of ["- Type this: ```\n- Write your code\n- Type it again: ```\n\nDone.", "1. Open it with: ```python\n2. Write your code",
      "- wrap code in ```\n  plain", "- a: ```x```\n  b"])
      assert.deepEqual(code(text), [], text);
    assert.deepEqual(code("- Type this: ```\n  then:\n  ```sh\n  ls\n  ```"), ["ls"], "the closing fence of the next block is not this one's");
  },
  numbers_go_on_when_every_item_says_1() {
    assert.deepEqual(lists("1. a\n\n1. b\n\n\n1. c"), ["<ol>", '<ol start="2">', '<ol start="3">']);
    assert.deepEqual(lists("1. a\n\n   ```\n   x\n   ```\n\n1. b"), ["<ol>", '<ol start="2">'], "with a code block in the item");
    assert.deepEqual(lists("1. a\n\n2. b"), ["<ol>", '<ol start="2">']);
    assert.deepEqual(lists("1. a\n2. b\n\n1. c"), ["<ol>", "<ol>"], "a new list");
    assert.deepEqual(lists("1. a\n\n1) b\n2) c"), ["<ol>", "<ol>"], "1) after 1. is another list");
    assert.deepEqual(lists("1. a\n\ntext\n\n1. b"), ["<ol>", "<ol>"], "text between them: a new list");
    assert.deepEqual(lists("1. a\n\n- x\n\n1. b"), ["<ol>", "<ul>", "<ol>"]);
  },
};

for (const [name, run] of Object.entries(cases)) {
  try { run(); console.log("ok " + name); }
  catch (e) { console.log("FAIL " + name + ": " + e.message.split("\n")[0]); process.exitCode = 1; }
}

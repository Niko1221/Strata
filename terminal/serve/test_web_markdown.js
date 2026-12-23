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
vm.runInContext(slice("function inline(s)", "// An ```svg") + slice("function codeBlock(", "// ------------------------------------------------------------------ Chat"), page);
const md = (text) => page.markdown(text);
const code = (text) => [...md(text).matchAll(/<pre><code>([\s\S]*?)<\/code><\/pre>/g)].map((m) => m[1]);
const lists = (text) => md(text).match(/<[ou]l[^>]*>/g);

const cases = {
  indented_fence() {
    assert.deepEqual(code("1. Create:\n\n   ```python\n   def f():\n       return 1\n   ```"), ["def f():\n    return 1"], "the fence's indent goes, the code's stays");
    assert.deepEqual(code("- Run:\n  ```bash\n  cd app   # go\n  npm start\n  ```"), ["cd app   # go\nnpm start"]);
    assert.deepEqual(code("Run:\n ```\nls\n ```"), ["ls"], "a line with less indent than the fence is kept whole");
    assert.deepEqual(code("```md\n    ```\n```"), ["    ```"], "a fence indented 4 more does not close the block");
    assert.deepEqual(code("- Config: ```yaml\na:\n  b: 1\n    c: 2\n```"), ["a:\n  b: 1\n    c: 2"], "code left of its fence keeps its nesting");
    assert.deepEqual(code("   ```python\ndef f():\n  if x:\n\n    return 1\n   ```"), ["def f():\n  if x:\n\n    return 1"]);
    assert.match(md("  ```\n  a\n  ```\nafter"), /<\/div><p>after<\/p>$/);
  },
  markdown_block_holding_an_indented_block() {
    const text = "```markdown\n1. Install:\n   ```bash\n   npm i\n   ```\n2. Run it\n```\nafter";
    assert.deepEqual(code(text), ["1. Install:\n   ```bash\n   npm i\n   ```\n2. Run it"], "a block opened at column 0 closes only there");
    assert.match(md(text), /<\/div><p>after<\/p>$/);
  },
  fence_on_the_list_line() {
    for (const [first, shown] of [["- ```bash", ""], ["1. ```bash", ""], ["1. Install: ```bash", "Install: "], ["* **Install:** ```", "<strong>Install:</strong> "],
      ["1. 安装：```bash", "安装："], ["1. Install ```bash", "Install "], ["- **Install** ```bash", "<strong>Install</strong> "],
      ["- Use `npm`: ```bash", 'Use <code class="inline">npm</code>: ']]) {
      const text = first + "\n   npm i\n   ```\n\nNow **open** it.";
      assert.deepEqual(code(text), [/^[-*]/.test(first) ? " npm i" : "npm i"], first);
      assert.ok(md(text).includes("<li>" + shown + "</li>"), md(text));
      assert.match(md(text), /<\/div><p>Now <strong>open<\/strong> it\.<\/p>$/, first);
    }
    assert.deepEqual(code("- wrap code in ```\nplain"), [], "backticks at the end of a sentence open nothing");
  },
  still_streaming() {
    assert.deepEqual(code("1. a\n\n   ```python\n   def f():\n       ret"), ["def f():\n    ret"]);
  },
  html_in_an_indented_block_stays_text() {
    const html = md("- x:\n  ```<img src=x>\n  <script>alert(1)</script>\n  ```");
    assert.ok(!/<script|<img/.test(html), html);
    assert.ok(html.includes("&lt;script&gt;alert(1)&lt;/script&gt;") && html.includes("&lt;img src=x&gt;"), html);
  },
  numbering_goes_on() {
    assert.deepEqual(lists("1. a\n\n2. b\n\n3. c"), ["<ol>"], "blank lines do not split the list");
    assert.deepEqual(lists("1. a\n\n1. b"), ["<ol>"], "also when every item says 1.");
    assert.deepEqual(lists("1. a\n   - x\n2. b"), ["<ol>", "<ul>", '<ol start="2">']);
    assert.deepEqual(lists("1. a\n\n   ```\n   x\n   ```\n\n2. b"), ["<ol>", '<ol start="2">']);
    assert.deepEqual(lists("4. d\n5. e"), ['<ol start="4">']);
    assert.match(md("1. a\n\ntext"), /<\/ol><p>text<\/p>$/);
  },
};

const name = process.argv[2];
if (name && !cases[name]) throw new Error("unknown test " + name);
for (const [n, fn] of name ? [[name, cases[name]]] : Object.entries(cases)) {
  try { fn(); console.log("ok " + n); }
  catch (e) { console.log("FAIL " + n + ": " + e.message.split("\n")[0]); process.exitCode = 1; }
}

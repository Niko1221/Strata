// The page's Markdown (inline, codeBlock, takeCode, blocks, markdown in serve/web/app.js), run in Node.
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
vm.runInContext(slice("function inline(s", "// An ```svg") + slice("function codeBlock(", "// ------------------------------------------------------------------ Chat"), page);
const md = (text) => page.markdown(text);
const code = (text) => [...md(text).matchAll(/<pre[^>]*><code>([\s\S]*?)<\/code><\/pre>/g)].map((m) => m[1]);
const lists = (text) => md(text).match(/<[ou]l[^>]*>/g);

const cases = {
  indented_fence() {
    assert.deepEqual(code("1. Create:\n\n   ```python\n   def f():\n       return 1\n   ```"), ["def f():\n    return 1"], "the fence's indent goes, the code's stays");
    assert.deepEqual(code("- Run:\n  ```bash\n  cd app   # go\n  npm start\n  ```"), ["cd app   # go\nnpm start"]);
    assert.deepEqual(code("Run:\n ```\nls\n ```"), ["ls"], "a line with less indent than the fence is kept whole");
    assert.deepEqual(code("Run:\n\n    ```sh\n    ls\n    ```\nafter"), ["ls"]);
    assert.deepEqual(code("```md\n    ```\n```"), ["    ```"], "a fence indented 4 more does not close the block");
    assert.deepEqual(code("````md\n```\nx\n```\n````"), ["```\nx\n```"], "a longer fence holds a shorter one");
    assert.deepEqual(code("```js``` is inline\ntext"), []);
    assert.match(md("  ```\n  a\n  ```\nafter"), /<\/div><p>after<\/p>$/);
  },
  code_keeps_its_nesting() {
    const yaml = "- name: x\n  run: y";
    assert.deepEqual(code("10. Add:\n   ```yaml\n   - name: x\n     run: y\n   ```"), [yaml], "a fence left of the item's text");
    assert.deepEqual(code("1. Add:\n\t```make\n\tall:\n\t\tgcc a.c\n\t```"), ["all:\n\tgcc a.c"], "tabs");
    assert.deepEqual(code("- Config: ```yaml\na:\n  b: 1\n    c: 2\n```"), ["a:\n  b: 1\n    c: 2"], "code left of its fence");
    assert.deepEqual(code("   ```python\ndef f():\n  if x:\n\n    return 1\n   ```"), ["def f():\n  if x:\n\n    return 1"]);
    assert.deepEqual(code("1. Run:\n   ```sh\n   cat <<EOF\nhi\nEOF\n   ```\n2. Next"), ["   cat &lt;&lt;EOF\nhi\nEOF"]);
    assert.equal(md("1. Run:\n   ```sh\nls\n```\n2. **Next**").match(/<li>/g).length, 2, "the list goes on after it");
    const deep = Array.from({length: 12}, (_, i) => " ".repeat(2 * i) + "- a").join("\n") + "\n" + " ".repeat(24);
    assert.ok(md(deep + "```sh\n" + " ".repeat(24) + "ls\n" + " ".repeat(24) + "```").includes("<code>ls</code>"), "also below the deepest list level");
  },
  markdown_block_holding_an_indented_block() {
    const text = "1. Install:\n   ```bash\n   npm i\n   ```\n2. Run it";
    assert.deepEqual(code("```markdown\n" + text + "\n```\nafter"), [text], "the inner block's fence does not end the outer one");
    assert.match(md("```markdown\n" + text + "\n```\nafter"), /<\/div><p>after<\/p>$/);
    const line = "- Run: ```sh\n  go\n  ```";
    assert.deepEqual(code("```markdown\n" + line + "\n```\nafter"), [line]);
    assert.deepEqual(code("- ```markdown\n  " + text.replace(/\n/g, "\n  ") + "\n  ```"), [text]);
  },
  a_bare_fence_inside_the_code_does_not_close_it() {
    const doc = 'def add(a, b):\n\t"""\n\tExample:\n\t```\n\tadd(1, 2)\n\t```\n\t"""\n\treturn a + b';
    assert.deepEqual(code("```python\n" + doc + "\n```"), [doc.replace(/"/g, "&quot;")], "a tab counts as 4 columns");
    const readme = "# App\n1. Install:\n   ```\n   npm i\n   ```\n2. Run it";
    assert.deepEqual(code("1. Create README.md:\n\n    ```markdown\n    " + readme.replace(/\n/g, "\n    ") + "\n    ```\n\n2. **Push** it."), [readme]);
  },
  fence_on_the_list_line() {
    for (const [first, shown] of [["- ```bash", ""], ["1. ```bash", ""], ["1. Install: ```bash", "Install: "], ["* **Install:** ```", "<strong>Install:</strong> "],
      ["1. 安装：```bash", "安装："], ["1. Install ```bash", "Install "], ["- **Install** ```bash", "<strong>Install</strong> "],
      ["- Use `npm`: ```bash", 'Use <code class="inline">npm</code>: ']]) {
      const text = first + "\n   npm i\n   ```\n\nNow **open** it.";
      assert.deepEqual(code(text), [/^[-*]/.test(first) ? " npm i" : "npm i"], first);
      assert.ok(md(text).includes("<li>" + shown + '<div class="st-code">'), md(text));
      assert.match(md(text), /<\/div><\/li><\/[ou]l><p>Now <strong>open<\/strong> it\.<\/p>$/, first);
    }
    assert.deepEqual(code("- ```sh\n        ls\n        ```\nafter"), ["      ls"], "a closing fence right under the code");
    assert.deepEqual(code("1. a\n   - Run: ```sh\n     ls\n     ```\n   - b\n2. c"), ["ls"]);
    assert.deepEqual(lists("1. a\n   - Run: ```sh\n     ls\n     ```\n   - b\n2. c"), ["<ol>", "<ul>"], "the box stays inside its item");
    assert.deepEqual(code("- wrap code in ```\nplain"), [], "backticks at the end of a sentence open nothing");
  },
  a_fence_without_its_partner_stays_in_its_item() {
    const next = "2. Next:\n   ```sh\n   ls\n   ```";
    assert.deepEqual(code("1. Install.```bash\n   npm i\n   ```\n" + next), ["ls"], "only the closing one");
    assert.deepEqual(code("1. a:\n   ```sh\n   pwd\n" + next), ["pwd", "ls"], "only the opening one");
    assert.deepEqual(code("1. a: ```sh\n   pwd\n\n" + next), ["pwd", "ls"]);
    assert.deepEqual(code("- a\n  ```sh\n  pwd\n\nText.\n\n```\nls\n```"), ["pwd", "ls"]);
    assert.deepEqual(code("- a.```sh\n  pwd\n  ```\nText\n```\nls\n```"), ["ls"]);
    assert.deepEqual(code("- Type this: ```\n- Write your code\n\nSo:\n```sh\nls\n```"), ["ls"]);
    assert.deepEqual(code("a. Run: ```sh\n      ls\n      ```\nb. x"), []);
    assert.deepEqual(code("- End it with\n  ```\n"), []);
    for (const text of ["1. Open it with ```python\n2. Write your code", "- Type this: ```\n- Write your code\n- Type it again: ```\n\nDone."])
      assert.deepEqual(code(text), [], "a sentence about code blocks");
    assert.ok(md("```markdown\n1. Run:\n   ```\n   npm i\n   ```\n2. x\n```\nafter").includes("after"), "no text is lost");
  },
  still_streaming() {
    assert.deepEqual(code("1. a\n\n   ```python\n   def f():\n       ret"), ["def f():\n    ret"]);
    assert.deepEqual(code("1. a: ```python\n   def f():\n       ret"), ["def f():\n    ret"]);
  },
  html_in_an_indented_block_stays_text() {
    const html = md("- x:\n  ```<img src=x>\n  <script>alert(1)</script>\n  ```");
    assert.ok(!/<script|<img/.test(html), html);
    assert.ok(html.includes("&lt;script&gt;alert(1)&lt;/script&gt;") && html.includes("&lt;img src=x&gt;"), html);
    assert.ok(!md("```\nx\n```\n\0" + "0\0").includes("</div><div"), "the answer cannot name a code box itself");
  },
  numbering_goes_on() {
    assert.deepEqual(lists("1. a\n\n2. b"), ["<ol>", '<ol start="2">']);
    assert.deepEqual(lists("1. a\n\n1. b\n\n\n1. c"), ["<ol>", '<ol start="2">', '<ol start="3">'], "also when every item says 1.");
    assert.deepEqual(lists("1. a\n\n   ```\n   x\n   ```\n\n1. b"), ["<ol>", '<ol start="2">']);
    assert.deepEqual(lists("1. a\n\n3. c"), ["<ol>", '<ol start="3">'], "other numbers are shown as written");
    assert.deepEqual(lists("1. a\n2. b\n\n1. c"), ["<ol>", "<ol>"], "a new list");
    assert.deepEqual(lists("1. a\n   - x\n2. b"), ["<ol>", "<ul>"]);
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

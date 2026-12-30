// workspace_search finds what is there: behind many files, deep down, in every line of a chunk, in every alphabet and right after an edit.
import './helpers/isolate-profile.mjs';
import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { chunkSourceFile, createWorkspaceIndexManager } from '../server/workspace-index.mjs';
import { createCognitiveMemoryStore } from '../server/cognitive-memory.mjs';

const German = 'Gr\u00f6\u00dfe', Russian = '\u043d\u0430\u0441\u0442\u0440\u043e\u0439\u043a\u0430', Chinese = '\u6570\u636e\u5e93';
function rig(t) {
  const dir = mkdtempSync(join(tmpdir(), 'search-finds-')), ws = join(dir, 'ws'), m = createWorkspaceIndexManager({ dataDir: join(dir, 'data') }), open = [m];
  t.after(() => { for (const x of open) x.close(); rmSync(dir, { recursive: true, force: true, maxRetries: 5 }); });
  const put = (f, text) => { mkdirSync(dirname(join(ws, f)), { recursive: true }); writeFileSync(join(ws, f), text); };
  return { dir, ws, put, open, find: query => m.searchWorkspace({ workspacePath: ws, query }).results };
}

test('code behind 2,510 notes and code ten folders deep are the first hit', t => {
  const r = rig(t), deep = 'services/billing/src/main/java/com/acme/shop/billing/ledger/InvoiceLedger.java';
  for (let i = 0; i < 2510; i++) r.put(`docs/d${i}.md`, `note ${i}\n`);
  r.put('src/loop.py', 'class AgentLoop:\n    pass\n'); r.put(deep, 'public class InvoiceLedger {\n}\n');
  assert.equal(r.find('AgentLoop')[0]?.file, 'src/loop.py'); assert.equal(r.find('InvoiceLedger')[0]?.file, deep);
});

test('an excerpt holds every line that its header names, and no line of the file is in none', () => {
  for (const width of [10, 60, 140, 700, 3000]) {
    const lines = Array.from({ length: 200 }, (_, i) => `const v${i} = '${'x'.repeat(width)}';`), seen = new Set();
    for (const c of chunkSourceFile('a.js', lines.join('\n')).chunks) {
      assert.match(c.header, new RegExp(`Lines: L${c.startLine}-L${c.endLine}$`)); assert.equal(c.body, lines.slice(c.startLine - 1, c.endLine).join('\n'), `${width}: ${c.header}`);
      for (let n = c.startLine; n <= c.endLine; n++) seen.add(n);
    }
    assert.equal(seen.size, 200, `lines of ${width} characters`);
  }
  assert.match(chunkSourceFile('a.js', 'y'.repeat(5000)).chunks[0].header, /line cut after 3200 characters/);
});

test('a German, a Russian and a Chinese word find their file and their note first', t => {
  const r = rig(t), memory = createCognitiveMemoryStore({ dataDir: join(r.dir, 'data') }); r.open.push(memory);
  const words = { 'b.md': [German, 'of the window stays at 800 pixels, so that every button can be seen on a small screen.'], 'c.md': [Russian, 'is in the file config; the port of the server is changed only there and nowhere else.'], 'd.md': [Chinese, 'gets a copy each night before the clean-up starts, on the second disk of the old computer.'] };
  for (let i = 0; i < 80; i++) r.put(`n${i}.md`, `Greta gregor grenze ${i}\n`);
  memory.remember({ title: 'Greta', content: 'Greta gregor grenze', scope: 'global', source: 'user' });
  for (const [file, [word, more]] of Object.entries(words)) { r.put(file, `Die ${word} des Fensters\n`); memory.remember({ title: file, content: `${word} ${more}`, scope: 'global', source: 'user' }); }
  for (const [file, [word]] of Object.entries(words)) { assert.equal(r.find(word)[0]?.file, file); assert.equal(memory.recall({ query: word })[0]?.title, file); }
});

test('a search right after an edit finds the new name and no longer the old one', t => {
  const r = rig(t); r.put('a.js', 'function oldThing() { return 1; }\n'); r.put('b.js', 'function other() {}\n'); assert.equal(r.find('oldThing')[0].file, 'a.js');
  r.put('a.js', 'function shinyReplacement() { return 1; }\n');
  assert.match(r.find('shinyReplacement')[0].snippet, /shinyReplacement/); assert.ok(!r.find('oldThing').some(x => /oldThing/.test(x.snippet)));
});

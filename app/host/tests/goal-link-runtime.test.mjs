// The channel between the host and the process of the Harness (HarnessProcess): there only when somebody needs it, and each message goes to the right one.
import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { serveGoals } from '../server/agent/goal-link.mjs';
import { HarnessProcess } from '../server/agent/harness-runtime.mjs';
// Stands in for the Harness: tells what it can reach, asks both questions, ends when it has the answers it can get.
const CHILD = `import { writeFileSync } from 'node:fs'; const got = []; const out = () => writeFileSync('got.json', JSON.stringify({ ipc: !!process.send, got }));
out(); console.log('http://127.0.0.1:9/?token=abc'); process.on('message', m => { got.push(m); out(); }); setInterval(() => {}, 1000);
if (process.send) { process.send({ type: 'strata/before-tool', sessionId: 'session-1', id: 'b1' }); process.send({ type: 'strata/goal', id: 'g1', sessionId: 'session-goal-1', call: 'start', args: [{ before: null }] }); process.send({ type: 'strata/goal', id: 'g2', sessionId: 'session-goal-1', call: 'steal', args: [] }); }`;

test('no channel without a user; the hook before a tool and the goal wire alone or together', async t => {
  for (const [before, link] of [[false, false], [true, false], [false, true], [true, true]]) {
    const cwd = mkdtempSync(join(tmpdir(), 'wire-')), bin = join(cwd, 'child.mjs'), told = [], tools = []; writeFileSync(bin, CHILD);
    const hp = new HarnessProcess({ harness: { bin, dir: cwd }, home: join(cwd, 'home'), patchFile: join(cwd, 'p.yml'), cwd, ...(before && { beforeTool: id => tools.push(id) }), ...(link && { goalLink: serveGoals({ tell: (id, call, data) => { told.push([id, call, data]); return 'written'; } }) }) });
    const read = () => { try { return JSON.parse(readFileSync(join(cwd, 'got.json'), 'utf8')); } catch { return { got: [] }; } }, want = (before ? 1 : 0) + (link ? 2 : 0);
    try {
      await hp.start({ timeoutMs: 60_000 }); for (const end = Date.now() + 20_000; read().got.length < want && Date.now() < end;) await new Promise(r => setTimeout(r, 30)); await new Promise(r => setTimeout(r, 100));
      const { ipc, got } = read(), by = id => got.find(m => m.id === id); assert.equal(ipc, before || link, `${before} ${link}`); assert.equal(got.length, want);
      assert.deepEqual(tools, before ? ['session-1'] : []); assert.equal(by('b1')?.type, before ? 'strata/tracking-ready' : undefined);
      assert.deepEqual(told, link ? [['session-goal-1', 'start', { before: null }]] : []); if (link) { assert.equal(by('g1').value, 'written'); assert.equal(by('g2').value, null, 'an unknown call reaches nothing'); }
    } finally { await hp.stop(); await hp.closed; rmSync(cwd, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 }); }
  }
});

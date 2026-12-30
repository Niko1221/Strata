import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, mkdirSync, rmSync, symlinkSync, writeFileSync, utimesSync } from 'node:fs';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { DeliverableTracker, FolderClaims } from '../server/agent/deliverables.mjs';
import { followSession } from '../server/agent/session-follow.mjs';

function workspace(t) {
  const dir = mkdtempSync(join(tmpdir(), 'strata-preflight-'));
  t.after(() => rmSync(dir, { recursive: true, force: true, maxRetries: 3 }));
  return dir;
}

test('overlapping workspaces keep their own explicit outputs and withhold ambiguous files only in the common subtree', t => {
  const root = workspace(t);
  const nested = join(root, 'inner');
  mkdirSync(nested);
  const claims = new FolderClaims();
  const a = new DeliverableTracker(root, { claims, owner: 'a' });
  const b = new DeliverableTracker(nested, { claims, owner: 'b' });
  claims.begin(root, 'a');
  a.snapshot();
  claims.begin(nested, 'b');
  b.snapshot();
  writeFileSync(join(nested, 'theirs.md'), 'from b');
  assert.equal(b.check('theirs.md', { explicit: true }).status, 'created');
  writeFileSync(join(nested, 'ambiguous.md'), 'unknown owner');
  writeFileSync(join(root, 'mine.md'), 'from a');
  assert.deepEqual(b.sweep(), []);
  claims.end(nested, 'b');
  assert.deepEqual(a.sweep().map(d => d.path), ['mine.md']);
  claims.end(root, 'a');
});

test('a later anonymous rewrite does not inherit ownership from an earlier explicit edit in another chat', t => {
  const dir = workspace(t);
  const claims = new FolderClaims();
  claims.begin(dir, 'a');
  const a = new DeliverableTracker(dir, { claims, owner: 'a' });
  a.snapshot();
  writeFileSync(join(dir,'a.md'), 'me');
  assert.ok(a.check('a.md', { explicit: true }));
  claims.begin(dir, 'b');
  writeFileSync(join(dir,'a.md'), 'another writer');
  claims.end(dir, 'b');
  assert.deepEqual(a.sweep(), []);
});

test('an explicit output cannot follow a directory link out of the workspace', t => {
  const dir = workspace(t);
  const root = join(dir, 'project');
  mkdirSync(root);
  writeFileSync(join(dir,'unrelated.md'), 'not a deliverable');
  symlinkSync(dir, join(root, 'link'), 'junction');
  const tracker = new DeliverableTracker(root);
  tracker.snapshot();
  assert.equal(tracker.check('link/unrelated.md', { explicit:true }), null);
});

test('file timestamp changes alone are not new work, and same-length replacements stay visible', t => {
  const root = workspace(t);
  const path = join(root,'file.md');
  writeFileSync(path,'first\n');
  utimesSync(path, 123, 123);
  const tracker = new DeliverableTracker(root);
  tracker.snapshot();
  utimesSync(path, 456, 456);
  assert.equal(tracker.check(path), null);
  writeFileSync(path,'other\n');
  utimesSync(path, 456, 456);
  const changed = tracker.check(path, { explicit:true });
  assert.deepEqual([changed.status,changed.added,changed.removed],['changed',1,1]);
  assert.equal(tracker.check(path, { explicit:true }), null);
});

const item = seq => ({type:'event',event:{seq,type:'assistant/message'}});
const snapshot = (cursor, ...seqs) => ({type:'snapshot',header:{id:'s'},cursor,hasMore:false,records:seqs.map(item)});
test('reconnect rejects missing, repeated and out-of-order records, even if the gateway reports a complete page', () => {
  for (const bad of [snapshot(4,0,1,3,4),snapshot(3,0,1,2,2,3),snapshot(4,0,1,2),snapshot(3,3),snapshot(3),item(4)]) {
    let push, closed = 0;
    const items = [], errors = [];
    followSession({openStream(_,__,h){push=h.onItem;return {close(){closed++}}}}, { address: {kind:'session',sessionId:'s'} },
      {onItem: x=>items.push(x),onError:e=>errors.push(e)});
    push(snapshot(1,0,1));
    push(bad);
    push(item(5));
    assert.deepEqual([errors.length,closed,items.length],[1,1,1]);
  }
});

test('a task cancelled before launch never chooses a model or runs an unattended action', async () => {
  const { createAgentTaskRunner } = await import('../server/agent/task-run.mjs');
  const called = [];
  const task = createAgentTaskRunner({
    choice: () => { called.push('choice'); return { instanceId: 'm' }; },
    agent: {runTurn: async () => called.push('run'),forget: () => called.push('forget')},
  });
  await assert.rejects(task({ id:'cancel', mode:'bypass', prompt:'write' }, AbortSignal.abort()), {name:'AbortError'});
  assert.deepEqual(called, []);
});

test('same endpoint with a different slot count replaces its queue without invalidating unrelated routes', async () => {
  const { buildProfile } = await import('../server/agent/profile.mjs');
  const a = { id:'a', modelId:'m', context:32768, baseUrl:'http://127.0.0.1:1234' };
  const b = { ...a, id:'b', slots:2, baseUrl:'http://127.0.0.1:1235' };
  const config = slots => buildProfile({efficiencyHook:'efficiency.mjs', local:[{...a,slots}, b],connections:[]});
  const one = config(1), four = config(4);
  assert.notEqual(one.routes[0].fp, four.routes[0].fp);
  assert.equal(one.routes[1].fp, four.routes[1].fp);
  assert.equal(one.toolsSignature, four.toolsSignature);
  assert.equal(config(Infinity).routes[0].fp, one.routes[0].fp);
  assert.equal(config(NaN).signature, one.signature);
});

test('temporary results are withdrawn before completion and disappear from reconnects', t => {
  const root = workspace(t);
  const tracker = new DeliverableTracker(root);
  tracker.snapshot();
  const path = join(root, 'gone.txt');
  writeFileSync(path, 'temporary');
  tracker.check(path, {explicit:true});
  rmSync(path);
  assert.deepEqual(tracker.withdrawn(), [{type:'deliverable-removed',path:'gone.txt',abs:path}]);
  assert.equal(tracker.outputs.size,0);
  assert.deepEqual(tracker.withdrawn(),[]);
});

test('sweeping a large build publishes one group instead of thousands of growing lists', async () => {
  const { ActivityGroups } = await import('../server/agent/deliverables.mjs');
  const sent = [];
  const group = new ActivityGroups({emit:f=>sent.push(f)});
  for (let i=0;i<1000;i++) group.addFile({path:i+'.txt',added:2,removed:0});
  group.end();
  assert.equal(sent.length,1);
  assert.equal(sent[0].files.length,1000);
  assert.equal(sent[0].added,2000);
});

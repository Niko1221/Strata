import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { transform } from 'esbuild';

const { code } = await transform(await readFile(new URL('../src/lib/agents.ts', import.meta.url),'utf8'), {loader:'ts',format:'esm'});
const { updateAgent, runningAgents, settleAgents, todosOf, MAX_TODOS } = await import(`data:text/javascript;base64,${Buffer.from(code).toString('base64')}`);

test('partial agent updates retain identity and keep elapsed time moving',()=>{
  let agents=updateAgent([],{id:'a',name:'Review',status:'working',tokens:20,durationMs:1000},5000);
  agents=updateAgent(agents,{id:'a',tokens:30},7000);
  assert.equal(agents.length,1);
  assert.equal(agents[0].name,'Review');
  assert.equal(agents[0].durationMs,3000);
  agents=updateAgent(agents,{id:'a',status:'completed'},8000);
  assert.equal(agents[0].durationMs,4000);
  assert.equal(runningAgents(agents),0);
});
test('queued and finished agents do not inflate the running count',()=>{
  let agents=[];
  for(const [id,status] of [['a','working'],['b','queued'],['c','failed'],['d','completed']])agents=updateAgent(agents,{id,status},5000);
  assert.equal(runningAgents(agents),1);
  assert.equal(runningAgents(updateAgent(agents,{id:'b',status:'working'},6000)),2);
});
test('late and malformed frames cannot overwrite newer agent readings',()=>{
  const agents=updateAgent([],{id:'a',status:'completed',durationMs:5000,tokens:42,updatedAt:6000},6000);
  assert.equal(updateAgent(agents,{id:'a',status:'working',updatedAt:4000},7000),agents);
  assert.equal(updateAgent(agents,{name:'Missing identity'},7000),agents);
  const next=updateAgent(agents,{id:'a',durationMs:-1,tokens:NaN,status:'unknown'},7000);
  assert.equal(next[0].durationMs,5000);
  assert.equal(next[0].tokens,42);
  assert.equal(next[0].status,'completed');
});

test('helper to-dos: valid only, clipped and capped; a frame without todos keeps the previous list, garbage is rejected', () => {
  assert.deepEqual(todosOf('nope'), {});
  assert.deepEqual(todosOf([null, 3, { content: '   ' }, { content: 'ok', status: 'weird' }]), { todos: [{ content: 'ok', status: 'pending' }] });
  const many = todosOf(Array.from({ length: MAX_TODOS + 4 }, (_, i) => ({ content: `t${i}`, status: 'completed' }))).todos;
  assert.equal(many.length, MAX_TODOS);
  assert.equal(many.at(-1).content, `t${MAX_TODOS + 3}`);
  assert.equal(todosOf([{ content: 'x'.repeat(300), status: 'in_progress' }]).todos[0].content.length, 160);
  assert.deepEqual(todosOf([]), {});

  let agents = updateAgent([], { id: 'a', status: 'working', todos: [{ content: 'One', status: 'pending' }] }, 5000);
  agents = updateAgent(agents, { id: 'a', status: 'working', updatedAt: 6000 }, 6000);
  assert.deepEqual(agents[0].todos, [{ content: 'One', status: 'pending' }], 'a frame without todos keeps the list');
  agents = updateAgent(agents, { id: 'a', todos: 'garbage', updatedAt: 7000 }, 7000);
  assert.deepEqual(agents[0].todos, [{ content: 'One', status: 'pending' }], 'garbage todos are rejected');
  agents = updateAgent(agents, { id: 'a', todos: [], updatedAt: 8000 }, 8000);
  assert.equal(agents[0].todos, undefined, 'an explicit empty list clears them');
});

test('helper runningTool and tps merge rules: a later frame never carries a stale speed', () => {
  let agents = updateAgent([], { id: 'a', status: 'working', runningTool: true, tps: 42.5 }, 5000);
  assert.equal(agents[0].runningTool, true);
  assert.equal(agents[0].tps, 42.5);
  agents = updateAgent(agents, { id: 'a', status: 'working', updatedAt: 6000 }, 6000);
  assert.equal(agents[0].runningTool, false, 'a frame that does not say runningTool means false');
  assert.equal('tps' in agents[0], false, 'a frame without tps does not carry the old speed');
  agents = updateAgent(agents, { id: 'a', status: 'working', tps: -3, updatedAt: 7000 }, 7000);
  assert.equal('tps' in agents[0], false, 'a non-positive speed is dropped');
  agents = updateAgent(agents, { id: 'a', status: 'working', tps: NaN, updatedAt: 8000 }, 8000);
  assert.equal('tps' in agents[0], false, 'a non-finite speed is dropped');
});

test('helper outputTokens merges only when valid and is never carried over', () => {
  let agents = updateAgent([], { id: 'a', status: 'working', outputTokens: 12 }, 5000);
  assert.equal(agents[0].outputTokens, 12);
  agents = updateAgent(agents, { id: 'a', status: 'working', outputTokens: 0, updatedAt: 6000 }, 6000);
  assert.equal(agents[0].outputTokens, 0, 'zero generated tokens is valid');
  agents = updateAgent(agents, { id: 'a', status: 'working', updatedAt: 7000 }, 7000);
  assert.equal('outputTokens' in agents[0], false, 'a frame without outputTokens leaves no stale value');
  let at = 8000;
  for (const bad of [-1, NaN, Infinity, '5']) {
    agents = updateAgent(agents, { id: 'a', status: 'working', outputTokens: bad, updatedAt: at }, at);
    assert.equal('outputTokens' in agents[0], false, `invalid outputTokens ${String(bad)} is ignored`);
    at += 1000;
  }
  agents = updateAgent(agents, { id: 'a', status: 'working', outputTokens: 7, updatedAt: at }, at);
  assert.equal(agents[0].outputTokens, 7, 'a later valid value is merged');
});

test('a saved helper row that says working is stopped after a reload, and a live frame brings it back (#4218)',()=>{
  const saved=[{id:'a',name:'x',description:'',status:'working',durationMs:5,tokens:1,updatedAt:1000},{id:'b',name:'y',description:'',status:'completed',durationMs:5,tokens:1,updatedAt:1000}];
  const settled=settleAgents(saved);
  assert.deepEqual(settled.map(a=>a.status),['cancelled','completed']);
  assert.equal(runningAgents(settled),0);
  assert.equal(saved[0].status,'working','the saved list is not changed');
  assert.equal(settleAgents(undefined),undefined);
  assert.equal(updateAgent(settled,{id:'a',status:'working',updatedAt:2000})[0].status,'working');
});

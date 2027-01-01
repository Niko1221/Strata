import test from 'node:test';
import assert from 'node:assert/strict';
import { createTaskService, nextRun, validateTask } from '../server/tasks.mjs';
import { createLocalShare } from '../server/local-share.mjs';
const draft = { title:'Review', prompt:'Review my notes.', frequency:'daily', at:'09:00', weekday:1, timeZone:'Europe/Zagreb', enabled:true };
test('schedules respect local weekdays and DST, and reject invalid input', () => {
  assert.equal(nextRun(draft, Date.parse('2026-10-06T06:59:00Z')), '2026-10-06T07:00:00.000Z');
  assert.equal(nextRun({...draft,frequency:'weekdays'},Date.parse('2026-10-09T07:00:00Z')), '2026-10-12T07:00:00.000Z');
  assert.equal(nextRun(draft,Date.parse('2026-10-24T07:01:00Z')), '2026-10-25T08:00:00.000Z');
  assert.equal(nextRun({...draft,at:'02:30'},Date.parse('2026-10-25T00:30:00Z')), '2026-10-26T01:30:00.000Z');
  assert.throws(()=>validateTask({...draft,at:'25:60'}));
  assert.throws(()=>validateTask({...draft,timeZone:'Not/A_Zone'}));
  assert.throws(()=>validateTask({...draft,prompt:''}));
});
test('tasks persist, prevent overlapping runs, pause and resume without catch-up bursts', async () => {
  let now=Date.parse('2026-10-06T06:59:00Z'), saved=[], count=0, release;
  const service=createTaskService({read:()=>saved,write:t=>{saved=structuredClone(t);},now:()=>now,run:()=>{count++;return new Promise(resolve=>{release=resolve;});}});
  const task=service.put(draft); now=Date.parse(task.nextRunAt);service.tick();service.tick();
  assert.equal(count,1);assert.equal(saved[0].status,'running');assert.throws(()=>service.put({title:'New'},task.id),/Stop/);
  release({text:'Checked notes.',demo:true});await new Promise(resolve=>setImmediate(resolve));
  assert.equal(saved[0].status,'done');assert.equal(saved[0].output,'Checked notes.');assert.equal(saved[0].demo,true);
  service.put({enabled:false},task.id);assert.equal(saved[0].nextRunAt,null);
  now+=7*24*60*60*1000;
  const restarted=createTaskService({read:()=>saved,write:t=>{saved=structuredClone(t);},now:()=>now,run:async()=>({text:'new',demo:true})});
  restarted.put({enabled:true},task.id);assert.ok(Date.parse(saved[0].nextRunAt)>now);restarted.close();service.close();
});
test('a task that is at work while the PC sleeps goes on after it; one that works too long is ended', async () => {
  const wait = ms => new Promise(r => setTimeout(r, ms)), sleep = () => Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, 1500);
  const ends = async work => { const service = createTaskService({ read: () => [], write() {}, timeoutMs: 1000, run: async (_, signal) => { await work(); signal.throwIfAborted(); return { text: 'ready' }; } }), { id } = service.put(draft); await service.execute(id); return service.list()[0].error; };
  assert.equal(await ends(async () => { await wait(100); sleep(); await wait(200); }), null);
  assert.equal(await ends(() => wait(2500)), 'The task reached its time limit.');
});
test('G-11 (#10171 / #10937): per-task timeoutMs overrides Settings default, 0 disables timeout, and null restores default', async () => {
  const wait = ms => new Promise(r => setTimeout(r, ms));
  let defaultLimit = 200;
  let records = [];
  const service = createTaskService({
    read: () => records,
    write: next => { records = structuredClone(next); },
    defaultTimeoutMs: () => defaultLimit,
    run: async (task, signal) => {
      await wait(task.prompt === 'slow' ? 500 : 120);
      signal.throwIfAborted();
      return { text: 'finished' };
    },
  });
  // Inherits Settings default (200ms) -> 500ms run times out
  const inherited = service.put({ ...draft, prompt: 'slow' });
  assert.equal(inherited.timeoutMs, undefined);
  await service.execute(inherited.id);
  assert.equal(service.list().find(t => t.id === inherited.id).error, 'The task reached its time limit.');

  // Per-task override (1500ms) -> 500ms run succeeds even while default is 200ms
  const longer = service.put({ ...draft, prompt: 'slow', timeoutMs: 1500 });
  assert.equal(longer.timeoutMs, 1500);
  await service.execute(longer.id);
  assert.equal(service.list().find(t => t.id === longer.id).status, 'done');

  // Per-task timeoutMs: 0 -> no limit even while default is 200ms
  const unlimited = service.put({ ...draft, prompt: 'slow', timeoutMs: 0 });
  assert.equal(unlimited.timeoutMs, 0);
  await service.execute(unlimited.id);
  assert.equal(service.list().find(t => t.id === unlimited.id).status, 'done');

  // Clearing timeoutMs back to null deletes the override and follows dynamic Settings default
  const cleared = service.put({ timeoutMs: null }, longer.id);
  assert.equal(cleared.timeoutMs, undefined);
  defaultLimit = 0; // Settings default set to No limit -> inherited task succeeds
  await service.execute(cleared.id);
  assert.equal(service.list().find(t => t.id === cleared.id).status, 'done');

  // Validation rejects negative or NaN timeoutMs
  assert.throws(() => validateTask({ ...draft, timeoutMs: -10 }), /run limit/);
  assert.throws(() => validateTask({ ...draft, timeoutMs: 'bad' }), /run limit/);
  service.close();
});
test('sharing never exposes host controls or files, and a key is checked when one is set', async () => {
  let key=false;
  const share=createLocalShare({host:'127.0.0.1',port:0,hasKey:()=>key,handle:(req,res)=>{res.writeHead(req.headers.authorization==='Bearer test-only-key'?200:401);res.end('API');}});
  key=true;
  try {
    const {url}=await share.start();const origin=new URL(url).origin;
    assert.equal((await fetch(origin+'/api/tasks')).status,404);
    assert.equal((await fetch(origin+'/examples/project-brief.pdf')).status,404);
    assert.equal((await fetch(url+'/models')).status,401);
    assert.equal((await fetch(url+'/models',{headers:{authorization:'Bearer test-only-key'}})).status,200);
  } finally {await share.stop();}
  assert.equal(share.state().active,false);
});

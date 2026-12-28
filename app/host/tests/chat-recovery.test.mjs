import test from 'node:test';
import assert from 'node:assert/strict';
import { appendFile, mkdtemp, mkdir, open, readFile, readdir, rename, rm } from 'node:fs/promises';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { createChatStore } from '../server/chat-store.mjs';
import { createChatRecovery } from '../server/chat-recovery.mjs';

const turn = (id, req = 'req', message = 'assistant') => ({
  id, title:'Test', messages:[
    { id:'user', role:'user', content:'Do not copy the whole conversation' },
    { id:message, role:'assistant', content:'', requestId:req, streaming:true },
  ],
});

async function setup(t, opts = {}) {
  const dir = await mkdtemp(join(tmpdir(), 'strata-recovery-'));
  t.after(() => rm(dir, {recursive:true,force:true}));
  const store = createChatStore({dir,onSaved:(...args) => recovery.saved(...args)});
  let recovery = createChatRecovery(store.root, opts);
  t.after(() => recovery.drain());
  const read = async id => JSON.parse(await store.read(id))?.session;
  const save = session => store.save(session.id, JSON.stringify(session));
  const begin = async (id, request, onFailure) => {
    await save(turn(id,request));
    return recovery.begin(id,request,onFailure);
  };
  return {
    store,read,save,begin, get recovery() { return recovery; },
    restart() { recovery = createChatRecovery(store.root, opts); },
    path:id=>join(store.root,id+'.reply.jsonl'),
    replay:(id,request='req')=>recovery.replay(id,request,read),
  };
}

test('first text is saved immediately, a quiet tail is flushed, and a torn final line is ignored',async t=>{
  const d = await setup(t,{interval:50});
  const w = await d.begin('a','req');
  w.frame({ type:'start', requestId:'engine:1', model:'Local' });
  w.frame({ type:'delta', requestId:'engine:1', text:'one' });
  await t.waitFor(async()=>assert.match(await readFile(d.path('a'),'utf8'), /one/));
  for (let i=0;i<500;i++) w.frame({ type:'delta', text:'🐾' });
  await t.waitFor(async()=>assert.match(await readFile(d.path('a'),'utf8'), /🐾/));
  const raw = await readFile(d.path('a'),'utf8');
  assert.equal(raw.trim().split('\n').length,2);
  assert(!raw.includes('Do not copy'));
  assert.equal(await d.replay('a'), null, 'another window cannot take over an active plain turn');
  await appendFile(d.path('a'),'[{"content":"TORN"}]');
  d.restart();
  const frames = await d.replay('a');
  assert.deepEqual(frames.map(f=>f.type),['start','resync']);
  assert.equal(frames[1].content,'one'+'🐾'.repeat(500));
  assert.equal(frames[0].requestId,'req','restore against the original pre-handshake request');
  assert.equal(frames[0].model,'Local');
  assert.deepEqual(await d.replay('a'),frames,'a second crash before acknowledgment can replay again');
  const current=await d.read('a');
  Object.assign(current.messages.at(-1),{streaming:false,interrupted:true,content:frames[1].content});
  await d.save(current); await d.recovery.drain();
  assert.equal(await d.replay('a'),null);
  assert(!(await readdir(d.store.root)).some(n=>n.endsWith('.jsonl')));
});

test('completed answer survives after the serving request replaces the client request, including a mid-stream full save',async t=>{
  const d = await setup(t);
  const w = await d.begin('b','req');
  w.frame({type:'start',requestId:'host-id'});
  w.frame({type:'delta',requestId:'host-id',text:'start'});
  const copy = await d.read('b');
  Object.assign(copy.messages.at(-1),{requestId:'host-id',content:'start'});
  await d.store.save('b',JSON.stringify(copy),{durable:false});
  w.frame({type:'delta',requestId:'host-id',text:' end'});
  w.frame({type:'done',tokensOut:2,tokensIn:5});
  w.frame({type:'delta',text:'too late'});
  await d.recovery.drain();d.restart();
  assert.equal(await d.replay('b','req'),null);
  const [start,sync,done] = await d.replay('b','host-id');
  assert(start.resumed && sync.checkpoint);
  assert.equal(sync.content,'start end');
  assert.equal(done.type,'done');
  assert.equal(done.tokensOut,2);
});

test('recovery requires the exact chat, request and message, and never replays tools or approvals',async t=>{
  const d=await setup(t);
  assert.equal(d.recovery.begin('a','req'),undefined);
  await d.save(turn('a'));
  assert.equal(d.recovery.begin('a','wrong'),undefined);
  const w=d.recovery.begin('a','req');
  w.frame({type:'delta',text:'safe'});
  w.frame({type:'agent-tool',tool:{id:'never',args:{command:'SECRET'}}});
  w.frame({type:'agent-question',callId:'SECRET'});
  w.frame({type:'delta',chatId:'other',text:'SECRET'});
  w.frame({type:'delta',requestId:'different',text:'SECRET'});
  w.frame({type:'error',message:'SECRET'});
  await d.recovery.drain();d.restart();
  assert.equal(await d.replay('a','other'),null);
  assert.equal(await d.replay('../a'),null);
  const frames=await d.replay('a');
  assert.equal(frames[1].content,'safe');
  assert(!String(await readFile(d.path('a'))).includes('SECRET'));
  for(const changed of [{id:'different'},{role:'user'},{stopped:true},{streaming:false}]) {
    const s=turn('a');Object.assign(s.messages[1],changed);
    assert.equal(await d.recovery.replay('a','req',async()=>s),null);
  }
  await d.store.remove('a');
  await d.recovery.discard('a');
  assert.equal(await d.replay('a'),null);
  await assert.rejects(readFile(d.path('a')),{code:'ENOENT'});
});

test('delivered follow-ups preserve the order of the answer and reasoning across a restart',async t=>{
  const d=await setup(t);
  const w=await d.begin('a','req');
  w.frame({type:'reasoning',text:'α'});
  w.frame({type:'delta',text:'A📚'});
  w.frame({type:'agent-follow-up',message:{id:'p1',text:'second',at:'2026-04-04'}});
  w.frame({type:'delta',text:'B'});
  w.frame({type:'queued-message',state:'pending',message:{text:'not sent'}});
  w.frame({type:'queued-message',state:'delivered',message:{id:'p2',text:'third'}});
  w.frame({type:'delta',text:'C'});
  await w.finish();d.restart();
  const [,sync]=await d.replay('a');
  assert.equal(sync.content,'A📚BC'); assert.equal(sync.replace,undefined);
  assert.deepEqual(sync.followUps.map(p=>[p.id,p.offset,p.reasoningOffset]),[['p1',3,1],['p2',4,1]]);
});

test('an answer that began anew after a lost connection is kept once, with its follow-ups',async t=>{
  const d=await setup(t);
  const w=await d.begin('a','req');
  w.frame({type:'reasoning',text:'α'});
  w.frame({type:'delta',text:'Whole. '});
  w.frame({type:'agent-follow-up',message:{id:'p1',text:'second',at:'2026-04-04'}});
  w.frame({type:'delta',text:'The pagoda has '});
  w.frame({type:'agent-follow-up',message:{id:'p2',text:'it comes again with the new attempt',at:'2026-04-05'}});
  await d.recovery.drain();
  w.frame({type:'resync',content:'shown to a page that came back',reasoning:''});
  w.frame({type:'resync',replace:true,content:'Whole. ',reasoning:'α',followUps:[{id:'p1',text:'second',at:'2026-04-04',offset:7,reasoningOffset:1}]});
  w.frame({type:'delta',text:'The pagoda has seven floors.'});
  await w.finish();d.restart();
  const [,sync]=await d.replay('a');
  assert.equal(sync.content,'Whole. The pagoda has seven floors.');
  assert.equal(sync.replace,true,'the saved chat may still hold the lost half: the page must know');
  assert.equal(sync.reasoning,'α');
  assert.deepEqual(sync.followUps.map(p=>[p.id,p.offset,p.reasoningOffset]),[['p1',7,1]]);
});

test('a late flush or cleanup cannot corrupt the next turn or a parallel chat',async t=>{
  const d=await setup(t);
  const w=await d.begin('a','req');
  w.frame({type:'delta',text:'old'});
  w.frame({type:'delta',text:'late'});
  const complete=turn('a');complete.messages[1].streaming=false;
  await d.save(complete);
  const a=await d.begin('a','next'), b=await d.begin('b','next');
  for(let i=0;i<30;i++) {
    w.frame({type:'delta',text:'foreign'});
    a.frame({type:'delta',text:'a'});b.frame({type:'delta',text:'b'});
  }
  await d.recovery.drain();d.restart();
  for(const id of ['a','b']) assert.equal((await d.replay(id,'next'))[1].content,id.repeat(30));
});

test('a failed incremental write warns once and leaves the durable chat available',async t=>{
  const warnings=[];
  const d=await setup(t,{warn:id=>warnings.push(id)});
  let notices=0;
  const w=await d.begin('a','req',()=>notices++);
  await mkdir(d.path('a'));
  w.frame({type:'delta',text:'one'});
  await d.recovery.drain();
  w.frame({type:'delta',text:'two'});
  await w.finish();
  assert.deepEqual(warnings,['a']); assert.equal(notices,1);
  assert.deepEqual(await d.read('a'),turn('a'));
});

test('a write that is refused once loses nothing: the next one brings all of the text, also over a torn line',async t=>{
  const d=await setup(t,{warn(){}}), w=await d.begin('a','req'), file=d.path('a');
  w.frame({type:'delta',text:'one '});await d.recovery.drain();
  await rename(file,file+'.away');await mkdir(file);
  w.frame({type:'delta',text:'two '});await d.recovery.drain();
  await rm(file,{recursive:true});await rename(file+'.away',file);await appendFile(file,'[{"content":"TO');
  w.frame({type:'delta',text:'three'});await w.finish();d.restart();
  assert.equal((await d.replay('a'))[1].content,'one two three');
});

test('a line that the disk took only in part, without an error, spoils nothing: the next one brings all of the text',async t=>{
  const d=await setup(t,{warn(){}}), w=await d.begin('a','req');
  w.frame({type:'delta',text:'one '});await d.recovery.drain();
  const h=await open(d.path('a')), proto=Object.getPrototypeOf(h), write=proto.write;await h.close();
  t.after(()=>{proto.write=write;});
  proto.write=function(b,from,length,at){return write.call(this,b,from,length>>1,at);};
  w.frame({type:'delta',text:'two '});await d.recovery.drain();proto.write=write;
  w.frame({type:'delta',text:'three '});await d.recovery.drain();
  w.frame({type:'delta',text:'four'});await w.finish();d.restart();
  assert.equal((await d.replay('a'))[1].content,'one two three four');
});

test('cleanup after a shutdown between the final save or delete and unlink retains unrelated interrupted turns',async t=>{
  const d=await setup(t);
  for (const id of ['complete','deleted','partial']) {
    const w=await d.begin(id,'req');
    w.frame({ type:'delta',text:'words' }); await w.finish();
  }
  const whole=turn('complete');
  whole.messages[1].streaming=false;
  const orphaned=await readFile(d.path('complete'));
  await d.save(whole);await d.recovery.drain();
  await appendFile(d.path('complete'),orphaned);
  await d.store.remove('deleted');
  d.restart();
  await d.recovery.prune(d.store);
  assert.deepEqual((await readdir(d.store.root)).filter(n=>n.endsWith('.jsonl')),['partial.reply.jsonl']);
  assert.equal((await d.replay('partial'))[1].content,'words');
});

test('journal restores a verified result only and never upgrades interrupted text on restart', async t => {
  const d = await setup(t);
  for (const [id, fields] of Object.entries({
    eof: { finishReason:null }, length: { finishReason:'length' }, cancelled: { cancelled:true },
    guard: { finishReason:'stop', noteReason:'cut' }, thought: { finishReason:'stop' },
    pending: { finishReason:'stop' }, native: { finishReason:'stop' },
  })) {
    const w = await d.begin(id,'req');
    w.frame({ type:id === 'thought' ? 'reasoning' : 'delta', text:'prefix' });
    if (id === 'pending') w.frame({type:'agent-tool',tool:{id:'write',state:'running'}});
    if (id === 'native') w.frame({type:'native-tool',event:{id:'write',event:'call'}});
    w.frame({ type:'done', ...fields });
    await d.recovery.drain();
    d.restart();
    const frames = await d.replay(id);
    assert.deepEqual(frames.map(f => f.type), ['start', 'resync']);
    assert.equal(frames[1].content || frames[1].reasoning, 'prefix');
  }
  const w = await d.begin('tools','req');
  w.frame({type:'agent-tool',tool:{id:'saved',state:'running'}});
  w.frame({type:'agent-tool',tool:{id:'saved',state:'done',result:'never replay this'}});
  w.frame({type:'done',finishReason:'stop'});
  await d.recovery.drain();
  d.restart();
  const frames = await d.replay('tools');
  assert.equal(frames.at(-1).checkpointResult, true);
  assert(!JSON.stringify(frames).includes('never replay'));
});

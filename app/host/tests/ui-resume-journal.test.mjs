import test from 'node:test';
import assert from 'node:assert/strict';
import { randomUUID } from 'node:crypto';
import { DatabaseSync } from 'node:sqlite';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { build } from 'esbuild';
import { openChatStore } from '../server/chat-library.mjs';
import { openResumeJournal } from '../server/ui-resume.mjs';
import { draftWriter } from '../src/lib/composer-draft.ts';

const profile = randomUUID(), key = 'strata.chat-draft.s_alice';
const load = async entry => {
  const b = await build({ entryPoints:['src/lib/' + entry + '.ts'], bundle:true, platform:'node', format:'esm', write:false });
  return import('data:text/javascript;base64,' + Buffer.from(b.outputFiles[0].text).toString('base64') + '#' + randomUUID());
};

test('a committed profile draft and reminder survive worker restart, stay out of chat and vanish with permanent deletion', async t => {
  const dir = mkdtempSync(join(tmpdir(), 'ui-journal-'));
  let store = await openChatStore({dir});
  t.after(async () => { await store.close(); rmSync(dir,{recursive:true,force:true}); });
  const session = { id:'s_alice', title:'Example', messages:[], createdAt:new Date().toISOString(), updatedAt:new Date().toISOString() };
  await store.save(session.id, JSON.stringify(session), {baseRev:0});
  const edited = Date.now();
  await store.resume(profile, {key, value:'pending question',edited});
  await store.resume(profile, {key:'location',value:session.id,edited:edited+1});
  await store.resume(profile, {key:'strata.unsent-files.s_alice',value:'2',edited:edited+2});
  await store.close();
  store = await openChatStore({dir});
  assert.deepEqual((await store.resume(profile)).rows.map(x => x.value),['pending question','s_alice','2']);
  assert.deepEqual((await store.resume(randomUUID())).rows,[]);
  assert.doesNotMatch(await store.read(session.id),/pending question/);
  assert.equal(store.rev(session.id),1);
  await store.remove(session.id,{baseRev:1});
  assert.deepEqual((await store.resume(profile)).rows,[]);
  await assert.rejects(store.resume(profile,{key,value:'resurrect',edited:edited+3}), {code:'chat-deleted'});
});

test('one draft cannot overwrite a newer copy or revive a cleared one and the journal has content and age bounds', t => {
  const db = new DatabaseSync(':memory:');
  t.after(()=>db.close());
  db.exec('CREATE TABLE deleted (id TEXT PRIMARY KEY)');
  const journal = openResumeJournal(db), now = Date.now();
  const write = (value,edited,base)=>journal(profile,{key,value,edited,base},now);
  write('old',now);
  assert.deepEqual(write('old',now), {edited:now}, 'same write after a lost receipt is harmless');
  assert.throws(()=>write('rewrite',now),{code:'stale-draft'});
  write('fresh',now+1,now);
  assert.throws(()=>write('',now+2,now),{code:'stale-draft'});
  write('',now+3,now+1);
  assert.throws(()=>write('late',now+4,now+1),{code:'stale-draft'});
  assert.equal(journal(profile,undefined,now).rows[0].value,'');
  for(const [name,value] of [['strata.unsent-files.s_alice','file.txt'],['location','../x'],[key,'X'.repeat(65537)],[key,{file:'bad'}]]){
    assert.throws(()=>journal(profile,{key:name,value,edited:now},now),{code:'bad-draft'});
  }
  for(let n=0;n<30;n++)journal(profile,{key:key+n,value:'v',edited:now+5+n},now);
  assert.equal(journal(profile,undefined,now).rows.length,24);
  assert.equal(journal(profile,undefined,now+8*86400000).rows.length,0);
});

test('continuous typing checkpoints without waiting for a quiet pause', t => {
  t.mock.timers.enable({apis:['setTimeout']});
  const saved = [], writer = draftWriter(v=>saved.push(v));
  for(let i=1;i<=8;i++){writer.write(String(i));t.mock.timers.tick(100)}
  assert.deepEqual(saved,['8']);
  writer.write('9');
  writer.write('');
  t.mock.timers.tick(1200);
  assert.deepEqual(saved,['8','']);
});

test('a stale launch can renew one token for concurrent writes without replaying a model or tool action', async t => {
  const {installHostToken} = await load('host-token');
  let token = 'a'.repeat(64), refreshes=0;
  const fresh = 'b'.repeat(64), calls=[];
  globalThis.document = {querySelector:()=>({getAttribute:()=>token,setAttribute:(_,v)=>{token=v}})};
  globalThis.window = {location:{href:'http://127.0.0.1:1234/'},fetch:async(url,init)=>{
    if(url==='/'){
      assert.equal(init.redirect,'error');
      assert.equal(init.mode,'same-origin');
      refreshes++;
      return new Response('<meta name="strata-token" content="'+fresh+'">',{headers:{'content-type':'text/html'}});
    }
    const current = init.headers.get('x-strata-token');
    calls.push([url,current,init.headers.get('x-strata-base-rev'),init.body]);
    return current===fresh ? Response.json({ok:true}) : Response.json({code:'bad-token'},{status:403});
  }};
  t.after(()=>{delete globalThis.document;delete globalThis.window;});
  installHostToken();
  const write={method:'PUT',body:'text',headers:{'x-strata-base-rev':'13'}};
  const action={method:'POST',body:'work'};
  const responses=await Promise.all([window.fetch('/api/chats/s_alice',write),window.fetch('/api/chat/stream',action),
    window.fetch('/api/chat/approve',action),window.fetch('/api/chats/x',{method:'PUT',body:'unguarded'}),window.fetch('/api/ui-resume',write)]);
  assert.deepEqual(responses.map(r=>r.status),[200,403,403,403,200]);
  assert.equal(refreshes,1);
  assert.deepEqual(calls.filter(c=>c[1]===fresh).map(c=>c[0]).sort(),['/api/chats/s_alice','/api/ui-resume']);
  assert.deepEqual(calls.find(c=>c[0].includes('alice')&&c[1]===fresh).slice(2),['13','text']);
});

test('cold start restores only newer durable rows, preserves the selected chat and never restores file data', async t => {
  const ui = await load('ui-resume');
  const storage = () => {
    const data = new Map();
    return {getItem:k=>data.get(k)??null,setItem:(k,v)=>data.set(k,String(v)),removeItem:k=>data.delete(k)};
  };
  const oldFetch = globalThis.fetch;
  globalThis.localStorage=storage();
  globalThis.sessionStorage=storage();
  globalThis.document={querySelector:()=>({})};
  globalThis.window={location:{hash:''}, history:{replaceState:(_,__,h)=>{window.location.hash=h}}};
  t.after(()=>{
    globalThis.fetch=oldFetch;
    for(const k of ['window','document','localStorage','sessionStorage'])delete globalThis[k];
  });
  const now=Date.now(), fileKey='strata.unsent-files.s_alice', b='strata.chat-draft.s_bob', c='strata.chat-draft.s_c';
  localStorage.setItem('strata.resume-profile',profile);
  localStorage.setItem(ui.UI_RESUME_KEY,JSON.stringify({hash:'#/chat/old',activeSession:'old',savedAt:now-50,
    drafts:{[b]:'more recent in browser',[c]:'expired'},
    editedAt:{[b]:now-10,[c]:now-8*86400000}}));
  const rows=[
    {key:'location',value:'s_alice',edited:now-20},
    {key,value:'one second',edited:now-15},
    {key:b,value:'stale',edited:now-30},
    {key:fileKey,value:'2',edited:now-30},
    {key:'not-a-draft',value:'no',edited:now-30},
  ];
  globalThis.fetch=async()=>Response.json({rows});
  await ui.prepareUiResume();
  const boot=ui.hydrateInitialUiResume();
  assert.equal(boot.activeSession,'s_alice');
  assert.equal(window.location.hash,'#/chat/s_alice');
  assert.equal(sessionStorage.getItem(fileKey),'2');
  assert.equal(sessionStorage.getItem(key),'one second');
  assert.equal(sessionStorage.getItem(b),'more recent in browser');
  assert.equal(sessionStorage.getItem(c),null);
  assert.equal(sessionStorage.getItem('not-a-draft'),null);
});

function browser(t) {
  const storage = () => {
    const data = new Map();
    return {getItem:k=>data.get(k)??null,setItem:(k,v)=>data.set(k,String(v)),removeItem:k=>data.delete(k)};
  };
  const oldFetch = globalThis.fetch;
  globalThis.localStorage=storage();
  globalThis.document={querySelector:()=>({})};
  localStorage.setItem('strata.resume-profile',profile);
  t.after(()=>{
    globalThis.fetch=oldFetch;
    for(const k of ['document','localStorage','sessionStorage'])delete globalThis[k];
  });
  return () => { globalThis.sessionStorage=storage(); };
}
const settle = () => new Promise(resolve=>setImmediate(resolve));

test('offline startup and repeated lost receipts recover a queued clear without replaying newer window edits', async t => {
  browser(t)();
  const ui = await load('ui-resume');
  const db = new DatabaseSync(':memory:');
  t.after(()=>db.close());
  db.exec('CREATE TABLE deleted (id TEXT PRIMARY KEY)');
  const journal = openResumeJournal(db);
  let attempts = 0;
  globalThis.fetch=async(_,opts)=>{
    if(!opts.body) throw new Error('unavailable at startup');
    const ack = journal(profile,JSON.parse(opts.body));
    if(++attempts<=2) throw new Error('lost receipt');
    return Response.json(ack);
  };
  await ui.prepareUiResume();
  t.mock.timers.enable({apis:['setTimeout']});
  ui.syncDraftToResume(key,'draft',null);
  ui.syncDraftToResume(key,'','draft');
  await settle();
  t.mock.timers.tick(750);
  await settle();
  t.mock.timers.tick(1500);
  await settle();
  assert.equal(attempts,4);
  assert.equal(journal(profile).rows[0].value,'');
});

test('a pruned receipt can be recreated but a different window’s newer draft cannot be overwritten', async t => {
  browser(t)();
  const journal = await load('draft-journal'), now=Date.now()-1000;
  const db = new DatabaseSync(':memory:');
  t.after(()=>db.close());
  db.exec('CREATE TABLE deleted (id TEXT PRIMARY KEY)');
  const host=openResumeJournal(db);
  host(profile,{key,value:'first',edited:now});
  globalThis.fetch=async(_,opts)=>{
    try {return Response.json(host(profile,opts.body && JSON.parse(opts.body)));}
    catch(e){return Response.json({code:e.code},{status:e.status});}
  };
  await journal.readJournal();
  for(let i=1;i<=24;i++)host(profile,{key:key+i,value:'other',edited:now+i});
  journal.saveResumeRow(key,'recover',now+50);
  await settle();
  assert.equal(host(profile).rows.find(r=>r.key===key)?.value,'recover');
  host(profile,{key,value:'newer window',base:now+50,edited:now+60});
  journal.saveResumeRow(key,'',now+70);
  await settle();
  assert.equal(host(profile).rows.find(r=>r.key===key)?.value,'newer window');
});

test('a local reminder clear survives a lost host write and a cold launch', async t => {
  const restart = browser(t);
  const marker='strata.unsent-files.s_alice';
  const rows=[{key:marker,value:'2',edited:Date.now()-1000}];
  globalThis.fetch=async(_,opts)=>opts.body ? new Response(null,{status:404}) : Response.json({rows});
  restart();
  const ui=await load('ui-resume');
  await ui.prepareUiResume();
  assert.equal(sessionStorage.getItem(marker),'2');
  sessionStorage.removeItem(marker);
  ui.syncMissingFiles('s_alice',0);
  await settle();
  restart();
  await (await load('ui-resume')).prepareUiResume();
  assert.equal(sessionStorage.getItem(marker),null);
});

test('legacy hosts do not get background polling or journal writes', async t => {
  browser(t)();
  const journal = await load('draft-journal');
  let calls=0;
  globalThis.fetch=async()=>{calls++;return new Response('old app HTML');};
  await journal.readJournal();
  journal.saveResumeRow(key,'browser only',Date.now());
  await settle();
  assert.equal(calls,1);
});

test('a late startup read cannot replace a live draft or authorize writes on top of an unseen revision', async t => {
  browser(t)();
  const ui=await load('ui-resume');
  const pending=Promise.withResolvers(), edits=[];
  globalThis.fetch=async(_,opts)=>{
    if(!opts.body) return pending.promise;
    edits.push(JSON.parse(opts.body));
    return Response.json({code:'stale-draft'},{status:409});
  };
  t.mock.timers.enable({apis:['setTimeout']});
  const boot=ui.prepareUiResume();
  await settle();
  t.mock.timers.tick(1000);
  await boot;
  sessionStorage.setItem(key,'live');
  ui.syncDraftToResume(key,'live',null);
  pending.resolve(Response.json({rows:[{key,value:'other window',edited:Date.now()}]}));
  await settle();
  ui.syncDraftToResume(key,'my edit','live');
  await settle();
  assert.equal(sessionStorage.getItem(key),'live');
  assert.equal(ui.readUiResume().drafts[key],'my edit');
  assert.deepEqual(edits.map(e=>e.base),[0,0]);
});

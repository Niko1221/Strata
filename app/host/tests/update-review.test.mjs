import './helpers/isolate-profile.mjs';
import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, mkdirSync, writeFileSync, rmSync, readFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { removeLast, stopFirst } from './helpers/scratch.mjs';
import { DatabaseSync } from 'node:sqlite';
import { build } from 'esbuild';
import { createUpdateReview, releaseReview, saveRecoverySet, updateBusy, recoveryRecord } from '../server/update-review.mjs';
import { inspectRecovery } from '../server/recovery-check.mjs';
import { schema, legacySummary, createSqlChats } from '../server/chat-sql.mjs';
import { createAppUi } from '../server/app-ui.mjs';
import { createControl } from '../server/control-runtime.mjs';
import { writeShellPrefs, readShellPrefs } from '../server/shell-prefs.mjs';

const review = () => releaseReview({
  verdict: { available: true, package: 'a'.repeat(64), version: '1.2.3', review: { changes:['a','b','c','d'], issues:['issue'], bytes:123 } },
  control:{ installed:'1.2.0', offered:'1.3.0', status:'available' }, app:{}, appVersion:'1.2.2',
});
const handle = manager => manager.register({ strata:{ review:review() } }).strata.review.id;
const status = { state:'staged', package: 'a'.repeat(64), version:'1.2.3' };
const tick = () => new Promise(resolve => setImmediate(resolve));

test('reviewing performs no acquisition, duplicate clicks join, applying consumes one handle after an idle check',async () => {
  let calls = 0, pending = 'Waiting for chats.';
  const manager=createUpdateReview({ updater:{ download: async o => { ++calls; assert.equal(o.packageId,status.package); return status; } }, roster:()=>'', busy:async()=>pending });
  const id = handle(manager);
  assert.equal(calls,0);
  assert.throws(()=>manager.claim(id),/changed/);
  manager.stage(id,true);manager.stage(id,true);await tick();
  assert.equal(calls,1);
  assert.equal((await manager.status()).state,'waiting');
  pending='';
  assert.equal((await manager.status()).state,'ready');
  assert.equal(manager.claim(id).component,'app');
  assert.throws(()=>manager.claim(id),/changed/);
});

test('rejects a replaced package, stale review, roster change, cancellation and unmet prerequisites', async () => {
  let time=0, roster='a';
  const manager=createUpdateReview({updater:{download:async()=>({...status,package:'b'.repeat(64)})},roster:()=>roster,now:()=>time,busy:async()=>''});
  const id=handle(manager);
  manager.stage(id,true);await tick();
  assert.equal((await manager.status()).state,'error');
  manager.cancel(id);
  assert.equal((await manager.status()).state,'none');
  roster='b';assert.throws(()=>manager.stage(id,true),/changed/);
  const old=handle(manager);time=2e6;assert.throws(()=>manager.stage(old,true),/changed/);
  const offer=review();
  assert.equal(offer.changes.length,3);
  assert.equal(offer.releaseUrl,'https://github.com/Niko1221/Strata/releases/tag/v1.2.3');
  const blocked = releaseReview({verdict:{available:true,version:'1.2.3',package:status.package,review:{requires:['Engine x']}},app:{},control:{}});
  assert.equal(blocked.canStage,false);
  assert.equal(blocked.blocked,true);
});

test('all work classes prevent update handoff', () => {
  const ready={requests:[],tasks:[],jobs:[],files:{items:[]}};
  assert.equal(updateBusy(ready),'');
  assert.equal(updateBusy({...ready,files:{active:1,items:[{state:'paused'}]}}),'');
  assert.ok(updateBusy({...ready,files:{active:1,items:[{state:'paused',child:{pid:2}}]}}));
  assert.ok(updateBusy({...ready,files:{active:1}}));
  for(const work of [{chats:1},{saving:1},{other:true},{requests:[{state:'generating'}]},{tasks:[{status:'running'}]},{jobs:[{state:'running',kind:'load'}]},{files:{items:[{state:'verifying'}]}}])
    assert.ok(updateBusy({...ready,...work}));
});

test('only a staged and verified Control package is ready, and the CLI receives its identity for both steps', async () => {
  const identity = 'c'.repeat(64), target = '1.2.3', seen = [];
  let release, mismatch = false;
  const control = createControl({control:{dir:'/c',python:'/p',cli:'/c/strata.py'},env:{},run:async args => {
    seen.push(args);
    if (args.includes('--stage-control') && !mismatch) await new Promise(resolve => { release = resolve; });
    const staged = {component:'control',status:'staged',version:target,identity:mismatch ? 'd'.repeat(64) : identity,changed:false};
    return {code:0,json:{ok:true,results:[staged]}};
  }});
  const offer = (hash) => releaseReview({control:{installed:'1.2.2',offered:target,status:'available',identity:hash},app:{},appVersion:'1.0.0'});
  const manager=createUpdateReview({control,roster:()=>'',busy:async()=>''});
  assert.equal(offer(undefined).canStage,false);
  const handle=()=>manager.register({strata:{review:offer(identity)}}).strata.review.id;
  const id=handle();
  manager.stage(id,true);
  await tick();
  assert.equal((await manager.status()).state,'downloading');
  assert.throws(()=>manager.claim(id),/changed/);
  assert.ok(seen[0].includes('--no-engine'));
  assert.equal(seen[0][seen[0].indexOf('--stage-control')+1],identity);
  release();
  await tick();
  assert.equal((await manager.status()).state,'ready');
  const plan=manager.claim(id);
  await control.update({engine:false,control:true,expectedControl:plan.packageId});
  assert.equal(seen[1][seen[1].indexOf('--expected-control')+1],identity);
  assert.ok(seen[1].includes('--no-engine'));
  manager.finish();
  mismatch=true;
  manager.stage(handle(),true);await tick();
  assert.equal((await manager.status()).state,'error');
});

test('a registered Linux window bridge forwards staging and apply independently and browser mode removes tray access', async () => {
  const calls=[];
  const ui=createAppUi({env:{STRATA_UI_MODE:'window'},createUpdater:({env})=>env.STRATA_SHELL_TOKEN?{
    download:async()=>calls.push('stage'),apply:async()=>calls.push('apply'),tray:async()=>({available:true}),
  }:null});
  ui.setBridge({url:'http://127.0.0.1:23456',token:'a'.repeat(64)});
  await ui.updater.download(); assert.deepEqual(calls,['stage']);
  await ui.updater.apply(); assert.deepEqual(calls,['stage','apply']);
  assert.ok((await ui.tray()).available);
  await ui.switchToBrowser({openPage:false});
  assert.equal((await ui.tray()).available,false);
});

test('SQL recovery gate holds the profile, preserves a later conversation, refuses changed pins and newer schemas', async t => {
  const data=mkdtempSync(join(tmpdir(),'strata-recovery-'));
  removeLast(t,data);
  const home=join(data,'history');
  mkdirSync(join(home,'chats'),{recursive:true});
  writeFileSync(join(home,'active'),'sqlite');
  const db=new DatabaseSync(join(home,'library.sqlite'));
  stopFirst(t,()=>db.close());
  db.exec(schema);
  const engine={identity:'package-1',active:true,pinned:true,version:'1'};
  const control={version:'1.0',engines:async()=>({policy_version:1,families:[{family:'qwen',engines:[engine]}]}), downloadsList:async()=>({active:0})};
  await saveRecoverySet({directory:data,control,plan:review(),snapshot:{}});
  const record=readFileSync(recoveryRecord(data,'app','1.2.3'),'utf8');
  assert.ok(JSON.parse(record).engines[0].packages[0].pinned);
  // An unsuccessful install of the next release must not replace the record.
  await saveRecoverySet({directory:data,control,plan:{...review(),target:'1.2.4'},snapshot:{}});
  db.exec("INSERT INTO chats VALUES ('new',1,'','{}',0,0,0,'New chat',0,'{}',NULL,NULL)");
  const args={data,current:'1.2.3',previous:'1.2.2',control};
  const guard=await inspectRecovery(args);
  await assert.rejects(inspectRecovery(args),/using this profile/);
  guard.close();
  assert.equal(db.prepare('SELECT id FROM chats').get().id,'new');
  engine.pinned=false;await assert.rejects(inspectRecovery(args),/pins/);
  engine.pinned=true;db.exec('PRAGMA user_version=2');
  await assert.rejects(inspectRecovery(args),/Incompatible/);
  assert.equal(db.prepare('SELECT id FROM chats').get().id,'new');
});

test('tray follows completion time in the active workspace, never read time or archived, interrupted or removed replies', async () => {
  const result=await build({entryPoints:['src/lib/tray-chat.ts'],bundle:true,format:'esm',write:false});
  const {latestFinishedChat}=await import('data:text/javascript;base64,'+Buffer.from(result.outputFiles[0].text).toString('base64'));
  const chat=(id,completedAt,extra={})=>({id,workspace:'/a',messages:[{role:'assistant',content:'ok',completedAt}],...extra});
  const library={activeWorkspace:'a',workspaces:[{id:'a',path:'/a'},{id:'b',path:'/b'}],sessions:[
    chat('old',12,{updatedAt:new Date().toISOString()}),chat('success',14),chat('other',44,{workspace:'/b'}),
    chat('deleted',42,{trashedAt:'today'}),chat('archived',43,{archived:true}),
    chat('partial',null),chat('failed',23,{messages:[{role:'assistant',content:'x',completedAt:23,interrupted:true}]}),
  ]};
  assert.equal(latestFinishedChat(library),'success');
  library.sessions[1].workspace='/b';assert.equal(latestFinishedChat(library),'old');
  library.sessions[0].archived=true;assert.equal(latestFinishedChat(library),'');
});

test('failed replies never mask the last success in legacy and incremental history summaries', t => {
  const db=new DatabaseSync(':memory:');
  t.after(()=>db.close());
  db.exec(schema);
  const chats=createSqlChats(db), meta={id:'one',title:'Test'};
  const success={id:'a',role:'assistant',content:'Done',completedAt:78};
  const failure={id:'b',role:'assistant',content:'Oops',completedAt:99,error:'Failed'};
  assert.equal(legacySummary({...meta,messages:[success,failure]}).latestFinishedAt,78);
  chats.save(meta.id,JSON.stringify({...meta,messages:[success]}),{baseRev:0});
  const result=chats.save(meta.id,JSON.stringify({meta,from:1,messages:[failure]}),{delta:true,baseRev:1,operationId:'append'});
  assert.equal(result.entry.summary.latestFinishedAt,78);
});

test('close preference survives upgrade and changing minimize behavior', t => {
  const dir=mkdtempSync(join(tmpdir(),'strata-tray-'));
  t.after(()=>rmSync(dir,{recursive:true,force:true}));
  const file=join(dir,'shell-prefs.json');
  writeShellPrefs({tray:true},file);writeShellPrefs({minimize:false},file);
  assert.equal(readShellPrefs(file).tray,true);assert.equal(readShellPrefs(file).minimize,false);
});

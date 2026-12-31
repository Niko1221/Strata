import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, writeFileSync, renameSync, rmSync, mkdirSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { launchRecord, checkRevision, unchanged } from '../server/local-readiness.mjs';
import { createDownloads } from '../server/downloads.mjs';

test('local launch · same-size replacement, detached volume and engine pin invalidate a reviewed launch', t=>{
 const root=mkdtempSync(join(tmpdir(),'strata-stamp-'));
 t.after(()=>rmSync(root,{recursive:true,force:true}));
 const file=join(root,'part.gguf'),path=join(root,'strata-build.json');
 const config={args:['--native',file]},raw=JSON.stringify(config);
 writeFileSync(path,raw);writeFileSync(file,'ABCD');
 const record=()=>launchRecord({entry:{model:'build',ready:true},engine:{usable:true,componentsDir:root},path,raw,config});
 const reviewed=record();
 assert.equal(unchanged(reviewed),true);
 assert.throws(()=>checkRevision(reviewed,'another-build',raw),/changed/);
 writeFileSync(join(root,'other'),'WXYZ');renameSync(join(root,'other'),file);
 assert.equal(unchanged(reviewed),false);
 const next=record();mkdirSync(join(root,'.updates'));writeFileSync(join(root,'.updates/state.json'),'{}');
 assert.equal(unchanged(next),false);
 const final=record();rmSync(file);assert.equal(unchanged(final),false);
});

test('local launch · a missing optional reader only blocks saved explicit requests', ()=>{
 const decide=(entry,config={})=>launchRecord({entry,config,raw:'{}',native:true}).readiness;
 const entry={ready:true,picturesMissing:true};
 assert.equal(decide(entry).action,'load');
 assert.equal(decide(entry,{ui_vision_chosen:true,ui_vision_enabled:true}).missing,'vision');
 assert.equal(decide({ready:false,custom:true}).action,'locate');
 assert.equal(decide({ready:false}).action,'repair');
});

test('per-job mirror change is validated and leaves the global preference alone', async ()=>{
 const calls=[];
 const downloads=createDownloads({control:{downloadsAction:(...args)=>calls.push(args)}});
 assert.throws(()=>downloads.source('one','https://invalid.invalid'));
 await downloads.source('one','modelscope');
 assert.deepEqual(calls,[['source','one',{source:'modelscope'}]]);
});

test('Control · only stopped or stale owner slots can be reclaimed',async()=>{
 const { createControl }=await import('../server/control-runtime.mjs');
 const runtime=createControl({control:{dir:'/unused',python:'/unused'}});
 for(const state of ['starting','ready','failed','unknown','stopping','stopped','stale']){
   runtime.status=async()=>({state});
   if(state==='stopped'||state==='stale')await runtime.requireFreeSlot('app-1');
   else await assert.rejects(runtime.requireFreeSlot('app-1'),/session/);
 }
});

test('local launch · a shape pin invalidates that family even while its old package stays installed', t => {
  const root = mkdtempSync(join(tmpdir(), 'strata-shape-'));
  t.after(() => rmSync(root, {recursive:true, force:true}));
  const stateDir = join(root, 'shapes', 'q4_lite', '.updates');
  mkdirSync(stateDir, {recursive:true});
  const record = engineShape => launchRecord({entry:{model:'demo',ready:true},
    config:{},raw:'{}',native:true,engine:{componentsDir:root},proof:{schema:1,parts:[],engineShape}});
  const q4 = record('q4_lite'), other = record('inkling2');
  assert.equal(unchanged(q4), true);
  writeFileSync(join(stateDir, 'state.json'), '{"engine":{"pinned":"v2"}}');
  assert.equal(unchanged(q4), false);
  assert.throws(() => checkRevision(q4, q4.readiness.revision, '{}'), /changed/);
  assert.equal(unchanged(other), true);
});

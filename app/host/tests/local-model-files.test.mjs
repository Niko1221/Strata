import test from 'node:test';
import assert from 'node:assert/strict';
import { copyFileSync, existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, realpathSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { basename, dirname, join } from 'node:path';
import { tmpdir } from 'node:os';
import { inspectLocalFiles, reviewLocalFiles, verifyLocalFiles, rememberLocalFiles, relinkLocalFiles } from '../server/local-model-files.mjs';
import { checkInstallConsent } from '../server/install-review.mjs';

function fixture(t) {
  const root = realpathSync(mkdtempSync(join(tmpdir(),'strata-own-model-')));
  t.after(() => rmSync(root,{recursive:true,force:true}));
  const library = join(root,'models'), input = join(root,'mine'), target = join(root,'moved');
  for (const dir of [input,library,target]) mkdirSync(dir);
  const names = ['own-00001-of-00002.gguf','own-00002-of-00002.gguf','mmproj.gguf'];
  const source = join(input,names[0]);
  for (const name of names) {
    writeFileSync(join(input,name),'GGUF'+name);
    copyFileSync(join(input,name),join(target,name));
  }
  writeFileSync(join(input,'notes.txt'),'private notes');
  const args = {reviewDownload:true, family:'inkling-2-mini', model:'SQ-15', custom_label:'Mine',gguf_dir:source,ownFiles:'copy'};
  const path = join(root,'strata-inkling-2-mini-custom-mine.json');
  const entry = {model:'mine',readiness:{action:'locate',revision:'rev'}};
  const config = {custom:true,custom_source:source,display_name:'Mine',base_model:args.model,base_family:args.family,
    args:['--native',source,'--ctx','1234'],vision:{mmproj:join(input,names[2])},exe:'/engine',own_gguf_dir:input,
    own_gguf_files:{shard1:source,shard2:join(input,names[1])},log:join(input,'leave.log')};
  writeFileSync(path,JSON.stringify(config));
  const options = {root:library,freeOn:()=>1e9,progress(){},signal:new AbortController().signal,
    record:()=>({entry,path,config:JSON.parse(readFileSync(path))}),
    preview:async source => ({
      model_dir:dirname(source), file_count:2, file_set_status:'plausible',
      files:names.slice(0,2).map(name => {
        const path=join(dirname(source),name);
        return {name,path,bytes:statSync(path).size};
      }),
      projectors:[{name:names[2],status:'ok'}],
      candidate_selection:{family:args.family,model:args.model,custom:true},
    })};
  return {args,options,names,source,target,library,config};
}

test('copy is exclusive, reviewed, and limited to the exact checked files', async t => {
  const {args,options,names,source} = fixture(t);
  const local = await inspectLocalFiles(args,options);
  const review = reviewLocalFiles(local);
  assert.equal(review.plan.disk_required_gb,local.bytes/1e9);
  assert.equal(review.plan.copy_target,join(local.folder,basename(source)));
  assert.equal(existsSync(local.folder),false);
  checkInstallConsent(review.review.key,review);
  await assert.rejects(inspectLocalFiles(args,{...options,freeOn:()=>null}),/space/);
  await assert.rejects(verifyLocalFiles(local,{...options,freeOn:()=>local.bytes-1}),/space/);
  assert.equal(existsSync(local.folder),false);
  await verifyLocalFiles(local,options);
  assert.deepEqual(readdirSync(local.folder).sort(),[...names].sort());
  for (const name of names) assert.deepEqual(readFileSync(join(local.folder,name)),readFileSync(join(dirname(source),name)));
  await assert.rejects(inspectLocalFiles(args,options),/already exists/);
  await assert.rejects(verifyLocalFiles(local,options),/EEXIST/);
  assert.deepEqual(readFileSync(review.plan.copy_target),readFileSync(source));
});

test('consent expires on a same-size shard replacement or lost source and copy never follows a guessed path', async t => {
  const {args,options,source,names} = fixture(t);
  const local = await inspectLocalFiles(args,options);
  const setup = {review:{key:'plan'}};
  const review = reviewLocalFiles(local,setup);
  const shard = join(dirname(source),names[1]);
  writeFileSync(shard,'x'.repeat(statSync(shard).size));
  const changed = await inspectLocalFiles(args,options);
  assert.notEqual(review.review.key,reviewLocalFiles(changed,setup).review.key);
  await assert.rejects(verifyLocalFiles(local,options),/changed/);
  await assert.rejects(inspectLocalFiles({...args,gguf_files:{model:'/other'}},options),/changed/);
  await assert.rejects(inspectLocalFiles(args,{...options,preview:async source => {
    const preview=await options.preview(source);
    preview.files[0].name='../other.gguf';
    return preview;
  }}),/changed/);
  rmSync(shard);
  await assert.rejects(verifyLocalFiles(changed,options));
  assert.equal(existsSync(changed.folder),false);
});

test('cancellation never removes originals or unrelated files', async t => {
  const {args,options,source} = fixture(t);
  const local = await inspectLocalFiles(args,options);
  const cancel = new AbortController();
  await assert.rejects(verifyLocalFiles(local,{...options,signal:cancel.signal,progress() {
    writeFileSync(join(local.folder,'unrelated'),'keep');
    cancel.abort();
  }}),{name:'AbortError'});
  assert.deepEqual(readdirSync(local.folder),['unrelated']);
  assert.ok(existsSync(source));
});

test('a relink checks digests and config stamps, and preserves ID, settings, original files and unrelated paths', async t => {
  const {args,options,names,source,target,config} = fixture(t);
  const local = await inspectLocalFiles({...args,ownFiles:'link'},options);
  const manifest = await verifyLocalFiles(local,options);
  rememberLocalFiles(options.record(),local,manifest);
  const moved = join(target,names[0]);
  const request = {...args,ownFiles:'relink',relinkId:'mine',expectedRevision:'rev',gguf_dir:moved};
  await assert.rejects(inspectLocalFiles({...request,expectedRevision:'wrong'},options),/match/);
  const original = readFileSync(moved);
  writeFileSync(moved,Buffer.alloc(original.length));
  const impostor = await inspectLocalFiles(request,options);
  const wrong = await verifyLocalFiles(impostor,options);
  assert.throws(()=>relinkLocalFiles(impostor,wrong),/match/);
  assert.equal(options.record().config.custom_source,source);
  writeFileSync(moved,original);
  const stale = await inspectLocalFiles(request,options);
  const next = await verifyLocalFiles(stale,options);
  writeFileSync(stale.path,JSON.stringify({...stale.config,temperature:0.6}));
  assert.throws(()=>relinkLocalFiles(stale,next),/match/);
  const reviewed = await inspectLocalFiles(request,options);
  relinkLocalFiles(reviewed,await verifyLocalFiles(reviewed,options));
  const updated = options.record().config;
  assert.equal(updated.custom_source,moved);
  assert.equal(updated.own_gguf_dir,target);
  assert.equal(updated.own_gguf_files.shard2,join(target,names[1]));
  assert.equal(updated.vision.mmproj,join(target,names[2]));
  assert.equal(updated.temperature,0.6);
  assert.equal(updated.exe,config.exe);
  assert.equal(updated.log,config.log);
  assert.deepEqual(updated.args,['--native',moved,'--ctx','1234']);
  assert.deepEqual(readFileSync(source),original);
});

test('a moved pack updates verified sidecar paths and refuses an unverified tokenizer or drafter', async t => {
  const {args,options,names,source,target,library,config} = fixture(t);
  const {path} = options.record();
  const local = await inspectLocalFiles({...args,ownFiles:'link'},options);
  rememberLocalFiles(options.record(),local,await verifyLocalFiles(local,options));
  const request = {...args,ownFiles:'relink',relinkId:'mine',expectedRevision:'rev',gguf_dir:join(target,names[0])};
  const saved = {...options.record().config, nemochonk_vision:config.vision.mmproj,
    tokenizer:join(library,'tokenizer-serve'),nemochonk_dmtp5:join(library,'draft.strata')};
  for (const [key,name] of [['tokenizer','tokenizer-serve'],['nemochonk_dmtp5','draft.strata']]) {
    const unresolved = {...saved,[key]:join(dirname(source),name)};
    writeFileSync(path,JSON.stringify(unresolved));
    await assert.rejects(inspectLocalFiles(request,options),/needs preparation/);
    assert.deepEqual(options.record().config,unresolved);
  }
  writeFileSync(path,JSON.stringify(saved));
  const reviewed = await inspectLocalFiles(request,options);
  relinkLocalFiles(reviewed,await verifyLocalFiles(reviewed,options));
  const updated = options.record().config;
  assert.equal(updated.nemochonk_vision,join(target,names[2]));
  assert.equal(updated.tokenizer,saved.tokenizer);
  assert.equal(updated.nemochonk_dmtp5,saved.nemochonk_dmtp5);
});

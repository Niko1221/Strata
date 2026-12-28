import {test} from 'node:test';
import assert from 'node:assert/strict';
import {mkdtempSync, rmSync, truncateSync, writeFileSync} from 'node:fs';
import {join} from 'node:path';
import {tmpdir} from 'node:os';
import {
  applyHyDraft,
  companionList,
  draftList,
  hyDraftList,
  normalizeHyDraft,
  offerDeclined,
} from '../server/drafter-options.mjs';
import {HY4_DFLY_FILE, HY4_GSQ_RCO_DFLY_FILE} from '../server/hy4.mjs';
import {companionEngine} from '../server/native-companions.mjs';

test('a model can advertise zero, one, two or three supported methods without leaking other models or changing Auto', () => {
  const ids = ['mtp','dflash2','dspark'];
  const candidates = ids.map(id=>({id,state:id==='mtp'?'ready':'download',gb:1.2}));
  for (let count=0;count<=3;count++) {
    const allowed = ids.slice(0,count);
    const list = draftList([...candidates,...candidates, {id:'bogus',state:'ready'}],allowed,'mtp');
    assert.deepEqual(list.options.map(x=>x.id),allowed);
    assert.equal(list.auto,count?'mtp':'off');
  }
  assert.equal(draftList(candidates,ids,'dflash2').auto,'off');
  assert.equal(draftList([...candidates].reverse(),ids,'mtp').auto,'mtp');
});
test('not now is isolated by model and method, including older unscoped preferences', () => {
  const config = {ui_drafter_declined:['mtp'],ui_drafter_offer:'declined'};
  assert.equal(offerDeclined(config,'mtp'),true);
  assert.equal(offerDeclined(config,'dflash2'),false);
  assert.equal(offerDeclined({},'mtp'),false);
  assert.equal(offerDeclined({ui_drafter_offer:'declined'},'mtp'),true);
});
test('legacy MTP-capable Hy4 trunk keeps both methods and swaps complete argument sets even after Off or removal', t => {
  const dir=mkdtempSync(join(tmpdir(),'hy-choice-'));
  t.after(()=>rmSync(dir,{recursive:true,force:true}));
  const file=join(dir,'draft.gguf');
  writeFileSync(file,'GGUF');
  const args=['--native','Hy4-Flash-Q4_K_M_MTP_Q8_0-00001-of-00002.gguf','--draft','dfly2.1','--draft-model',file,'--draft-max','5','--draft-window','confidence','--context','8192'];
  const original={args,hy4_gguf_build:'Q4_K_M_MTP_Q8_0',mtp:false,drafting:'dfly2.1'};
  assert.deepEqual(hyDraftList(original,dir).options.map(o=>[o.id,o.state]),[['mtp','ready'],['dfly2.1','ready']]);
  assert.equal(hyDraftList(original,dir).auto,'dfly2.1');
  for (const id of ['mtp','off','dfly2.1','auto']) {
    const cfg={...original};
    applyHyDraft(cfg,dir,id);
    assert.deepEqual(cfg.args.slice(0,4),['--native','Hy4-Flash-Q4_K_M_MTP_Q8_0-00001-of-00002.gguf','--context','8192']);
    assert.equal(cfg.args.includes('--mtp'),id==='mtp');
    assert.equal(cfg.args.includes('--draft-model'),id==='dfly2.1'||id==='auto');
    assert.equal(cfg.args.includes('--draft-window'),cfg.args.includes('--draft-model'));
    assert.equal(cfg.args.includes('--draft-tokens'),id==='mtp');
    if (id==='dfly2.1'||id==='auto') assert.equal(cfg.args[cfg.args.indexOf('--draft-max')+1],'5');
    assert.equal(original.args,args);
  }
  rmSync(file);
  assert.throws(()=>applyHyDraft({...original},dir,'dfly2.1'), /unavailable/);
  assert.equal(hyDraftList(original,dir).auto,'mtp');
  // A config that originally carried --mtp (even without MTP_Q8_0 in the filename) also marks MTP ready.
  const withMtpFlag = {args:['--native','custom-hy4.gguf','--mtp','--draft-tokens','3'],mtp:true,drafting:'mtp'};
  assert.equal(hyDraftList(withMtpFlag,dir).options.find(o=>o.id==='mtp').state,'ready');
  assert.equal(hyDraftList(withMtpFlag,dir).auto,'mtp');
});

test('Hy4.1 CUDA/SYCL/HIP canonicalize DFly2.1 while preserving backend --draft token and ARCH-18 C4 omitted --draft-max', t => {
  const dir=mkdtempSync(join(tmpdir(),'hy-backends-'));
  t.after(()=>rmSync(dir,{recursive:true,force:true}));
  const dfly=join(dir,HY4_GSQ_RCO_DFLY_FILE);
  writeFileSync(dfly,'GGUF');

  assert.equal(normalizeHyDraft('dfly'),'dfly2.1');
  assert.equal(normalizeHyDraft('dfly21'),'dfly2.1');
  assert.equal(normalizeHyDraft('dfly2.1'),'dfly2.1');
  assert.equal(normalizeHyDraft('off'),'off');

  // CUDA: hy4_flash.py writes drafting:"dfly2.1" with --draft dfly and omits --draft-max so C++ auto-tunes K.
  const cudaCfg={
    arch:'hy4-flash', backend:'cuda', hy4_gguf_build:'GSQ-RCO-IQ2_XXS', mtp:false, drafting:'dfly2.1',
    args:['--native',join(dir,'Hy4.1-flash-GSQ-RCO-IQ2_XXS.gguf'),'--context','131072','--draft','dfly','--draft-model',dfly,'--draft-window','confidence'],
  };
  const cudaList=hyDraftList(cudaCfg,dir);
  assert.deepEqual(cudaList.options.map(o=>[o.id,o.state]),[['mtp','unavailable'],['dfly2.1','ready']]);
  assert.equal(cudaList.auto,'dfly2.1');

  for (const choice of ['dfly2.1','auto','dfly']) {
    const copy={...cudaCfg};
    applyHyDraft(copy,dir,choice);
    assert.equal(copy.drafting,'dfly2.1');
    assert.equal(copy.args[copy.args.indexOf('--draft')+1],'dfly');
    assert.equal(copy.args[copy.args.indexOf('--draft-model')+1],dfly);
    assert.equal(copy.args[copy.args.indexOf('--draft-window')+1],'confidence');
    assert.equal(copy.args.includes('--draft-max'),false,'must never inject --draft-max 3 over C++ K auto-tuner');
  }

  // Round-trip Off -> DFly2.1 on CUDA/SYCL/HIP re-emits each backend's exact --draft CLI token without --draft-max.
  for (const [backend, expectedToken] of [['cuda','dfly'],['sycl','dfly21'],['hip','dfly2.1']]) {
    const cfg={
      arch:'hy4-flash', backend, hy4_gguf_build:'GSQ-RCO-IQ2_XXS', hy4_dfly:dfly, drafting:'off',
      args:['--native',join(dir,'Hy4.1-flash-GSQ-RCO-IQ2_XXS.gguf'),'--context','131072'],
    };
    applyHyDraft(cfg,dir,'dfly2.1');
    assert.equal(cfg.drafting,'dfly2.1');
    assert.equal(cfg.args[cfg.args.indexOf('--draft')+1],expectedToken,backend);
    assert.equal(cfg.args[cfg.args.indexOf('--draft-model')+1],dfly,backend);
    assert.equal(cfg.args[cfg.args.indexOf('--draft-window')+1],'confidence',backend);
    assert.equal(cfg.args.includes('--draft-max'),false,backend);
  }

  // Explicit --draft-max is preserved when already present.
  const explicitMax={...cudaCfg,args:[...cudaCfg.args,'--draft-max','6']};
  applyHyDraft(explicitMax,dir,'dfly2.1');
  assert.equal(explicitMax.args[explicitMax.args.indexOf('--draft-max')+1],'6');
});

test('Hy4.1 Metal emits --draft dfly21 --draft-model, preserves optional --draft-tokens, and never injects --draft-max or --draft-window', t => {
  const dir=mkdtempSync(join(tmpdir(),'hy-metal-'));
  t.after(()=>rmSync(dir,{recursive:true,force:true}));
  const dfly=join(dir,HY4_GSQ_RCO_DFLY_FILE);
  writeFileSync(dfly,'GGUF');
  const baseArgs=['--native',join(dir,'Hy4.1-flash-GSQ-RCO-IQ2_XXS.gguf'),'--pack',join(dir,'pack'),'--context','131072','--serve'];

  // Metal C4 (no --draft-tokens)
  const metalAuto={
    arch:'hy4-flash', backend:'metal', hy4_gguf_build:'GSQ-RCO-IQ2_XXS', drafting:'dfly2.1', mtp:false,
    args:[...baseArgs,'--draft','dfly21','--draft-model',dfly],
  };
  applyHyDraft(metalAuto,dir,'dfly2.1');
  assert.deepEqual(metalAuto.args,[...baseArgs,'--draft','dfly21','--draft-model',dfly]);
  assert.equal(metalAuto.args.includes('--draft-max'),false);
  assert.equal(metalAuto.args.includes('--draft-window'),false);
  assert.equal(metalAuto.args.includes('--draft-tokens'),false);

  // Metal with explicit --draft-tokens 5 (preserved)
  const metalExplicit={
    arch:'hy4-flash', backend:'metal', hy4_gguf_build:'GSQ-RCO-IQ2_XXS', drafting:'dfly2.1', mtp:false,
    args:[...baseArgs,'--draft','dfly21','--draft-model',dfly,'--draft-tokens','5'],
  };
  applyHyDraft(metalExplicit,dir,'auto');
  assert.deepEqual(metalExplicit.args,[...baseArgs,'--draft','dfly21','--draft-model',dfly,'--draft-tokens','5']);
  assert.equal(metalExplicit.args.includes('--draft-max'),false);
  assert.equal(metalExplicit.args.includes('--draft-window'),false);

  // Metal binary exe without backend field, returning from Off
  const metalExeOnly={
    arch:'hy4-flash', exe:'component:strata-hy4-metal', hy4_gguf_build:'GSQ-RCO-IQ2_XXS', hy4_dfly:dfly, drafting:'off',
    args:[...baseArgs],
  };
  applyHyDraft(metalExeOnly,dir,'dfly2.1');
  assert.deepEqual(metalExeOnly.args,[...baseArgs,'--draft','dfly21','--draft-model',dfly]);
});

test('Hy4.1 discovers official GSQ-RCO dfly-Hy4.1-flash-Q8_0.gguf, cfg.hy4_dfly, and AngelSlim DFly with >100MB guard', t => {
  const dir=mkdtempSync(join(tmpdir(),'hy-gsq-dfly-'));
  t.after(()=>rmSync(dir,{recursive:true,force:true}));
  const trunk=join(dir,'Hy4.1-flash-GSQ-RCO-IQ2_XXS.gguf');
  writeFileSync(trunk,'GGUF');
  const offCfg={arch:'hy4-flash',backend:'cuda',hy4_gguf_build:'GSQ-RCO-IQ2_XXS',drafting:'off',args:['--native',trunk,'--context','131072']};

  // Truncated sibling file (<= 100 MB) is not treated as ready.
  const gsqDfly=join(dir,HY4_GSQ_RCO_DFLY_FILE);
  writeFileSync(gsqDfly,'GGUF');
  assert.equal(hyDraftList(offCfg,dir).options.find(o=>o.id==='dfly2.1').state,'unavailable');
  assert.equal(hyDraftList(offCfg,dir).auto,'off');

  // Valid GSQ-RCO sibling (> 100 MB) is discovered even after switching to Off.
  truncateSync(gsqDfly, 100_000_001);
  assert.equal(hyDraftList(offCfg,dir).options.find(o=>o.id==='dfly2.1').state,'ready');
  assert.equal(hyDraftList(offCfg,dir).auto,'dfly2.1');
  const restored={...offCfg};
  applyHyDraft(restored,dir,'dfly2.1');
  assert.equal(restored.args[restored.args.indexOf('--draft')+1],'dfly');
  assert.equal(restored.args[restored.args.indexOf('--draft-model')+1],gsqDfly);

  // An active .part marker alongside a discovered sibling blocks readiness.
  writeFileSync(gsqDfly+'.part','downloading');
  assert.equal(hyDraftList(offCfg,dir).options.find(o=>o.id==='dfly2.1').state,'unavailable');
  rmSync(gsqDfly+'.part');
  rmSync(gsqDfly);

  // AngelSlim fallback filename Hy4.1-flash-DFly2.1-Q8_0.gguf (> 100 MB) is also discovered.
  const angelDfly=join(dir,HY4_DFLY_FILE);
  writeFileSync(angelDfly,'GGUF');
  truncateSync(angelDfly, 100_000_001);
  assert.equal(hyDraftList(offCfg,dir).options.find(o=>o.id==='dfly2.1').state,'ready');
  const angelRestored={...offCfg};
  applyHyDraft(angelRestored,dir,'auto');
  assert.equal(angelRestored.args[angelRestored.args.indexOf('--draft-model')+1],angelDfly);
  rmSync(angelDfly);

  // Explicitly configured cfg.hy4_dfly works even with small dummy test files.
  const smallDfly=join(dir,'custom-dfly.gguf');
  writeFileSync(smallDfly,'GGUF');
  const withKey={...offCfg,hy4_dfly:smallDfly};
  assert.equal(hyDraftList(withKey,dir).options.find(o=>o.id==='dfly2.1').state,'ready');
  applyHyDraft(withKey,dir,'dfly2.1');
  assert.equal(withKey.args[withKey.args.indexOf('--draft-model')+1],smallDfly);
});

test('MTP-less Hy4.1-Flash trunks (GSQ-RCO, AngelSlim, Xylolabs) never advertise MTP as ready and fall back Auto to Off', t => {
  const dir=mkdtempSync(join(tmpdir(),'hy-no-mtp-'));
  t.after(()=>rmSync(dir,{recursive:true,force:true}));
  for (const [build, file] of [
    ['GSQ-RCO-IQ2_XXS', 'Hy4.1-flash-GSQ-RCO-IQ2_XXS.gguf'],
    ['GSQ-RCO-Q3_K_S', 'Hy4.1-flash-GSQ-RCO-Q3_K_S.gguf'],
    ['IQ2_CH', 'Hy4.1-flash-IQ2_CH-00001-of-00002.gguf'],
    ['Q4_K_M', 'Hy4.1-flash-Q4_K_M-00001-of-00002.gguf'],
    ['IQ3_S', 'Hy4.1-flash-IQ3_S-00001-of-00002.gguf'],
  ]) {
    const cfg={
      arch:'hy4-flash', backend:'cuda', hy4_gguf_build:build, model_name:`hy4-flash-${build.toLowerCase()}`,
      mtp:false, drafting:'mtp', args:['--native',join(dir,file),'--context','131072'],
    };
    const list=hyDraftList(cfg,dir);
    const mtpRow=list.options.find(o=>o.id==='mtp');
    assert.equal(mtpRow.state,'unavailable',build);
    assert.match(mtpRow.reason,/no built-in MTP head/,build);
    assert.equal(list.auto,'off',`${build} Auto falls back to off when DFly is absent`);
    assert.throws(()=>applyHyDraft({...cfg},dir,'mtp'),/unavailable/,build);
    const autoCfg={...cfg};
    applyHyDraft(autoCfg,dir,'auto');
    assert.equal(autoCfg.drafting,'off',build);
    assert.equal(autoCfg.args.includes('--mtp'),false,build);
  }
});

test('DeepSeek and Glimmer use their own companion paths, not the Qwen download', t=>{
  const dir=mkdtempSync(join(tmpdir(),'sidecar-'));
  t.after(()=>rmSync(dir,{recursive:true,force:true}));
  for (const [exe,id] of [['strata-dsv41','dspark'],['strata-glimmer','dflash2']]){
    const cfg={exe:'component:'+exe,args:['--model','model.gguf']};
    const engine=companionEngine(cfg);
    assert.ok(engine);
    assert.equal(companionList(cfg,engine,dir).options[0].state,'unavailable');
    writeFileSync(join(dir,engine.file),'GGUF');
    const list=companionList(cfg,engine,dir);
    assert.deepEqual(list.options.map(o=>[o.id,o.state]),[[id,'ready']]);
    assert.equal(list.auto,'off');
  }
});

test('the picker follows the validated adapter inventory, including three methods and stale choices', async () => {
  let inventoryChoices;
  try {
    const {transform} = await import('esbuild');
    const {readFileSync} = await import('node:fs');
    const {code} = await transform(readFileSync(new URL('../src/lib/drafting.ts',import.meta.url), 'utf8'), {loader:'ts',format:'esm'});
    ({inventoryChoices} = await import('data:text/javascript;base64,' + Buffer.from(code).toString('base64')));
  } catch (err) {
    if (err?.code !== 'ERR_MODULE_NOT_FOUND') throw err;
    ({inventoryChoices} = await import('../src/lib/drafting.ts'));
  }
  const defaults = ['auto','mtp','off'];
  const ids = ['mtp','dflash2','dspark'];
  const rows = ids.map(id=>({id,state:'ready'}));
  for (const n of [1,2,3]) {
    const list = draftList(rows, ids.slice(0,n), 'mtp');
    assert.deepEqual(inventoryChoices(defaults,list.options,'mtp'), ['auto',...ids.slice(0,n),'off']);
  }
  assert.deepEqual(inventoryChoices(defaults,rows.slice(1),'mtp'), ['auto','dflash2','dspark','mtp','off']);
  assert.deepEqual(inventoryChoices(defaults,undefined,'off'), defaults);
  assert.equal(inventoryChoices(null,rows,'auto'),null);
});
test('a stale method from another engine cannot be submitted as a native setting', async () => {
  const {validateNativeSettings: validate} = await import('../server/native-settings.mjs');
  const qwen = {exe:'component:strata-engine'};
  for (const drafting of ['dspark','dfly','dfly2','dfly2.1']) assert.throws(()=>validate({drafting},qwen),/supported option/);
  const inkling = {exe:'component:strata-inkling'};
  assert.deepEqual(validate({drafting:'dspark'},inkling),{drafting:'dspark'});
  assert.throws(()=>validate({drafting:'mtp'},inkling),/supported option/);
  assert.throws(()=>validate({drafting:'dflash2'},{arch:'hy4-flash'}),/supported option/);
});

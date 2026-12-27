import {test} from 'node:test';
import assert from 'node:assert/strict';
import {mkdtempSync, rmSync, writeFileSync} from 'node:fs';
import {join} from 'node:path';
import {tmpdir} from 'node:os';
import {applyHyDraft, companionList, draftList, hyDraftList, offerDeclined} from '../server/drafter-options.mjs';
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
test('Hy4.1 keeps both files and swaps complete argument sets even after Off or removal', t => {
  const dir=mkdtempSync(join(tmpdir(),'hy-choice-'));
  t.after(()=>rmSync(dir,{recursive:true,force:true}));
  const file=join(dir,'draft.gguf');
  writeFileSync(file,'GGUF');
  const args=['--native','model.gguf','--draft','dfly2.1','--draft-model',file,'--draft-max','5','--draft-window','confidence','--context','8192'];
  const original={args,mtp:false,drafting:'dfly2.1'};
  assert.deepEqual(hyDraftList(original,dir).options.map(o=>o.state),['ready','ready']);
  for (const id of ['mtp','off','dfly2.1','auto']) {
    const cfg={...original};
    applyHyDraft(cfg,dir,id);
    assert.deepEqual(cfg.args.slice(0,4),['--native','model.gguf','--context','8192']);
    assert.equal(cfg.args.includes('--mtp'),id==='mtp');
    assert.equal(cfg.args.includes('--draft-model'),id==='dfly2.1'||id==='auto');
    assert.equal(cfg.args.includes('--draft-window'),cfg.args.includes('--draft-model'));
    assert.equal(cfg.args.includes('--draft-tokens'),id==='mtp');
    assert.equal(original.args,args);
  }
  rmSync(file);
  assert.throws(()=>applyHyDraft({...original},dir,'dfly2.1'), /unavailable/);
  assert.equal(hyDraftList(original,dir).auto,'mtp');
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
  const {transform} = await import('esbuild');
  const {readFileSync} = await import('node:fs');
  const {code} = await transform(readFileSync(new URL('../src/lib/drafting.ts',import.meta.url), 'utf8'), {loader:'ts',format:'esm'});
  const {inventoryChoices} = await import('data:text/javascript;base64,' + Buffer.from(code).toString('base64'));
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

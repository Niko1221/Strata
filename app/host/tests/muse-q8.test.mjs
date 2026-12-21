import test from 'node:test';
import assert from 'node:assert/strict';
import { resolve } from 'node:path';
import { EventEmitter } from 'node:events';
import { PassThrough } from 'node:stream';
import { benchmark, modelArgs, presets } from '../server/muse-bench.mjs';
import { chat, start, status, stop } from '../server/muse-chat.mjs';
import { museSelection } from '../server/muse-selection.mjs';
import { Q8_LABEL, Q8_PRESET as key, museVariant } from '../src/lib/muse-variant.ts';
import { sidebarModel } from '../src/lib/composer-model.ts';

// Paths are inert labels. Test callbacks replace every device query and spawn.
const env = {
  STRATA_MUSE_PYTHON: resolve('python'), STRATA_MUSE_SCRIPT: resolve('bench.py'),
  STRATA_MUSE_ENGINE: resolve('runner'), STRATA_MUSE_DENSE: resolve('dense.gguf'),
  STRATA_MUSE_MOE4: resolve('Q4_K.gguf'), STRATA_MUSE_MOE4_Q8_0: resolve('Q8 選択', 'renamed.gguf'),
  STRATA_MUSE_QSA_INDEX: resolve('shared Muse.qsa'), STRATA_MUSE_DEVICE:'0',
  STRATA_MUSE_JULIETTA_LAYER0: resolve('layer0.mgjt'), STRATA_MUSE_JULIETTA_DRAFT: resolve('draft.bin'),
};
const cards = [{index:1,name:'A',bus:'0000:04:00.0'}, {index:0,name:'B',bus:'0000:01:00.0'}];
const query = async () => ({stdout:'0, 00000000:01:00.0, B\n1, 00000000:04:00.0, A\n'});
const selected = {cards, qsa:false, vramOnly:false, ram:16384, vram:8192};
const flag = (args, name) => {
  assert.equal(args.filter(x => x === name).length, 1, name);
  return args[args.indexOf(name) + 1];
};
const worker = () => Object.assign(new EventEmitter(), {
  stdin:new PassThrough(), stdout:new PassThrough(), stderr:new PassThrough(),
});

test('Q8_0 is opt-in, distinct and never inherits the Q4 router or draft', async () => {
  assert.deepEqual(presets(env), ['dense','moe4',key,'julietta','dense-draft','moe4-draft']);
  for (const bad of [undefined, null, 3, 'relative.gguf', resolve('bad') + '\0']) {
    const invalid = {...env, STRATA_MUSE_MOE4_Q8_0:bad};
    assert.ok(!presets(invalid).includes(key));
    await assert.rejects(benchmark(key, '', invalid, assert.fail), /Unknown/);
  }
  const only = {...env, STRATA_MUSE_DENSE:'', STRATA_MUSE_MOE4:''};
  assert.deepEqual(presets(only), [key]);
  assert.deepEqual(presets({...only, STRATA_MUSE_MOE4:env.STRATA_MUSE_MOE4_Q8_0}), [key]);
  for (const bad of ['julietta', key+'-draft', key+'-julietta', env.STRATA_MUSE_MOE4_Q8_0]) {
    assert.throws(() => start(bad, {local:only,chosen:cards}, assert.fail), /Unknown/);
    await assert.rejects(benchmark(bad, '', only, assert.fail), /Unknown/);
  }
  assert.equal(flag(modelArgs('julietta',env),'--model-path'), env.STRATA_MUSE_MOE4);
  assert.equal(flag(modelArgs('moe4',env),'--qsa-index'), env.STRATA_MUSE_QSA_INDEX);
  for (const preset of ['dense','moe4','julietta','dense-draft','moe4-draft',key]) {
    assert.equal(flag(modelArgs(preset,env),'--qsa-index'), env.STRATA_MUSE_QSA_INDEX);
    assert.equal(flag(modelArgs(preset,env,false),'--qsa-index'), 'off');
  }
  assert.equal(flag(modelArgs(key,{...env,STRATA_MUSE_QSA_INDEX:undefined}),'--qsa-index'), 'auto');
});

test('Engram follows the chosen proposal and keeps Q4 and Q8 reader paths separate', () => {
  const q4 = resolve('q4-reader.mge'), q8 = resolve('q8-reader.mge');
  const local = {...env, STRATA_MUSE_JULIETTA_ENGRAM:q4, STRATA_MUSE_JULIETTA_Q8_DRAFT:resolve('q8-draft.mgd')};
  assert.equal(flag(modelArgs('moe4-draft',local),'--julietta-engram'),q4);
  for (const k of ['dense','moe4',key,key+'-draft']) assert.ok(!modelArgs(k,local).includes('--julietta-engram'));
  local.STRATA_MUSE_JULIETTA_Q8_ENGRAM = q8;
  assert.equal(flag(modelArgs(key+'-draft',local),'--julietta-engram'),q8);
  local.STRATA_MUSE_JULIETTA_ENGRAM = 'untrusted.mge';
  assert.ok(!modelArgs('moe4-draft',local).includes('--julietta-engram'));
});

test('Q8_0 alone ignores a stale Q4 proposal until the displayed choice is confirmed', () => {
  const options = [key, key+'-draft'];
  const fallback = museVariant(options, 'moe4', true);
  assert.ok(fallback.available && !fallback.draft && fallback.key === key);
  const confirmed = museVariant(options, fallback.variant, !fallback.draft);
  assert.equal(confirmed.key, key+'-draft');
});

test('Q8_0 benchmark, completion and resident chat share the PCI order, budgets and model', async () => {
  for (const order of [cards,[...cards].reverse(),cards.slice(0,1)]) {
    const session = await museSelection({...selected,cards:order}, {...env,STRATA_MUSE_VRAM_ONLY:'1'}, query);
    const inspect = args => {
      assert.equal(flag(args,'--model-path'), env.STRATA_MUSE_MOE4_Q8_0);
      assert.equal(flag(args,'--qsa-index'), 'off');
      assert.equal(flag(args,'--gpus'), order.map(c => c.bus).join(','));
      assert.equal(flag(args,'--ram-budget-mib'), '16384');
      assert.equal(flag(args,'--vram-budget-mib'), '8192');
      for (const ignored of ['--device','--vram-only','--julietta-draft','--julietta-layer0']) {
        assert.ok(!args.includes(ignored));
      }
    };
    for (const prompt of ['', '日本語']) {
      await benchmark(key,prompt,session.local,async (_,args,opts) => {
        inspect(args);
        assert.equal(opts.env.STRATA_MUSE_VRAM_ONLY, undefined);
        assert.equal(opts.env.STRATA_MUSE_INPUT, prompt);
        assert.equal(args.includes('--prompt-env'), !!prompt);
        return {stdout:'{}'};
      },session.qsa);
    }
    const child = worker();
    try {
      start(key,session,(_,args) => { inspect(args); return child; });
      const frame = data => child.stdout.write(JSON.stringify(data)+'\n');
      frame({type:'ready',pid:19,cards:session.chosen});
      assert.equal(status().key, key);
      assert.equal(status().phase, 'ready');
      const sent = [];
      const done = chat(19,[{role:'user',content:'test'}], event => sent.push(event), new AbortController().signal);
      frame({type:'done',turns:1});
      await done;
      assert.match(sent[0].model,/Q8_0/);
      assert.match(sent[0].model,/isichan-ai/);
    } finally { stop(); child.emit('close'); }
  }
});

test('explicit Q8 QSA and strict VRAM settings persist without leaking host staging', async () => {
  for (const path of ['off',env.STRATA_MUSE_QSA_INDEX]) {
    const session = await museSelection({...selected,qsa:true,vramOnly:true},
      {...env,STRATA_MUSE_QSA_INDEX:path,STRATA_MUSE_NVME_DIR:resolve('spill')},query);
    const inspect = args => {
      assert.equal(flag(args,'--qsa-index'),path === 'off' ? 'auto' : path);
      assert.ok(args.includes('--vram-only'));
      assert.ok(!args.includes('--ram-budget-mib') && !args.includes('--nvme-dir'));
      assert.equal(flag(args,'--vram-budget-mib'), '8192');
    };
    await benchmark(key,'',session.local,async (_,args) => { inspect(args); return {stdout:'{}'}; },session.qsa);
    const child = worker();
    try { start(key,session,(_,args) => { inspect(args); return child; }); }
    finally { stop(); child.emit('close'); }
  }
});

test('Q8 uses the existing sidebar chip for a resident and a benchmark, preserving a chosen API', () => {
  const view = museVariant([key], 'moe4', true);
  assert.equal(view.key,key);
  assert.ok(view.q8 && !view.draft && !view.available);
  assert.equal(museVariant(presets(env),'moe4',true).key,'moe4-draft');
  const base = {modelName:'remote', modelQuant:'provider', modelState:{status:'Ready',loaded:true}};
  for (const phase of ['ready','generating']) {
    const current = {label:Q8_LABEL,phase,phaseLabel:'稼働中',cards};
    const local = sidebarModel(base,false,current);
    assert.match(local.modelName,/MoE-4.*Q8_0.*isichan-ai/);
    assert.equal(local.modelQuant,'稼働中 · GPU 2 → GPU 1');
    assert.equal(sidebarModel(base,true,current).modelName, 'remote');
  }
});

test('Q8_0 router orders four experts, optionally combined with independently configured token proposals', async () => {
  const route = key + '-julietta', draft = key + '-draft';
  const enabled = {...env, STRATA_MUSE_JULIETTA_Q8_LAYER0:resolve('router 4.mgjt'),
    STRATA_MUSE_JULIETTA_Q8_DRAFT:resolve('same vocabulary.bin')};
  const keys = presets(enabled);
  assert.ok(keys.includes(route) && keys.includes(draft));
  const both = route + '-draft';
  assert.ok(keys.includes(both));
  assert.ok(!presets({...enabled, STRATA_MUSE_JULIETTA_Q8_DRAFT:''}).includes(both));
  assert.ok(!presets({...enabled, STRATA_MUSE_JULIETTA_Q8_LAYER0:''}).includes(both));
  assert.ok(!presets({...enabled, STRATA_MUSE_JULIETTA_Q8_DRAFT:enabled.STRATA_MUSE_JULIETTA_Q8_LAYER0}).includes(both));
  assert.ok(!presets({...enabled,STRATA_MUSE_MOE4_Q8_0:''}).includes(route));
  assert.ok(!presets({...enabled,STRATA_MUSE_JULIETTA_Q8_LAYER0:env.STRATA_MUSE_JULIETTA_LAYER0}).includes(route));
  for (const path of [null, 'relative', resolve('bad')+'\0']) {
    const invalid = presets({...enabled,STRATA_MUSE_JULIETTA_Q8_LAYER0:path,STRATA_MUSE_JULIETTA_Q8_DRAFT:path});
    assert.ok(!invalid.includes(route) && !invalid.includes(draft));
  }
  const keep = museVariant(keys, route, true);
  assert.ok(keep.q8 && keep.routed && keep.available && keep.draft && keep.key === both);
  assert.equal(museVariant(keys, route, false).key, route);
  assert.equal(museVariant(['julietta','julietta-draft'], 'julietta', true).key, 'julietta');
  const propose = museVariant(keys, key, true);
  assert.ok(propose.q8 && !propose.routed && propose.available && propose.draft && propose.key === draft);
  const session = await museSelection(selected, enabled, query);
  for (const choice of [key, route, draft, both]) {
    const inspect = args => {
      assert.equal(flag(args, '--model-path'), enabled.STRATA_MUSE_MOE4_Q8_0);
      assert.equal(flag(args, '--qsa-index'), 'off');
      assert.equal(flag(args, '--gpus'), '0000:04:00.0,0000:01:00.0');
      assert.equal(args.includes('--julietta-layer0'), (choice === route || choice === both));
      assert.equal(args.includes('--julietta-draft'), (choice === draft || choice === both));
      if ((choice === route || choice === both)) assert.equal(flag(args, '--julietta-layer0'), enabled.STRATA_MUSE_JULIETTA_Q8_LAYER0);
      if ((choice === draft || choice === both)) assert.equal(flag(args, '--julietta-draft'), enabled.STRATA_MUSE_JULIETTA_Q8_DRAFT);
      assert.ok(!args.includes(env.STRATA_MUSE_JULIETTA_LAYER0) && !args.includes(env.STRATA_MUSE_JULIETTA_DRAFT));
    };
    await benchmark(choice,'',session.local,async (_,args) => { inspect(args); return {stdout:'{}'}; },session.qsa);
    const child = worker();
    try {
      start(choice,session,(_,args) => { inspect(args); return child; });
      assert.equal(status().key,choice);
      child.stdout.write(JSON.stringify({type:'ready',pid:42,cards:session.chosen})+'\n');
      const sent = [];
      const done = chat(42,[{role:'user',content:'test'}], e => sent.push(e),new AbortController().signal);
      child.stdout.write('{"type":"done","turns":1}\n');
      await done;
      assert.equal(sent[0].model.includes('4/4'), (choice === route || choice === both));
      assert.equal(sent[0].model.includes('draft'), (choice === draft || choice === both));
    } finally { stop(); child.emit('close'); }
  }
});

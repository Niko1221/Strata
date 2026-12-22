import test from 'node:test';
import assert from 'node:assert/strict';
import {EventEmitter} from 'node:events';
import {PassThrough} from 'node:stream';
import {resolve} from 'node:path';
import {active,status,start,stop,chat} from '../server/muse-chat.mjs';

const chosen = ['0000:04:00.0','0000:01:00.0'].map((bus,index)=>({bus,index}));
const local = Object.fromEntries(['SCRIPT','PYTHON','ENGINE','MOE4'].map(k=>['STRATA_MUSE_'+k,resolve('fake')]));
function worker() {
  return Object.assign(new EventEmitter(),{stdin:new PassThrough(),stdout:new PassThrough(),stderr:new PassThrough()});
}
test('two turns use one resident process and reject stale or concurrent sends',async()=>{
  const child=worker();
  start('moe4',{local,chosen},()=>child);
  const frame=f=>child.stdout.write(JSON.stringify(f)+'\n');
  frame({type:'ready',pid:11,cards:chosen});
  const controller=new AbortController();
  const frames=[];
  const send=pid=>chat(pid,[{role:'user',content:'hello'}],f=>frames.push(f.type),controller.signal);
  await assert.rejects(send(12));
  assert.throws(()=>start('moe4',{local,chosen},worker));
  for (let turns=1;turns<=2;turns++) {
    const promise=send(11);
    await assert.rejects(send(11));
    frame({type:'delta',text:'hi'});
    frame({type:'done',turns});
    await promise;
    assert.equal(status().turns,turns);
  }
  assert.deepEqual(frames,['start','delta','done','start','delta','done']);
  stop();
  child.emit('close');
  assert.equal(active(),false);
});
test('wrong PCI order refuses readiness',()=>{
  const child=worker();
  start('moe4',{local,chosen},()=>child);
  child.stdout.write(JSON.stringify({type:'ready',pid:11,cards:[...chosen].reverse()})+'\n');
  child.emit('close');
  assert.equal(status().phase,'error');
  stop();
});

test('resident chat keeps draft opt-in and separate from Top-3', () => {
  const configured = {...local, STRATA_MUSE_DENSE: resolve('dense.gguf'),
    STRATA_MUSE_JULIETTA_DRAFT: resolve('draft file.bin'), STRATA_MUSE_JULIETTA_LAYER0: resolve('layer0.mgjt')};
  assert.throws(() => start('moe4-draft', {local, chosen}, assert.fail), /Unknown/);
  assert.throws(() => start('julietta-draft', {local:configured, chosen}, assert.fail), /Unknown/);
  for (const key of ['dense', 'moe4', 'julietta', 'dense-draft', 'moe4-draft']) {
    const child = worker();
    try {
      start(key, {local:configured, chosen}, (_, args) => {
        assert.ok(args.includes('serve'));
        assert.equal(args[args.indexOf('--model-path') + 1], key.startsWith('dense') ? configured.STRATA_MUSE_DENSE : configured.STRATA_MUSE_MOE4);
        assert.equal(args.includes('--julietta-layer0'), key === 'julietta');
        assert.equal(args.includes('--julietta-draft'), key.endsWith('-draft'));
        if (key.endsWith('-draft')) assert.equal(args[args.indexOf('--julietta-draft') + 1], configured.STRATA_MUSE_JULIETTA_DRAFT);
        return child;
      });
      assert.equal(status().key, key);
    } finally {
      stop();
      child.emit('close');
    }
  }
});

test('resident chat forwards custom --ctx and announces matching contextMax', async () => {
  const child = worker();
  const withCtx = { ...local, STRATA_MUSE_CTX: '32768' };
  let seenArgs = [];
  start('moe4', { local: withCtx, chosen, qsa: true, ctx: 32768 }, (_, args) => {
    seenArgs = args;
    return child;
  });
  assert.equal(seenArgs[seenArgs.indexOf('--ctx') + 1], '32768');
  assert.equal(status().ctx, 32768);
  child.stdout.write(JSON.stringify({ type: 'ready', pid: 22, cards: chosen }) + '\n');
  const controller = new AbortController();
  const frames = [];
  const promise = chat(22, [{ role: 'user', content: 'hi' }], f => frames.push(f), controller.signal);
  child.stdout.write(JSON.stringify({ type: 'done', turns: 1, tokensIn: 10, tokensOut: 4, prefillTps: 100, tps: 50 }) + '\n');
  await promise;
  assert.equal(frames[0].contextMax, 32768);
  assert.equal(frames[1].contextMax, 32768);
  stop();
  child.emit('close');
});

test('resident chat forwards 1M model-card context limit (1048576)', async () => {
  const child = worker();
  const withCtx = { ...local, STRATA_MUSE_CTX: '1048576' };
  let seenArgs = [];
  start('moe4', { local: withCtx, chosen, qsa: true, ctx: 1048576 }, (_, args) => {
    seenArgs = args;
    return child;
  });
  assert.equal(seenArgs[seenArgs.indexOf('--ctx') + 1], '1048576');
  assert.equal(status().ctx, 1048576);
  child.stdout.write(JSON.stringify({ type: 'ready', pid: 23, cards: chosen }) + '\n');
  const controller = new AbortController();
  const frames = [];
  const promise = chat(23, [{ role: 'user', content: 'hi' }], f => frames.push(f), controller.signal);
  child.stdout.write(JSON.stringify({ type: 'done', turns: 1, tokensIn: 10, tokensOut: 4, prefillTps: 100, tps: 50 }) + '\n');
  await promise;
  assert.equal(frames[0].contextMax, 1048576);
  assert.equal(frames[1].contextMax, 1048576);
  stop();
  child.emit('close');
});

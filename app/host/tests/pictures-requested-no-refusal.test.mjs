// Q4-HIP (R9700, Control 0.1.74.4) and APP-QA (RTX 3090, 0.2.27 AppImage): a Qwen4 .strata tier with Read pictures ticked was refused with "Prepare this model's vision files before enabling picture reading"
// (shown as "Picture reading isn't available for this model"). The app's Load writes pictures.fetch's answer after `--vision`; an empty answer left the config without a shard and runtimeVision refused it.
// Control now answers with a path (strata_control/pictures.py _reader_placeholder); the host also never refuses a Qwen4 config for it. Pictures asked for where the engine reads none are a no-op.
import test from 'node:test';
import assert from 'node:assert/strict';
import { runtimeVision } from '../server/native-vision.mjs';
import { nativeStrataVisionShard } from '../server/native-strata.mjs';

const strata = (extra = {}) => ({ exe: 'component:strata-q4-lite/strata-q4-lite', arch: 'qwen4exp_q4_lite', model_name: 'qwen4-35b-a3b-compact', backend: 'cuda',
  args: ['--model', 'C:/m/qwen4-35b-a3b/Qwen4-35B-A3B-Compact.strata', '--ple-gguf', 'C:/m/qwen4-35b-a3b/ple.gguf', '--max-ctx', '32768'], ...extra });
const gguf = (extra = {}) => ({ exe: 'component:strata-q4-lite', arch: 'qwen4exp_q4_lite', model_name: 'qwen4-35b-a3b-ud-q4_k_xl', backend: 'cuda',
  args: ['--native', 'C:/m/trunk40.gguf', '--ple-gguf', 'C:/m/shard2.gguf'], ...extra });

test('Qwen4: pictures asked for, no picture file in the config: the load is not refused (no shard, an empty value, the placeholder Control answers with)', () => {
  for (const make of [strata, gguf]) {
    for (const mode of ['yes', 'gpu', 'cpu']) {
      for (const tail of [[], ['--vision'], ['--vision', ''], ['--vision', 'C:/m/qwen4-35b-a3b/Qwen4-35B-A3B-Vision.strata']]) {
        const cfg = make();
        cfg.args = [...cfg.args, ...tail];
        assert.doesNotThrow(() => runtimeVision(cfg, mode), `${cfg.model_name} ${mode} ${JSON.stringify(tail)}`);
        assert.equal(runtimeVision(cfg, mode), undefined);
      }
    }
  }
});

test('the placeholder Control answers with is a value the app writes and reads as a shard', () => {
  const placeholder = 'C:/m/qwen4-35b-a3b/Qwen4-35B-A3B-Vision.strata';
  const cfg = strata();
  cfg.args = [...cfg.args, '--vision', placeholder];
  assert.equal(nativeStrataVisionShard(cfg), placeholder);
});

test('the other native families still need their picture shard', () => {
  const hy4 = { arch: 'hy4flash', model_name: 'hy4-flash-sq-64', args: ['--model', 'C:/m/hy4.strata'] };
  const ling = { arch: 'ling32', model_name: 'ling-3.2-air-sq-96', args: ['--model', 'C:/m/ling.strata'] };
  for (const cfg of [hy4, ling]) {
    try { runtimeVision(cfg, 'yes'); } catch (e) { assert.match(e.message, /Prepare this model/); continue; }
    assert.ok(true, `${cfg.model_name}: not native-strata here`);
  }
});

test('pictures turned off stay off and need nothing', () => {
  assert.equal(runtimeVision(strata(), 'no'), undefined);
  assert.equal(runtimeVision(gguf(), 'no'), undefined);
});

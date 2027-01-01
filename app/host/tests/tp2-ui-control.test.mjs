import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { applyTpMode, tpModeOf, tpSupportedFor, instanceTpDegree } from '../server/native-control.mjs';

const root = resolve(import.meta.dirname, '..');

test('G-01: applyTpMode writes --tp 2 / --tp 1 for Qwen4/NemoChonk (CUDA) and strips override on auto', () => {
  const cfg = { exe: 'strata-q4-lite', args: ['--native', 'model.gguf', '--tp', '2'], env: { STRATA_TP: '2', NCX_TP_AUTO: '1', KEEP: 'yes' } };
  applyTpMode(cfg, 'auto');
  assert.equal(cfg.ui_tp, 'auto');
  assert.deepEqual(cfg.args, ['--native', 'model.gguf']);
  assert.deepEqual(cfg.env, { KEEP: 'yes' });
  assert.equal(tpModeOf(cfg), 'auto');

  applyTpMode(cfg, 'on');
  assert.equal(cfg.ui_tp, 'on');
  assert.deepEqual(cfg.args, ['--native', 'model.gguf', '--tp', '2']);
  assert.equal(tpModeOf(cfg), 'on');

  applyTpMode(cfg, 'off');
  assert.equal(cfg.ui_tp, 'off');
  assert.deepEqual(cfg.args, ['--native', 'model.gguf', '--tp', '1']);
  assert.equal(tpModeOf(cfg), 'off');
});

test('G-01: applyTpMode uses --tp 1 (on) / --tp 0 (off) for Muse-Glimmer (CUDA)', () => {
  const cfg = { arch: 'muse-glimmer', exe: 'strata-glimmer', args: ['--model', 'g.gguf'] };
  applyTpMode(cfg, 'on');
  assert.deepEqual(cfg.args, ['--model', 'g.gguf', '--tp', '1']);
  assert.equal(tpModeOf(cfg), 'on');

  applyTpMode(cfg, 'off');
  assert.deepEqual(cfg.args, ['--model', 'g.gguf', '--tp', '0']);
  assert.equal(tpModeOf(cfg), 'off');

  applyTpMode(cfg, 'auto');
  assert.deepEqual(cfg.args, ['--model', 'g.gguf']);
  assert.equal(tpModeOf(cfg), 'auto');
});

test('G-01 Stage B: applyTpMode defensively strips --tp and never emits it on unsupported families or backends', () => {
  // DeepSeek-V4.1 supports NVIDIA CUDA and AMD HIP, but not SYCL/Metal.
  const dsHip = { arch: 'deepseek41', exe: 'component:strata-dsv41', backend: 'hip', args: ['--model', 'ds.gguf'] };
  assert.equal(tpSupportedFor(dsHip), true);
  applyTpMode(dsHip, 'on');
  assert.deepEqual(dsHip.args, ['--model', 'ds.gguf', '--tp', '2']);
  applyTpMode(dsHip, 'off');
  assert.deepEqual(dsHip.args, ['--model', 'ds.gguf', '--tp', '1']);

  const unsupportedCases = [
    { label: 'q4_lite on AMD HIP (cfg.backend)', cfg: { arch: 'qwen4exp_q4_lite', exe: 'component:strata-q4-lite', backend: 'hip', args: ['--native', 'q4.gguf', '--tp', '2'], env: { STRATA_TP: '2' }, ui_tp: 'on' }, hw: null },
    { label: 'q4_lite on AMD HIP (hardware.engine_vendor)', cfg: { arch: 'qwen4exp_q4_lite', exe: 'component:strata-q4-lite', args: ['--native', 'q4.gguf', '--tp', '2'] }, hw: { engine_vendor: 'amd' } },
    { label: 'q4_lite on Intel SYCL', cfg: { arch: 'qwen4exp_q4_lite', exe: 'component:strata-q4-lite', backend: 'sycl', args: ['--native', 'q4.gguf'] }, hw: null },
    { label: 'nemochonk on AMD HIP', cfg: { arch: 'nemochonk', exe: 'component:strata-nemochonk', backend: 'hip', args: ['--model', 'ncx.strata', '--tp', '2'] }, hw: null },
    { label: 'glimmer on AMD HIP', cfg: { arch: 'muse-glimmer', exe: 'component:strata-glimmer', backend: 'hip', args: ['--model', 'g.gguf', '--tp', '1'] }, hw: null },
    { label: 'dsv41 on Intel SYCL', cfg: { arch: 'deepseek41', exe: 'component:strata-dsv41', backend: 'sycl', args: ['--model', 'ds.gguf', '--tp', '2'] }, hw: null },
    { label: 'inkling2 on NVIDIA CUDA', cfg: { arch: 'inkling2_loop', exe: 'component:strata-inkling', backend: 'cuda', args: ['--native', 'ink.gguf', '--tp', '2'] }, hw: { engine_vendor: 'nvidia' } },
    { label: 'ling32 on NVIDIA CUDA', cfg: { arch: 'ling32', exe: 'component:strata-ling32', backend: 'cuda', args: ['--model', 'ling.strata'] }, hw: { engine_vendor: 'nvidia' } },
    { label: 'hy4 on NVIDIA CUDA', cfg: { arch: 'hy4-flash', exe: 'component:strata-hy4', backend: 'cuda', args: ['--model', 'hy4.gguf'] }, hw: { engine_vendor: 'nvidia' } },
    { label: 'qwen (Qwen3.8-Flash-Next) on NVIDIA CUDA', cfg: { arch: 'qwen4exp', exe: 'component:strata-engine', backend: 'cuda', args: ['--model', 'q38.gguf', '--tp', '2'] }, hw: { engine_vendor: 'nvidia' } },
  ];

  for (const { label, cfg, hw } of unsupportedCases) {
    assert.equal(tpSupportedFor(cfg, hw), false, `${label}: tpSupportedFor must be false`);
    for (const mode of ['on', 'off', 'auto']) {
      const clone = structuredClone(cfg);
      applyTpMode(clone, mode, hw);
      assert.equal(clone.args.includes('--tp'), false, `${label} (mode=${mode}): must NEVER emit --tp`);
      assert.equal(clone.ui_tp, undefined, `${label} (mode=${mode}): ui_tp must be cleared`);
      assert.equal(clone.env?.STRATA_TP, undefined, `${label} (mode=${mode}): STRATA_TP must be stripped`);
      assert.equal(clone.env?.NCX_TP_AUTO, undefined, `${label} (mode=${mode}): NCX_TP_AUTO must be stripped`);
    }
  }
});

test('G-01: instanceTpDegree detects live engine metrics and configured dual-GPU TP=2', () => {
  assert.equal(instanceTpDegree(null, { engine: { tp: 2 } }), 2);
  assert.equal(instanceTpDegree(null, { engine: { tp_active: true } }), 2);
  assert.equal(instanceTpDegree(null, { engine: { tp: 1 } }), 1);
  assert.equal(instanceTpDegree({ gpu: [0, 1], ui_tp: 'on', args: ['--tp', '2'] }, null), 2);
  assert.equal(instanceTpDegree({ gpu: [0, 1], ui_tp: 'off', args: ['--tp', '1'] }, null), 1);
  assert.equal(instanceTpDegree({ gpu: 0, ui_tp: 'on', args: ['--tp', '2'] }, null), undefined);
});

test('G-01: Models tab, ModelLibrary, Sidebar status bar, and ChatModelPicker wire TP=2 control and badge', () => {
  const models = readFileSync(resolve(root, 'src/components/NativeModels.tsx'), 'utf8');
  const library = readFileSync(resolve(root, 'src/components/ModelLibrary.tsx'), 'utf8');
  const sidebar = readFileSync(resolve(root, 'src/app/Sidebar.tsx'), 'utf8');
  const picker = readFileSync(resolve(root, 'src/components/ChatModelPicker.tsx'), 'utf8');

  assert.match(models, /Tensor parallelism \(TP=2\)/);
  assert.match(models, /On \(TP=2\)/);
  assert.match(models, /tpOffered/);
  assert.match(library, /isTp2Active\(instance\)/);
  assert.match(sidebar, /enginechip__tp/);
  assert.match(picker, /isTp2Active\(current\)/);
});

import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { applyTpMode, tpModeOf, instanceTpDegree } from '../server/native-control.mjs';

const root = resolve(import.meta.dirname, '..');

test('G-01: applyTpMode writes --tp 2 / --tp 1 for Qwen4/NemoChonk and strips override on auto', () => {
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

test('G-01: applyTpMode uses --tp 1 (on) / --tp 0 (off) for Muse-Glimmer', () => {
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

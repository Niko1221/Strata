// #8060: on 0.2.27 the app regenerated a Qwen4 UD GGUF's native-instances config through isNativeStrata(), which
// removed the run config's "vision" entry; the server then rejected every image with "this server was started
// without the vision encoder".  0.2.28 recognizes the GGUF build on the program `strata` (qwen4ReadsWithASection)
// and keeps the section.  These cases pin that path: a regression here is the 400 in #8060 again.
import test from 'node:test';
import assert from 'node:assert/strict';
import { runtimeVision, qwen4ReadsWithASection } from '../server/native-vision.mjs';

const gguf = {
  arch: 'qwen4exp_q4_lite',
  backend: 'sycl',
  model_name: 'qwen4-35b-a3b-ud-q4_k_xl',
  args: ['--pack', 'pack-UD-Q4_K_XL', '--native', 'trunk40.gguf', '--native-dense-gguf', 'trunk40.gguf',
         '--ple-gguf', 'Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf'],
  vision: { exe: 'strata-vision.exe', mmproj: 'mmproj-BF16.gguf', model: 'trunk40.gguf', gpu: false,
            max_tokens: 300, cpu_exe: 'strata-vision-cpu.exe' },
};

test('a Qwen4 UD GGUF keeps its vision section (the 400 in #8060)', () => {
  assert.equal(qwen4ReadsWithASection(gguf), true);
  assert.deepEqual(runtimeVision(gguf), gguf.vision);
});

test('the picture choice still applies to the kept section', () => {
  assert.equal(runtimeVision(gguf, 'no'), undefined);
  assert.deepEqual(runtimeVision(gguf, 'cpu'), {
    exe: 'strata-vision-cpu.exe', mmproj: 'mmproj-BF16.gguf', model: 'trunk40.gguf', gpu: false, max_tokens: 300 });
  assert.equal(runtimeVision(gguf, 'gpu').gpu, true);
});

test('a Qwen4 .strata tier stays on its native --vision shard', () => {
  const strata = {
    arch: 'qwen4exp_q4_lite',
    backend: 'cuda',
    model_name: 'qwen4-35b-a3b-compact',
    args: ['--model', 'Qwen4-35B-A3B-Compact.strata', '--vision', 'Qwen4-35B-A3B-Vision.strata'],
  };
  assert.equal(qwen4ReadsWithASection(strata), false);
  assert.equal(runtimeVision(strata), undefined);
});

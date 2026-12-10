import test from 'node:test';
import assert from 'node:assert/strict';

import { resolveCustomTarget } from '../server/custom-plan.mjs';

const custom = {
  model: 'qwen4-35b-a3b-custom-uncensored',
  custom: true,
  display_name: 'Qwen4 35B Uncensored',
  model_name: 'qwen4-35b-a3b-ud-iq4_xs',
  base_family: 'qwen4-35b-a3b',
  base_model: 'UD-IQ4_XS',
  ownGgufDir: 'D:\\models\\uncensored',
  custom_source: 'D:\\models\\uncensored\\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf',
};

test('a custom version plans with its own base family, label and folder', () => {
  const out = resolveCustomTarget({ family: 'qwen4-35b-a3b', model: 'UD-IQ4_XS', customId: custom.model, context: 131072 }, [custom]);
  assert.equal(out.family, 'qwen4-35b-a3b');
  assert.equal(out.model, 'UD-IQ4_XS');
  assert.equal(out.custom_label, 'Qwen4 35B Uncensored');
  assert.equal(out.gguf_dir, 'D:\\models\\uncensored');
  assert.equal(out.context, 131072);
  assert.equal('customId' in out, false, 'the installer never receives customId');
});

test('a row without a name or a folder still resolves, without inventing either', () => {
  const { display_name, model_name, ownGgufDir, custom_source, ...bare } = custom;
  const out = resolveCustomTarget({ customId: custom.model }, [bare]);
  assert.equal(out.family, 'qwen4-35b-a3b');
  assert.equal(out.model, 'UD-IQ4_XS');
  assert.equal('custom_label' in out, false);
  assert.equal('gguf_dir' in out, false);
});

test('no customId, an unknown id, or a row that is not a custom build changes nothing', () => {
  const args = { family: 'qwen4-35b-a3b', model: 'UD-IQ4_XS' };
  assert.deepEqual(resolveCustomTarget(args, [custom]), args);
  assert.deepEqual(resolveCustomTarget({ ...args, customId: 'nope' }, [custom]), { ...args, customId: 'nope' });
  assert.deepEqual(resolveCustomTarget({ ...args, customId: custom.model }, [{ ...custom, custom: false }]), { ...args, customId: custom.model });
});

test('a custom row with no base model is left alone rather than guessed', () => {
  const args = { family: 'qwen4-35b-a3b', model: 'UD-IQ4_XS', customId: custom.model };
  assert.deepEqual(resolveCustomTarget(args, [{ ...custom, base_model: '' }]), args);
  assert.deepEqual(resolveCustomTarget(args, [{ ...custom, base_family: undefined }]), args);
});

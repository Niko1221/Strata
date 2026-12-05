// #7483: an installed custom build (its own GGUF, imported under a label) must reach the native list with its custom fields,
// or the Models page's Version dropdown cannot offer it.
import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { createNativeControl } from '../server/native-control.mjs';

test('an installed custom build keeps custom, display_name, base_family, base_model and custom_bytes in the native list (#7483)', async t => {
  const root = mkdtempSync(join(tmpdir(), 'strata-custom-installed-'));
  const install = join(root, 'install');
  const before = process.env.STRATA_INSTALL_DIR;
  process.env.STRATA_INSTALL_DIR = install;
  mkdirSync(install, { recursive: true });
  const configPath = join(install, 'strata-inkling-2-mini-custom-inkling-unbound-v3.json');
  writeFileSync(configPath, JSON.stringify({ model_name: 'Inkling Unbound v3', custom: true, display_name: 'Inkling Unbound v3', base_family: 'inkling-2-mini', base_model: 'SQ-20', custom_bytes: 17782517280, args: [] }));
  // The row Control's `models list --installed` writes for this build (terminal/strata_control/models.py _summary, custom_models.summary_fields).
  const row = { id: 'inkling-2-mini-custom-inkling-unbound-v3', name: 'Inkling Unbound v3', source_config: configPath, component_status: 'present', issue_codes: [], missing: [], context_tokens: 65536, backend: 'cuda',
    custom: true, display_name: 'Inkling Unbound v3', base_family: 'inkling-2-mini', base_model: 'SQ-20', custom_bytes: 17782517280, display_family: 'Inkling-2-Mini', badge: 'Custom' };
  const control = { control: { dir: root }, version: '0.2.23', installedModels: async () => ({ install_dir: install, models: [row] }),
    engine: async () => ({ usable: true, engine: { version: '0.1.71', platform: 'darwin', backend: 'metal', root: join(root, 'engine') } }) };
  const native = createNativeControl({ control, directory: join(root, 'data'), spawnProcess: () => { throw new Error('no process'); }, fetcher: async () => Response.json({}), requests: () => [] });
  try {
    t.after(() => { if (before === undefined) delete process.env.STRATA_INSTALL_DIR; else process.env.STRATA_INSTALL_DIR = before; rmSync(root, { recursive: true, force: true }); });
    const state = await native.refresh(true);
    const installed = state.installed.models.find(m => m.model === row.id);
    assert.ok(installed, 'the installed build is listed');
    assert.equal(installed.ready, true);
    assert.equal(installed.custom, true);
    assert.equal(installed.display_name, 'Inkling Unbound v3');
    assert.equal(installed.base_family, 'inkling-2-mini');
    assert.equal(installed.base_model, 'SQ-20');
    assert.equal(installed.custom_bytes, 17782517280);
  } finally {
    await native.close();
  }
});

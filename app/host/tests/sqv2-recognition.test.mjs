import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, mkdirSync, realpathSync, rmSync, truncateSync, writeFileSync } from 'node:fs';
import { execFileSync } from 'node:child_process';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { readFileSync } from 'node:fs';
import { markLocalFilesOnDisk } from '../server/native-control.mjs';
import { pickModelsDirectory } from '../server/store.mjs';

function makeSizedFile(filePath, size) {
  writeFileSync(filePath, '');
  if (process.platform === 'win32') {
    try { execFileSync('fsutil', ['sparse', 'setflag', filePath], { stdio: 'ignore' }); } catch {}
  }
  truncateSync(filePath, size);
}

test('pickModelsDirectory recognizes .strata model files in legacy models dir', () => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-weights-'));
  try {
    const home = join(dir, 'home');
    const sub = join(home, 'models', 'inkling-2-mini');
    const preferred = join(dir, 'preferred');
    mkdirSync(sub, { recursive: true });
    writeFileSync(join(sub, 'Inkling-2-Mini-SQv2-20.strata'), 'x');
    const picked = pickModelsDirectory({ saved: null, home, preferred, fixedByEnv: false });
    assert.equal(picked.directory, realpathSync(join(home, 'models')));
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('markLocalFilesOnDisk recognizes Inkling-2-Mini-SQv2-20.strata in Models/inkling-2-mini', () => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-sqv2-'));
  try {
    const inkDir = join(dir, 'Models', 'inkling-2-mini');
    mkdirSync(inkDir, { recursive: true });
    makeSizedFile(join(inkDir, 'Inkling-2-Mini-SQv2-20.strata'), 19374768128);
    makeSizedFile(join(inkDir, 'Inkling-2-Mini-Vision-v2.strata'), 636551168);

    const catalog = {
      families: [{
        family: 'inkling-2-mini',
        sizes: [
          { id: 'inkling-2-mini-sq-20', model: 'SQ-20', installed: false, download_gb: 21.0 },
          { id: 'inkling-2-mini-sq-15', model: 'SQ-15', installed: false, download_gb: 16.0 },
        ],
      }],
    };

    const markedPartial = markLocalFilesOnDisk(catalog, dir);
    const sq20Partial = markedPartial.families[0].sizes.find((s) => s.model === 'SQ-20');
    const sq15Partial = markedPartial.families[0].sizes.find((s) => s.model === 'SQ-15');
    assert.equal(sq20Partial.files_on_disk, true);
    assert.equal(sq20Partial.local_files_path.toLowerCase(), join(inkDir, 'Inkling-2-Mini-SQv2-20.strata').toLowerCase());
    assert.equal(sq20Partial.remaining_download_gb, 0.6);
    assert.equal(sq15Partial.files_on_disk, undefined);

    makeSizedFile(join(inkDir, 'dflash2.safetensors'), 551600700);
    const markedFull = markLocalFilesOnDisk(catalog, dir);
    const sq20Full = markedFull.families[0].sizes.find((s) => s.model === 'SQ-20');
    assert.equal(sq20Full.files_on_disk, true);
    assert.equal(sq20Full.local_files_path.toLowerCase(), join(inkDir, 'Inkling-2-Mini-SQv2-20.strata').toLowerCase());
    assert.equal(sq20Full.remaining_download_gb, 0);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('Models UI labels On disk and Set up & load exist in VersionPicker and NativeModels', () => {
  const vp = readFileSync(new URL('../src/components/VersionPicker.tsx', import.meta.url), 'utf8');
  const nm = readFileSync(new URL('../src/components/NativeModels.tsx', import.meta.url), 'utf8');
  assert.match(vp, /"On disk"|'On disk'/);
  assert.match(nm, /"Model files on disk"|'Model files on disk'/);
  assert.match(nm, /"Set up & load"|'Set up & load'/);
});

test('installArgs wires local_files_path into gguf_dir when setting up unregistered on-disk files', () => {
  const nc = readFileSync(new URL('../server/native-control.mjs', import.meta.url), 'utf8');
  assert.match(nc, /size\?\.local_files_path\s*&&\s*existsSync\(size\.local_files_path\)/);
  assert.match(nc, /gguf_dir:\s*size\.local_files_path/);
});

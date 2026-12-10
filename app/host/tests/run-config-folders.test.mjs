// #7981: the person's own files folder and the data folder of a run config, read from the files it names, not from the
// depth of --native. The paths are the ones setup writes (terminal/setup.py, terminal/strata_control/qwen4_family.py
// metal_paths); the first two are run configs from a Mac (desktop 0.2.28) that the old rule read as an own folder, so
// the next install got `--gguf-dir <that folder>` and stopped with "… is missing … drop --gguf-dir".
import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, mkdirSync, rmSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { readFileSync } from 'node:fs';
import { runConfigFolders, dataFolderAbove, runDataFolder, modelFiles } from '../server/run-config-folders.mjs';

const D = '/Users/me/Documents/Strata';
const all = () => true;
const mac = { appDataFolder: D, exists: all, platform: 'darwin' };

const qwen4MacTier = {                       // qwen4_family.metal_engine_args: the converted GGUF in metal/<tier>, the .strata two levels up
  arch: 'qwen4exp_q4_lite', backend: 'metal',
  args: ['--pack', `${D}/models/qwen4-35b-a3b/metal/balanced/pack`, '--native', `${D}/models/qwen4-35b-a3b/metal/balanced/Balanced.gguf`,
    '--native-dense-gguf', `${D}/models/qwen4-35b-a3b/metal/balanced/Balanced.gguf`, '--ple-gguf', `${D}/models/qwen4-35b-a3b/Qwen4-35B-A3B-PLE-Q4.gguf`,
    '--max-context', '262144', '--vision'],
};
const flashNextMac = {                       // setup.py, Mac: the repacked file in <data>/metal, the pack in <data>/packs/<tag>
  backend: 'metal',
  args: ['--pack', `${D}/packs/unsloth-ud-iq2_xs`, '--native', `${D}/metal/unsloth-ud-iq2_xs-metal.gguf`,
    '--ple-gguf', `${D}/models/unsloth-ud-iq2_xs/Qwen3.8-Flash-Next-UD-IQ2_XS-00003-of-00003.gguf`, '--max-context', '65536', '--vision'],
};

test('a Qwen4 Mac tier set up by the app is Strata\'s, not an own folder', () => {
  assert.deepEqual(runConfigFolders(qwen4MacTier, mac), { ownFolder: undefined, sourceFolder: `${D}/models/qwen4-35b-a3b`, dataFolder: D });
});

test('a Flash-Next model set up on a Mac (<data>/metal) is Strata\'s, not an own folder', () => {
  assert.equal(runConfigFolders(flashNextMac, mac).ownFolder, undefined);
  assert.equal(runConfigFolders(flashNextMac, mac).sourceFolder, `${D}/models/unsloth-ud-iq2_xs`, 'the draft-layer install finds the shards, not <data>/metal');
});

test('a Flash-Next Mac install from the person\'s folder still finds that folder through the shard it reads in place', () => {
  const own = { ...flashNextMac, args: flashNextMac.args.map(a => a.replace(`${D}/models/unsloth-ud-iq2_xs`, '/Volumes/SSD/my ggufs')) };
  assert.equal(runConfigFolders(own, mac).ownFolder, '/Volumes/SSD/my ggufs');
  assert.equal(runConfigFolders(own, mac).sourceFolder, '/Volumes/SSD/my ggufs');
});

test('a prepared NVFP4 model (models/<repo>/prepared) is Strata\'s', () => {
  const cfg = { args: ['--pack', `${D}/models/nvidia--Qwen3.8-Flash-Next-FP4-Local/prepared/pack`, '--native', `${D}/models/nvidia--Qwen3.8-Flash-Next-FP4-Local/prepared/dense.gguf`] };
  assert.deepEqual(runConfigFolders(cfg, { ...mac, platform: 'linux' }), { ownFolder: undefined, sourceFolder: `${D}/models/nvidia--Qwen3.8-Flash-Next-FP4-Local/prepared`, dataFolder: D });
});

test('the plain layout <data>/models/<tag>/<file> stays Strata\'s, as before', () => {
  for (const platform of ['darwin', 'linux', 'win32']) {
    const cfg = { args: ['--native', `${D}/models/iq3_xxs/Qwen3.8-Flash-Next-UD-IQ3_XXS-00001-of-00002.gguf`, '--pack', `${D}/packs/iq3_xxs`] };
    assert.equal(runConfigFolders(cfg, { ...mac, platform }).ownFolder, undefined, platform);
    assert.equal(runConfigFolders(cfg, { ...mac, platform }).sourceFolder, `${D}/models/iq3_xxs`, `${platform}: the draft-layer install still names the shards' folder, as before`);
  }
});

test('a data folder spelled Models is Strata\'s on every platform', () => {
  for (const platform of ['darwin', 'linux', 'win32']) {
    const cfg = { args: ['--native', `${D}/Models/qwen4-35b-a3b/metal/compact/Compact.gguf`] };
    assert.equal(runConfigFolders(cfg, { ...mac, platform }).ownFolder, undefined, platform);
  }
});

test('a GGUF in the person\'s own folder is still their folder, wherever it is', () => {
  for (const folder of ['/Volumes/SSD/my ggufs', `${D}/my-ggufs`, 'C:/Users/me/Downloads']) {
    const cfg = { args: ['--native', `${folder}/Qwen3.8-Flash-Next-IQ3_XXS-00001-of-00002.gguf`, '--pack', `${D}/packs/iq3_xxs`] };
    assert.equal(runConfigFolders(cfg, mac).ownFolder, folder, folder);
  }
});

test('the folder setup remembered (own_gguf_dir) wins over the paths', () => {
  assert.equal(runConfigFolders({ ...qwen4MacTier, own_gguf_dir: '/Volumes/SSD/qwen4' }, mac).ownFolder, '/Volumes/SSD/qwen4');
  assert.equal(runConfigFolders({ ...qwen4MacTier, own_gguf_dir: '/gone' }, { ...mac, exists: p => p !== '/gone' }).ownFolder, undefined, 'a remembered folder that is gone is not handed to setup');
});

test('a file that is not on the disk is never handed to setup as an own folder', () => {
  const cfg = { args: ['--native', '/Volumes/SSD/my ggufs/x.gguf'] };
  assert.equal(runConfigFolders(cfg, { ...mac, exists: () => false }).ownFolder, undefined);
});

test('the data folder is the one above models at any depth, else the app\'s', () => {
  assert.equal(dataFolderAbove(`${D}/models/qwen4-35b-a3b/metal/balanced/Balanced.gguf`), D);
  assert.equal(dataFolderAbove(`${D}/models/models/q2_0/x.gguf`), D, 'a nest of models folders is one');
  assert.equal(dataFolderAbove(`${D}/metal/x-metal.gguf`), undefined);
  assert.equal(runConfigFolders(flashNextMac, mac).dataFolder, D);
  assert.equal(runConfigFolders({ args: ['--native', '/elsewhere/x.gguf'] }, { ...mac, appDataFolder: undefined }).dataFolder, undefined);
  assert.equal(runDataFolder(flashNextMac), D);
  assert.equal(runDataFolder({ args: ['--mtp', `${D}/mtp/rt`] }), D);
  assert.equal(runDataFolder(qwen4MacTier), undefined);
});

test('the model files are read in argument order, and a flag with no path is not a file', () => {
  assert.deepEqual(modelFiles({ args: ['--model', '/d/X.strata', '--native', '/d/n.gguf', '--ple-gguf', '--vision'] }), ['/d/n.gguf', '/d/X.strata']);
  assert.deepEqual(modelFiles({}), []);
  assert.deepEqual(runConfigFolders({}, mac), { ownFolder: undefined, sourceFolder: undefined, dataFolder: D });
});

test('on a real folder: a Mac tier under a temporary data folder is Strata\'s, a file beside it is not', () => {
  const root = mkdtempSync(join(tmpdir(), 'strata-folders-'));
  try {
    const tier = join(root, 'Strata', 'models', 'qwen4-35b-a3b', 'metal', 'balanced'), mine = join(root, 'mine');
    for (const d of [tier, mine]) mkdirSync(d, { recursive: true });
    writeFileSync(join(tier, 'Balanced.gguf'), 'x'); writeFileSync(join(mine, 'x.gguf'), 'x');
    assert.equal(runConfigFolders({ args: ['--native', join(tier, 'Balanced.gguf')] }, { appDataFolder: join(root, 'Strata') }).ownFolder, undefined);
    assert.equal(runConfigFolders({ args: ['--native', join(mine, 'x.gguf')] }, { appDataFolder: join(root, 'Strata') }).ownFolder, mine);
  } finally { rmSync(root, { recursive: true, force: true }); }
});

test('the host reads both folders through runConfigFolders, and the draft-layer install hands setup the folder of the model\'s own files', () => {
  const source = readFileSync(new URL('../server/native-control.mjs', import.meta.url), 'utf8');
  assert.match(source, /const folders=runConfigFolders\(cfg,\{appDataFolder:info\.data_folder\?\?undefined\}\)/);
  assert.match(source, /const ownGgufDir=folders\.ownFolder;/);
  assert.doesNotMatch(source, /basename\(dirname\(dirname\(nativeFile\)\)\)/, 'no reading of the --native depth is left');
  assert.match(source, /const sourceFolder=runConfigFolders\(config,[^)]*\)\.sourceFolder;try\{await install\(job,\{[^}]*\.\.\.\(sourceFolder\?\{gguf_dir:sourceFolder\}:\{\}\)/);
});

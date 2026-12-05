import { existsSync } from 'node:fs';
import { basename, dirname, isAbsolute, relative, resolve, sep } from 'node:path';

/**
 * Where a run config's model lives (#7981): the person's own files folder, if it has one, and the data folder.
 *
 * The host used to read both from the shape of the `--native` path: a file two levels under a folder called `models`
 * (`<data>/models/<tag>/<file>`) was Strata's, anything else the person's own folder, handed to setup as `--gguf-dir` at
 * the next install. Strata itself writes model files deeper and elsewhere: a Qwen4-35B-A3B Mac tier's converted GGUF in
 * `<data>/models/qwen4-35b-a3b/metal/<tier>/`, Flash-Next's Mac file in `<data>/metal/`, a prepared NVFP4 model in
 * `<data>/models/<repo>/prepared/`; and a data folder can be spelled `Models`. Each read as the person's own folder, so
 * the install that a setting change (or, with #7981's context bug, every Load) runs stopped with "… is missing … drop
 * --gguf-dir".
 *
 * Now a file is Strata's when it lies, at any depth, in one of Strata's own places of a data folder this config shows
 * (`models`, `metal`, `packs`, `mtp`; the name in any case): the data folder of its `--pack` or `--mtp`, the one above a
 * `models` folder on a model file's path, and the app's data folder. The person's own folder is what setup remembered
 * (`own_gguf_dir`), else the folder of the first model file the config names outside those places. A Mac Flash-Next
 * install from the person's folder names its repacked file in `<data>/metal` but its PLE shard where it found it, so
 * that folder is still found.
 *
 * The source folder is where the model's own files are, for an install that must find them again (the draft-layer
 * install asks setup for the model by name): the folder of the first model file that is not a file Strata converted
 * for the Mac (one under a `metal` folder of a data folder). For `<data>/models/<tag>/<shard>` it is the shard's folder,
 * as before; for a Mac tier or a Mac Flash-Next file it is the folder of the shard the config also names (--ple-gguf).
 */

const MODEL_FILE_FLAGS = ['--native', '--native-dense-gguf', '--ple-gguf', '--embd-gguf', '--model'];
const STRATA_PLACES = ['models', 'metal', 'packs', 'mtp'];

const caseless = platform => platform === 'win32' || platform === 'darwin';
const key = (path, platform) => (caseless(platform) ? resolve(path).toLowerCase() : resolve(path));
const inside = (path, folder, platform) => {
  const rel = relative(key(folder, platform), key(path, platform));
  return rel === '' || (!!rel && !rel.startsWith('..') && !isAbsolute(rel));
};
const named = (path, name) => basename(path).toLowerCase() === name;

/** The value after `flag` in a run config's arguments, when it is a path (not the next flag). */
function flagValue(cfg, flag) {
  const args = Array.isArray(cfg?.args) ? cfg.args.map(String) : [];
  const i = args.indexOf(flag);
  const value = i >= 0 ? args[i + 1] : undefined;
  return typeof value === 'string' && value && !value.startsWith('--') ? value : undefined;
}

/** The model files a run config names, in argument order (--native first). */
export function modelFiles(cfg) {
  return MODEL_FILE_FLAGS.map(flag => flagValue(cfg, flag)).filter(Boolean);
}

/** The data folder above the `models` folder on a path (a nest `models/models/...` counts as one), or undefined. */
export function dataFolderAbove(path) {
  if (typeof path !== 'string' || !path) return undefined;
  let at = dirname(resolve(path));
  while (dirname(at) !== at) {
    if (named(at, 'models')) {
      while (named(dirname(at), 'models') && dirname(dirname(at)) !== dirname(at)) at = dirname(at);
      return dirname(at);
    }
    at = dirname(at);
  }
  return undefined;
}

/** The data folder the config's own `--pack <data>/packs/<tag>` or `--mtp <data>/mtp/rt` names, or undefined. */
export function runDataFolder(cfg) {
  const pack = flagValue(cfg, '--pack'), mtp = flagValue(cfg, '--mtp');
  if (pack && named(dirname(pack), 'packs')) return dirname(dirname(pack));
  if (mtp && named(mtp, 'rt') && named(dirname(mtp), 'mtp')) return dirname(dirname(mtp));
  return undefined;
}

/**
 * { ownFolder, sourceFolder, dataFolder } of a run config.
 * ownFolder: the person's folder setup should be given as --gguf-dir again, or undefined for a model in Strata's folders.
 * sourceFolder: the folder of the model's own files (the own folder, else the folder of its first file that Strata did not convert).
 * dataFolder: the data folder its files are in (above `models`), else the app's.
 */
export function runConfigFolders(cfg, { appDataFolder, exists = existsSync, platform = process.platform } = {}) {
  const files = modelFiles(cfg);
  const dataFolders = [runDataFolder(cfg), ...files.map(dataFolderAbove), appDataFolder].filter(d => typeof d === 'string' && d);
  // On a case-sensitive disk the two spellings setup and the app use (models, Models); elsewhere the comparison ignores case.
  const places = caseless(platform) ? STRATA_PLACES : STRATA_PLACES.flatMap(p => [p, p[0].toUpperCase() + p.slice(1)]);
  const strataOwn = file => dataFolders.some(data => places.some(place => inside(file, resolve(data, place), platform)));
  const remembered = typeof cfg?.own_gguf_dir === 'string' && cfg.own_gguf_dir && exists(cfg.own_gguf_dir) ? cfg.own_gguf_dir : undefined;
  const outside = remembered ? undefined : files.find(file => exists(file) && !strataOwn(file));
  const converted = file => dataFolders.some(data => {
    if (!inside(file, data, platform)) return false;
    return relative(resolve(data), resolve(file)).split(sep).slice(0, -1).some(part => part.toLowerCase() === 'metal');
  });
  const source = files.find(file => !converted(file));
  const ownFolder = remembered ?? (outside ? dirname(outside) : undefined);
  return {
    ownFolder,
    sourceFolder: ownFolder ?? (source ? dirname(source) : undefined),
    dataFolder: dataFolderAbove(files[0]) ?? appDataFolder ?? undefined,
  };
}

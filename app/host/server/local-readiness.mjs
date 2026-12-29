/** A short-lived local decision. The renderer gets the action and an opaque
 * revision. The host retains the watch list. Control verifies executables
 * separately at start, regardless of these invalidation hints. */
import { createHash } from 'node:crypto';
import { statSync } from 'node:fs';
import { isAbsolute, join, resolve } from 'node:path';

const digest = value => createHash('sha256').update(value).digest('hex');
function stamp(path) {
  try {
    const s = statSync(path, { bigint: true });
    return [s.dev, s.ino, s.size, s.mtimeNs, s.ctimeNs].map(String);
  } catch { return null; }
}

const reasons = {
  engine: 'Choose a compatible engine in Models → Engines.',
  repair: 'Some required files are missing or invalid.',
  locate: 'Reconnect the drive or locate the original model files.',
  prepare: 'These files need local preparation before loading.',
};
const changed = 'Model files or settings changed. Review the model and try again.';

export function launchRecord({entry, config, raw, path, engine, proof, native, size}) {
  const paths = new Map();
  const watch = file => {
    if (typeof file === 'string' && isAbsolute(file) && !paths.has(file)) paths.set(file, stamp(file));
  };
  watch(path);
  if (engine?.componentsDir) {
    // Shape engines keep their own activation and pin state. Changing it
    // need not touch the old executable or the main engine directory.
    const shape = proof?.engineShape;
    const root = typeof shape === 'string' && /^[a-z][a-z0-9_]{1,21}[a-z0-9]$/.test(shape)
      ? join(engine.componentsDir, 'shapes', shape) : engine.componentsDir;
    watch(join(root, '.updates', 'state.json'));
    watch(join(root, 'engine'));
  }
  const trusted = proof?.schema === 1 && Array.isArray(proof.parts);
  if (trusted) {
    for (const part of proof.parts) {
      if (typeof part?.path !== 'string' || !isAbsolute(part.path)) continue;
      // Windows exposes creation/change times and file IDs differently
      // between Python and libuv. Compare subsequent stamps in one runtime.
      if (process.platform === 'win32') watch(part.path);
      else paths.set(part.path, part.stamp);
    }
  } else {
    // Older Control versions have no component stamps. Watch the local paths
    // we know, and leave the final component validation to runtime start.
    for (const value of [...(Array.isArray(config.args) ? config.args : []), config.exe,
      config.tokenizer, config.vision?.mmproj, config.own_gguf_dir,
      config.glimmer_mmproj, config.glimmer_draft, config.dsv41_mmproj, config.dsv41_dspark, config.dsv41_engram,
      config.hy4_engram, config.hy4_vision, config.hy4_dfly]) watch(value);
  }
  for (const value of Object.values(config.own_gguf_files ?? {})) {
    if (typeof value === 'string' && config.own_gguf_dir) watch(resolve(config.own_gguf_dir, value));
  }
  const optional = new Set(trusted ? proof.optional : []);
  if (entry.picturesMissing || (size?.images && !entry.visionPrepared)) optional.add('vision');
  if (entry.draftMissing) optional.add('drafting');
  const missing = (optional.has('vision') && config.ui_vision_chosen && config.ui_vision_enabled)
    ? 'vision' : optional.has('drafting') && config.drafting==='mtp' ? 'drafting' : (trusted && proof.missing || undefined);
  const external = !!(entry.custom || config.own_gguf_dir);
  const action = (size?.needsNewerEngine || (!native && engine?.usable === false) || proof?.action === 'engine') ? 'engine'
    : entry.move?.ok ? 'prepare'
    : !entry.ready ? (external ? 'locate' : 'repair')
    : missing ? 'repair' : 'load';
  const configHash = digest(raw);
  const identity = [entry.model, configHash, proof?.revision, engine?.version, engine?.backend, action, missing, [...paths]];
  const readiness = { action, revision: digest(JSON.stringify(identity)), optional: [...optional],
    ...(missing && action === 'repair' && entry.ready ? {missing, reason: missing === 'vision'
      ? 'Add vision files or load once without images.' : 'Add drafting files or load once without drafting.'}
      : reasons[action] ? {reason: reasons[action]} : {}) };
  return { readiness, path, configHash: trusted && proof.configHash || configHash, paths };
}

export function unchanged(record, {skipConfig = false} = {}) {
  if (!record) return false;
  for (const [file, prior] of record.paths) {
    if (skipConfig && file === record.path) continue;
    const now = stamp(file);
    if (now?.join() !== prior?.join()) return false;
  }
  return true;
}

export function checkRevision(record, expected, raw) {
  if (!record || (expected != null && record.readiness.revision !== expected) ||
      digest(raw) !== record.configHash || !unchanged(record)) throw new Error(changed);
}

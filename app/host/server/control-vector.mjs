import { createHash } from 'node:crypto';
import { createReadStream } from 'node:fs';
import { stat } from 'node:fs/promises';
import { resolve } from 'node:path';
import { capture, groups, merge } from './native-user-args.mjs';

const scaled = '--control-vector-scaled', plain = '--control-vector';
const range = '--control-vector-layer-range', mode = '--cvec-mode', dir = '--cvec-dir';
const invalid = () => { throw new Error('Invalid or unsupported control vector options.'); };
export function splitVector(args, dense = false) {
  const rest = [], vector = [], files = [], seen = new Map();
  for (const g of groups(args)) {
    const [flag, value, end] = g;
    if (!/^--(?:control-vector|cvec-)/.test(flag)) { rest.push(...g); continue; }
    if (![plain,scaled,range,mode,dir].includes(flag) || seen.has(flag) || g.length !== (flag === range ? 3 : 2) ||
        g.some(x => typeof x !== 'string' || !x || /[\x00-\x1f\x7f]/.test(x))) invalid();
    if (flag === range && (!/^\d+$/.test(value) || !/^\d+$/.test(end) || +value < 1 || +value > +end || +end > 2147483647)) invalid();
    if (flag === mode && !['project','add'].includes(value)) invalid();
    if (flag === dir && value !== 'per-layer' && (dense || !/^single:[1-9]\d*$/.test(value))) invalid();
    if (flag === plain) files.push(value);
    if (flag === scaled) for (const item of value.split(',')) {
      const at = item.lastIndexOf(':'), scale = item.slice(at + 1);
      if (at < 1 || !/^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][+-]?\d+)?$/.test(scale) || !Number.isFinite(Math.fround(+scale))) invalid();
      files.push(item.slice(0, at));
    }
    seen.set(flag,value);
    vector.push(...g);
  }
  if (vector.length && (seen.has(plain) === seen.has(scaled) || (dense && (seen.has(plain) || files.length !== 1)))) invalid();
  return {rest, vector, files};
}

// A path alone cannot identify a vector replaced in place between two loads.
export async function vectorIdentity(source, launch, policy, cwd) {
  const read = cfg => splitVector(merge(cfg.args ?? [], capture(cfg)), policy === 'q38dense');
  const {vector, files} = read(source);
  if (JSON.stringify(vector) !== JSON.stringify(read(launch).vector)) invalid();
  if (!vector.length) {
    if (source.refusal_direction_removal) invalid();
    return '';
  }
  if (!['q38','q38dense'].includes(policy) || launch.split_fallback || launch.replicas || launch.slot_save_path) invalid();
  const hash = createHash('sha256').update(JSON.stringify(vector));
  for (const file of files) {
    const path = resolve(cwd, launch.cwd || '.', file);
    if (!(await stat(path)).isFile()) invalid();
    const content = createHash('sha256');
    for await (const chunk of createReadStream(path)) content.update(chunk);
    hash.update(content.digest());
  }
  return hash.digest('hex');
}

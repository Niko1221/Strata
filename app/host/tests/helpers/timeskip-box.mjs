/** A finished Time-skip run on the disk, without an agent, and the ways its Keep can be cut off, held up or damaged. */
import assert from 'node:assert/strict';
import fs, { existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { syncBuiltinESMExports } from 'node:module';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { createForkTimeskip } from '../../server/timeskip-fork.mjs';

export const windows = process.platform !== 'win32' && 'only Windows';
// Nothing here is about a power loss, and a flush takes long on a busy disk.
fs.fsyncSync = () => {}; syncBuiltinESMExports();
/** Long files, so that the app can end inside one: B makes one longer and one shorter, A keeps the length. */
export const long = (letter, kb) => letter.repeat(kb * 1024 + 7);
export const OLD = { 'a.txt': 'a old', 'sub/b.txt': long('o', 70), '.index.json': '{"mine":1}', 'gone.txt': 'goes' };
export const A = { ...OLD, 'a.txt': 'a by A', 'sub/b.txt': long('a', 70), 'only-a.txt': 'A' };
export const NEW = { 'a.txt': long('n', 70), 'sub/b.txt': 'b new', '.index.json': '{"mine":2}', 'made/größe.txt': 'made' };
export const put = (root, files) => { for (const [rel, text] of Object.entries(files)) { mkdirSync(dirname(join(root, rel)), { recursive: true }); writeFileSync(join(root, rel), text); } };
export const read = (root, at = '') => Object.fromEntries(readdirSync(join(root, at), { withFileTypes: true }).flatMap(e => e.isSymbolicLink() ? [] : e.isDirectory() ? Object.entries(read(root, at + e.name + '/')) : [[at + e.name, readFileSync(join(root, at + e.name), 'utf8')]]).sort());
export const sorted = files => Object.fromEntries(Object.entries(files).sort());
export const same = (root, files, what) => { const now = read(root), want = sorted(files); assert.deepEqual(Object.keys(now), Object.keys(want), what); for (const rel in want) assert.ok(now[rel] === want[rel], `${rel}, ${what}`); };
export const hashes = files => Object.fromEntries(Object.entries(files).map(([rel, text]) => [rel, createHash('sha256').update(text).digest('hex')]));

/**
 * The app ends at change number `at` of the disk: that one is done by half, and nothing after it reaches the disk, whatever the program still
 * tries. True when it ended, false when `work` was through before.
 */
export function endsAt(at, work) {
  const real = {}, CHANGES = ['copyFileSync', 'ftruncateSync', 'linkSync', 'openSync', 'renameSync', 'rmSync', 'writeFileSync', 'writeSync'], PLAIN = ['chmodSync', 'futimesSync', 'mkdirSync'];   // no content: not counted
  const half = {
    // Linux ends one write at any page (4 KB) when the app is killed. Windows was never seen to.
    writeSync: (fd, bytes, from, length, at) => { if (length > 4096) real.writeSync(fd, bytes, from, (length >> 1) & ~4095 || 4096, at); },
    copyFileSync: (from, to) => { const fd = real.openSync(to, 'w'); real.writeSync(fd, readFileSync(from).subarray(0, 3)); fs.closeSync(fd); },
    writeFileSync: (to, text) => { const fd = real.openSync(to, 'w'); real.writeSync(fd, String(text).slice(0, 20)); fs.closeSync(fd); },
    rmSync: path => { const one = existsSync(path) && fs.statSync(path).isDirectory() && readdirSync(path)[0]; if (one) real.rmSync(join(path, one), { recursive: true }); },
  };
  let n = 0, ended = false;
  for (const name of [...CHANGES, ...PLAIN]) {
    real[name] = fs[name];
    fs[name] = (...a) => {
      if (name === 'openSync' && (a[1] ?? 'r') === 'r') return real.openSync(...a);
      if (!ended && CHANGES.includes(name) && ++n > at) { ended = true; half[name]?.(...a); }
      if (ended) throw Object.assign(new Error('the app has ended'), { code: 'ENDED' });
      return real[name](...a);
    };
  }
  syncBuiltinESMExports();
  try { work(); } catch (e) { if (!ended) throw e; } finally { Object.assign(fs, real); syncBuiltinESMExports(); }
  return ended;
}
/** The errors that a virus scanner or another account causes. */
export const locked = () => Object.assign(new Error('EBUSY: resource busy or locked'), { code: 'EBUSY' });
/** One call of node:fs behaves in another way while `work` runs. */
export function instead(name, fn, work) {
  const real = fs[name];
  fs[name] = (...a) => fn(real, ...a); syncBuiltinESMExports();
  try { return work(); } finally { fs[name] = real; syncBuiltinESMExports(); }
}

export function box(t, old = OLD, b = NEW, a = A) {
  const root = mkdtempSync(join(tmpdir(), 'strata-tsc-')), ws = join(root, 'ws'), dir = join(root, 'ts'), run = join(dir, 'run1'), said = [];
  t.after(() => rmSync(root, { recursive: true, force: true, maxRetries: 3 }));
  const x = { root, ws, dir, run, said, back: join(run, 'rollback'), meta: join(run, 'run.json') };
  x.fresh = (more = {}, base = hashes(old)) => {
    for (const p of [ws, dir]) rmSync(p, { recursive: true, force: true });
    put(ws, old); put(join(run, 'A'), a); put(join(run, 'B'), b);
    writeFileSync(join(run, 'base.json'), JSON.stringify(base));
    x.save({ id: 'run1', kind: 'fork', phase: 'completed', workspace: ws, prompt: 'improve', startedAt: Date.now() / 1000 - 60, finishedAt: Date.now() / 1000 - 10, a: { state: 'done', root: join(run, 'A') }, b: { state: 'done', root: join(run, 'B') }, ...more });
  };
  x.save = meta => writeFileSync(x.meta, JSON.stringify(meta));
  x.open = more => createForkTimeskip({ agent: {}, dir, log: line => said.push(line), ...more });
  x.keep = { id: 'run1', which: 'b' }; x.restore = { id: 'run1', restore: true };
  /** Keep B that ends when `rel` is the next file to be changed. */
  x.cutBefore = rel => {
    const ts = x.open(), to = join(ws, rel);
    let ended = false;
    const stop = (real, path, ...rest) => { if (ended || path === to) { ended = true; throw Object.assign(new Error('the app has ended'), { code: 'ENDED' }); } return real(path, ...rest); };
    assert.throws(() => instead('rmSync', stop, () => instead('openSync', (real, path, flag, ...rest) => flag === 'r' ? real(path, flag, ...rest) : stop(real, path, flag, ...rest), () => ts.apply(x.keep))), { code: 'ENDED' });
  };
  x.fresh();
  return x;
}
/** After a start the host names a version, or none, and exactly that is in the folder. */
export function judge(x, what) {
  const text = readFileSync(x.meta, 'utf8'); assert.doesNotThrow(() => JSON.parse(text), what);   // written whole or not at all
  const ts = x.open(), { decision, half } = ts.status('run1');
  assert.equal(half, null, what);
  same(x.ws, decision === 'b' ? NEW : decision === 'a' ? A : OLD, `${what}, the host says ${decision}`);
  assert.deepEqual(readdirSync(x.run).filter(n => n.startsWith('rollback')), decision ? ['rollback'] : [], what);
  return ts;
}

/** Another program has the file open while `work` runs: it cannot be written, or (`all`) not even be read. delete-names.test.mjs does it with a real one. */
export const held = (file, work, all = false) => {
  const no = (real, path, ...rest) => { if (path === file && (all || !rest[0]?.startsWith?.('r') || rest[0] === 'r+')) throw locked(); return real(path, ...rest); };
  return instead('openSync', no, () => all ? instead('readFileSync', no, work) : work());
};

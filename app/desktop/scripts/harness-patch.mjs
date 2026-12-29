/** The common part of the harness-*.mjs patches of a flattened, disposable staged Harness: exact edits, and refusal before writing on any mismatch. */
import { createHash } from 'node:crypto';
import { lstatSync, readFileSync, realpathSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';

const sha256 = bytes => createHash('sha256').update(bytes).digest('hex');
const unlinked = target => realpathSync(target) === target && lstatSync(target).isFile() && lstatSync(target).nlink === 1;

/** The text with every edit made. Throws when an edit does not find its text exactly once. */
export function patchedSource(label, edits, source) {
  let out = source;
  for (const [before, after] of edits) {
    if (out.split(before).length !== 2) throw new Error(`Harness ${label} patch: expected exactly one ${JSON.stringify(before.trim().slice(0, 60))}`);
    out = out.replace(before, () => after);
  }
  return out;
}

/** One file; returns its BUNDLE.json provenance entry. */
export function patchStagedFile(label, patch, edits, stagedRoot) {
  const fail = message => { throw new Error(`Harness ${label} patch: ${message}`); };
  const root = realpathSync(resolve(stagedRoot)), target = join(root, patch.file), folder = `node_modules/${patch.package}/`;
  let manifest, alone, before;
  try {
    manifest = JSON.parse(readFileSync(join(root, folder, 'package.json'), 'utf8'));
    alone = unlinked(target);
    before = readFileSync(target);
  } catch (error) { fail(`cannot read a standalone staged ${patch.package.split('/').at(-1)} dependency (${error.message})`); }
  if (!alone) fail('expected an unlinked staged module');
  if (manifest?.name !== patch.package || manifest?.version !== patch.version) fail(`expected ${patch.package} ${patch.version}; review the patch before staging a different version`);
  if (sha256(before) !== patch.beforeSha256) fail(`unexpected ${patch.file.slice(folder.length)} SHA-256; review the dependency source before staging`);
  const after = Buffer.from(patchedSource(label, edits, before.toString('utf8')));
  writeFileSync(target, after);
  return { ...patch, afterSha256: sha256(after) };
}

/** Several files that belong together: all are checked before one is written. textOf(source, index) gives the new text, check(entry) may refuse it. Returns the provenance entries. */
export function patchStagedFiles(patches, textOf, stagedRoot, check = () => {}) {
  const root = realpathSync(stagedRoot);
  const copies = patches.map((patch, i) => {
    const target = join(root, patch.file);
    const manifest = JSON.parse(readFileSync(join(root, 'node_modules', patch.package, 'package.json'), 'utf8'));
    if (manifest.name !== patch.package || manifest.version !== patch.version) throw Error('Unexpected package for ' + patch.id);
    if (!unlinked(target)) throw Error('Expected unlinked staged copy for ' + patch.id);
    const before = readFileSync(target);
    if (sha256(before) !== patch.beforeSha256) throw Error('Unexpected input SHA-256 for ' + patch.id);
    const text = textOf(before.toString('utf8'), i);
    const entry = { ...patch, afterSha256: sha256(text) };
    check(entry);
    return { target, text, entry };
  });
  for (const { target, text } of copies) writeFileSync(target, text);
  return copies.map(c => c.entry);
}

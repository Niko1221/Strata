/** A preview grants one short-lived review of a particular local folder. Only the host chooses the source of the eventual copy. */
import { createHash, randomUUID } from 'node:crypto';
import { constants, lstatSync, mkdirSync, readdirSync, renameSync } from 'node:fs';
import { lstat, mkdir, mkdtemp, open, readdir, rm, writeFile } from 'node:fs/promises';
import { basename, isAbsolute, join, relative, resolve, sep } from 'node:path';
import { duplicateSkill, folderSkill, installSkillFolder, SKILL_EXTRAS_LIMITS } from './skill-files.mjs';
import { skillEdit } from './skill-edits.mjs';

const reviewRequired = () => Object.assign(new Error('The folder changed or the review expired. Review the folder again before adding it.'), { code: 'skill-review-required' });

// Hash file contents as well as paths and permissions. When confirming, write those same bytes
// into a private staging directory. Never re-open a source file after verifying its contents.
async function snapshot(folder, stage) {
  const limits = SKILL_EXTRAS_LIMITS;
  const digest = createHash('sha256');
  let text, entries = 0, bytes = 0;
  if (!(await lstat(folder)).isDirectory()) throw new Error('Choose a skill folder without symbolic links.');
  const walk = async (dir, depth) => {
    if (depth > limits.depth) throw new Error(`Skill folders can be up to ${limits.depth} levels deep.`);
    const files = await readdir(join(folder, dir), { withFileTypes: true });
    if (!depth && !files.some(f => f.name === 'SKILL.md')) throw new Error('That folder has no SKILL.md. Choose the folder containing the instructions.');
    for (const entry of files.sort((a, b) => a.name < b.name ? -1 : a.name > b.name ? 1 : 0)) {
      const path = join(dir, entry.name);
      if (path !== 'SKILL.md' && ++entries > limits.files) throw new Error(`A skill can have up to ${limits.files} supporting files and folders.`);
      if (entry.isDirectory()) {
        digest.update(JSON.stringify(['dir', path]));
        if (stage) await mkdir(join(stage, path));
        await walk(path, depth + 1);
        continue;
      }
      if (!entry.isFile()) throw new Error('Choose a folder with only regular files and folders. Symbolic links are unsupported.');
      const file = await open(join(folder, path), constants.O_RDONLY | constants.O_NOFOLLOW | constants.O_NONBLOCK);
      try {
        const { size, mode } = await file.stat();
        if (size > limits.file || bytes + size > limits.bytes) throw new Error('Skills can be up to 64 MiB total and 16 MiB per file.');
        const data = await file.readFile();
        if (data.length !== size) throw reviewRequired();
        bytes += size;
        digest.update(JSON.stringify(['file', path, mode, size])).update(data);
        if (path === 'SKILL.md') text = data.toString('utf8');
        if (stage) await writeFile(join(stage, path), data, { flag: 'wx', mode: mode & 0o777 });
      } finally { await file.close(); }
    }
  };
  await walk('', 0);
  const fields = folderSkill(basename(folder), text);
  if (!fields.body) throw new Error('SKILL.md needs instructions after the optional header.');
  return { fields, fingerprint: digest.digest('hex') };
}

export function skillImports(workspace, requireUnusedId = () => {}) {
  const root = join(workspace, 'skills');
  const reviews = new Map();

  function checkDestination(name) {
    const parent = lstatSync(root, { throwIfNoEntry: false });
    if (parent && !parent.isDirectory()) throw new Error('The workspace skills folder must be a regular directory.');
    if (lstatSync(join(root, name), { throwIfNoEntry: false })) throw duplicateSkill(name);
    requireUnusedId(`ws-${name}`);
  }

  async function preview(path) {
    const folder = resolve(path);
    const toLibrary = relative(folder, root);
    if (!basename(folder) || (!isAbsolute(toLibrary) && toLibrary !== '..' && !toLibrary.startsWith('..' + sep))) {
      throw new Error('Choose an individual skill folder outside the library.');
    }
    checkDestination(basename(folder));
    const { fields, fingerprint } = await snapshot(folder);
    const token = randomUUID();
    // Closing a review never needs a write or a cleanup request. Retain neither files nor text.
    if (reviews.size >= 16) reviews.delete(reviews.keys().next().value);
    reviews.set(token, { folder, fingerprint, expires: Date.now() + 30 * 60_000 });
    return { ...fields, folder, token };
  }

  async function add(body, save) {
    const review = reviews.get(body.token);
    if (!review || review.expires < Date.now()) throw reviewRequired();
    const { folder, fingerprint } = review;
    const name = basename(folder);
    checkDestination(name);
    mkdirSync(workspace, { recursive: true });
    const stage = await mkdtemp(join(workspace, '.strata-import-'));
    try {
      let current;
      try { current = await snapshot(folder, stage); }
      catch (e) {
        if (e.path?.startsWith(stage + sep) || e.code === 'ENOSPC') throw e;
        throw reviewRequired();
      }
      if (fingerprint !== current.fingerprint || reviews.get(body.token) !== review) throw reviewRequired();
      const changed = Object.keys(current.fields).filter(k => body[k] !== undefined && JSON.stringify(body[k]) !== JSON.stringify(current.fields[k]));
      const edit = skillEdit(Object.fromEntries(changed.map(k => [k, body[k]])));
      // Publish synchronously so a concurrent scan cannot see half a folder or miss its scope.
      checkDestination(name);
      installSkillFolder(root, name, dir => {
        for (const child of readdirSync(stage)) renameSync(join(stage, child), join(dir, child));
        save(`ws-${name}`, edit);
      });
      reviews.delete(body.token);
      return name;
    } catch (e) {
      if (e.code === 'skill-review-required') reviews.delete(body.token);
      throw e;
    } finally {
      await rm(stage, { recursive: true, force: true }).catch(e => console.warn('skills · could not clean import staging folder:', e.message));
    }
  }
  return { preview, add };
}

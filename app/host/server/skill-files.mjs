/**
 * Skills on disk, for the app and for the agent.
 *
 * The app keeps the skills a person writes in its own folder (`<data>/skills/<id>/SKILL.md`). The agent (the Harness) finds skills by scanning
 * folders of `<name>/SKILL.md` files whose frontmatter has a kebab-case `name` and a `description`. So the app also writes the whole current
 * list (bundled, written, added, edited, switched on or off) into one folder the Harness is told to scan (`materializeSkills`), every time
 * anything changes. The Harness watches that folder, so a skill saved in the app is there for the next message without a restart.
 */
import { copyFileSync, existsSync, lstatSync, mkdirSync, readFileSync, readdirSync, renameSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { basename, dirname, join } from 'node:path';
import { createHash } from 'node:crypto';
import { copyTree } from './copy-tree.mjs';

/** The note a skill's agent folder keeps of the files it copied from the skill's own folder, so a file taken out there is taken out here too (#6245). */
const COPIED = '.strata-copied.json';
export const SKILL_EXTRAS_LIMITS = { files: 500, bytes: 64 * 1024 * 1024, depth: 6, file: 16 * 1024 * 1024 };

/**
 * A skill's instructions refer to its own files ("run scripts/build.py", "use the template in assets/"). The agent reads `<agent skills>/<name>/`, so those
 * files go there beside the SKILL.md (#6245): every file under `from` except the SKILL.md at its top, in the same places. Not followed: links, folders whose
 * name starts with a dot, node_modules; not copied past the limits (500 files, 64 MB, 6 levels, 16 MB a file). A file that is already there with the same
 * size and a newer or equal time is left alone (the agent treats every write as a change); a file the person took out of the skill is taken out here.
 * @returns {string[]} the relative paths now copied
 */
export function copySkillExtras(from, to, limits = SKILL_EXTRAS_LIMITS) {
  const found = [];
  let bytes = 0;
  const walk = (dir, rel, depth) => {
    if (depth > limits.depth) return;
    for (const entry of readdirSync(dir, { withFileTypes: true })) {
      if (found.length >= limits.files) return;
      const name = entry.name, relative = rel ? `${rel}/${name}` : name;
      if (!rel && name.toLowerCase() === 'skill.md') continue;
      if (entry.isDirectory()) {
        if (name.startsWith('.') || name === 'node_modules') continue;
        walk(join(dir, name), relative, depth + 1);
      } else if (entry.isFile() && !name.startsWith('.')) {
        const size = statSync(join(dir, name)).size;
        if (size > limits.file || bytes + size > limits.bytes) continue;
        bytes += size;
        found.push(relative);
      }
    }
  };
  walk(from, '', 0);
  for (const relative of found) {
    const source = join(from, ...relative.split('/')), target = join(to, ...relative.split('/'));
    let current = false;
    try { const a = statSync(source), b = statSync(target); current = a.size === b.size && b.mtimeMs >= a.mtimeMs; } catch { /* not there yet */ }
    if (!current) { mkdirSync(dirname(target), { recursive: true }); copyFileSync(source, target); }
  }
  let before = [];
  try { before = JSON.parse(readFileSync(join(to, COPIED), 'utf8')); } catch { /* the first copy */ }
  const now = new Set(found);
  for (const relative of Array.isArray(before) ? before : []) {
    if (typeof relative === 'string' && !now.has(relative) && !relative.includes('..')) rmSync(join(to, ...relative.split('/')), { force: true });
  }
  const note = JSON.stringify(found);
  let same = false; try { same = readFileSync(join(to, COPIED), 'utf8') === note; } catch { /* not there yet */ }
  if (!same) writeFileSync(join(to, COPIED), note);
  return found;
}

/** The kebab-case name the Harness requires, from what a person typed ("Directory opener" -> "directory-opener"). */
export function skillSlug(name) {
  return String(name ?? '').toLowerCase().normalize('NFKD').replace(/[̀-ͯ]/g, '').replace(/[^a-z0-9]+/g, '-').replace(/^-+|-+$/g, '').slice(0, 60);
}

const yamlText = value => JSON.stringify(String(value ?? '').replace(/\s+/g, ' ').trim());
const hashedSlug = value => `skill-${createHash('sha256').update(value).digest('hex').slice(0, 16)}`;

/** `SKILL.md` text: the frontmatter the Harness reads, then the instructions. */
export function skillFileText({ name, title = null, description, body, hidden = false, manualOnly = false, onlyIn = null, notIn = [], alsoIn = [] }) {
  return `---\nname: ${skillSlug(name)}\n${title ? `title: ${yamlText(title)}\n` : ''}description: ${yamlText(description ?? name)}\n${hidden || manualOnly ? 'disable-model-invocation: true\n' : ''}${hidden ? 'user-invocable: false\n' : ''}${onlyIn ? `metadata:\n  strata-only-in: ${JSON.stringify(onlyIn)}\n${notIn.length ? `  strata-not-in: ${JSON.stringify(JSON.stringify(notIn))}\n` : ''}${alsoIn.length ? `  strata-also-in: ${JSON.stringify(JSON.stringify(alsoIn))}\n` : ''}` : ''}---\n\n${String(body ?? '').trim()}\n`;
}

/** Name, description and instructions out of a SKILL.md (frontmatter optional). */
export function parseSkillFile(text) {
  const raw = String(text ?? '').replace(/^﻿/, '').replace(/\r\n/g, '\n');
  const m = /^---\n([\s\S]*?)\n---\n?/.exec(raw);
  if (!m) return { name: null, title: null, description: null, body: raw.trim() };
  const lines = m[1].split('\n');
  const field = key => {
    const at = lines.findIndex(l => new RegExp(`^${key}:`, 'i').test(l));
    if (at < 0) return null;
    const head = lines[at].slice(key.length + 1).trim();
    // The value runs on under its key while the lines are indented (#7484): a plain or quoted value wrapped over lines, or a `>` / `|` block.
    const more = [];
    for (let j = at + 1; j < lines.length && (lines[j] === '' || /^\s/.test(lines[j])); j++) more.push(lines[j].trim());
    while (more.length && more[more.length - 1] === '') more.pop();
    if (/^[|>][-+]?$/.test(head)) return head.startsWith('|') ? more.join('\n') : more.filter(Boolean).join(' ');
    const line = [head, ...more].filter(Boolean).join(' ');
    try { if (/^["']/.test(line)) return typeof JSON.parse(line.replace(/^'(.*)'$/, '"$1"')) === 'string' ? JSON.parse(line.replace(/^'(.*)'$/, '"$1"')) : line; } catch { /* plain scalar */ }
    return line;
  };
  return { name: field('name'), title: field('title'), description: field('description'), body: raw.slice(m[0].length).trim(), ...(/^(?:true|yes|on|1)$/i.test(field('disable-model-invocation') ?? '') ? { manualOnly: true } : {}) };
}

/** Keep the import review identical to the entry a folder scan would show. */
export function folderSkill(name, text, source = 'workspace') {
  const parsed = parseSkillFile(text);
  const label = name.replace(/-/g, ' ');
  return {
    name: parsed.title || label.replace(/^./, c => c.toUpperCase()),
    description: parsed.description ?? (source === 'created' ? 'A skill you wrote.' : `Workspace skill loaded from ${name}/SKILL.md`),
    triggers: [label],
    body: parsed.body,
    ...(parsed.manualOnly ? { manualOnly: true } : {}),   // only the person may start it: /name
  };
}

/** Reserve the new folder exclusively. Roll back only a folder this operation created. */
export function installSkillFolder(root, name, install) {
  const dir = join(root, name);
  mkdirSync(root, { recursive: true });
  if (!lstatSync(root).isDirectory()) throw new Error('The skills folder must be a regular directory.');
  try { mkdirSync(dir, { mode: 0o700 }); }
  catch (e) {
    if (e.code === 'EEXIST') throw duplicateSkill(name);
    throw e;
  }
  try { install(dir); }
  catch (e) {
    rmSync(dir, { recursive: true, force: true });
    throw e;
  }
}

export function duplicateSkill(name) {
  return Object.assign(new Error(`You already have a skill called “${name}”. Choose a different name or folder.`), { code: 'skill-already-exists' });
}

/** Where a skill written in the app lives, and writing it there. */
export function writeCreatedSkill(root, { name, description, body }, save = () => {}) {
  const title = String(name ?? '').trim();
  if (!/[\p{L}\p{N}]/u.test(title)) throw new Error('Give the skill a name with letters or numbers in it.');
  // The Harness requires an ASCII slug even when the entire title is written in another script.
  const id = skillSlug(title) || hashedSlug(title.normalize('NFC'));
  installSkillFolder(root, id, dir => {
    writeFileSync(join(dir, 'SKILL.md'), skillFileText({ name: id, title, description, body }), { flag: 'wx' });
    save(`my-${id}`);
  });
  return id;
}

/**
 * Make `root` hold exactly the skills the agent may use: one folder each, a SKILL.md with frontmatter. A skill switched off is written
 * with `disable-model-invocation` (the agent does not offer it). Folders of skills that are gone are moved to `skills-removed` next to `root`, but only
 * folders Strata wrote (named in `.strata-skills.json`, or holding `.strata-copied.json`): a folder the person put in `root` is never removed, and a
 * skill whose name it shares is written under another name (#6857). Only this folder is touched.
 * A skill that comes from a folder of its own (`folders`: skill id -> that folder) brings the rest of the folder along (`copySkillExtras`).
 * @param {string} root
 * @param {Array<{id: string, name: string, description?: string, body?: string, enabled?: boolean}>} skills
 * @param {Map<string, string>|Record<string, string>} [folders]
 */
export function materializeSkills(root, skills, folders = {}) {
  const folderOf = id => (folders instanceof Map ? folders.get(id) : folders?.[id]);
  mkdirSync(root, { recursive: true });
  const manifest = readOwned(root);
  const keep = new Set();
  for (const s of skills) {
    if (!s.body?.trim()) continue;
    const naturalSlug = skillSlug(s.id.replace(/^(?:ws|my)-/, '') || s.name);
    const slug = naturalSlug || hashedSlug(s.id);
    let unique = slug, n = 2;
    // A folder the person put here by hand is theirs: a skill with the same name goes under another name instead of over it (#6857).
    while (keep.has(unique) || isForeign(root, unique, manifest)) unique = `${slug}-${n++}`;
    keep.add(unique);
    const dir = join(root, unique);
    try {
    mkdirSync(dir, { recursive: true });
    const triggerList = Array.isArray(s.triggers) ? s.triggers.map(t => String(t ?? '').trim()).filter(Boolean).slice(0, 6) : [];
    const baseDesc = `${s.name}. ${s.description ?? ''}`.trim();
    const extraTriggers = triggerList.filter(t => !baseDesc.toLowerCase().includes(t.toLowerCase()));
    const fullDesc = extraTriggers.length ? `${baseDesc} (Triggers: ${extraTriggers.join(', ')})` : baseDesc;
    const text = skillFileText({ name: unique, title: !naturalSlug || /^skill-[a-f0-9]{16}$/.test(slug) ? s.name : null,
      description: fullDesc, body: s.body, hidden: s.enabled === false, manualOnly: s.manualOnly === true, onlyIn: s.onlyInPath, notIn: s.notInPaths, alsoIn: s.alsoInPaths });
    const file = join(dir, 'SKILL.md');
    // Only a changed skill is rewritten: the agent watches this folder and treats every write as a change to its list.
    let same = false; try { same = readFileSync(file, 'utf8') === text; } catch { /* not there yet */ }
    if (!same) writeFileSync(file, text);
    } catch (e) { console.warn(`skills · could not write "${unique}"; it keeps its old text:`, e.message); }
    const from = folderOf(s.id);
    if (from) { try { copySkillExtras(from, dir); } catch (e) { console.warn(`skills · could not copy the files of "${unique}":`, e.message); } }
  }
  // Only a folder Strata wrote is ever taken away, and it is moved aside, not deleted (#6857). Everything else in this folder is the person's.
  for (const entry of readdirSync(root, { withFileTypes: true })) {
    if (!entry.isDirectory() || keep.has(entry.name) || !isOwned(root, entry.name, manifest)) continue;
    try { moveAside(root, entry.name); } catch (e) { console.warn(`skills · could not move the folder of the removed skill "${entry.name}" aside; it stays:`, e.message); }
  }
  writeOwned(root, [...keep]);
  return [...keep];
}

/** The note the agent skills folder keeps of the folders Strata wrote in it. Not a folder, so the agent's scan skips it. */
const OWNED = '.strata-skills.json';
/** Where a removed skill's folder goes: next to the agent skills folder, outside what the agent scans. */
export const SKILLS_REMOVED = 'skills-removed';
export const KEEP_ARCHIVED_SKILLS = 40;
export const MAX_ARCHIVED_SKILLS_BYTES = 128 * 1024 * 1024;
const KEEP_REMOVED = KEEP_ARCHIVED_SKILLS;

function directoryBytes(root) {
  let total = 0;
  let entries;
  try { entries = readdirSync(root, { withFileTypes: true }); } catch { return 0; }
  for (const entry of entries) {
    const full = join(root, entry.name);
    if (entry.isDirectory()) total += directoryBytes(full);
    else if (entry.isFile()) {
      try { total += statSync(full).size; } catch { /* ignore */ }
    }
  }
  return total;
}

/** The folder names Strata wrote here the last time, or null when there is no note yet (a folder from 0.2.20 or older). */
function readOwned(root) {
  try {
    const note = JSON.parse(readFileSync(join(root, OWNED), 'utf8'));
    if (Array.isArray(note?.folders)) return new Set(note.folders.filter(name => typeof name === 'string' && name && !/[\\/]/.test(name) && name !== '..'));
  } catch { /* no note yet, or one that cannot be read */ }
  return null;
}

function writeOwned(root, names) {
  const note = JSON.stringify({ folders: [...names].sort() });
  let same = false; try { same = readFileSync(join(root, OWNED), 'utf8') === note; } catch { /* not there yet */ }
  if (!same) writeFileSync(join(root, OWNED), note);
}

/** A folder Strata made: named in the note, or holding the copy note of `copySkillExtras` (every folder 0.2.20 wrote for a skill that has a folder of its own). */
function isOwned(root, name, manifest) {
  return Boolean(manifest?.has(name)) || existsSync(join(root, name, COPIED));
}

/** What `skillFileText` writes: a frontmatter of name, optional title, a quoted description, optional hidden flag, then the body. */
function looksWritten(root, name) {
  try {
    const text = readFileSync(join(root, name, 'SKILL.md'), 'utf8');
    return text.startsWith(`---\nname: ${name}\n`) && /^---\nname: [^\n]*\n(?:title: "[^\n]*"\n)?description: "[^\n]*"\n(?:disable-model-invocation: true\n)?(?:user-invocable: false\n)?(?:metadata:\n  strata-only-in: [^\n]*\n(?:  strata-not-in: [^\n]*\n)?(?:  strata-also-in: [^\n]*\n)?)?---\n\n/.test(text);
  } catch { return false; }
}

/** A folder at `name` that Strata did not make. Folders from before the note existed that look like what Strata writes are taken for its own once, so an upgrade does not leave a twin. */
function isForeign(root, name, manifest) {
  if (!existsSync(join(root, name))) return false;
  if (isOwned(root, name, manifest)) return false;
  return !(manifest === null && looksWritten(root, name));
}

const archiveTime = date => date.toISOString().replace(/[-:.TZ]/g, '').slice(0, 14);

/** Move a user-created or workspace skill folder into `skills-removed/<name>-<time>` (#7209). */
export function archiveSkillFolder(sourceDir, removedRoot, { maxCount = KEEP_REMOVED, maxBytes = MAX_ARCHIVED_SKILLS_BYTES } = {}) {
  const cleanName = basename(sourceDir).replace(/[^a-zA-Z0-9._-]/g, '-').slice(0, 64) || 'skill';
  mkdirSync(removedRoot, { recursive: true });
  const to = join(removedRoot, `${cleanName}-${archiveTime(new Date())}-${Math.random().toString(36).slice(2, 6)}`);
  try { renameSync(sourceDir, to); } catch {
    copyTree(sourceDir, to);      // (not cpSync: #8466, copy-tree.mjs)
    rmSync(sourceDir, { recursive: true, force: true });
  }
  try {
    const entries = readdirSync(removedRoot, { withFileTypes: true })
      .filter(e => e.isDirectory())
      .map(e => {
        const full = join(removedRoot, e.name);
        let mtimeMs = 0;
        try { mtimeMs = statSync(full).mtimeMs; } catch { /* ignore */ }
        // Moving a folder preserves its old mtime. The suffix records when it was archived.
        const time = /-(\d{14})-[a-z0-9]+$/.exec(e.name)?.[1] ?? archiveTime(new Date(mtimeMs));
        return { full, time, mtimeMs };
      })
      .sort((a, b) => Number(a.full === to) - Number(b.full === to) || a.time.localeCompare(b.time) || a.mtimeMs - b.mtimeMs);
    while (entries.length > maxCount) {
      const gone = entries.shift();
      rmSync(gone.full, { recursive: true, force: true });
    }
    if (Number.isFinite(maxBytes) && maxBytes >= 0) {
      const sized = entries.map(e => ({ ...e, bytes: directoryBytes(e.full) }));
      let totalBytes = sized.reduce((sum, e) => sum + e.bytes, 0);
      while (sized.length > 0 && totalBytes > maxBytes) {
        const oldest = sized.shift();
        rmSync(oldest.full, { recursive: true, force: true });
        totalBytes -= oldest.bytes;
      }
    }
  } catch { /* the backups are a convenience */ }
  return to;
}

/** Move a folder Strata wrote out of the scanned folder into `skills-removed/<name>-<time>`, so a skill whose source went missing for a moment can be put back. */
function moveAside(root, name) {
  archiveSkillFolder(join(root, name), join(dirname(root), SKILLS_REMOVED));
}

/** Safe single directory name for a workspace ID under `skills-workspaces/`. */
export function safeWorkspaceDirName(workspaceId) {
  const raw = String(workspaceId ?? '').trim();
  const clean = raw.replace(/[^A-Za-z0-9._-]+/g, '_').replace(/^\.+|\.+$/g, '').slice(0, 64);
  if (clean && clean === raw) return clean;
  const hash = createHash('sha256').update(raw || 'root').digest('hex').slice(0, 12);
  return `${clean || 'ws'}-${hash}`;
}

/**
 * Concurrency-safe skill materialization:
 * - `globalDir` (`skills-live/`) holds ONLY global skills (`!s.onlyIn`), so concurrent chats in
 *   different workspaces never overwrite each other's active skills on disk.
 * - `workspacesDir` (`skills-workspaces/<wsId>/`) holds each workspace's scoped (`onlyIn`) skills
 *   in its own isolated directory.
 */
export function syncScopedSkills({ globalDir, workspacesDir, skills, folders = {} }) {
  const list = Array.isArray(skills) ? skills : [];
  const globalSkills = list.filter(s => !s?.onlyIn);
  const globalNames = materializeSkills(globalDir, globalSkills, folders);

  const byWorkspace = new Map();
  for (const s of list) {
    if (!s?.onlyIn) continue;
    const key = String(s.onlyIn);
    if (!byWorkspace.has(key)) byWorkspace.set(key, []);
    byWorkspace.get(key).push(s);
  }

  const workspaces = {};
  if (workspacesDir) {
    mkdirSync(workspacesDir, { recursive: true });
    const activeDirs = new Set();
    for (const [wsId, wsSkills] of byWorkspace.entries()) {
      const dirName = safeWorkspaceDirName(wsId);
      activeDirs.add(dirName);
      workspaces[wsId] = {
        dir: join(workspacesDir, dirName),
        skills: materializeSkills(join(workspacesDir, dirName), wsSkills, folders),
      };
    }
    // Remove stale workspace skill directories that Strata created when all scoped skills left that workspace.
    for (const entry of readdirSync(workspacesDir, { withFileTypes: true })) {
      if (!entry.isDirectory() || activeDirs.has(entry.name)) continue;
      const full = join(workspacesDir, entry.name);
      if (existsSync(join(full, OWNED))) {
        try { rmSync(full, { recursive: true, force: true }); } catch { /* best effort */ }
      }
    }
  }

  return { global: globalNames, workspaces };
}

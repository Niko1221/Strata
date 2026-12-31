/**
 * What a goal may do without a card in a chat that asks first. The person gives two rights, each for one run and its folder: change files, and run exactly
 * this check. They stand in the row of the run (goal-chain.mjs), and the gate (plugins/strata-gate.mjs) asks for each call anew. What is not proven here
 * asks as in a chat. A late yes counts once, for an equal call on files that are as they were then.
 */
import { createHash } from 'node:crypto';
import { readFileSync, realpathSync, statSync } from 'node:fs';
import { basename, dirname, isAbsolute, join, relative, resolve, sep } from 'node:path';
import { approvalVersion } from './approval-version.mjs';
import { parseCommand } from './check-runner.mjs';

export const EDITS = new Set(['write', 'edit']), SHELLS = new Set(['pwsh', 'bash']);
/** id of a session -> (command, signal) => the result of its check in the closed box. The gate starts a granted check only through it. */
export const boxed = new Map();
const RANK = ['plan', 'manual', 'bypass'];
/** A mode that gives less than the one before. A word that nobody knows gives nothing. */
export const stricter = (now, before) => RANK.indexOf(now) < RANK.indexOf(before);

/** What starts programs or steers an assistant later, when nobody looks, keeps asking: each name that begins with a dot, but for those that only say which files count, and these. */
const CONTROL = /^(?:\.(?!(?:git|docker|prettier|eslint)ignore$|editorconfig$|gitkeep$).*|node_modules|bower_components|venv)$/i;
const CONTROL_FILE = /^(?:package\.json|(?:agents?|claude|gemini|qwen)(?:\.\w+)?\.md|jenkinsfile|(?:lefthook|appveyor|(?:azure|bitbucket)-pipelines)\.ya?ml|bunfig\.toml|.+\.code-workspace|(?:.*profile|autorun)\.(?:ps1|cmd|bat))$/i, DEVICE = /^(?:con|prn|aux|nul|com\d|lpt\d|conin\$|conout\$)(?:\..*)?$/i;

/** Is the real place of this file an ordinary file, or none yet, inside the folder? */
export function mayEdit(root, file) {
  if (typeof file !== 'string' || !file.trim() || /[\0-\x1f]/.test(file) || /^[\\/]{2}/.test(file) || file.replace(/^[A-Za-z]:(?=[\\/])/, '').includes(':')) return false;
  const target = resolve(root, file); if (!approvalVersion(root, { name: 'edit', args: { file_path: target } })) return false;      // no link on the way, a file or nothing: the same test that binds a yes in a chat
  let real = target; const missing = [];
  try {
    for (;;) try { real = join(realpathSync.native(real), ...missing); break; } catch (e) { if (e.code !== 'ENOENT' || dirname(real) === real) return false; missing.unshift(basename(real)); real = dirname(real); }
    const at = relative(realpathSync.native(root), real), parts = at.split(sep);
    return !!at && !isAbsolute(at) && parts[0] !== '..' && !parts.some(p => /[. ]$/.test(p) || DEVICE.test(p) || CONTROL.test(p)) && !CONTROL_FILE.test(parts.at(-1)) && (missing.length > 0 || statSync(real).nlink < 2);
  } catch { return false; }
}

/** The command of a shell call that could be a check: alone, in the folder of the run, in the foreground. */
export function plainCheck(root, name, args) {
  if (!SHELLS.has(name) || typeof args?.command !== 'string' || Object.keys(args).some(k => !['command', 'description', 'timeoutMs', 'workdir'].includes(k))) return null;
  return relative(root, resolve(root, String(args.workdir ?? '.'))) ? null : args.command.trim();
}

const hash = x => createHash('sha256').update(x).digest('hex'), bound = (root, file_path) => approvalVersion(root, { name: 'edit', args: { file_path } });
/**
 * The text of a plain file of the project. '': there is none, or it lies elsewhere, and then nothing is opened. null: nobody can hold on to it: a link, a pipe,
 * more than 5 MB. A file that says it is empty is not read: some of those never end.
 */
function textOf(root, p) {
  const r = relative(root, p); if (!r || isAbsolute(r) || r.split(sep)[0] === '..' || (process.platform === 'win32' && /[:*?]/.test(r))) return '';
  const v = bound(root, p); if (!v) return bound(root, join(p, '-')) ? '' : null; if (v.includes('|absent|')) return '';
  try { const { size } = statSync(p); return size > 5e6 ? null : size ? readFileSync(p) : ''; } catch { return null; }
}
/** What a right for a check holds on to: its words and the files of the project that it names, for npm and the like also package.json. null: no right can be given for it. */
export function pinOf(root, command) {
  const { argv, dir } = parseCommand(command); if (!argv || argv.some(w => /(?:^|[\s;&|])(?:cd|pushd|set-location)\s/i.test(w))) return null;      // a shell inside that goes elsewhere: nobody knows what its names mean
  const at = resolve(root, dir), node = /^(?:.*[\\/])?node(?:\.exe)?$/i.test(argv[0]), more = /\b(?:npm|pnpm|yarn|bun|npx)\b|\s--run\b/.test(command) ? ['package.json', '.npmrc'] : /\bmake\b/.test(command) ? ['GNUmakefile', 'makefile', 'Makefile'] : [];
  const words = argv.flatMap((w, i) => [w, ...(i ? node ? ['.js'] : [] : ['.com', '.exe', '.bat', '.cmd']).map(e => w + e), ...w.split(/["'=]/), ...w.split(/[\s"'`=;|&(),<>]+/)]);      // a name may have a blank; `node check` starts check.js
  const texts = [...new Set([...words.filter(w => /\w/.test(w)), ...more])].map(f => textOf(root, resolve(at, f))); return texts.includes(null) ? null : hash([command, ...texts].map(hash).join());
}

/** One call without the words that the model writes around it. */
export function callKey(root, name, args = {}) {
  const { description, justification, sandbox_permissions, timeoutMs, ...rest } = args; if (SHELLS.has(name)) rest.workdir = resolve(root, String(rest.workdir ?? '.')); if (EDITS.has(name)) rest.file_path = resolve(root, String(rest.file_path));
  return hash(JSON.stringify([SHELLS.has(name) ? 'shell' : name, Object.entries(rest).sort((a, b) => (a[0] < b[0] ? -1 : 1))]));
}
/** What a late yes for write or edit was given for: the file as it was. */
export const stateOf = (root, file) => { const p = resolve(root, String(file)); return hash(textOf(root, p) ?? String(bound(root, p))); };
/** The call as a person and the model read it. */
export const callText = (name, args = {}) => String(SHELLS.has(name) ? args.command : args.file_path ? `${name} ${args.file_path}` : `${name} ${args.url ?? args.query ?? args.queries ?? JSON.stringify(args)}`);

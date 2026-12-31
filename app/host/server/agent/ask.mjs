/**
 * An approval question in plain words: what the agent is about to do, as a sentence a person who never opens a terminal can answer.
 *
 * `askFor(name, args)` returns `{ id, params, why, detail }`:
 *   - `id` + `params` name one fixed sentence the page translates (src/lib/ask.ts holds the English templates and `{0}` slots),
 *   - `why` is an optional second fixed sentence id, `detail` a short plain line (a path) shown beneath it,
 *   - `closed` is a place closed to the assistant that the command also reaches (askClosed),
 *   - the exact command or arguments stay on the card under "Details" for experts.
 * Anything not recognised falls back to a generic question, never to the raw command as the headline.
 */

import { REACHES, TOO_FAR } from './closed-places.mjs';
import { COMPUTER_USE_SERVER } from './computer-use-guard.mjs';
import { isReadOnlyShell } from './plugins/strata-gate.mjs';

const KNOWN_FOLDERS = { documents: 'Documents', downloads: 'Downloads', desktop: 'Desktop', pictures: 'Pictures', music: 'Music', videos: 'Videos' };

const clip = (value, max = 120) => { const t = String(value ?? '').replace(/\s+/g, ' ').trim(); return t.length > max ? `${t.slice(0, max - 1)}…` : t; };
const unquote = text => String(text ?? '').trim().replace(/^(['"])(.*)\1$/, '$2');
const baseName = path => { const t = unquote(path).replace(/[\\/]+$/, ''); return t.split(/[\\/]/).pop() || t; };
const hasExtension = path => /\.[A-Za-z0-9]{1,8}$/.test(baseName(path));
const isExecutable = path => /\.(exe|msi|bat|cmd|ps1|com|scr|msix|appx|vbs|vbe|js|jse|wsf|wsh|hta|lnk|url|pif|msc|cpl|reg|jar|sh)$/i.test(unquote(path));

/** Words of a command line, quotes kept together. */
function words(text) {
  const out = []; const re = /"([^"]*)"|'([^']*)'|(\S+)/g; let m;
  while ((m = re.exec(text))) out.push(m[1] ?? m[2] ?? m[3]);
  return out;
}

/** The first argument that is not a switch (-Name value pairs are skipped by the callers that need them). */
const firstPath = list => list.find(w => !/^-/.test(w)) ?? '';

function folderAsk(target) {
  const clean = unquote(target);
  const known = KNOWN_FOLDERS[baseName(clean).toLowerCase()];
  if (known) return { id: 'open-known-folder', params: [known], why: 'opens-window', detail: clip(clean, 160) };
  if (isExecutable(clean)) return { id: 'run-program', params: [baseName(clean)], why: 'run-program-why', detail: clip(clean, 160) };
  if (hasExtension(clean)) return { id: 'open-file', params: [baseName(clean)], why: 'opens-window', detail: clip(clean, 160) };
  return { id: 'open-folder', params: [baseName(clean) || clean], why: 'opens-window', detail: clip(clean, 160) };
}

function shellAsk(command) {
  // Output that joins another one (2>&1) or is thrown away goes to no file and is no step of its own. What stands in quotes is text.
  const text = String(command ?? '').replace(/"[^"]*"|'[^']*'|(?:(?<=\s)[1-6*])?>{1,2}(?:&\d|\s*(?:\$null|\/dev\/null))(?![\w./\\-])/gi, m => (/^["']/.test(m) ? m : ' ')).trim();
  // Several steps in one command: say so rather than guessing at one of them.
  const steps = (text.match(/(?:"[^"]*"|'[^']*'|[^;&|\r\n"']|["'])+/g) ?? []).map(s => s.trim()).filter(Boolean);
  const first = steps[0] ?? '';
  // What happens at an error says nothing about what the command does.
  // -Path:x is -Path x.
  const w = words(first).flatMap(x => /^(-[a-z]+):(?!\$(?:true|false)$)(.+)$/i.exec(x)?.slice(1) ?? [x]).filter((x, i, all) => ![x, all[i - 1]].some(y => /^-(?:erroraction|ea)$/i.test(y)));
  const verb = (w[0] ?? '').toLowerCase().replace(/\.exe$/, '');
  const rest = w.slice(1);
  const writerLast = steps.length === 2 && !/[;&\n]/.test(text.replace(/"[^"]*"|'[^']*'/g, '')) && isReadOnlyShell(first) && /^(set-content|add-content|out-file|tee-object)\b/i.test(steps[1]);
  if (writerLast) return shellAsk(steps[1]);
  if (steps.length > 1) {
    return { id: 'run-steps', params: [steps.length], why: 'run-steps-why', detail: clip(first, 100) };
  }
  // A block, a computed part or a call in brackets can do more than the first word says.
  if (/[{}`]|[$@]\(|\(/.test(first.replace(/"[^"$`]*"|'[^']*'/g, '')) && !/^[.&]\s/.test(first)) return { id: 'run-command', params: [], why: 'run-command-why' };
  if (verb === 'start-process' || verb === 'start' || verb === 'saps') {
    const pathAt = rest.findIndex((x, i) => !/^-/.test(x) && !(i > 0 && /^-(argumentlist|args|workingdirectory|verb|wait)$/i.test(rest[i - 1])));
    const nameFlag = rest.findIndex(x => /^-(filepath|path)$/i.test(x));
    const target = nameFlag >= 0 ? rest[nameFlag + 1] : rest[pathAt] ?? '';
    const lower = baseName(target).toLowerCase();
    if (/^explorer(\.exe)?$/.test(lower)) {
      const argAt = rest.findIndex(x => /^-(argumentlist|args)$/i.test(x));
      const tail = argAt >= 0 ? rest.slice(argAt + 1) : rest.filter((x, i) => i !== (nameFlag >= 0 ? nameFlag + 1 : pathAt));
      const folder = tail.find(x => !/^-/.test(x) && !/^\/(select|e|root)/i.test(x));
      return folder ? folderAsk(folder) : { id: 'open-explorer', params: [], why: 'opens-window' };
    }
    if (isExecutable(target)) return { id: 'run-program', params: [baseName(target)], why: 'run-program-why', detail: clip(unquote(target), 160) };
    if (target) return folderAsk(target);
  }
  if (verb === 'explorer') return rest.length ? folderAsk(firstPath(rest.filter(x => !/^\/(select|e|root)/i.test(x))) || rest[0]) : { id: 'open-explorer', params: [], why: 'opens-window' };
  if (verb === 'invoke-item' || verb === 'ii' || verb === 'xdg-open' || verb === 'open') return folderAsk(firstPath(rest));
  if (verb === 'remove-item' || verb === 'rm' || verb === 'del' || verb === 'erase' || verb === 'rmdir' || verb === 'rd') {
    const targets = rest.filter(x => !/^-/.test(x));
    if (targets.length > 1 || /,/.test(targets[0] ?? '')) return { id: 'run-command', params: [], why: 'run-command-why', detail: clip(text, 160) };
    const target = targets[0] ?? '';
    return { id: 'delete', params: [baseName(target) || 'these files'], why: 'delete-why', detail: clip(unquote(target), 160) };
  }
  if (verb === 'new-item' || verb === 'mkdir' || verb === 'md' || verb === 'ni') {
    const pathAt = rest.findIndex(x => /^-path$/i.test(x));
    // Several names, or a name apart from its folder: no single one is what is made.
    const names = rest.filter((x, i) => !/^-/.test(x) && !/^-(?:it\w*|type|value|m|mode)$/i.test(rest[i - 1] ?? ''));
    // Without a type New-Item makes a file. A link is neither.
    const typeAt = rest.findIndex(x => /^-(?:it\w*|type)$/i.test(x)), type = typeAt >= 0 ? rest[typeAt + 1] ?? '' : /^m/.test(verb) ? 'directory' : 'file';
    if (names.length > 1 || /,/.test(names[0] ?? '') || rest.some(x => /^-na?m?e?$/i.test(x)) || !/^[df]/i.test(type)) return { id: 'run-command', params: [], why: 'run-command-why', detail: clip(text, 160) };
    const target = pathAt >= 0 ? rest[pathAt + 1] : names[0] ?? '';
    return /^f/i.test(type) ? { id: 'create-file', params: [baseName(target)], why: 'replaces-if-exists', detail: clip(unquote(target), 160) } : { id: 'create-folder', params: [baseName(target) || target], detail: clip(unquote(target), 160) };
  }
  const moves = ['copy-item', 'cp', 'copy'].includes(verb) ? 'copy' : ['move-item', 'mv', 'move'].includes(verb) ? 'move' : ['rename-item', 'ren', 'rni'].includes(verb) ? 'rename' : null;
  if (moves) {
    const toAt = rest.findIndex(x => x === '-t' || /^-(?:des|newn)[a-z]*$/i.test(x)), to = toAt < 0 ? [] : rest.splice(toAt, 2).slice(1);   // the target has a name of its own and may stand first
    const paths = [...rest.filter(x => !/^-/.test(x)), ...to];
    return { id: moves, params: [baseName(paths[0])], detail: clip(paths.join('  →  '), 160) };
  }
  // What stands in quotes is text (the same length, so a place in one is the place in the other).
  const bare = first.replace(/"[^"]*"|'[^']*'/g, q => q[0] + '_'.repeat(q.length - 2) + q[0]);
  if (/(set-content|add-content|out-file|tee-object)/i.test(bare) || />{1,2}\s*\S+/.test(bare)) {
    const to = /(>{1,2}\s*)("[^"]+"|'[^']+'|\S+)/.exec(bare), redirect = to ? first.slice(to.index + to[1].length, to.index + to[0].length) : null;
    const cmdAt = w.findIndex(x => /^(set-content|add-content|out-file|tee-object)$/i.test(x));
    const after = cmdAt >= 0 ? w.slice(cmdAt + 1) : rest, writer = w[cmdAt]?.toLowerCase();
    const pathAt = after.findIndex(x => /^-(path|filepath|literalpath)$/i.test(x));
    const target = unquote(redirect ?? (pathAt >= 0 ? after[pathAt + 1] : firstPath(after.filter((x, i) => !/^-(?:encoding|value|inputobject|width|stream|filter|include|exclude)$/i.test(after[i - 1] ?? '')))));
    if (redirect === null && /,/.test(target)) return { id: 'run-command', params: [], why: 'run-command-why', detail: clip(text, 160) };
    // Add-Content, >> and -Append leave what is in the file; a single > beside them does not.
    const adds = !/(?<!>)>(?!>)/.test(bare) && (/>>/.test(bare) || writer === 'add-content' || (/^(?:out-file|tee-object)$/.test(writer) && /\s-ap[a-z]*(?::\s*\$true)?(?=\s|$)/i.test(bare)));
    return { id: 'write-file', params: [baseName(target) || 'a file'], why: adds ? 'adds-to-file' : 'replaces-if-exists', detail: clip(target, 160) };
  }
  if (verb === 'git') {
    const sub = (rest[0] ?? '').toLowerCase();
    if (['commit', 'push', 'pull', 'merge', 'rebase', 'reset', 'checkout', 'clone', 'fetch', 'stash', 'switch', 'tag', 'branch', 'add', 'rm', 'mv', 'cherry-pick', 'revert'].includes(sub)) return { id: 'git', params: [sub], why: 'changes-repo' };
  }
  if (['npm', 'pnpm', 'yarn', 'pip', 'pip3', 'winget', 'choco', 'scoop', 'apt', 'apt-get', 'brew', 'cargo', 'dotnet', 'npx'].includes(verb)) {
    const sub = (rest[0] ?? '').toLowerCase();
    if (/^(install|i|add|update|upgrade|remove|uninstall|restore|publish)$/.test(sub)) return { id: 'install', params: [verb], why: 'install-why', detail: clip(rest.slice(1).filter(x => !/^-/.test(x)).join(' '), 120) };
  }
  if (isExecutable(w[0] ?? '') || /^[.&]/.test(first) && isExecutable(rest[0] ?? '')) return { id: 'run-program', params: [baseName(isExecutable(w[0]) ? w[0] : rest[0])], why: 'run-program-why' };
  if (['python', 'python3', 'py', 'node', 'pwsh', 'powershell', 'bash', 'sh', 'cmd'].includes(verb)) {
    const script = rest.find(x => /\.(py|js|mjs|ps1|sh|bat|cmd)$/i.test(x));
    return script ? { id: 'run-script', params: [baseName(script)], why: 'run-program-why' } : { id: 'run-command', params: [], why: 'run-command-why' };
  }
  return { id: 'run-command', params: [], why: 'run-command-why' };
}

function computerUseTarget(args = {}) {
  if (args.element_token) return `element ${clip(args.element_token, 48)}`;
  if (Number.isFinite(Number(args.x)) && Number.isFinite(Number(args.y))) {
    const coord = `(${Math.round(Number(args.x))}, ${Math.round(Number(args.y))})`;
    return args.pid !== undefined ? `PID ${args.pid} at ${coord}` : coord;
  }
  if (args.pid !== undefined) return `PID ${args.pid}`;
  if (args.window_title || args.app) return clip(args.window_title || args.app, 60);
  return '';
}

function computerUseKeys(args = {}) {
  if (Array.isArray(args.keys)) return clip(args.keys.join('+'), 60);
  if (typeof args.keys === 'string') return clip(args.keys, 60);
  if (typeof args.hotkey === 'string') return clip(args.hotkey, 60);
  if (typeof args.shortcut === 'string') return clip(args.shortcut, 60);
  return clip(args.key ?? args.name ?? '', 40);
}

function computerUseAsk(action, args = {}) {
  switch (action) {
    case 'launch_app': {
      const rawPath = args.launch_path ?? args.path ?? '';
      const rawApp = args.name || args.app || (rawPath ? baseName(rawPath) : '') || args.bundle_id || args.aumid || args.executable || '';
      const app = clip(rawApp, 80);
      const detail = rawPath && clip(rawPath, 160) !== app ? clip(rawPath, 160) : '';
      return { id: 'desktop-open-app', params: [app || 'an app'], why: 'desktop-action-why', ...(detail ? { detail } : {}) };
    }
    case 'kill_app':
      return { id: 'desktop-close-app', params: [args.pid !== undefined ? `PID ${args.pid}` : 'an app'], why: 'desktop-close-why' };
    case 'click':
    case 'double_click':
    case 'right_click':
    case 'drag':
    case 'hover':
    case 'scroll':
    case 'move_cursor': {
      const verbs = {
        click: 'Click',
        double_click: 'Double-click',
        right_click: 'Right-click',
        drag: 'Drag',
        hover: 'Hover',
        scroll: 'Scroll',
        move_cursor: 'Move the cursor',
      };
      const target = computerUseTarget(args);
      return { id: 'desktop-click', params: [verbs[action]], why: 'desktop-action-why', ...(target ? { detail: target } : {}) };
    }
    case 'type_text':
    case 'set_value': {
      const preview = clip(args.text ?? args.value ?? '', 80);
      return { id: 'desktop-type', params: [], why: 'desktop-action-why', ...(preview ? { detail: preview } : {}) };
    }
    case 'press_key':
    case 'hotkey':
      return { id: 'desktop-keys', params: [computerUseKeys(args) || 'a key'], why: 'desktop-action-why' };
    case 'run_steps': {
      const steps = Array.isArray(args.steps) ? args.steps : [];
      const summary = clip(steps.map(s => String(s?.tool ?? s?.action ?? s?.name ?? '').trim()).filter(Boolean).join(', '), 80);
      return { id: 'desktop-steps', params: [steps.length], why: 'run-steps-why', ...(summary ? { detail: summary } : {}) };
    }
    case 'run_script':
      return { id: 'desktop-script', params: [], why: 'desktop-action-why' };
    case 'clipboard_read':
      return { id: 'desktop-read-clipboard', params: [], why: 'desktop-clipboard-read-why' };
    case 'clipboard_write':
      return { id: 'desktop-write-clipboard', params: [], why: 'desktop-action-why' };
    case 'invoke_menu': {
      const menu = clip(Array.isArray(args.path) ? args.path.join(' → ') : (args.path ?? args.menu ?? ''), 80);
      return { id: 'desktop-menu', params: [menu || 'an app menu'], why: 'desktop-action-why' };
    }
    default:
      return { id: 'desktop-control', params: [action.replaceAll('_', ' ')], why: 'desktop-action-why' };
  }
}

/** The gate asks because the command can open a closed place: the card keeps its question ("Delete x?") and names that place too. */
export const askClosed = (reason, ask) => (reason === TOO_FAR ? { ask: { id: 'run-command', ...ask, why: 'too-far' } } : reason?.startsWith(`${REACHES}: `) ? { ask: { id: 'run-command', ...ask, closed:reason.slice(REACHES.length + 2) } } : {});

/** @param {string} name tool name @param {object} args @param {string|null} [described] the model's own one-line description */
export function askFor(name, args = {}, described = null) {
  const path = args.file_path ?? args.path ?? args.filePath ?? '';
  switch (name) {
    case 'write': return { id: 'create-file', params: [baseName(path) || 'a file'], why: 'replaces-if-exists', detail: clip(path, 160) };
    case 'edit': return { id: 'change-file', params: [baseName(path) || 'a file'], detail: clip(path, 160) };
    case 'pwsh': case 'bash': {
      // A command that runs in another folder than the chat's: the card has to say which. (No `why`: the page would show that and drop the folder.)
      if (typeof args.workdir === 'string' && args.workdir.trim()) return { id: 'run-command', params: [], detail: clip(`${args.workdir}> ${args.command}`, 300) };
      const ask = shellAsk(args.command);
      // A command nothing above could read: the model's own one-line description is better than "Run a command" alone.
      if (ask.id === 'run-command' && described) return { ...ask, detail: clip(described, 140) };
      return ask;
    }
    case 'mcp__strata-memory__memory_remember': return { id: 'save-rule', detail: clip(args.content, 160) };
    case 'mcp__strata-memory__memory_forget': return { id: 'forget-rule', detail: clip(args.content, 160) };
    case 'read': case 'read_image': case 'glob': case 'grep': case 'present': case 'working_directory': {   // asked only for a path on another computer
      const path = String(args.file_path ?? args.path ?? args.filePath ?? args.cd ?? args.pattern ?? '');
      return { id: 'open-file', params: [baseName(path) || path], detail: clip(path, 300) };
    }
    case 'workflow': return { id: 'run-command', params: [], why: 'run-command-why' };
    case 'mcp__strata-admin__run_as_administrator': return { id: 'run-program', params: ['PowerShell (administrator)'], detail: clip(args.command, 300) };
    case 'job_kill': return { id: 'stop-task', params: [] };
    case 'web_fetch': {
      let host = String(args.url ?? '');
      try { host = new URL(host).hostname; } catch { /* keep the text */ }
      return { id: 'open-page', params: [clip(host, 80)], detail: clip(args.url, 160) };
    }
    default:
      // The person's own command run in a folder the assistant chose: the card has to say which (without a `why`, like a shell command above).
      if (String(name).startsWith('mcp__strata-commands__') && args.cwd) return { id: 'use-tool', params: [String(name).split('__').slice(1).join(' / ')], detail: clip(args.cwd, 300) };
      if (String(name).startsWith(COMPUTER_USE_SERVER)) return computerUseAsk(String(name).slice(COMPUTER_USE_SERVER.length), args);
      if (String(name).startsWith('mcp__')) return { id: 'use-tool', params: [String(name).split('__').slice(1).join(' / ')], why: 'use-tool-why' };
      return { id: 'use-other', params: [String(name)] };
  }
}

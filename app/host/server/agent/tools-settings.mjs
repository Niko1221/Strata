/**
 * What the person chose in Settings -> Tools, and the single place that validates it.
 *
 * Saved (inside the host's settings file): which tool groups are off, which web search service to use (and its key, which never leaves
 * this file: the screen only learns whether one is saved), whether the browser tool is on, and the person's own tools.
 *
 * The profile builder reads `profileView()`; the screen reads `view()`. Custom command and instruction tools are served by the app's
 * own small tool server (custom-tools-mcp.mjs) from a JSON file this module writes, so they appear to the assistant as ordinary tools:
 * `mcp__strata-instructions__<name>` (look-only: it just returns the person's instructions) and `mcp__strata-commands__<name>`
 * (runs the person's command; asks first in Manual and is refused in Plan). A person's own tool server (a web address or a program)
 * is added as `mcp__custom-<name>__...` and asks first in Manual like any connected tool.
 */
import { lstatSync, statSync } from 'node:fs';
import { join } from 'node:path';
import { saveOrKeep } from '../atomic-file.mjs';
import { GROUP_IDS, TOOL_GROUPS } from './tools-catalog.mjs';
import { SHELLS, clampTimeoutSec } from './custom-command-run.mjs';
import { MAX_BLOCKED, blockedForms, checkFolder } from './blocked-folders.mjs';
import { blockedFolderIn, closes, idOf, insideFolder } from './closed-places.mjs';

export const SEARCH_PROVIDERS = ['builtin', 'exa', 'perplexity', 'deepseek'];
export const AGENT_SHELLS = ['auto', 'git-bash', 'cmd'];
const KINDS = ['instructions', 'command', 'server'];
const NAME = /^[A-Za-z][A-Za-z0-9 _-]{0,39}$/;
const ENV_NAME = /^[A-Za-z_][A-Za-z0-9_]*$/;
const HEADER_NAME = /^[A-Za-z0-9-]+$/;
const MAX_CUSTOM = 40;
const MAX_KV = 50;

export const COMMANDS_SERVER = 'strata-commands';

const slug = value => String(value).toLowerCase().replace(/[^a-z0-9]+/g, '_').replace(/^_+|_+$/g, '').slice(0, 40) || 'tool';
const clean = (value, max) => String(value ?? '').replace(/\0/g, '').slice(0, max);

function cleanKvMap(raw, pattern) {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return {};
  const out = {};
  for (const [k, v] of Object.entries(raw)) {
    if (Object.keys(out).length >= MAX_KV) break;
    const key = String(k ?? '').trim();
    if (!pattern.test(key) || key.length > 128) continue;
    const val = String(v ?? '').replace(/[\0\r\n]/g, '').slice(0, 4000);
    out[key] = val;
  }
  return out;
}

function validateKvInput(input, before, { pattern, kindLabel, nameError }) {
  if (input === undefined) return { ...(before ?? {}) };
  const out = {};
  const rows = Array.isArray(input)
    ? input.map(r => ({ name: String(r?.name ?? '').trim(), value: r?.value === undefined ? '' : String(r.value), keep: r?.keep === true }))
    : (input && typeof input === 'object'
        ? Object.entries(input).map(([name, value]) => ({ name: String(name ?? '').trim(), value: String(value ?? ''), keep: false }))
        : null);
  if (!rows) throw new Error(`Invalid ${kindLabel}.`);
  const nonEmpty = rows.filter(r => r.name || r.value);
  if (nonEmpty.length > MAX_KV) throw new Error(`Use up to ${MAX_KV} ${kindLabel}.`);
  for (const row of nonEmpty) {
    if (!row.name || row.name.length > 128 || !pattern.test(row.name)) throw new Error(nameError);
    if (/[\0\r\n]/.test(row.value)) throw new Error(`Put each ${kindLabel.slice(0, -1)} value on one line.`);
    if (row.value.length > 4000) throw new Error(`Each ${kindLabel.slice(0, -1)} value can be at most 4,000 characters.`);
    if (row.keep && row.value === '' && before && Object.prototype.hasOwnProperty.call(before, row.name)) {
      out[row.name] = before[row.name];
    } else {
      out[row.name] = row.value;
    }
  }
  return out;
}

function normalize(raw, platform = process.platform) {
  const r = raw && typeof raw === 'object' ? raw : {};
  const search = r.search && typeof r.search === 'object' ? r.search : {};
  return {
    off: [...new Set((Array.isArray(r.off) ? r.off : []).filter(id => GROUP_IDS.includes(id)))],
    search: { provider: SEARCH_PROVIDERS.includes(search.provider) ? search.provider : 'builtin', key: typeof search.key === 'string' ? search.key : '' },
    browser: { enabled: r.browser?.enabled === true },
    // Manual mode asks once per chat before the first web search or page. This switch (off unless the person turned it on) skips that question.
    webWithoutAsking: r.webWithoutAsking === true,
    // A chat on an own model starts no helper on an online model, unless the person turned this on (plugins/strata-models.mjs).
    paidHelpers: r.paidHelpers === true,
    // #5968: Run as administrator (Windows only). Off unless the person turned it on; Windows asks for every call anyway.
    runAsAdmin: r.runAsAdmin === true,
    // #12270: Windows agent shell preference (auto = Direct-Exec/cmd.exe fast-path + PowerShell fallback, git-bash, or cmd).
    agentShell: AGENT_SHELLS.includes(r.agentShell) ? r.agentShell : 'auto',
    // #5737: folders the assistant may not touch, in any mode (blocked-folders.mjs; the approval gate refuses calls that name them)
    blockedFolders: [...new Set((Array.isArray(r.blockedFolders) ? r.blockedFolders : []).map(f => checkFolder(f, platform).folder).filter(Boolean))].slice(0, MAX_BLOCKED),
    // #7541 (G-21): folders where the assistant may write/edit files without asking in Ask first mode (shell commands still ask; blocked folders always win).
    trustedFolders: [...new Set((Array.isArray(r.trustedFolders) ? r.trustedFolders : []).map(f => checkFolder(f, platform).folder).filter(Boolean))].slice(0, MAX_BLOCKED),
    // #7935, #8924, #11206 (G-19): opt-in per-chat MCP tool toggles + token cost panel under Performance sidebar (OFF by default).
    perChatMcpToggles: r.perChatMcpToggles === true,
    custom: (Array.isArray(r.custom) ? r.custom : []).filter(t => t && NAME.test(t.name ?? '') && KINDS.includes(t.kind)).slice(0, MAX_CUSTOM).map(t => ({
      id: String(t.id), name: String(t.name), about: clean(t.about, 300), kind: t.kind, enabled: t.enabled !== false,
      instructions: clean(t.instructions, 20000), command: clean(t.command, 2000), address: clean(t.address, 2000),
      args: (Array.isArray(t.args) ? t.args : []).slice(0, 50).map(a => clean(a, 1000)),
      env: t.kind === 'server' ? cleanKvMap(t.env, ENV_NAME) : {},
      headers: t.kind === 'server' ? cleanKvMap(t.headers, HEADER_NAME) : {},
      // a command tool's folder, shell and time allowed (custom-command-run.mjs); '' / 'auto' / 120 when not set
      cwd: clean(t.cwd, 1000).trim(), shell: SHELLS.includes(t.shell) ? t.shell : 'auto', timeoutSec: clampTimeoutSec(t.timeoutSec),
    })),
  };
}

function validateCustom(body, existing) {
  const name = String(body?.name ?? '').trim();
  if (!NAME.test(name)) throw new Error('Give the tool a short name: letters, numbers, spaces or hyphens.');
  const about = clean(body?.about, 300).trim();
  if (!about) throw new Error('Say what the tool does, in a sentence. The assistant reads this to decide when to use it.');
  const kind = body?.kind;
  if (!KINDS.includes(kind)) throw new Error('Choose how the tool works.');
  const out = { name, about, kind, instructions: '', command: '', address: '', args: [], env: {}, headers: {}, cwd: '', shell: 'auto', timeoutSec: clampTimeoutSec(undefined) };
  if (kind === 'instructions') {
    out.instructions = clean(body.instructions, 20000).trim();
    if (!out.instructions) throw new Error('Write the instructions the assistant should follow when it uses this tool.');
  } else if (kind === 'command') {
    out.command = clean(body.command, 2000).trim();
    if (!out.command) throw new Error('Enter the command to run.');
    if (/[\r\n]/.test(out.command)) throw new Error('Put the command on one line.');
    // The edit form of Settings does not send these three: an edit keeps what the tool had.
    const before = existing.find(t => t.id === body.id && t.kind === 'command');
    out.cwd = body.cwd !== undefined ? clean(body.cwd, 1000).trim() : before?.cwd ?? '';
    if (/[\r\n]/.test(out.cwd)) throw new Error('Put the folder on one line.');
    if (body.shell !== undefined && !SHELLS.includes(body.shell)) throw new Error('Choose how the command runs: automatic, cmd, PowerShell, bash or sh.');
    out.shell = body.shell !== undefined ? body.shell : before?.shell ?? 'auto';
    if (body.timeoutSec !== undefined && !(Number(body.timeoutSec) >= 1 && Number(body.timeoutSec) <= 3600)) throw new Error('Give the time allowed in seconds, from 1 to 3600.');
    out.timeoutSec = body.timeoutSec !== undefined ? clampTimeoutSec(body.timeoutSec) : before?.timeoutSec ?? clampTimeoutSec(undefined);
  } else {
    out.address = clean(body.address, 2000).trim();
    if (!out.address) throw new Error('Enter the tool server’s web address, or the program that starts it.');
    if (/[\r\n]/.test(out.address)) throw new Error('Put the address or program on one line.');
    if (/^https?:\/\//i.test(out.address)) {
      let url; try { url = new URL(out.address); } catch { throw new Error('That web address is not valid.'); }
      if (url.username || url.password) throw new Error('Use a web address without a user name or password in it.');
    }
    out.args = (Array.isArray(body.args) ? body.args : []).slice(0, 50).map(a => clean(a, 1000)).filter(Boolean);
    const before = existing.find(t => t.id === body.id && t.kind === 'server');
    out.env = validateKvInput(body.env, before?.env, {
      pattern: ENV_NAME,
      kindLabel: 'environment variables',
      nameError: 'Environment variable names must start with a letter or underscore and contain only letters, numbers and underscores.',
    });
    out.headers = validateKvInput(body.headers, before?.headers, {
      pattern: HEADER_NAME,
      kindLabel: 'HTTP headers',
      nameError: 'HTTP header names can contain only letters, numbers and hyphens.',
    });
    if (body.timeoutSec !== undefined && !(Number(body.timeoutSec) >= 1 && Number(body.timeoutSec) <= 3600)) throw new Error('Give the time allowed in seconds, from 1 to 3600.');
    out.timeoutSec = body.timeoutSec !== undefined ? clampTimeoutSec(body.timeoutSec) : before?.timeoutSec ?? clampTimeoutSec(undefined);
  }
  if (existing.some(t => t.name.toLowerCase() === name.toLowerCase() && t.id !== body.id)) throw new Error('You already have a tool with that name.');
  return out;
}

const idFor = (name, existing) => {
  const base = slug(name);
  let id = base, n = 2;
  while (existing.some(t => t.id === id)) id = `${base}_${n++}`;
  return id;
};

/** The tool servers that are on, by the name the Harness knows them under. */
export function namedServers(custom) {
  const servers = new Map();
  for (const t of custom.filter(t => t.enabled && t.kind === 'server')) {
    const base = `custom-${t.id.replace(/_/g, "-")}`;
    let name = base.slice(0, 32);
    for (let n = 2; servers.has(name); n++) name = base.slice(0, 32 - `-${n}`.length) + `-${n}`;
    servers.set(name, t);
  }
  return servers;
}

/**
 * @param {{read: () => object|undefined, write: (value: object) => void, dataDir: string, serverFaults?: () => Map<string, string>, browser?: () => {found: boolean, name: string|null, path?: string|null, cli?: string|null}}} deps
 */
export function createAgentTools({ read, write, dataDir, browser = () => ({ found: false, name: null }), serverFaults = () => new Map(), platform = process.platform }) {
  const state = () => normalize(read(), platform);
  const filePath = join(dataDir, 'agent', 'custom-tools.json');
  /** The saved API keys, the search key and the login of the Harness. Each is the start of a name: .damaged-…, .new and .bak hold the same keys (closed-places.mjs, closes). */
  const KEY_FILES = ['model-providers.json', 'state.json', join('agent', 'home', '.credentials')].map(f => join(dataDir, f));
  const closedPlaces = () => [...state().blockedFolders.map(shown => ({ shown })), ...KEY_FILES.map(shown => ({ shown, keys: true }))];
  const keyFiles = () => blockedForms(KEY_FILES, { platform }).map(f => ({ ...f, keys: true }));

  /** The file the app's own tool server reads: instruction tools and command tools that are on. A running Harness sees in it that the person took paidHelpers or webWithoutAsking back, blocked a folder or (goals only) switched a group of tools off. */
  function writeToolFile(s) {
    const instructions = {}, commands = {};
    for (const t of s.custom.filter(t => t.enabled)) {
      const key = t.id;
      if (t.kind === 'instructions') instructions[key] = { description: t.about, text: t.instructions };
      else if (t.kind === 'command') commands[key] = { description: t.about, command: t.command, cwd: t.cwd, shell: t.shell, timeoutSec: t.timeoutSec };
    }
    saveOrKeep(filePath, () => JSON.stringify({ instructions, commands, off: s.off, webWithoutAsking: s.webWithoutAsking, paidHelpers: s.paidHelpers, blocked: blockedForms(s.blockedFolders, { platform }), trusted: blockedForms(s.trustedFolders, { platform }) }, null, 1));
  }

  const save = s => { write(s); writeToolFile(s); };

  function view() {
    const s = state(), named = namedServers(s.custom);
    const faults = new Map(named.size ? [...serverFaults()].map(([name, why]) => [named.get(name)?.id, why]) : []);
    const probe = browser();
    return {
      groups: TOOL_GROUPS.map(g => ({ id: g.id, name: g.name, about: g.about, area: g.area, asks: g.asks, enabled: !s.off.includes(g.id) })),
      search: { provider: s.search.provider, keySet: !!s.search.key },
      webWithoutAsking: s.webWithoutAsking,
      paidHelpers: s.paidHelpers,
      runAsAdmin: { enabled: s.runAsAdmin, available: platform === 'win32' },
      agentShell: { value: s.agentShell, available: platform === 'win32' },
      blockedFolders: s.blockedFolders,
      trustedFolders: s.trustedFolders,
      perChatMcpToggles: s.perChatMcpToggles,
      // `found` means the browser tool can run: a browser on this computer AND the tool server in the agent component.
      browser: { enabled: s.browser.enabled, found: !!(probe.found && probe.cli), name: probe.name ?? null, ...(probe.found && !probe.cli ? { missing: 'component' } : {}) },
      custom: s.custom.map(t => ({
        id: t.id, name: t.name, about: t.about, kind: t.kind, enabled: t.enabled,
        summary: t.kind === 'instructions' ? t.instructions.slice(0, 80) : t.kind === 'command' ? t.command : t.address,
        instructions: t.instructions, command: t.command, address: t.address, args: t.args,
        // Never send secret env/header values back to the browser — send only the saved names (#8933 / F-14).
        ...(t.kind === 'server' ? { envNames: Object.keys(t.env ?? {}), headerNames: Object.keys(t.headers ?? {}) } : {}),
        ...(t.kind === 'command' || t.kind === 'server' ? { timeoutSec: t.timeoutSec } : {}),
        ...(t.kind === 'command' ? { cwd: t.cwd, shell: t.shell } : {}),
        ...(faults.has(t.id) ? { fault: faults.get(t.id) } : {}),
      })),
    };
  }

  return {
    view,
    filePath,
    /** Whether no tool may open this path, by the gate's own rule and the settings of this moment. For the pages of the sidebar browser and the change of a goal, which no tool call names. A blocked folder that is not there now counts by its name. */
    closed: path => closedPlaces().some(entry => closes(entry, path)) || !!blockedFolderIn({ arguments: { file_path: path } }, blockedForms(state().blockedFolders.filter(f => !idOf(f)), { platform })),
    /** The same question for everything in one folder, from the top down, thousands of times: only what lies in it counts, for a link every place. */
    closedIn(root) {
      const places = closedPlaces(), id = idOf(root), inside = places.filter(entry => id && insideFolder(entry.shown, id));
      const files = inside.filter(entry => { try { return entry.keys || statSync(entry.shown).isFile(); } catch { return false; } });
      return path => { const it = lstatSync(path); return (it.isSymbolicLink() ? places : it.isFile() ? files : inside).some(entry => closes(entry, path)); };
    },
    /** For the profile builder: plain values, secrets included. Never sent to the screen. */
    profileView() {
      const s = state();
      const custom = s.custom.filter(t => t.enabled);
      const servers = Object.fromEntries([...namedServers(s.custom)].map(([name, t]) => [name, {
        ...(/^https?:\/\//i.test(t.address)
          ? { url: t.address, ...(t.headers && Object.keys(t.headers).length ? { headers: { ...t.headers } } : {}) }
          : { command: t.address, args: t.args, ...(t.env && Object.keys(t.env).length ? { env: { ...t.env } } : {}) }),
        timeoutSec: t.timeoutSec,
      }]));
      return {
        off: new Set(s.off),
        search: s.search,
        webWithoutAsking: s.webWithoutAsking,
        paidHelpers: s.paidHelpers,
        runAsAdminEnabled: s.runAsAdmin && platform === 'win32',
        agentShell: platform === 'win32' ? s.agentShell : 'auto',
        // The files with saved keys are closed for every tool in every mode, beside the folders the person blocked.
        blockedFolders: [...blockedForms(s.blockedFolders, { platform }), ...keyFiles()],
        trustedFolders: blockedForms(s.trustedFolders, { platform }),
        perChatMcpToggles: s.perChatMcpToggles,
        browserEnabled: s.browser.enabled && !!(browser().found && browser().cli),
        browserPath: browser().path ?? null,
        browserCli: browser().cli ?? null,
        servers,
        hasInstructionTools: custom.some(t => t.kind === 'instructions'),
        hasCommandTools: custom.some(t => t.kind === 'command'),
        toolFile: filePath,
      };
    },
    update(change) {
      const s = state();
      if (change?.groups) {
        for (const [id, on] of Object.entries(change.groups)) {
          if (!GROUP_IDS.includes(id)) throw new Error('That tool is not known.');
          s.off = on === false ? [...new Set([...s.off, id])] : s.off.filter(x => x !== id);
        }
      }
      if (change?.search) {
        const provider = change.search.provider;
        if (provider !== undefined) {
          if (!SEARCH_PROVIDERS.includes(provider)) throw new Error('Choose one of the listed search services.');
          if (provider !== s.search.provider) s.search = { provider, key: '' };   // a key belongs to its service
        }
        if (change.search.key !== undefined) {
          const key = String(change.search.key).trim();
          if (!key || key.length > 500 || /[\s\0]/.test(key)) throw new Error('That key does not look right. Paste it again without spaces.');
          s.search = { ...s.search, key };
        }
      }
      if (typeof change?.webWithoutAsking === 'boolean') s.webWithoutAsking = change.webWithoutAsking;
      if (typeof change?.paidHelpers === 'boolean') s.paidHelpers = change.paidHelpers;
      if (typeof change?.perChatMcpToggles === 'boolean') s.perChatMcpToggles = change.perChatMcpToggles;
      if (change?.runAsAdmin && typeof change.runAsAdmin.enabled === 'boolean') s.runAsAdmin = change.runAsAdmin.enabled;
      if (change?.agentShell !== undefined) {
        const shell = typeof change.agentShell === 'string' ? change.agentShell : change.agentShell?.value;
        if (!AGENT_SHELLS.includes(shell)) throw new Error('Choose Automatic, Git Bash or Command Prompt.');
        s.agentShell = shell;
      }
      if (change?.blockedFolders?.add !== undefined) {
        const { folder, error } = checkFolder(change.blockedFolders.add, platform);
        if (error) throw new Error(error);
        if (!s.blockedFolders.some(f => f.toLowerCase() === folder.toLowerCase())) {
          if (s.blockedFolders.length >= MAX_BLOCKED) throw new Error(`You can block up to ${MAX_BLOCKED} folders.`);
          s.blockedFolders = [...s.blockedFolders, folder];
        }
      }
      if (typeof change?.blockedFolders?.remove === 'string') s.blockedFolders = s.blockedFolders.filter(f => f !== change.blockedFolders.remove);
      if (change?.trustedFolders?.add !== undefined) {
        const { folder, error } = checkFolder(change.trustedFolders.add, platform);
        if (error) throw new Error(error);
        if (!s.trustedFolders.some(f => f.toLowerCase() === folder.toLowerCase())) {
          if (s.trustedFolders.length >= MAX_BLOCKED) throw new Error(`You can trust up to ${MAX_BLOCKED} folders.`);
          s.trustedFolders = [...s.trustedFolders, folder];
        }
      }
      if (typeof change?.trustedFolders?.remove === 'string') s.trustedFolders = s.trustedFolders.filter(f => f !== change.trustedFolders.remove);
      if (change?.browser && typeof change.browser.enabled === 'boolean') s.browser = { enabled: change.browser.enabled };
      if (change?.custom) {
        for (const [id, on] of Object.entries(change.custom)) {
          const t = s.custom.find(x => x.id === id);
          if (!t) throw new Error('That tool is not in your list.');
          t.enabled = on !== false;
        }
      }
      save(s);
      return view();
    },
    addCustom(body) {
      const s = state();
      if (s.custom.length >= MAX_CUSTOM) throw new Error(`You can have up to ${MAX_CUSTOM} tools of your own.`);
      const t = validateCustom(body, s.custom);
      s.custom.push({ id: idFor(t.name, s.custom), enabled: true, ...t });
      save(s);
      return view();
    },
    editCustom(id, body) {
      const s = state();
      const at = s.custom.findIndex(t => t.id === id);
      if (at < 0) throw new Error('That tool is not in your list.');
      const t = validateCustom({ ...body, id }, s.custom);
      s.custom[at] = { ...s.custom[at], ...t };
      save(s);
      return view();
    },
    removeCustom(id) {
      const s = state();
      if (!s.custom.some(t => t.id === id)) throw new Error('That tool is not in your list.');
      s.custom = s.custom.filter(t => t.id !== id);
      save(s);
      return view();
    },
    /** Make sure the tool server's file exists (host start). */
    ensureFile() { writeToolFile(state()); },
  };
}

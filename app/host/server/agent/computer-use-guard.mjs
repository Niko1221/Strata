/**
 * Approval classification and self-protection guard for built-in Cua Driver desktop control.
 * Pure ESM — zero subprocesses, zero AV/AMSI triggers.
 */
export const DEFAULT_PROTECTED_APP_NAMES = Object.freeze([
  'strata',
  'strata-desktop',
  'strata-glimmer',
  'strata-hy4',
  'strata-hy4-gguf',
  'strata-nemochonk',
  'strata-q4-lite',
  'strata-inkling',
  'strata-ling32',
  'strata-dsv41',
  'strata-vision',
]);

export const COMPUTER_USE_SERVER = 'mcp__strata-computer-use__';

/** Read-only observation tools that may run without asking in Manual and Plan modes.
 *  Intentionally excludes `clipboard_read` (privacy-sensitive plain text). */
export const COMPUTER_USE_LOOKING = new Set([
  'list_apps',
  'list_windows',
  'get_window_state',
  'get_desktop_state',
  'get_accessibility_tree',
  'get_cursor_position',
  'get_screen_size',
  'get_agent_cursor_state',
  'get_browser_state',
  'get_config',
  'get_guide',
  'get_recording_state',
  'get_session',
  'list_sessions',
  'debug_window_info',
  'health_report',
  'check_permissions',
  'check_for_update',
  'verify_state',
  'parse_visual_regions',
  'zoom',
  'page',
  'active_context',
  'browser_window_tabs',
  'screen_lock',
]);

const PID_FIELDS = ['pid', 'target_pid', 'process_id'];
const STRING_TARGET_FIELDS = [
  'app', 'app_name', 'name', 'process_name',
  'window_title', 'title', 'bundle_id', 'aumid', 'executable', 'launch_path', 'command',
];
const MUTATING_SCRIPT_VERBS_RE = /\b(?:kill_app|click|double_click|right_click|drag|type_text|hotkey|set_value|press_key|scroll|bring_to_front|set_window_frame|invoke_menu)\b/i;
const SCRIPT_PID_CONTEXT_RE = /\b(?:pid|kill_app|click|double_click|right_click|type_text|hotkey|set_value|press_key|bring_to_front|set_window_frame)\b/i;

const ask = reason => ({ kind: 'ask', reason });
const clip = (value, max = 80) => {
  const text = String(value ?? '').replace(/\s+/g, ' ').trim();
  return text.length > max ? `${text.slice(0, max - 1)}…` : text;
};
const escapeRe = value => value.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');

export function computerUseActionName(tool) {
  const s = String(tool ?? '');
  return s.startsWith(COMPUTER_USE_SERVER) ? s.slice(COMPUTER_USE_SERVER.length) : null;
}

export function isComputerUseReadOnly(tool) {
  const action = computerUseActionName(tool);
  return action !== null && COMPUTER_USE_LOOKING.has(action);
}

function describePointerTarget(args) {
  if (args?.element_token) return `element ${clip(args.element_token, 48)}`;
  if (Number.isFinite(Number(args?.x)) && Number.isFinite(Number(args?.y))) {
    const coord = `(${Math.round(Number(args.x))}, ${Math.round(Number(args.y))})`;
    return args?.pid !== undefined ? `PID ${args.pid} at ${coord}` : coord;
  }
  if (args?.pid !== undefined) return `PID ${args.pid}`;
  if (args?.app || args?.window_title) return clip(args.window_title || args.app, 60);
  return '';
}

function formatHotkey(args) {
  if (Array.isArray(args?.keys)) return clip(args.keys.join('+'), 60);
  if (typeof args?.keys === 'string') return clip(args.keys, 60);
  if (typeof args?.hotkey === 'string') return clip(args.hotkey, 60);
  if (typeof args?.shortcut === 'string') return clip(args.shortcut, 60);
  return '';
}

/**
 * Plain-English Manual-mode approval decision for a Cua Driver action.
 * Returns null for read-only observation tools.
 */
export function computerUseManualDecision(action, args = {}) {
  const name = String(action ?? '');
  if (COMPUTER_USE_LOOKING.has(name)) return null;

  const target = describePointerTarget(args);
  switch (name) {
    case 'click':
    case 'double_click':
    case 'right_click': {
      const verb = name === 'double_click' ? 'Double-click' : name === 'right_click' ? 'Right-click' : 'Click';
      return ask(target ? `${verb} on ${target}` : `${verb} on the screen`);
    }
    case 'drag':
      return ask(target ? `Drag on the screen (${target})` : 'Drag on the screen');
    case 'hover':
      return ask(target ? `Hover over ${target}` : 'Hover on the screen');
    case 'type_text':
    case 'set_value': {
      const preview = clip(args?.text ?? args?.value ?? '', 80);
      return ask(preview ? `Type text into an app: “${preview}”` : 'Type text into an app');
    }
    case 'press_key': {
      const key = clip(args?.key ?? args?.name ?? '', 40);
      return ask(key ? `Press the key ${key}` : 'Press a key');
    }
    case 'hotkey': {
      const combo = formatHotkey(args);
      return ask(combo ? `Press the keyboard shortcut ${combo}` : 'Press a keyboard shortcut');
    }
    case 'scroll':
      return ask('Scroll an app window');
    case 'launch_app': {
      const app = clip(args?.name ?? args?.app ?? args?.launch_path ?? args?.path ?? args?.bundle_id ?? args?.aumid ?? args?.executable ?? '', 80);
      return ask(app ? `Open the app ${app}` : 'Open an app');
    }
    case 'kill_app':
      return ask(args?.pid !== undefined ? `Close the app (PID ${args.pid})` : 'Close an app');
    case 'bring_to_front':
    case 'set_window_frame':
      return ask('Focus or resize an app window');
    case 'invoke_menu': {
      const menu = Array.isArray(args?.path) ? args.path.join(' → ') : (args?.path ?? args?.menu ?? '');
      const shown = clip(menu, 80);
      return ask(shown ? `Use an app menu: ${shown}` : 'Use an app menu');
    }
    case 'move_cursor':
      return ask('Move the agent cursor on the screen');
    case 'run_steps': {
      const steps = Array.isArray(args?.steps) ? args.steps : [];
      const names = steps
        .map(s => String(s?.tool ?? s?.action ?? s?.name ?? '').trim())
        .filter(Boolean);
      const summary = names.length ? `: ${clip(names.join(', '), 80)}` : '';
      return ask(`Run ${steps.length} desktop ${steps.length === 1 ? 'action' : 'actions'}${summary}`);
    }
    case 'run_script':
      return ask('Run a desktop automation script');
    case 'clipboard_read':
      return ask('Read the system clipboard');
    case 'clipboard_write':
      return ask('Replace the system clipboard');
    case 'start_recording':
      return ask('Start desktop recording');
    case 'stop_recording':
      return ask('Stop desktop recording');
    case 'set_config':
    case 'install_extension':
      return ask('Change Cua Driver settings');
    case 'set_agent_cursor':
    case 'set_agent_cursor_enabled':
    case 'set_agent_cursor_motion':
    case 'set_agent_cursor_theme':
    case 'set_agent_cursor_badge':
    case 'start_session':
    case 'end_session':
      return ask(`Update the desktop control session (${name.replaceAll('_', ' ')})`);
    default:
      return ask(`Control the desktop (${name.replaceAll('_', ' ')})`);
  }
}

function buildProtectedPids(options = {}) {
  const pidSet = new Set();
  const single = [options.hostPid, options.parentPid, options.desktopPid];
  for (const raw of single) {
    const n = Number(raw);
    if (Number.isInteger(n) && n > 0) pidSet.add(n);
  }
  const lists = [options.protectedPids, options.enginePids];
  for (const list of lists) {
    if (!Array.isArray(list)) continue;
    for (const raw of list) {
      const n = Number(raw);
      if (Number.isInteger(n) && n > 0) pidSet.add(n);
    }
  }
  return pidSet;
}

function buildProtectedNames(options = {}) {
  const base = Array.isArray(options.appNames) && options.appNames.length
    ? options.appNames
    : DEFAULT_PROTECTED_APP_NAMES;
  return [...new Set([
    ...base.map(n => String(n ?? '').replace(/\.exe$/i, '').trim().toLowerCase()).filter(Boolean),
    'strata desktop',
  ])];
}

function matchesProtectedName(text, protectedNames) {
  const s = String(text ?? '');
  if (!s.trim()) return null;
  if (/\bstrata(?:\s+desktop)?\b/i.test(s)) return s.match(/\bstrata(?:\s+desktop)?\b/i)?.[0] ?? 'Strata Desktop';
  for (const name of protectedNames) {
    const re = new RegExp(`(?<![A-Za-z0-9])${escapeRe(name)}(?:\\.exe)?(?![A-Za-z0-9])`, 'i');
    const hit = re.exec(s);
    if (hit) return hit[0];
  }
  return null;
}

function inspectObjectTargets(obj, pidSet, protectedNames) {
  if (!obj || typeof obj !== 'object') return null;

  for (const field of PID_FIELDS) {
    if (obj[field] === undefined || obj[field] === null || obj[field] === '') continue;
    const n = Number(obj[field]);
    if (Number.isInteger(n) && pidSet.has(n)) return `PID ${n}`;
  }

  for (const field of STRING_TARGET_FIELDS) {
    if (typeof obj[field] !== 'string') continue;
    const hit = matchesProtectedName(obj[field], protectedNames);
    if (hit) return hit;
  }

  return null;
}

function inspectStep(step, pidSet, protectedNames) {
  if (!step || typeof step !== 'object') return null;
  const direct = inspectObjectTargets(step, pidSet, protectedNames);
  if (direct) return direct;
  for (const nestedKey of ['args', 'arguments', 'params']) {
    const nested = step[nestedKey];
    if (!nested || typeof nested !== 'object') continue;
    const hit = inspectObjectTargets(nested, pidSet, protectedNames);
    if (hit) return hit;
  }
  if (Array.isArray(step.steps)) {
    for (const child of step.steps) {
      const hit = inspectStep(child, pidSet, protectedNames);
      if (hit) return hit;
    }
  }
  return null;
}

function inspectScript(scriptText, pidSet, protectedNames) {
  const text = String(scriptText ?? '');
  if (!text.trim()) return null;

  if (SCRIPT_PID_CONTEXT_RE.test(text)) {
    for (const pid of pidSet) {
      const pidRe = new RegExp(`(?<!\\d)${pid}(?!\\d)`);
      if (pidRe.test(text)) return `PID ${pid}`;
    }
  }

  if (MUTATING_SCRIPT_VERBS_RE.test(text)) {
    const specificNames = protectedNames.filter(n => n !== 'strata');
    for (const name of specificNames) {
      const re = new RegExp(`(?<![A-Za-z0-9])${escapeRe(name)}(?:\\.exe)?(?![A-Za-z0-9])`, 'i');
      const hit = re.exec(text);
      if (hit) return hit[0];
    }
    const desktopHit = /\bstrata[\s_-]+desktop\b/i.exec(text);
    if (desktopHit) return desktopHit[0];
  }

  return null;
}

/**
 * Prevent Cua Driver actions from targeting or closing Strata Desktop or its active engine PIDs.
 * Runs in every chat mode (Manual, Plan, Auto, Unattended).
 */
export function computerUseSelfGuard(tool, args = {}, options = {}) {
  const action = computerUseActionName(tool);
  if (action === null || COMPUTER_USE_LOOKING.has(action)) {
    return { blocked: false };
  }

  const pidSet = buildProtectedPids(options);
  const protectedNames = buildProtectedNames(options);
  const denyHit = matched => ({
    blocked: true,
    matched,
    reason: `Nothing ran. Desktop control cannot interact with or close Strata Desktop or its running model engine (${matched}).`,
  });

  const directHit = inspectObjectTargets(args, pidSet, protectedNames);
  if (directHit) return denyHit(directHit);

  if (action === 'run_steps' && Array.isArray(args?.steps)) {
    for (const step of args.steps) {
      const stepHit = inspectStep(step, pidSet, protectedNames);
      if (stepHit) return denyHit(stepHit);
    }
  }

  if (action === 'run_script') {
    const scriptHit = inspectScript(args?.script ?? args?.code ?? '', pidSet, protectedNames);
    if (scriptHit) return denyHit(scriptHit);
  }

  return { blocked: false };
}

/**
 * Compact RIL-style action strings for Strata's Live Sidebar Visual Browser.
 *
 * Inspired by FlashCUA's Real-time Interaction Language: one short line for a
 * whole action chain instead of several JSON tool calls, e.g.
 *
 *   «click!e5» «type!e1>"hello world">key!Enter» «press!Escape»
 *
 * parseRilActions() turns such a string into the same { name, args } objects
 * the regular browser_* tools take, so the shared dispatcher can run them
 * unchanged. Only verbs the browser manager already has are supported. The
 * browser_ril tool itself is opt-in (STRATA_VISUAL_BROWSER_RIL=1) so the
 * default tool surface stays unchanged.
 */

const DIRECTIONS = ['up', 'down', 'top', 'bottom'];
const PRESETS = ['desktop', 'tablet', 'mobile'];
const VERBS = ['click', 'hover', 'type', 'press', 'scroll', 'set_viewport'];

function fail(message, index) {
  throw new Error(`browser_ril action ${index + 1}: ${message}`);
}

/** Split a payload on '>' outside quoted text. Inside quotes a backslash makes the next character literal. */
function splitSegments(payload) {
  const segments = [];
  let current = '';
  let quoted = false;
  let escaped = false;
  for (const ch of payload) {
    if (escaped) {
      current += ch;
      escaped = false;
      continue;
    }
    if (ch === '\\' && quoted) {
      escaped = true;
      continue;
    }
    if (ch === '"') {
      quoted = !quoted;
      current += ch;
      continue;
    }
    if (ch === '>' && !quoted) {
      segments.push(current);
      current = '';
      continue;
    }
    current += ch;
  }
  segments.push(current);
  return segments;
}

/** A snapshot ref ("e5" or "@e5") or a coordinate pair ("511,413"). */
function parseTarget(token) {
  const ref = /^@?(e[1-9]\d*)$/.exec(token);
  if (ref) return { ref: ref[1] };
  const coords = token.split(',');
  if (coords.length === 2 && coords.every(part => /^-?\d+$/.test(part.trim()))) {
    return { x: Number(coords[0].trim()), y: Number(coords[1].trim()) };
  }
  return null;
}

function unquote(segment) {
  const match = /^"([\s\S]*)"$/.exec(segment);
  return match ? match[1] : null;
}

function parseAction(body, index) {
  if (body === 'snapshot') return [{ name: 'browser_snapshot', args: {} }];
  const bang = body.indexOf('!');
  if (bang === -1) fail(`expected "verb!target" inside « » but got ${JSON.stringify(body.slice(0, 40))}`, index);
  const verb = body.slice(0, bang);
  if (!VERBS.includes(verb)) fail(`unknown verb ${JSON.stringify(verb)}; use one of ${VERBS.join(', ')} or snapshot`, index);
  const segments = splitSegments(body.slice(bang + 1));
  switch (verb) {
    case 'click':
    case 'hover': {
      if (segments.length !== 1) fail(`${verb} takes one target: a snapshot ref like e5 or coordinates like 511,413`, index);
      const target = parseTarget(segments[0].trim());
      if (!target) fail(`${verb} target must be a ref like e5 or coordinates like 511,413, got ${JSON.stringify(segments[0].trim())}`, index);
      return [{ name: `browser_${verb}`, args: target }];
    }
    case 'type': {
      const target = parseTarget(segments[0].trim());
      if (!target?.ref) fail(`type needs an element ref like e1, got ${JSON.stringify(segments[0].trim())}`, index);
      const text = segments.length >= 2 ? unquote(segments[1].trim()) : '';
      if (segments.length >= 2 && text === null) fail('the typed text must be quoted, like "hello world"', index);
      const actions = [{ name: 'browser_type', args: { ref: target.ref, text } }];
      for (const segment of segments.slice(2)) {
        const chain = /^key!(.+)$/.exec(segment.trim());
        if (!chain) fail(`after type only >key!Name chains are allowed, got ${JSON.stringify(segment.trim())}`, index);
        actions.push({ name: 'browser_press', args: { key: chain[1].trim() } });
      }
      return actions;
    }
    case 'press': {
      if (segments.length !== 1) fail('press takes one key name like Escape', index);
      const key = segments[0].trim();
      if (!key) fail('press needs a key name like Escape', index);
      return [{ name: 'browser_press', args: { key } }];
    }
    case 'scroll': {
      if (segments.length !== 1) fail('scroll takes one direction, optionally followed by ,amount or ,ref', index);
      const parts = segments[0].split(',');
      const direction = parts[0].trim();
      if (!DIRECTIONS.includes(direction)) fail(`scroll direction must be one of ${DIRECTIONS.join(', ')}, got ${JSON.stringify(direction)}`, index);
      const args = { direction };
      for (const part of parts.slice(1)) {
        const token = part.trim();
        if (!token) fail('scroll has an empty ,token; use direction,amount or direction,ref', index);
        const ref = parseTarget(token);
        if (ref?.ref) {
          args.ref = ref.ref;
          continue;
        }
        if (/^-?\d+$/.test(token)) {
          args.amount = Number(token);
          continue;
        }
        fail(`scroll extra token must be a number or an element ref, got ${JSON.stringify(token)}`, index);
      }
      return [{ name: 'browser_scroll', args }];
    }
    case 'set_viewport': {
      if (segments.length !== 1) fail('set_viewport takes one preset', index);
      const preset = segments[0].trim();
      if (!PRESETS.includes(preset)) fail(`viewport preset must be one of ${PRESETS.join(', ')}, got ${JSON.stringify(preset)}`, index);
      return [{ name: 'browser_set_viewport', args: { preset } }];
    }
  }
}

/**
 * Parse one RIL action string into the { name, args } list the dispatcher runs.
 * Each action is wrapped in « » and actions are separated by whitespace; the
 * typed text and >key!Name chains stay inside the same « » as their type
 * action.
 */
export function parseRilActions(text) {
  const source = String(text ?? '');
  const actions = [];
  let cursor = 0;
  let index = 0;
  while (true) {
    const open = source.indexOf('«', cursor);
    if (open === -1) {
      const rest = source.slice(cursor);
      if (rest.trim() !== '') fail(`text outside an action is not allowed: ${JSON.stringify(rest.slice(0, 60))}`, index);
      break;
    }
    const gap = source.slice(cursor, open);
    if (gap.trim() !== '') fail(`text between two actions is not allowed: ${JSON.stringify(gap.slice(0, 60))}`, index);
    const close = source.indexOf('»', open + 1);
    if (close === -1) fail('the action is missing its closing »', index);
    actions.push(...parseAction(source.slice(open + 1, close), index));
    cursor = close + 1;
    index += 1;
  }
  if (actions.length === 0) fail('no actions found; wrap each action in « »', index);
  return actions;
}

export const VISUAL_BROWSER_RIL_TOOL = {
  name: 'browser_ril',
  description: 'Run a compact FlashCUA-style RIL action string instead of separate tool calls. Wrap each action in « »: «click!e5», «click!511,413», «hover!e3», «type!e1>"hello">key!Enter», «press!Escape», «scroll!down,300», «scroll!down,e4», «set_viewport!mobile», «snapshot». Key names match browser_press (Enter, Tab, Escape, Backspace, Delete, ArrowDown, ArrowUp, ArrowLeft, ArrowRight, PageDown, PageUp, Space). Inside quoted text a backslash makes the next character literal. Actions run in order and the last action result is returned with the list of what ran.',
  parameters: {
    type: 'object',
    properties: {
      actions: { type: 'string', description: 'One or more «verb!target» actions separated by spaces.' },
    },
    required: ['actions'],
    additionalProperties: false,
  },
};
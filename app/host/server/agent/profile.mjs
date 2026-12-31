/**
 * The Strata profile for the Harness (Cordis rows), made from what the host knows right now: one route for each ready local model and each model of a saved
 * API connection, so that each chat can pick its own.
 *   - `llm-pi-ai` takes `{ providers: { "<route>": {...} } }`; a route key at the top level is ignored without a word.
 *   - No cloud route is declared unless the person saved that connection, so nothing falls back to a hosted model by itself.
 * A route names a key by the NAME of an environment variable (`apiKeyEnv`). The values go back in `env`, for the process of the agent only: never into the
 * profile, a prompt or a log.
 */
import { createHash } from 'node:crypto';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { standardPreset, goalPreset } from './preset.mjs';
import { validMcpName } from '../mcp-names.mjs';
import { BUDGETS, isPrivateHost } from './llm-shape.mjs';
import { replyCap } from './reply-cut.mjs';
import { DDG_PROVIDER_ID } from '../web-search-ddg.mjs';
import { isHy41TwoLevelInstance, isHy41TwoLevelModel } from '../hy4.mjs';

const PROTOCOL = { 'openai-chat': 'openai-completions', 'openai-responses': 'openai-responses', anthropic: 'anthropic-messages' };

/** The window of an API model whose connection reports none. */
export const ASSUMED_API_CONTEXT = 128_000;

/** The chat modes as permission presets of the Harness. In "manual" the sandbox is open and the gate (plugins/strata-gate.mjs) asks BEFORE a change runs. */
export const MODE_PRESETS = Object.freeze({
  manual: { key: 'strata-manual', sandbox: 'danger-full-access', approval: 'ask', name: 'Ask first', description: 'Asks before changing a file or running a command that changes anything.' },
  plan: { key: 'strata-plan', sandbox: 'read-only', approval: 'never', name: 'Read only', description: 'Read-only. Nothing is changed and no approval prompts appear.' },
  // Only for the app itself where nobody watches (Time-skip).
  unattended: { key: 'strata-unattended', sandbox: 'workspace-write', approval: 'never', name: 'Unattended', description: 'Changes files in this folder and in the TEMP folder only. Never asks.' },
  bypass: { key: 'strata-bypass', sandbox: 'danger-full-access', approval: 'never', name: 'Auto', description: 'Full access without approval prompts. Files and commands anywhere on this computer run without asking.' },
});
const DEFAULT_MODE = 'manual';
/** Anything unknown is the mode that asks first. */
export const modeOf = value => (typeof value === 'string' && Object.hasOwn(MODE_PRESETS, value) ? value : DEFAULT_MODE);
export const chatModeOf = value => (value === 'unattended' ? DEFAULT_MODE : modeOf(value));
const WIDER = ['plan', 'manual', 'bypass'];
/** The one of two modes that allows less. */
export const narrower = (a, b) => (WIDER.indexOf(a) <= WIDER.indexOf(b) ? a : b);

const HERE = fileURLToPath(new URL('.', import.meta.url)), pathOf = file => join(HERE, file);
const plugin = (id, config = {}) => ({ id, name: pathOf(`plugins/${id}.mjs`), config });
/** The tools a person writes (instructions, commands). */
export const CUSTOM_TOOLS_SCRIPT = pathOf('custom-tools-mcp.mjs');
export const ADMIN_TOOL_SCRIPT = pathOf('admin-tool-mcp.mjs');
/** Becomes `!!js process.env.<NAME>` in the patch: the value stays out of it. */
const fromEnv = name => `@@JS:process.env.${name}@@`;
/** The row of a tool server that the app starts itself. */
const serverRow = (name, args, more) => ({ id: `mcp-${name}`, name: '@deepseek-ai/dsh-mcp-client', config: { serverName: name, transport: 'stdio', command: process.execPath, args, ...more } });
/** The same for one that talks to the host at `at.api`. */
const hostRow = (name, script, at, env) => {
  if (!at?.api || !at?.token) return [];
  const names = ['API', 'TOKEN'].map(x => `${name.replaceAll('-', '_').toUpperCase()}_${x}`);
  env[names[0]] = String(at.api); env[names[1]] = String(at.token);
  return [serverRow(name, [pathOf(script)], { env: Object.fromEntries(names.map(n => [n, fromEnv(n)])) })];
};
/** Names the exact tool event, the chat and its folder in each call to the host's own tool servers (memory, visual browser). */
export const SESSION_CONTEXT_PLUGIN = pathOf('plugins/strata-session-context.mjs');

/** The search service as the person knows it, for the question before the first web search in a chat. */
const SEARCH_NAMES = Object.freeze({ builtin: 'DuckDuckGo, or Bing when DuckDuckGo is busy', exa: 'Exa, or DuckDuckGo and Bing when Exa cannot answer', perplexity: 'Perplexity, or DuckDuckGo and Bing when Perplexity cannot answer', deepseek: 'DeepSeek' });

/**
 * Rows of upstream's own browser app that no Strata screen and no Strata tool uses. They cost seconds at the start and about 55 MB.
 * `api-remotes` is not in the list: without it every approval ends as denied.
 * tests/weight-start.test.mjs fails when a new Harness renames a row or needs one of them.
 */
export const UNUSED_ROWS = Object.freeze([
  // live editing of plugins, and the tools of a Harness developer
  'hmr client-hmr modules cordis-client-runner cordis-host-runner cordis-inspect-providers harness-dev-context',
  // other presets: a chat is always in one of ours
  'preset-minimal preset-ptc preset-cordis',
  // its own settings and plugin manager: this host writes the profile
  'plugin-manager plugin-inventory plugin-package-inventory-deepseek config-editor settings settings-controller',
  // DeepSeek account and its own model route
  'deepseek-account account-controller llm-deepseek llm-deepseek-account deepseek-llm-api-extensions',
  // telemetry, log export and feedback
  'otel session-telemetry-otel session-log-deepseek session-log-download command-feedback message-feedback',
  // services for its own pages
  'open-in-app session-reference file-reference-local terminal-controller workspace-files workspace-changes session-stats session-turn-outline schedule',
  // its pages
  'ui-open-in-app ui-settings-account ui-theme locale shortcuts ui-shortcuts ui-layout ui-renderer ui-session resources ui-sidebar ui-sidebar-right ui-sidebar-documentpreview',
  'ui-sidebar-browser ui-sidebar-terminal ui-sidebar-files ui-settings ui-settings-general ui-settings-models ui-plugin-manager ui-settings-plugin-inventory ui-conversation',
  'ui-approval ui-chat ui-brand-official ui-attachment ui-tool ui-cordis ui-deliverables ui-workspace ui-workflow-run ui-input-trigger ui-commands ui-skill ui-subagent',
  'ui-reference ui-secret-mask ui-jobs ui-schedule ui-goal ui-message-feedback ui-model-selection ui-permission ui-agent-preset ui-settings-session-log ui-settings-plugins',
  'ui-settings-shell ui-settings-agent-loop ui-settings-subagent ui-settings-web-search ui-plan ui-user-questions ui-trajectory',
].flatMap(ids => ids.split(' ')));

const NO_TOOLS_SETTINGS = { off: new Set(), search: { provider: 'builtin' } };

/** The tool servers (MCP) of the person as Harness client rows. A command or a URL goes into the patch as text, a secret (an env value or a header) into `env`.
 * A server that cannot be wired is named in `skipped`: left out in silence it looks like a broken tool. */
export function mcpRows(servers, env, skipped = [], taken = []) {
  const rows = [];
  const ids = new Set(taken);   // the row ids of the app's own tool servers: a second row with one id replaces the first without a word
  for (const [name, server] of Object.entries(servers ?? {})) {
    if (!server || server.disabled === true) continue;
    if (!validMcpName(name)) { skipped.push({ name, why: 'name' }); continue; }
    if (!server.command && !server.url) { skipped.push({ name, why: 'address' }); continue; }
    const id = slug(name, 32);
    if (ids.has(`mcp-${id}`)) { skipped.push({ name, why: 'duplicate' }); continue; }
    ids.add(`mcp-${id}`);
    // Numbered: two long names that start alike would be cut to one. The Harness hides a variable with SECRET in its name from the agent's shell.
    let secrets = 0;
    const hidden = (key, kind, values) => (values && Object.keys(values).length ? { [key]: Object.fromEntries(Object.entries(values).map(([k, value]) => {
      const variable = `STRATA_MCP_SECRET_${rows.length}_${kind}_${secrets++}`;
      env[variable] = String(value);
      return [k, fromEnv(variable)];
    })) } : {});
    const timeoutMs = Math.round([Number(server.timeoutSec ?? server.timeout_s ?? server.timeout) * 1000, Number(server.toolCallTimeoutMs), Number(process.env.STRATA_MCP_TIMEOUT_MS)].find(ms => ms > 0) ?? 0);
    const config = {
      serverName: name,
      reconnect: { maxAttempts: 1e9, maxDelayMs: 60000 },
      ...(timeoutMs ? { toolCallTimeoutMs: timeoutMs } : {}),
      ...(server.command
        ? { transport: 'stdio', command: String(server.command), args: Array.isArray(server.args) ? server.args.map(String) : [], ...(server.cwd ? { cwd: String(server.cwd) } : {}), ...hidden('env', 'E', server.env) }
        : { transport: 'streamable-http', url: String(server.url), ...hidden('headers', 'H', server.headers) }),
    };
    rows.push({ id: `mcp-server-${id}`, name: '@deepseek-ai/dsh-mcp-client', config });   // never the id of a row of upstream's own
  }
  return rows;
}

/** What the chat says when a tool server was left out, one notice for each reason (keys of the catalogs, src/locales/tools-<lang>.json). */
const SKIPPED_TEXT = {
  name: 'These tool servers were left out because their names are not allowed: {0}. A name can have up to 32 letters, numbers, hyphens or underscores.',
  address: 'These tool servers were left out because they have no program or web address: {0}.',
  duplicate: 'These tool servers were left out because another one has almost the same name: {0}.',
  lost: 'These tool servers cannot be reached, so the assistant works without them: {0}. The reason stands in Settings → Tools.',
};
export function mcpSkippedNotices(skipped) {
  return Object.entries(SKIPPED_TEXT).flatMap(([why, text]) => {
    const names = (skipped ?? []).filter(s => s.why === why).map(s => String(s.name).slice(0, 40));
    return names.length ? [{ code: `mcp-skipped-${why}-${names.join(',')}`.slice(0, 160), message: text.replace('{0}', names.join(', ')) }] : [];
  });
}

const slug = (value, max = 24) => String(value).toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-+|-+$/g, '').slice(0, max) || 'x';

const digest = text => createHash('sha256').update(text).digest('hex').slice(0, 16);

const windowOf = context => (Number.isFinite(context) && context > 0 ? context : 32768);
/** In a window up to this size each token kept free is missing in the conversation: a program and its tests did not fit beside each other at 32K. */
const TIGHT_WINDOW = 49_152;
/**
 * The room that a reply of a LOCAL model reserves. The Harness's compaction reads this number as taken: with nearly the whole window it never compacted, with half
 * of it a 32K window compacted every few steps. The engine cuts it to what is left of the context, and a reply may still be longer (replyCap in reply-cut.mjs).
 */
export function localOutputBudget(context) {
  const c = windowOf(context);
  return Math.max(4096, Math.min(32768, Math.floor(c * (c <= TIGHT_WINDOW ? 0.25 : 0.3))));
}

/** What compaction keeps free behind the reply. The Harness's default, 64K tokens, leaves no room in a local window, and it never compacts. An eighth of what
 * the reply leaves works from 16K up to the largest windows; compaction then starts at about 60 percent. */
export function compactionHeadroom(context, outputBudget, env = process.env) {
  const room = Math.max(0, windowOf(context) - outputBudget);
  return Math.max(512, Math.min(65536, Math.floor(room * headroomFraction(env, context))));
}

/** The share of the window at which compaction starts. On a large window this decides, not the headroom: a 256K chat summarises at 204K tokens. */
export const DEFAULT_THRESHOLD_RATIO = 0.8;
/** The Harness keeps 0.16 of the window (its `retainRatio`) and starts no chat when the threshold is not above that. */
export const MIN_THRESHOLD_RATIO = 0.17;

/** `Number(null)` is 0, and 0 is a legal headroom: an unset value must not become it. */
export function compactionNumber(value, min, max) {
  if (value === null || value === undefined || value === '' || typeof value === 'boolean') return null;
  const n = typeof value === 'number' ? value : Number.parseFloat(String(value));
  return Number.isFinite(n) && n >= min && n <= max ? n : null;
}
const asRatio = value => compactionNumber(value, MIN_THRESHOLD_RATIO, 0.99), asFraction = value => compactionNumber(value, 0, 0.5);
/** The person's own choice (Settings -> "Summarize older messages"). Not chosen: the environment and then the default count. */
let chosen = { thresholdRatio: null, headroomFraction: null };
export function setCompactionChoice(next = {}) {
  chosen = { thresholdRatio: asRatio(next?.thresholdRatio), headroomFraction: asFraction(next?.headroomFraction) };
  return { ...chosen };
}

export const thresholdRatio = (env = process.env) => chosen.thresholdRatio ?? asRatio(env?.STRATA_COMPACTION_THRESHOLD_RATIO) ?? DEFAULT_THRESHOLD_RATIO;

/** The share of the room left after the reply that compaction keeps free (0..0.5). */
export const DEFAULT_HEADROOM_FRACTION = 0.125;
export const defaultHeadroom = window => (window > 0 && window <= TIGHT_WINDOW ? 0.04 : DEFAULT_HEADROOM_FRACTION);
export const headroomFraction = (env = process.env, window = 0) => chosen.headroomFraction ?? asFraction(env?.STRATA_COMPACTION_HEADROOM_FRACTION) ?? defaultHeadroom(window);

/** What Settings -> Chat shows about the summarising point. Without a loaded `model` nobody knows which reserve is in force, so the default has no number. */
export function compactionView(saved, model) {
  const { STRATA_COMPACTION_THRESHOLD_RATIO: ratio, STRATA_COMPACTION_HEADROOM_FRACTION: fraction } = process.env;
  const choice = { thresholdRatio: asRatio(saved.thresholdRatio) === null ? null : saved.thresholdRatio, headroomFraction: asFraction(saved.headroomFraction) === null ? null : saved.headroomFraction };
  const sourceOf = (mine, fromOutside) => (mine !== null ? 'setting' : fromOutside !== null ? 'environment' : 'default');
  return {
    choice,
    effective: { thresholdRatio: thresholdRatio(), headroomFraction: headroomFraction(process.env, model?.context) },
    defaults: { thresholdRatio: DEFAULT_THRESHOLD_RATIO, headroomFraction: model ? defaultHeadroom(model.context) : null },
    source: { thresholdRatio: sourceOf(choice.thresholdRatio, asRatio(ratio)), headroomFraction: sourceOf(choice.headroomFraction, asFraction(fraction)) },
    model,
  };
}

/** Where compaction starts, in tokens. The same arithmetic as in the Harness (compaction-basic, resolveCompactSpec): both checks have to agree. */
export function compactionThreshold(context, outputBudget, env = process.env) {
  const w = windowOf(context);
  return Math.floor(Math.min(w * thresholdRatio(env), w - outputBudget - compactionHeadroom(w, outputBudget, env)));
}

const efforts = (off, low, medium, high, max) => Object.freeze({ off, low, medium, high, max });
/** The chat's Reasoning menu as words on the wire. A model with fewer levels takes the nearest one; null sends no thinking. */
export const LOCAL_EFFORTS = efforts(null, 'low', 'medium', 'high', 'high');
export const HY4_LOCAL_EFFORTS = efforts(null, 'high', 'high', 'high', 'max');
/** Hy4.1-Flash GGUF with the four levels of its own template (AngelSlim), and the builds whose template knows only on and off (Tencent, ISTA-DASLab GSQ-RCO, Xylolabs). */
export const HY41_LOCAL_EFFORTS = efforts(null, 'low', 'high', 'high', 'max');
export const HY41_OFFICIAL_LOCAL_EFFORTS = efforts(null, 'high', 'high', 'high', 'high');
export const INKLING_LOCAL_EFFORTS = efforts(null, 'low', 'medium', 'high', 'max');
export const LING32_LOCAL_EFFORTS = efforts(null, 'high', 'high', 'high', 'high');
export const NEMOCHONK_LOCAL_EFFORTS = efforts(null, 'low', 'high', 'high', 'max');
export const QWEN4_LOCAL_EFFORTS = efforts(null, 'low', 'high', 'high', 'xhigh');
export const QWEN4_EFFORT_API_LEVELS = efforts('none', 'low', 'high', 'high', 'xhigh');
export const isQwen4ModelId = id => /^(?:qwen\/)?qwen4(?:-35b-a3b|exp)?(?:[-_.]|$)/i.test(String(id ?? ''));
/** Muse-Glimmer 1.5 cannot stop thinking: Off is its lowest level. */
const GLIMMER_LOCAL_EFFORTS = efforts('low', 'low', 'medium', 'high', 'xhigh');
const DSV41_LOCAL_EFFORTS = efforts('none', 'low', 'medium', 'high', 'max');
/** The local families with levels of their own, by the engine's name or the model's. The first that fits counts. */
const FAMILIES = [[/^deepseek/i, /^deepseek(?:-v4\.1-flash|41)/i, () => DSV41_LOCAL_EFFORTS], [/^muse-glimmer$/i, /^(?:muse-glimmer|glimmer-)/i, () => GLIMMER_LOCAL_EFFORTS],
  [/^nemochonk$/i, /^nemochonk/i, () => NEMOCHONK_LOCAL_EFFORTS], [/^hy4-flash$/i, /^hy4\.1-flash/i, inst => (isHy41TwoLevelInstance(inst) ? HY41_OFFICIAL_LOCAL_EFFORTS : HY41_LOCAL_EFFORTS)],
  [/^hy4flash$/i, /^hy4-flash/i, () => HY4_LOCAL_EFFORTS], [/^inkling2_loop$/i, /^inkling-2-mini/i, () => INKLING_LOCAL_EFFORTS], [/^ling32$/i, /^ling-3\.2-air/i, () => LING32_LOCAL_EFFORTS],
  [/^qwen4(?:exp(?:_q4_lite)?)?$/i, { test: isQwen4ModelId }, () => QWEN4_LOCAL_EFFORTS]];
const localEfforts = inst => FAMILIES.find(([arch, called]) => arch.test(String(inst.arch ?? '')) || called.test(String(inst.modelId ?? '')))?.[2](inst) ?? LOCAL_EFFORTS;
/** What the forwarding endpoint has to know about a Hy4 model (llm-shape.mjs). */
function hy4Meta(inst) {
  const hy41 = inst.arch === 'hy4-flash' || /^hy4\.1-flash/i.test(String(inst.modelId ?? ''));
  if (!hy41 && inst.arch !== 'hy4flash' && !/^hy4-flash/i.test(String(inst.modelId ?? ''))) return null;
  return { hy4: true, hy41, ...(hy41 && isHy41TwoLevelInstance(inst) ? { hy41TwoLevel: true } : {}) };
}
export const OPENROUTER_EFFORTS = efforts('none', 'low', 'medium', 'high', 'xhigh');
const DEEPSEEK_EFFORTS = efforts('none', 'low', 'high', 'high', 'max');
const EFFORT_API_LEVELS = efforts('none', 'low', 'medium', 'high', 'high');
const ANTHROPIC_EFFORTS = efforts(null, 'low', 'medium', 'high', 'max');
export const REASONING_FORMATS = Object.freeze(['auto', 'default', 'strata', 'deepseek', 'effort']);
const isOpenRouter = conn => conn.provider === 'openrouter' || /(^|\.)openrouter\.ai$/i.test(URL.parse(conn.baseUrl)?.hostname);
export function connectionReasoningFormat(conn) {
  if (conn.protocol === 'openai-responses') return conn.reasoningFormat === 'default' ? 'default' : 'responses';
  if (conn.protocol === 'anthropic') return conn.reasoningFormat === 'default' ? 'default' : 'anthropic';
  if (conn.protocol !== 'openai-chat') return 'default';
  if (conn.reasoningFormat && conn.reasoningFormat !== 'auto') return conn.reasoningFormat;
  return isOpenRouter(conn) ? 'openrouter'
    : conn.provider === 'deepseek' ? 'deepseek'
    : conn.provider === 'google' ? 'google'
    : 'effort';
}

/** Levels for the Responses and Anthropic protocols: from the shipped catalog, else (Anthropic) from the model list. No "off" where the model cannot stop thinking. */
function nativeEfforts(conn, model, row) {
  if (!['openai-responses', 'anthropic'].includes(conn.protocol) || model.reasoning === false) return null;
  if (row ? !row.reasoning : model.reasoning !== true || conn.protocol === 'openai-responses') return null;   // without a row the Responses levels below count
  const map = row?.thinkingLevelMap ?? (row ? {} : { off: null, max: 'max' });
  const out = {};
  if (map.off !== null) out.off = conn.protocol === 'anthropic' ? null : map.off ?? 'none';
  for (const level of ['low', 'medium', 'high']) if (map[level] !== null) out[level] = map[level] ?? level;
  const top = map.max ?? map.xhigh ?? out.high; if (top) out.max = top;
  return Object.keys(out).some(k => k !== 'off') ? out : null;
}
export function connectionReasoningEfforts(conn, model, { explicit = false } = {}) {
  const format = connectionReasoningFormat(conn);
  if (format === 'default' || model.reasoning === false) return null;
  const allowUnknown = explicit || conn.kind === 'provider' || conn.reasoningFormat === format;
  if (model.reasoning !== true && !allowUnknown) return null;
  if (/^hy4\.1-flash/i.test(String(model?.id ?? '')) && (format === 'strata' || format === 'effort' || format === 'responses')) {
    return isHy41TwoLevelModel(model?.id) ? HY41_OFFICIAL_LOCAL_EFFORTS : HY41_LOCAL_EFFORTS;
  }
  if (/^hy4-flash/i.test(String(model?.id ?? '')) && (format === 'strata' || format === 'effort' || format === 'responses')) return HY4_LOCAL_EFFORTS;
  switch (format) {
    case 'strata': return isQwen4ModelId(model.id) ? QWEN4_LOCAL_EFFORTS : LOCAL_EFFORTS;
    case 'openrouter': return OPENROUTER_EFFORTS;
    case 'deepseek': return DEEPSEEK_EFFORTS;
    case 'anthropic': return ANTHROPIC_EFFORTS;
    case 'google':
    case 'effort':
    case 'responses': return isQwen4ModelId(model.id) ? QWEN4_EFFORT_API_LEVELS : EFFORT_API_LEVELS;
    default: return null;
  }
}
export const effortOf = value => {
  const key = String(value ?? '').toLowerCase();
  return key === 'xhigh' || key === 'x-high' ? 'max' : ['off', 'minimal', 'low', 'medium', 'high', 'max'].includes(key) ? key : null;
};

/**
 * The room that compaction keeps free for a reply of an API model. Up to 64K it is the share of a local model (with 32K reserved in a window of 40K a chat was
 * summarized again and again); `replies` below still allows more. `maxOutput` is what the model can write, not what every reply should reserve (#5011): a larger
 * window keeps at most half of itself for it.
 */
export function outputBudget(context, maxOutput = null) {
  const c = Number.isFinite(context) && context > 0 ? Math.floor(context) : null, most = Number.isFinite(maxOutput) && maxOutput > 0 ? Math.floor(maxOutput) : null;
  if (c === null) return Math.max(1, most ?? 32768);
  const share = most !== null && c > 65_536 ? Math.floor(c / 2) : localOutputBudget(c);
  return Math.max(1, Math.min(most ?? Infinity, share, c - Math.min(4096, Math.floor(c / 4))));
}

/** pi-ai sends OpenAI's own field `store` to every OpenAI-style server, and some refuse what they do not know: Gemini answers 400 (#5903). */
const storeCompat = baseURL => (URL.parse(baseURL)?.hostname === 'api.openai.com' ? {} : { supportsStore: false });
/** The Strata server ignores a top-level `enable_thinking` (pi-ai's `qwen` format): the model thought with the menu on Off. */
const THINKING_COMPAT = { supportsStore: false, thinkingFormat: 'chat-template', chatTemplateKwargs: { enable_thinking: { $var: 'thinking.enabled' }, reasoning_effort: { $var: 'thinking.effort', omitWhenOff: true } } };
/** Without the code for an empty completion: the same request again hides the missing answer and can take six model calls to report it. */
const AGENT_RETRY_POLICY = { mode: 'normal', maxRetries: 12, retryableCodes: ['RATE_LIMIT', 'SERVER', 'TIMEOUT', 'TRANSPORT'], backoff: { maxDelayMs: 30_000 } };

/**
 * @param {Array<{id:string,label?:string,baseUrl:string,modelId:string,context?:number,key?:string,vision?:boolean,slots?:number}>} input.local  the ready local instances
 * @param {Array<{id:string,name:string,baseUrl:string,protocol:string,apiKey?:string,models:Array<{id:string,name?:string,contextMax?:number|null}>}>} input.connections
 * @returns {{patch:string, env:Record<string,string>, routes:Array, defaultRoute:object|null, signature:string}}
 */
export function buildProfile({ guardLocal = false, goalEngine, efficiencyHook, workspaceHook, local = [], connections = [], gate = true, tools = NO_TOOLS_SETTINGS, skillsDir = null, proxyBase, searchMock, holdMs, defaultLocalId, workingMemory, contextOptimizer, visualBrowser, cognitiveMemory, catalog = () => null }) {
  const providers = {};
  const env = {};
  const routes = [];
  const mcpEnv = {};
  let slots = 0;
  /** When compaction starts: for the Harness, and in tokens for our own plugins. */
  const compaction = [], compactionLimits = {};
  /** The longest reply of an API model with a small window, where it is more than the budget: a model that is cut while it still thinks gives no answer. */
  const replies = {};
  const addCompaction = (provider, model, window, out) => {
    compaction.push({ provider, model, headroomTokens: compactionHeadroom(window, out), thresholdRatio: thresholdRatio() });
    (compactionLimits[provider] ??= {})[model] = compactionThreshold(window, out);
  };
  /** Copies of a provider with the person's Response settings: they go through this host's forwarding endpoint (llm-shape.mjs). */
  const shapeTargets = {};
  const shapeTargetMeta = {};
  function addShaped(route, def, meta = null) {
    if (!proxyBase) return {};
    const shaped = {};
    for (const budget of [0, ...BUDGETS]) {
      const key = `${route}~s${budget}`;
      providers[key] = { ...def, displayName: `${def.displayName} (with your response settings)`, baseURL: `${proxyBase}/${key}/v1`, ...(budget ? { headers: { ...(def.headers ?? {}), 'x-strata-budget': String(budget) } } : {}) };
      shapeTargets[key] = def.baseURL;
      if (meta) shapeTargetMeta[key] = meta;
      for (const m of def.models) addCompaction(key, m.id, m.contextWindow, m.maxTokens);
      shaped[budget] = key;
    }
    return { shaped };
  }

  local.forEach((inst, index) => {
    const route = index === 0 ? 'strata-local' : `strata-local-${slug(inst.id)}`;
    const keyEnv = `STRATA_LOCAL_KEY_${index}`;
    env[keyEnv] = inst.key || 'strata-local';   // pi-ai's client sends nothing without some key
    const context = inst.context ?? 32768, name = inst.label || inst.modelId, maxTokens = localOutputBudget(context);
    providers[route] = {
      displayName: inst.label ? `Strata (local) ${inst.label}` : 'Strata (local)',
      api: 'openai-completions',
      baseURL: inst.baseUrl,
      apiKeyEnv: keyEnv,
      retryPolicy: AGENT_RETRY_POLICY,
      // While a long prompt is read only SSE comments come, which pi-ai's client drops: its idle timer of 300 s would cut the request (#3623).
      streamIdleTimeoutMs: 60 * 60_000,
      compat: THINKING_COMPAT,
      models: [{
        id: inst.modelId, name, contextWindow: context, maxTokens,
        input: inst.vision ? ['text', 'image'] : ['text'],
        reasoning: true,
        reasoningEfforts: localEfforts(inst),
      }],
    };
    addCompaction(route, inst.modelId, context, maxTokens);
    const capacity = Number.isSafeInteger(inst.slots) && inst.slots > 0 ? inst.slots : 1;
    slots = Math.max(slots, capacity);
    // A reloaded model can keep its URL and ID but have a new inference queue. The name of the key's variable is left out: it changes when another model is unloaded.
    const made = { ...providers[route], apiKeyEnv: undefined };
    const fp = digest(`${JSON.stringify(efficiencyHook ? [made, capacity] : made)}|${env[keyEnv]}`);
    const meta = hy4Meta(inst), copies = addShaped(route, providers[route], meta);
    // Helper agents use this provider itself. Its requests keep their body and go through the same check of the instance as the shaped ones.
    if (guardLocal && copies.shaped) providers[route].baseURL = `${proxyBase}/${route}/v1`;
    routes.push({ route, fp, ...(efficiencyHook ? { slots: capacity } : {}), kind: 'local', connectionName: 'this computer', instanceId: inst.id, modelId: inst.modelId, arch: inst.arch ?? null, name, contextWindow: context, vision: !!inst.vision,
      drafter: inst.drafter ?? null, reasoningLoopRecovery: inst.reasoningLoopRecovery === true, ...(meta?.hy41TwoLevel ? { hy41TwoLevel: true } : {}), ...copies });
  });

  connections.forEach(saved => {
    // A number the person or the provider's list gave wins; the shipped catalog fills what is missing.
    const rows = new Map(saved.models.map(m => [m.id, catalog(saved.provider, m.id)]));
    const conn = { ...saved, models: saved.models.map(m => ({ ...m, contextMax: m.contextMax ?? rows.get(m.id)?.contextWindow ?? null, maxOutput: m.maxOutput ?? rows.get(m.id)?.maxTokens ?? null })) };
    const windowed = m => m.contextMax ?? ASSUMED_API_CONTEXT;
    const protocol = PROTOCOL[conn.protocol];
    if (!protocol) return;
    const route = `api-${slug(conn.id).slice(0, 12)}`;
    const keyEnv = `STRATA_API_KEY_${slug(conn.id).replace(/-/g, '_').toUpperCase().slice(0, 12)}`;
    // A model server on this network can do without a key, but the OpenAI-style client sends nothing without some value.
    const keyless = !conn.apiKey;
    env[keyEnv] = conn.apiKey || 'not-needed';
    const baseURL = protocol === 'anthropic-messages' ? conn.baseUrl.replace(/\/v1\/?$/, '') : conn.baseUrl;
    const format = connectionReasoningFormat(conn);
    // A private address says nothing about its wire format.
    const ownServer = protocol === 'openai-completions' && format !== 'openrouter' && isPrivateHost(baseURL);
    const reply = m => outputBudget(windowed(m), m.maxOutput);
    providers[route] = {
      displayName: conn.name,
      api: protocol,
      baseURL,
      retryPolicy: AGENT_RETRY_POLICY,
      ...(ownServer ? { streamIdleTimeoutMs: 60 * 60_000 } : {}),   // reads a long prompt in silence, like the local engine
      apiKeyEnv: keyEnv,
      ...(protocol === 'openai-completions' ? { compat: format === 'strata' ? THINKING_COMPAT : {
        ...storeCompat(baseURL),
        ...({ openrouter: { thinkingFormat: 'openrouter' }, deepseek: { thinkingFormat: 'deepseek', supportsReasoningEffort: true, requiresReasoningContentOnAssistantMessages: true }, google: { supportsReasoningEffort: true }, effort: { supportsReasoningEffort: true } }[format]),
      } } : {}),
      models: conn.models.map(m => {
        const row = rows.get(m.id), reasoningEfforts = nativeEfforts(conn, m, row) ?? connectionReasoningEfforts(conn, m);
        const compat = {
          ...(format === 'openrouter' && /^~?anthropic\//.test(m.id) ? { cacheControlFormat: 'anthropic' } : {}),
          ...(conn.protocol === 'anthropic' && reasoningEfforts && (row ? row.compat?.forceAdaptiveThinking : true) ? { forceAdaptiveThinking: true } : {}),
        };
        return {
          id: m.id, name: m.name || m.id,
          contextWindow: windowed(m), maxTokens: reply(m),
          // On unless the model or the person switches them off.
          input: m.vision !== false && (protocol === 'openai-completions' || m.vision === true || row?.input?.includes('image')) ? ['text', 'image'] : ['text'],
          ...(Object.keys(compat).length ? { compat } : {}),
          ...(reasoningEfforts ? { reasoning: true, reasoningEfforts } : {}),
        };
      }),
    };
    const fp = digest(`${JSON.stringify(providers[route])}|${conn.apiKey ?? ''}`);
    // Online or not: a server in the own network that wants a key may be a forwarder, and Ollama sends its "cloud" models on.
    // `near`: that server with a key. As the target of a helper it is online, but a chat on it is a chat on an own model.
    const cloud = m => !isPrivateHost(baseURL) || /[:-]cloud$/i.test(m.id);
    const reach = m => (cloud(m) ? { online: true } : keyless ? {} : { online: true, near: true });
    const shaped = ownServer ? addShaped(route, providers[route]) : {};
    for (const [i, m] of conn.models.entries()) {
      addCompaction(route, m.id, windowed(m), reply(m));
      const most = m.contextMax <= 65_536 ? Math.min(m.maxOutput || Infinity, replyCap(m.contextMax)) : 0;
      if (most > reply(m)) (replies[route] ??= {})[m.id] = most;
      routes.push({ route, fp, ...(providers[route].models[i].input.includes('image') ? {} : { textOnly: true }), kind: 'api', connectionId: conn.id, connectionName: conn.name, modelId: m.id, name: m.name || m.id, contextWindow: windowed(m), ...(ownServer ? { ownServer: true } : {}), ...reach(m), ...shaped });
    }
  });

  // The model the chat runs on, not whichever was loaded first. One Harness, one set of tool servers: those of that model.
  const defaultInstance = local.find(i => i.id === defaultLocalId) ?? local[0] ?? null;
  const defaultRoute = routes.find(r => r.kind === 'local' && r.instanceId === defaultInstance?.id) ?? null;
  const mcpSkipped = [];
  // Its servers wait as long as its "Tool timeout (seconds)" says, unless a server names its own (#5788); else the client's 60 s.
  const modelTimeoutS = Number(defaultInstance?.mcpTimeoutS);
  const modelServers = Object.fromEntries(Object.entries(defaultInstance?.mcpServers ?? {}).map(([name, s]) => [name,
    modelTimeoutS > 0 && s && typeof s === 'object' && (s.timeoutSec ?? s.timeout_s ?? s.timeout ?? s.toolCallTimeoutMs) == null ? { ...s, timeout_s: modelTimeoutS } : s]));
  const own = (kind, on, more) => on && tools.toolFile ? [serverRow(`strata-${kind}`, [CUSTOM_TOOLS_SCRIPT, kind, tools.toolFile], more)] : [];
  const hostRows = [...hostRow('strata-visual-browser', 'visual-browser-mcp.mjs', visualBrowser, env), ...hostRow('strata-memory', 'strata-memory-mcp.mjs', cognitiveMemory, env)];
  const adminEnv = (() => {
    if (!tools.runAsAdminEnabled || !process.env.STRATA_SHELL_BRIDGE || !process.env.STRATA_SHELL_TOKEN) return {};
    env.STRATA_ADMIN_BRIDGE_URL = String(process.env.STRATA_SHELL_BRIDGE);
    env.STRATA_ADMIN_BRIDGE_TOKEN = String(process.env.STRATA_SHELL_TOKEN);
    return { env: { STRATA_SHELL_BRIDGE: fromEnv('STRATA_ADMIN_BRIDGE_URL'), STRATA_SHELL_TOKEN: fromEnv('STRATA_ADMIN_BRIDGE_TOKEN') } };
  })();
  const defaultSupportsVision = defaultRoute ? !!defaultRoute.vision : routes.some(r => r.vision || (r.kind === 'api' && !r.textOnly));
  const useCuaTextOnly = tools.computerUseSupportsTextOnly !== false && (
    tools.computerUseMode === 'text-only' ||
    (tools.computerUseMode !== 'visual' && !defaultSupportsVision)
  );
  const cuaArgs = [...(Array.isArray(tools.computerUseMcpArgs) && tools.computerUseMcpArgs.length ? tools.computerUseMcpArgs : ['mcp'])];
  if (useCuaTextOnly && !cuaArgs.includes('--text-only')) cuaArgs.push('--text-only');
  const computerUseOn = !!(tools.computerUseEnabled && tools.computerUsePath);
  const ownRows = [...own('instructions', tools.hasInstructionTools), ...own('commands', tools.hasCommandTools, { toolCallTimeoutMs: 3_615_000 }),
    // Playwright's tool server on the person's own Chrome or Edge, in a separate empty profile.
    ...(tools.browserEnabled && tools.browserPath && tools.browserCli ? [serverRow('browser', ['--import', new URL('../safe-rm.mjs', import.meta.url).href, tools.browserCli, '--browser', 'chromium', '--isolated', ...(process.env.STRATA_BROWSER_HEADLESS === '1' ? ['--headless'] : []), '--executable-path', tools.browserPath])] : []),
    ...(computerUseOn ? [{
      id: 'mcp-strata-computer-use',
      name: '@deepseek-ai/dsh-mcp-client',
      config: {
        serverName: 'strata-computer-use',
        transport: 'stdio',
        command: tools.computerUsePath,
        args: cuaArgs,
        toolCallTimeoutMs: 120_000,
        reconnect: { maxAttempts: 1e9, maxDelayMs: 60000 },
      },
    }] : []),
    ...hostRows,
    ...(tools.runAsAdminEnabled ? [serverRow('strata-admin', [ADMIN_TOOL_SCRIPT], { toolCallTimeoutMs: 135_000, ...adminEnv })] : [])];
  const mcp = mcpRows({ ...modelServers, ...(tools.servers ?? {}) }, mcpEnv, mcpSkipped, ownRows.map(r => r.id));
  Object.assign(env, mcpEnv);
  if (process.platform === 'win32' && tools.agentShell && tools.agentShell !== 'auto') env.STRATA_AGENT_SHELL = tools.agentShell;
  // A keyed search service only with its key, never a half-set-up one.
  const searchOn = !tools.off.has('search');
  const keyed = ['exa', 'perplexity', 'deepseek'].includes(tools.search.provider) && tools.search.key ? tools.search.provider : null;
  if (searchOn && keyed) env.STRATA_SEARCH_KEY = tools.search.key;
  const webRows = !searchOn ? [] : keyed === 'deepseek'
    ? [{ id: 'web', config: { searchProvider: 'deepseek-official', fetchProvider: 'http' } }, { id: 'web-search-deepseek', config: { apiKeyEnv: 'STRATA_SEARCH_KEY' } }]
    : [{ id: 'web', config: { searchProvider: keyed ?? DDG_PROVIDER_ID, fetchProvider: 'http' } }, { id: 'web-search-deepseek', disabled: true },
      { insert: [{ id: 'strata-web-search', name: pathOf('plugins/strata-search.mjs'), config: { provider: keyed ?? 'duckduckgo', keyEnv: 'STRATA_SEARCH_KEY', ...(searchMock ? { mock: searchMock } : {}) } }] }];
  const subagentRoutes = routes.map(r => ({ provider: r.route, model: r.modelId, name: r.name, connection: r.connectionName, local: r.kind === 'local', ...(r.online ? { online: true } : {}), ...(r.near ? { near: true } : {}) }));
  const ownServers = [...new Set(routes.filter(r => r.ownServer).map(r => r.route))];
  // The queue of a local engine has no end: helpers beyond its slots wait for their turn. Without a local model the Harness's own default.
  const helperLimit = slots > 0 ? Math.max(slots, 4) : 8;
  const standard = standardPreset({ off: tools.off, search: searchOn, skillsDir, compaction, compactionLimits, helperLimit,
    instructionBytes: Math.min(65536, ...local.map(i => Math.floor((i.context ?? 32768) / 2))),   // project rules never fill a small window
    modelNames: subagentRoutes.length > 0, computerUse: computerUseOn });
  const entries = [
    ...(workspaceHook ? [{ insert: [{ id: 'strata-workspace', name: workspaceHook, config: {} }] }] : []),
    ...(defaultRoute ? [{ id: 'agent-default-model', name: '@deepseek-ai/dsh-agent-default-model', config: { provider: defaultRoute.route, model: defaultRoute.modelId } }] : []),
    { id: 'llm-pi-ai', name: '@deepseek-ai/dsh-llm-pi-ai', config: { providers } },
    // This replaces the Harness's own three presets as well: a chat is always in one of ours.
    { id: 'permission', config: { presets: Object.fromEntries(Object.values(MODE_PRESETS).map(({ key, sandbox, approval, name, description }) => [key, { sandbox, approval, name, description }])), defaultPreset: MODE_PRESETS[DEFAULT_MODE].key } },
    { id: 'subagent', config: { maxActiveSubagents: helperLimit } },
    ...(gate ? [{ insert: [plugin('strata-gate', { web: { provider: SEARCH_NAMES[keyed ?? 'builtin'], skipAsk: tools.webWithoutAsking === true }, blocked: tools.blockedFolders ?? [], protectedPids: [process.pid, process.ppid].filter(n => Number.isInteger(n) && n > 0), ...(tools.toolFile ? { settings: tools.toolFile } : {}), ...(skillsDir ? { skillCopies: skillsDir } : {}) })] }] : []),
    { insert: [plugin('strata-log')] },
    { insert: [plugin('strata-results', { limits: compactionLimits }), plugin('strata-hold', holdMs ? { shortMs: holdMs } : {}), plugin('strata-skills')] },
    { id: 'repeat-tool-reminder', config: { exclude: ['job_output'] } },
    // A page is cut before it is converted: 100,000 characters of styles or menus would leave no text of the article.
    { id: 'web-fetch-http', config: { maxBodyChars: 500000 } },
    { insert: [plugin('strata-fetch-limits')] },
    { insert: [plugin('strata-stream-repair')] },
    { insert: [plugin('strata-rules')] },
    // the timeouts are the Harness's own (a config row replaces the shipped one)
    process.platform === 'win32' ? { id: 'pwsh-sandbox', config: { timeoutMs: 120000, maxOutputBytes: 1048576 } } : { id: 'bash-sandbox', config: { timeoutMs: 60000, maxOutputBytes: 1048576 } },
    // A job keeps both streams in one memory. With less than two times maxOutputBytes it drops output before the shell opens a file for it.
    { id: 'jobs', config: { retainBytes: 2 * 1048576 } },
    ...(process.platform === 'win32' ? [{ insert: [plugin('strata-shell')] }] : []),
    ...(efficiencyHook ? [{ insert: [{ id: 'strata-efficiency', name: efficiencyHook, config: {
      routes: routes.filter(r => r.kind === 'local').map(r => ({ route: r.route, window: r.contextWindow, slots: r.slots })),
      batch: !tools.off.has('files'), skills: !tools.off.has('skills'),
    } }] }] : []),
    { insert: [plugin('strata-context', { ...(contextOptimizer?.enabled ? { contextOptimizer } : {}), ...(ownServers.length ? { ownServers } : {}), replies })] },
    ...(workingMemory ? [{ insert: [plugin('strata-working-memory'), plugin('strata-edit-recovery')] }] : []),
    ...(!tools.off.has('questions') ? [{ insert: [plugin('strata-questions', { goalWaitMs: Number(process.env.STRATA_GOAL_QUESTION_MS) || 600_000 })] }] : []),
    ...(subagentRoutes.length ? [{ id: 'subagent-model-selection-settings', config: { enabled: true, allowedModels: routes.flatMap(r => [r.route, ...Object.values(r.shaped ?? {})].map(provider => ({ provider, model: r.modelId }))) } },
      { insert: [plugin('strata-models', { routes: subagentRoutes, ...(tools.paidHelpers === true ? { paidHelpers: true, settings: tools.toolFile } : {}) })] }] : []),
    ...(hostRows.length ? [{ insert: [plugin('strata-session-context')] }] : []),
    ...(mcp.length || ownRows.length ? [{ insert: [...mcp, ...ownRows] }] : []),
    // Three tools for the resources of tool servers. The app's own servers have none.
    ...(mcp.length ? [] : [{ id: 'mcp-resources', disabled: true }]),
    ...webRows,
    { id: 'preset-standard', name: '@deepseek-ai/dsh-agent-preset', config: standard },
    ...(goalEngine && !tools.off.has('goals') ? [{ insert: [{ id: 'preset-goal', name: '@deepseek-ai/dsh-agent-preset', config: goalPreset(standard) }, plugin('strata-goal', { shell: !tools.off.has('shell'), ...(tools.toolFile ? { settings: tools.toolFile } : {}) })] }] : []),
    // Strata names its chats itself: this would be one more model call on every first prompt.
    { id: 'session-title-llm', disabled: true },
    // The converter for Office documents is not shipped.
    { id: 'office-to-pdf', disabled: true },
    ...UNUSED_ROWS.map(id => ({ id, disabled: true })),
  ];
  // JSON is valid YAML, and no model id or display name can break its quotes. What travels in the environment (fromEnv) is swapped in afterwards.
  const json = JSON.stringify(entries, null, 2).replace(/"@@JS:([A-Za-z0-9_.]+)@@"/g, '!!js $1');
  const patch = `# Generated by the Strata host. Contains credential NAMES only, never values.\n${json}\n`;
  const signature = digest(patch + JSON.stringify(Object.entries(env).sort()));
  // Decides whether a running agent restarts for the next message: the tools it is offered, and the settings of the gate, which reads them once. The routes are
  // compared separately, and the numbers that follow the loaded models stay out: a second model in memory must not restart the Harness.
  const gateEntry = entries.find(e => e.insert?.some(x => x.id === 'strata-gate')) ?? null;
  const ofModels = new Set(['modelPolicies', 'limits', 'maxBytes', 'maxConcurrentAgents']);
  const presetText = JSON.stringify(entries.find(e => e.id === 'preset-standard'), (key, value) => (ofModels.has(key) ? undefined : value));
  const toolsSignature = digest(JSON.stringify([workspaceHook, efficiencyHook, mcp, ownRows, webRows, presetText, thresholdRatio(), headroomFraction(), gateEntry, tools.paidHelpers === true, tools.agentShell ?? 'auto', env.STRATA_SEARCH_KEY ?? '', mcpEnv, ...(contextOptimizer?.enabled ? [contextOptimizer] : [])]));
  return { patch, env, routes, defaultRoute, signature, toolsSignature, shapeTargets, shapeTargetMeta, mcpSkipped, toolLimits: Object.fromEntries([...mcp, ...ownRows].filter(r => r.config.toolCallTimeoutMs).map(r => [`mcp__${r.config.serverName}__`, r.config.toolCallTimeoutMs])) };
}

/** The route for a chat's model choice. Only an API route has a connectionId, only a local one an instanceId. */
export function routeFor({ routes, defaultRoute }, choice) {
  const { connectionId, instanceId, modelId } = choice ?? {};
  if (connectionId) return routes.find(r => r.connectionId === connectionId && r.modelId === modelId) ?? null;
  return instanceId ? routes.find(r => r.instanceId === instanceId) ?? null : defaultRoute;
}

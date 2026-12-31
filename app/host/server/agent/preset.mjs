/**
 * The agent preset of the app's chats: the Harness's `standard` preset (packages/bundle/web-app/presets/standard.patch.yml of the pinned version) with the
 * differences the app needs. A patch replaces the whole preset row, so the list stands here again; tests/agent-tools.test.mjs compares it with the Harness's own
 * (when STRATA_HARNESS_DIR is set), so an update that adds or renames a plugin fails a test and drops no tool in silence.
 *
 *   - `tool-schedule` is out: the app has its own scheduler (server/tasks.mjs), and reminder tools would run behind its back.
 *   - The `planning` group (`exit_plan_mode`) is out: Plan in the app is a permission preset, and the Harness's needs a review the app does not have.
 *   - `tool-bash` / `tool-pwsh`: exactly one, by operating system (the Harness chooses the same at load).
 *   - `tool-ask-user` can be switched off in Settings -> Tools: then the agent asks in plain text.
 */

import { SYSTEM } from './goal-texts.mjs';
import { withoutDisabled } from './tools-catalog.mjs';

const COMPACTION_PLUGIN = new URL('./plugins/strata-compaction.mjs', import.meta.url).href;

/** Plugin ids of the Harness's `standard` preset, in its order, for that test. */
export const STANDARD_PLUGIN_IDS = [
  'persona', 'agent-instructions', 'time-context', 'tool-bash', 'tool-pwsh', 'tool-fs', 'tool-fs-search', 'tool-jobs',
  'tool-schedule', 'skill-filesystem', 'tool-skill', 'command-goal', 'tool-goal', 'planning', 'compaction', 'delegation',
  'tool-ask-user', 'tool-todo', 'tool-web', 'present', 'tool-plugin-manager',
];
export const REMOVED_PLUGIN_IDS = ['tool-schedule', 'planning'];

/** A request without the helper tools goes without this paragraph (plugins/strata-context.mjs, helperWords). */
export const HELPER_WORDS = 'To continue delegated work (also after a pause), use list_agents and send_message; idle helpers resume. Use subagent for new work ("ask a subagent", "ask model X": set model). subagent_fork copies only finished messages: put the newest and your findings into prompt. Never look for a model with shell commands or wait with sleep: end your turn so its answer arrives.';

export const COMPUTER_USE_WORDS = 'Desktop control (Cua Driver) is enabled. Use find_tools("strata-computer-use") to load desktop tools, start with list_windows, inspect apps with get_window_state using a query filter instead of full raw trees, act with element_token or batched run_steps (with observe), and verify state afterwards. Never click, type into, or close Strata Desktop itself.';

/**
 * The whole system prompt of a chat. The Harness's own is about 4.8 KB about working on the Harness itself: a local model would pay for it on every first
 * message, and the person sees its words in the chat ("DSH", "sandbox"). The tools state their own rules.
 */
export const AGENT_PROMPT = [
  'You are a helpful assistant that can work on this computer through your tools. You are running as {{model}}.',
  'Answer directly and briefly; use a tool only when needed. Use plain words, not tool names or jargon.',
  'Edit only text you have seen, read a file before you replace it, and prefer small edits. Use glob, grep and read for files; use the shell to run programs. Do not narrate each single tool call ("Let me check…"). On multi-step tasks, track 3–5 stages with todo_write. When the work is done, always end with a short written answer for the person: what you did and what you found. Never end a turn right after a tool result.',
  'Starting a program, folder or page only confirms it started. Never say a window opened, a page rendered or that you checked how it looks unless a tool confirmed it. On failure, state what went wrong in one sentence and what you will try next.',
  'To show an image, SVG, HTML or PDF from local folders, use the present tool (browsers cannot open file://). Start programs detached without waiting: Start-Process on Windows, open on macOS, xdg-open on Linux.',
  HELPER_WORDS,
  'Tokens starting with @ are files or folders the person named. A failed or refused action changed nothing; say so and never claim undone work.',
].join('\n\n');

/** The Harness's own runtime context is off (`includeRuntimeContext` below): without this line a model on Windows spends its first steps on `ls`, `uname` and `wc`. */
export const OS_LINES = {
  win32: 'This computer runs Windows and the shell tool is PowerShell: uname, wc and grep do not exist here; use Get-ChildItem, Get-Content, Select-String and Measure-Object. Do not add 2>&1 to a program: its error output is shown anyway. There is no need to check which system this is.',
  darwin: 'This computer runs macOS and the shell tool is a Unix shell. There is no need to check which system this is.',
  linux: 'This computer runs Linux and the shell tool is a Unix shell. There is no need to check which system this is.',
};

export function agentPromptFor(platform = process.platform, { modelNames = false, computerUse = false } = {}) {
  // {{model_name}}, the name as the person knows it, comes from plugins/strata-models.mjs (#5971); a variable that nobody registered fails the prompt.
  const prompt = modelNames ? AGENT_PROMPT.replace('{{model}}', '{{model_name}}') : AGENT_PROMPT;
  const line = OS_LINES[platform];
  const base = (() => {
    if (!line) return prompt;
    const [first, ...rest] = prompt.split('\n\n');
    return [first, line, ...rest].join('\n\n');
  })();
  return computerUse ? `${base}\n\n${COMPUTER_USE_WORDS}` : base;
}

/** The small preset a goal works on, about half of the chat's: no helpers, no questions, no plan list. The rules of the person and the files of the project are cut at the same place as in a chat. */
const GOAL_PLUGINS = new Set(['persona', 'agent-instructions', 'tool-bash', 'tool-pwsh', 'tool-fs', 'tool-fs-search', 'tool-jobs', 'compaction', 'tool-web']);
export const goalPreset = standard => ({ id: 'goal', order: 2, plugins: standard.plugins.filter(p => GOAL_PLUGINS.has(p.id)).map(p => (p.id === 'persona' ? { ...p, config: { ...p.config, prefix: SYSTEM(process.platform === 'win32') + '{{person_rules}}' } } : p)) });

/** A plugin of the Harness: most packages are called like their row. */
const dsh = (id, config, file = id) => ({ id, name: `@deepseek-ai/dsh-${file}`, ...(config ? { config } : {}) });
/** @returns {object} the `config` of the `preset-standard` row */
export function standardPreset({ platform = process.platform, search = false, off = new Set(), skillsDir, compaction = [], compactionLimits = {}, instructionBytes = 65536, modelNames, helperLimit, computerUse = false } = {}) {
  const plugins = [
    dsh('persona', { prefix: agentPromptFor(platform, { modelNames, computerUse }) + '{{person_rules}}', complete: false, includeRuntimeContext: false }),
    dsh('agent-instructions', { maxBytes: instructionBytes }),
    dsh('time-context'),
    dsh(platform === 'win32' ? 'tool-pwsh' : 'tool-bash'),
    dsh('tool-fs'),
    dsh('tool-fs-search', { sampleOverCapGlobResults: true }),
    dsh('tool-jobs'),
    // The Harness watches the folder of the Skills page: a skill saved in the app is there at once.
    dsh('skill-filesystem', skillsDir && { customSkillDirs: [skillsDir] }),
    dsh('tool-skill'),
    dsh('command-goal'),
    dsh('tool-goal'),
    {
      id: 'compaction', name: 'cordis:group', group: true, isolate: { compaction: true, toolResultPruner: true },
      config: [
        dsh('compaction-basic', compaction.length && { modelPolicies: compaction }),
        { id: 'strata-compaction', name: COMPACTION_PLUGIN, config: { limits: compactionLimits } },
        dsh('command-compact'),
        dsh('tool-result-pruner', { thresholdChars: 8192, headChars: 4096, tailChars: 1024 }, 'compaction-tool-result-pruner'),
      ],
    },
    {
      id: 'delegation', name: 'cordis:group', group: true, isolate: { workflowEngine: true },
      config: [
        dsh('tool-subagent-control'),
        dsh('tool-subagent-list-agents', null, 'tool-subagent-control/list-agents'),
        dsh('tool-subagent', { provider: 'spawn', toolName: 'subagent', modelSelectionSettings: true }),
        dsh('tool-subagent-fork', { provider: 'fork', toolName: 'subagent_fork' }, 'tool-subagent'),
        dsh('workflow-ptc', { provider: 'spawn', ...(helperLimit ? { maxConcurrentAgents: helperLimit } : {}) }),
        dsh('tool-workflow'),
      ],
    },
    dsh('tool-ask-user'),
    dsh('tool-todo', { allowParallelInProgress: true }),
    dsh('tool-web', { fetch: !off.has('fetch'), search: search && !off.has('search'), searchTimeoutMs: 60000, fetchMaxOutputChars: 500000 }),
    dsh('present', null, 'tool-present'),
    { ...dsh('tool-plugin-manager', null, 'plugin-manager/tools'), disabled: true },
  ];
  // The groups the person switched off in Settings -> Tools; a web plugin with both halves off is not loaded at all.
  return { id: 'standard', order: 1, plugins: withoutDisabled(plugins, off).filter(p => p.id !== 'tool-web' || p.config.fetch || p.config.search) };
}

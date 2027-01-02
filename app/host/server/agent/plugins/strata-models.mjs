/**
 * Helper agents on a model the person names: the Harness `subagent` tool with a forgiving model choice.
 *
 * The pinned Harness's `subagent` tool takes an exact `provider` route key and model id, and its discovery tool lists them as
 * `api-1b2c3d4e-5f/deepseek/deepseek-v3.2`. Nobody (and no small local model) can guess that from "ask DeepSeek". This plugin keeps the
 * Harness's tool and its checks and changes three things at the seam where the tool is called:
 *
 *   - the choice: the model id, `provider/id`, the name in the model picker, or "the local model" (any letters) is turned into the route
 *     the Harness needs; a close guess is not started but answered with "Did you mean ...?" for the person to confirm; nothing that fits
 *     is answered with the plain list of models that can be used (server/agent/model-routes.mjs);
 *   - the words the assistant reads: the tool says when to use it ("ask a subagent", "ask model X") and that the model must never be looked for
 *     with shell commands or in the environment;
 *   - the discovery tool lists the models by the names the person knows.
 *
 * It rewrites no Harness file: the two tool definitions the Harness registers for each chat are wrapped in place (their `execute` and their
 * text), once each. A Harness update that renames them leaves the tools as they were and the test that runs the real Harness fails.
 *
 * It also keeps a chat on this computer: when the chat runs on an own model, none of its helpers sends anything to an online model, unless the
 * person allows it in Settings -> Tools (`config.paidHelpers`). Every request to a model is checked, so no tool goes around it.
 *
 * Plain ESM, loaded by absolute path like strata-gate.mjs. `config.routes` is the table the profile wrote (model-routes.mjs documents a route).
 */
import { readFileSync } from 'node:fs';
import { jobNoticed } from '../goal-proof.mjs';
import { modelProblem, resolveModel, routeList } from '../model-routes.mjs';

export const name = 'strata-models';
export const inject = ['tools', 'systemPrompt', 'sessions'];

/**
 * #5971: the name of the model a chat runs on, as the person knows it (the model picker's name), for the persona's {{model_name}}. The
 * Harness's own {{model}} is the route's model id, which for a model on this computer is a file name such as a quantization: asked which
 * model it is, the assistant had nothing to go on and said "Claude". Found by the agent's provider route and model id; the id when no route fits.
 */
export function modelNameOf(routes, options) {
  const route = (Array.isArray(routes) ? routes : []).find(r => r.provider === String(options?.provider ?? '').split('~')[0] && r.model === options?.model);
  return String(route?.name || options?.model || 'an AI model');
}

/**
 * The route an agent's next request goes to. session/selectModel appends a "model/selection" event to the session log; the next request
 * uses it and logs a "request/header" for it; agent.options holds only the model the agent was created with (the Harness default,
 * "deepseek-flash" in the packaged app). Read on Strix, 11-16: the request went to the chosen model while {{model}} said "deepseek-flash",
 * and on the real Harness here a switch was named only one turn late when the header alone was read. So: the newest selection that no
 * request has used yet, else the last request's header, else the options.
 */
export function currentRoute(agent) {
  const session = agent?.session;
  try {
    const log = Array.isArray(session?.log) ? session.log : [];
    for (let i = log.length - 1; i >= 0; i--) {
      const event = log[i];
      if (event?.type === 'model/selection' && event.data?.model) return { provider: event.data.provider, model: event.data.model };
      if (event?.type === 'request/header') break;
    }
    const header = session?.requestHeader?.()?.config;
    if (header?.model) return { provider: header.provider, model: header.model };
  } catch { /* the options below */ }
  return agent?.options;
}


/** What the assistant is told in the tool's own text, so every model (a small local one and a hosted one alike) knows when and how. */
export const SUBAGENT_GUIDANCE = ' Use this tool to start a new helper. For continued work, including after a pause or restart, find the existing direct helper with list_agents and resume it with send_message. For a new assignment ("ask a subagent", "ask DeepSeek", "use the local model", "ask model X"), do not look for the model yourself with shell commands, in the environment or on this computer. To use a particular model, give `model` as its name or id (for example "DeepSeek V3.2" or "deepseek/deepseek-v3.2", or "local" for the model running on this computer); `provider` is optional. `list_subagent_models` shows what can be used. After starting a helper, do not wait with sleep or commands: end your turn and its answer arrives as a new message.';
const MODEL_WORDS = 'The model to use for the helper: its name as the person knows it ("DeepSeek V3.2"), its id ("deepseek/deepseek-v3.2") or "local" for the model running on this computer. Omit it to use this chat\'s model.';
const PROVIDER_WORDS = 'Optional: the connection the model belongs to ("OpenRouter"). Usually the model alone is enough.';

/** What the model reads when its helper would use an online model. events.mjs finds the names in it, for the line to the person: it is the last line of a text, or the Harness says below it that it shortened a long result. */
const refusal = name => `Nothing was sent to the online model ${name}. This chat runs on the person's own model, so its helpers do too: start the helper without naming a model. Only the person can allow it: Settings → Tools → Helpers on online models.`;
export const PAID_REFUSAL = /(?:^|\n)(?:Error: )?Nothing was sent to the online model (.+?)\. This chat runs on the person's own model.*\s*(?:\(Omitted [^]*)?$/;

const wrapped = new WeakSet();

/** The two wrappers' behaviour, apart from the Harness objects (the tests call these directly). */
export function subagentArgs(routes, given, own = null) {
  const args = Object.fromEntries(Object.entries(given ?? {}).filter(([k, v]) => !(['provider', 'model', 'reasoning_effort'].includes(k) && typeof v === 'string' && !v.trim())));
  const result = resolveModel(routes, args);
  const same = result.status === 'exact' && own && result.route.model === own.model && result.route.provider === String(own.provider ?? '').split('~')[0];
  if (result.status === 'inherit' || same) { const { provider, model, ...rest } = args; return { ok: true, args: rest }; }
  if (result.status !== 'exact') return { ok: false, args };
  const { provider, model } = result.route;
  return { ok: true, args: { ...args, provider, model } };
}

export function apply(ctx, config = {}) {
  const routes = Array.isArray(config.routes) ? config.routes : [];
  ctx.systemPrompt.variable('model_name', context => modelNameOf(routes, currentRoute(context?.agent)));

  const rowOf = to => {
    const rows = routes.filter(r => r.provider === String(to?.provider ?? '').split('~')[0]);
    return rows.find(r => r.model === to.model) ?? rows[0];
  };
  /** The person's yes. It is taken back at once, also in the middle of a turn; a new yes counts from the next message. */
  let yes = config.paidHelpers === true;
  const allowed = () => {
    if (config.paidHelpers === true) try { yes = JSON.parse(readFileSync(config.settings, 'utf8')).paidHelpers !== false; } catch { /* held: as it was last */ }
    return yes;
  };
  /** The routes that the helpers of this session's chat may use. A chat that cannot be found counts as one on an own model. A chat on an own server with a key keeps that one model. */
  const openTo = session => {
    while (session?.header?.origin === 'subagent') session = ctx.sessions.get(session.header.parentSession);
    const chat = rowOf(session && currentRoute({ session }));
    return allowed() || (chat?.online && !chat.near) ? routes : routes.filter(r => !r.online || r === chat);
  };
  if (routes.some(r => r.online)) {
    /** The names of refused models, for the text in which the chat hears of it: under the id of the helper, for a helper of a workflow under the id of the run. The Harness says there only "failed" or null. */
    const names = new Map(), runOfJob = new Map();
    const keep = (id, name) => names.set(id, (names.get(id) ?? new Set()).add(name));
    ctx.on('llm/stream', (options, next) => {
      const session = ctx.sessions.get(options.sessionId), row = session?.header?.origin === 'subagent' ? rowOf(options) : null;
      if (!row?.online || openTo(session).includes(row)) return next();
      keep(String(options.sessionId), row.name);
      throw new Error(refusal(row.name));
    }, { global: true, prepend: true });
    ctx.on('workflow/agent-end', (run, agent) => {
      const helper = String(agent.childId);
      for (const name of names.get(helper) ?? []) keep(run.id, name);
      names.delete(helper);
    }, { global: true });
    /** The message or result with the reason below it, said once. */
    const withReason = (message, id) => {
      const refused = names.get(id);
      return names.delete(id) ? { ...message, content: [...message.content, { type: 'text', text: `\n${refusal([...refused].join(', '))}` }] } : message;
    };
    ctx.on('agent/pre-step', async (_step, next) => {
      const decision = await next(), about = m => (m.source?.kind === 'subagent-settled' ? m.source.senderSessionId : runOfJob.get(jobNoticed(m)));
      return decision?.messages?.some?.(m => names.has(about(m))) ? { ...decision, messages: decision.messages.map(m => withReason(m, about(m))) } : decision;
    });
    ctx.on('tools/post-execute', async (exec, result, next) => {
      const decision = await next(), value = result.value;
      if (exec.name === 'workflow' && value?.jobId) runOfJob.set(value.jobId, value.runId);
      // A workflow that failed gives no value: its run, if one began, is the newest in the log since its call.
      const run = runOfJob.get(exec.arguments?.job_id) ?? (exec.name === 'workflow' ? value?.runId ?? exec.agent?.session?.log?.findLast(e => e.type === 'tool-workflow/run-start' || (e.type === 'tool/call' && e.data.callId === exec.rootCallId))?.data.runId : undefined);
      return decision.kind === 'accept' && names.has(run) ? withReason({ ...decision, content: decision.content ?? result.content }, run) : decision;
    });
  }

  // A helper keeps the model it was made on. When another local model took that place, the helper goes on with it.
  ctx.on('agent/request', async (_step, next) => {
    const call = await next();
    const [key] = String(call?.provider ?? '').split('~');
    const here = routes.filter(r => r.local && r.provider === key);
    return here.length && !here.some(r => r.model === call.model) ? { ...call, model: here[0].model } : call;
  });

  const wrapSubagent = def => {
    if (wrapped.has(def)) return;
    wrapped.add(def);
    const original = def.execute;
    def.description = `${def.description}${SUBAGENT_GUIDANCE}`;
    const props = def.parameters?.properties;
    if (props?.model) props.model = { ...props.model, description: MODEL_WORDS };
    if (props?.provider) props.provider = { ...props.provider, description: PROVIDER_WORDS };
    def.execute = function execute(args, exec) {
      const request = args && typeof args === 'object' ? args : {};
      const open = openTo(exec?.agent?.session), meant = resolveModel(routes, request), fits = meant.route ? [meant.route] : meant.options ?? [];
      if (fits.length && !fits.some(r => open.includes(r))) throw new Error(refusal(fits.map(r => r.name).join(', ')));
      const problem = modelProblem(open, request);
      if (problem) throw new Error(problem);
      const settled = subagentArgs(open, request, currentRoute(exec?.agent));
      return original.call(this, settled.args, exec);
    };
  };

  const wrapList = def => {
    if (wrapped.has(def)) return;
    wrapped.add(def);
    def.description = 'List the models a helper agent can be started on, by the names the person knows. Then give `model` (a name or id from the list, or "local") to the subagent tool.';
    def.parameters = { type: 'object', properties: {} };   // the Harness's own provider and model did nothing here
    def.execute = function execute(_args, exec) {
      const open = openTo(exec?.agent?.session);
      const left = open.length < routes.length ? '\nOnline models are not offered: this chat runs on the person\'s own model. The person can allow them: Settings → Tools → Helpers on online models.' : '';
      return (open.length
        ? `Models a helper can use:\n${routeList(open)}\nStart one with the subagent tool: model = its name or id.`
        : 'No other model is set up. A helper agent uses this chat\'s own model.') + left;
    };
  };

  const wrapAll = () => {
    let agents;
    try { agents = ctx.get('agents')?.list?.() ?? []; } catch { return; }
    for (const agent of agents) {
      try {
        const sub = ctx.tools.get('subagent', agent);
        if (sub) wrapSubagent(sub);
        const list = ctx.tools.get('list_subagent_models', agent);
        if (list) wrapList(list);
      } catch { /* a tool that is not there yet is wrapped at the next change */ }
    }
  };
  ctx.on('tools/change', wrapAll);
  wrapAll();
}

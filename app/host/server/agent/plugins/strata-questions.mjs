import { parseQuestions } from '../user-questions.mjs';

export const name = 'strata-questions';
export const inject = { agents: true, tools: true, userQuestions: true, goals: { required: false } };

export function apply(ctx, config = {}) {
  // A question during a goal waits a limited time: nobody may be there. In an ordinary chat it waits as before. Where nobody can answer, the model reads that.
  ctx.on('tools/execute', async (exec, next) => {
    if (exec.name !== 'ask_user_question') return next();
    let owner = exec.agent;
    for (let i = 0; i < 32 && owner?.session.header?.origin === 'subagent'; i++) owner = ctx.agents.get(owner.session.header.parentSession);
    let active = false; try { active = owner && ctx.get('goals')?.get(owner)?.phase === 'active'; } catch { /* no goal service */ }
    const limit = new AbortController(), caller = exec.signal;
    const timer = active ? setTimeout(() => limit.abort(new Error('no answer')), config.goalWaitMs ?? 600_000) : null;
    exec.signal = AbortSignal.any([caller, limit.signal]);
    let result, failure;
    try { result = await next(); } catch (e) { failure = e; } finally { clearTimeout(timer); exec.signal = caller; }
    const refused = /no user-questions answerer/.test(String(failure?.message ?? '') + (result?.isError ? JSON.stringify(result.content ?? '') : ''));
    if (!refused && (!limit.signal.aborted || caller?.aborted || (result && !result.isError))) { if (failure) throw failure; return result; }
    const custom = (!active ? 'Nobody can answer questions here now. ' : refused ? 'Nobody can answer during these steps, so the goal goes on. ' : 'Nobody answered in time, so the goal goes on. ') + 'Choose the most sensible option yourself, say in the closing message what you chose, and continue. This is no permission for anything.';
    const value = { answers: (exec.arguments?.questions ?? []).map(q => ({ id: String(q.id), selected: [], custom })) };   // the Harness writes the result text from the value
    return { isError: false, value, content: [{ type: 'text', text: JSON.stringify(value) }] };
  }, { prepend: true });
  ctx.on('tools/execute', async (exec, next) => {
    const child = exec.agent;
    const header = child?.session.header;
    if (exec.name !== 'ask_user_question' || header?.origin !== 'subagent' || !header.parentSession) return next();
    const parent = ctx.agents.get(header.parentSession);
    // The Harness lets only a live root ask the person. Relay through the exact
    // live owner, keeping the question tied to the child's cancellable tool call.
    if (!parent || !ctx.agents.roots().includes(parent) || !ctx.agents.isOwnedBy(child.id, parent)) return next();
    const raw = exec.arguments?.questions;
    if (!Array.isArray(raw)) return next();
    const questions = parseQuestions(raw.map(q => ({ ...q, multiSelect: q?.multi_select === true })));
    if (!questions.length) return next();
    // Strip unset optional fields before the gateway checks for lossless JSON.
    const wireQuestions = JSON.parse(JSON.stringify(questions));
    const value = await ctx.userQuestions.ask({ agent: parent, questions: wireQuestions, signal: exec.signal, strataHelperId: child.id });
    return { isError: false, value, content: [{ type: 'text', text: JSON.stringify(value) }] };
  });
}

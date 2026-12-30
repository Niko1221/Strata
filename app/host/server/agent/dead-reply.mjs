/** A reply that ends a turn without an answer or a call: ask the model once more, inside the same turn. Here text is never run as a call (written-calls.mjs does it for tools that only read). */
import { randomUUID } from 'node:crypto';
import { ToolDraft, cutCalls, cutNudge } from './reply-cut.mjs';
import { callItself, ourName } from './written-calls.mjs';

const note = text => ({ id: randomUUID(), role: 'user', source: { kind: 'strata-dead-reply' }, content: [{ type: 'text', text }] });
const isHelper = session => !!session.header?.parentSession || session.header?.origin === 'subagent';

/** The tool that a whole text call at the end of a reply names (its last tag may be missing), a declared one or one that we have under another name, or null. */
export function textCall(text, declared) {
  const known = name => declared.includes(name) || !!ourName(name, declared);
  if (/^\{[\s\S]*\}$/.test(text)) { try { const o = JSON.parse(text); return known(o?.name) && o.arguments && typeof o.arguments === 'object' ? o.name : null; } catch { return null; } }
  const at = text.lastIndexOf('<tool_call>');
  if (at < 0 || (text.slice(0, at).match(/```/g) ?? []).length % 2) return null;
  const body = /^<tool_call>\s*([\s\S]*?)\s*(?:<\/tool_call>\s*)?$/.exec(text.slice(at))?.[1] ?? '';
  let name = /^<function=([\w.-]+)>[\s\S]*<\/function>$/.exec(body)?.[1];
  if (!name) { try { name = JSON.parse(body)?.name; } catch { /* not a call */ } }
  return known(name) ? name : null;
}

/** The calls that a reply was still writing when the length limit cut it, or null when it was not cut. */
function cutIn(stream) {
  if (stream?.findLast?.(c => c.chunk?.type === 'finish')?.chunk.reason?.kind !== 'max-tokens') return null;
  return cutCalls(stream.filter(c => c.type === 'tool-call-chunks').map(c => { const draft = new ToolDraft(c.id, c.name); draft.add(c.args.join('')); return draft; }));
}

const textOf = reply => reply.data.message.content.filter(b => b.type === 'text').map(b => b.text).join('\n');
/** A call whose beginning stands in the replies before, which the length limit cut: the model was asked to carry on and did so as text. */
function endedCall(log, text, declared) {
  if (!/<\/(?:function|tool_call)>$/.test(text)) return null;
  const replies = log.filter(e => e.type === 'assistant/message'); for (let i = replies.length - 2; i >= 0 && cutIn(replies[i].data.stream); i--) text = textOf(replies[i]) + text;
  return textCall(text, declared);
}

/** Did the bridge itself start this run with a correction of such a call (tool-fix.mjs)? It counts them and ends the turn; asking here too would double every one. */
const corrected = session => /^toolfix-/.test(session.log.findLast(e => e.type === 'user/message' && ['user', 'goal'].includes(e.data?.source?.kind))?.data.source.rpcId ?? '');

export function recoverDeadReplies(ctx) {
  const used = new WeakMap();   // session -> the turn that had its one extra question
  const once = (session, turn) => { if (used.get(session) === turn) return false; used.set(session, turn); return true; };
  const inGoal = (session, turn) => {
    for (let i = session.log.length - 1; i >= 0; i--) {
      const e = session.log[i];
      if (e.type === 'turn/start' && e.data?.turn === turn) break;
      if (e.type === 'user/message' && e.data?.source?.kind === 'goal') return true;
    }
    return false;
  };
  ctx.on?.('agent/turn-stopping', ({ agent, turn, signal }) => {
    if (signal.aborted) return;
    const session = agent.session;
    const last = session.log.findLast(e => e.type === 'assistant/message');
    if (!last || last.data.turn !== turn) return;
    const blocks = last.data.message.content;
    if (blocks.some(b => b.type === 'tool-call')) return;
    const text = textOf(last).trim();
    const cut = cutIn(last.data.stream);
    if (cut) {   // the bridge says so in a chat and in a goal: a word from here would make it come after the next step, when it is no longer true
      if (session.header?.origin === 'subagent' && (cut.length || !text) && once(session, turn)) agent.steer(note(cutNudge({ calls: cut })));
      return;
    }
    const declared = (session.requestHeader?.()?.tools ?? []).map(t => t.name), call = text && (textCall(text, declared) ?? endedCall(session.log, text, declared));
    if (call && corrected(session)) return;
    if (call) { if (once(session, turn)) agent.steer(note(callItself(call, ourName(call, declared), !isHelper(session) && !inGoal(session, turn)))); return; }
    if (!text && (isHelper(session) || inGoal(session, turn)) && once(session, turn)) agent.steer(note('You stopped after thinking, without an answer or a tool call. Take the next step now, or write your report.'));
  }, { prepend: true });   // the listeners run one after the other: this one before strata-hold, which waits for a running command
  ctx.on?.('agent/request-error', async (event, next) => {
    const session = event.agent.session;
    if (event.failure?.code === 'EMPTY_RESPONSE' && (isHelper(session) || inGoal(session, event.turn)) && once(session, event.turn)) return { kind: 'retry' };
    return next();
  });
}

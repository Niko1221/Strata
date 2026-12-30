/**
 * Repairs what model servers get wrong inside a stream, before the Harness, the page or the log see it: arguments that never became JSON keep their raw text (pi-ai closes half an
 * object for them; the tool layer refuses the raw text and tells the model), a call without an id gets one, faults and end words get a code that the retry and summary handlers know,
 * a reply that never said why it ended gets its reason, and a call that only reads and was written as text becomes a call of our tool (written-calls.mjs).
 */
import { randomUUID } from 'node:crypto';
import { refusedFor, TOO_LARGE } from '../context-budget.mjs';
import { wholeObject } from '../tool-args.mjs';
import { callReader } from '../written-calls.mjs';
export const name = 'strata-stream-repair';
export const inject = ['llm'];

const END_WORDS = /^Provider finish_reason: (?:eos|eos_token|eot|end_turn|stop_sequence|stopped|completed?|done)$/i;
export function reasonOf(reason, tools) {
  if (reason?.kind !== 'error') return reason;
  const text = String(reason.failure?.message ?? '');
  const unnamed = reason.failure?.code === 'PI_AI_ERROR', refused = refusedFor(text);
  if (unnamed && END_WORDS.test(text)) return { kind: tools ? 'tool-calls' : 'stop' };
  const code = TOO_LARGE.test(text) || !refused && /context (?:size|window|length) (?:has been |was )?exceeded/i.test(text) ? 'CONTEXT_WINDOW_EXCEEDED'
    : refused === '402' || /billing_error|credit balance is too low|requires more credits/i.test(text) ? 'QUOTA'
    : refused && reason.failure?.code === 'CONTEXT_WINDOW_EXCEEDED' ? (refused === '429' ? 'RATE_LIMIT' : 'AUTH')   // pi-ai goes by words such as "too many tokens"
    : /times in \d+ minutes, so (?:it|the engine) is not started again/.test(text) ? 'INVALID_REQUEST'   // the local engine gave up for minutes: asking again is useless
    : unnamed && /^Provider finish_reason: (?:network_)?error$|compute error|\bserver_error\b|\bapi_error\b|overloaded|server had an error|internal (?:server )?error|malformed server-sent event|the engine stopped unexpectedly|the engine restarted while|the next request restarts it|; retry later|try again (?:shortly|in a moment)/i.test(text) ? 'SERVER' : null;
  return code ? { ...reason, failure: { ...reason.failure, code } } : reason;
}

/** What providers take as the name of a call. Another one (functions.read, none) makes them refuse each later request of the chat. With one of thousands of letters the Harness tried for ever, on Windows, to save its long refusal in a file of that name. */
export const callName = name => (/^[\w-]{1,64}$/.test(name) ? name : name.replace(/[^\w-]+/g, '_').slice(0, 64) || 'unnamed');
/** JSON writes only half signs as \ud8... Each becomes U+FFFD: strict servers refuse them, with every request of the chat. */
export const wholeSigns = json => (/\\ud[89a-f]/.test(json) ? json.replace(/(?<!\\)((?:\\\\)*)\\ud[89a-f]../g, '$1\ufffd') : json);
/**
 * A number that is no count (12.5, -3, "3") goes into the log of the chat, and the Harness never opens that log again. inForm() drops such a usage before pi-ai adds "3" to 3166
 * and takes the chat for too long; repair() does it for the other two kinds of server.
 */
const isCount = n => Number.isSafeInteger(n) && n >= 0;
const counts = usage => Object.entries(usage).every(([key, n]) => (n && typeof n === 'object' ? counts(n) : n == null || !key.endsWith('_tokens') || isCount(n)));
export async function* repair(stream) {
  const raw = new Map(), ids = new Map();
  let tools = 0;
  const idOf = index => { if (!ids.has(index)) ids.set(index, `call_${randomUUID()}`); return ids.get(index); };
  for await (const chunk of stream) {
    if (chunk.type === 'tool-call-delta') {
      raw.set(chunk.index, (raw.get(chunk.index) ?? '') + (chunk.argumentsDelta ?? ''));
      yield chunk.id ? chunk : { ...chunk, id: idOf(chunk.index) };
    } else if (chunk.type === 'block-end' && chunk.block?.type === 'tool-call') {
      tools++;
      const text = raw.get(chunk.index) ?? '', value = text.trim() ? wholeObject(text) : null;
      yield { ...chunk, block: { ...chunk.block, name: callName(chunk.block.name), id: chunk.block.id && !ids.has(chunk.index) ? chunk.block.id : idOf(chunk.index), ...(text.trim() ? { arguments: value ? JSON.stringify(value) : text } : {}) } };
    } else if (chunk.type === 'finish') {
      for (const block of chunk.replayState?.blocks ?? []) if (block.thinkingSignature === PARTS) block.thinkingSignature = '';   // shown, and not sent back in a field that such a server never had
      yield { ...chunk, reason: reasonOf(chunk.reason, tools) };
    } else if (chunk.type !== 'usage' || Object.values(chunk.usage ?? {}).every(isCount)) yield chunk;
  }
}

/** The field for thinking that came in parts. */
const PARTS = 'reasoning_text';
const wordsIn = x => (typeof x === 'string' ? x : Array.isArray(x) ? x.map(part => wordsIn(part?.text)).join('') : '');
/**
 * Puts the lines of one reply into the form pi-ai reads. Text as a list of parts becomes text. Two calls under one index or one id stay two: a new id counts only beside a name,
 * because some servers give each piece of a call a new one. Id, name and arguments become text. The number of an error stands before its words, where the retry reads it.
 */
function inForm() {
  const calls = new Map(), ids = new Set(); let next = 0;   // index of the server -> { id, at: the index given on }
  return text => {
    if (!/^data:.*"(?:(?:content|tool_calls)"\s*:\s*\[|(?:error|usage)"\s*:\s*\{)/.test(text)) return text;
    let o; try { o = JSON.parse(text.slice(5)); } catch { return text; }
    const choice = o.choices?.[0], delta = choice?.delta ?? {}, error = o.error ?? choice?.error; let changed = false;
    for (const at of [o, choice]) if (at?.usage && !counts(at.usage)) { delete at.usage; changed = true; }
    if (/^[45]\d\d$/.test(error?.code) && typeof error.message === 'string') { o.error = { ...error, message: `${error.code}: ${JSON.stringify(error)}` }; changed = true; }
    if (Array.isArray(delta.content)) {
      const thought = delta.content.map(part => wordsIn(part?.thinking)).join('');
      delta.content = wordsIn(delta.content); if (thought) delta[PARTS] = thought; changed = true;
    }
    for (const call of Array.isArray(delta.tool_calls) ? delta.tool_calls : []) {
      for (const [o, key] of [[call, 'id'], [call.function, 'name'], [call.function, 'arguments']]) if (!['string', 'undefined'].includes(typeof (o?.[key] ?? undefined))) { o[key] = typeof o[key] === 'object' ? JSON.stringify(o[key]) : String(o[key]); changed = true; }
      const { index, id } = call; let known = calls.get(index); if (typeof index !== 'number') continue;
      if (!known || id && known.id && id !== known.id && call.function?.name) {
        calls.set(index, known = { id, at: Math.max(index, next) }); next = known.at + 1;
        if (id && ids.has(id)) { call.id = `${id}_${known.at}`; changed = true; }
        ids.add(id);
      }
      if (index !== known.at) { call.index = known.at; changed = true; }
    }
    return changed ? 'data: ' + JSON.stringify(o) : text;
  };
}

/**
 * A line with which the server reports an error in a form of its own: pi-ai's client knows only {"error": ...}. An error code (400 to 599) counts always. Beside text of the
 * answer only it and a field named error... count. A line without text may also be a good status ("code": 0, "message": "success").
 */
const good = value => /^(?:0|200|ok|success|completed|finished|done|none)$/i.test(String(value)) || (!!value && typeof value === 'object' && !Object.keys(value).length);
function reportsError(text) {
  if (/^(?::?\s*error\s*:|event:\s*error\b)/i.test(text)) return true;
  if (!/^(?:data:)?\s*\{/.test(text)) return false;
  let o; try { o = JSON.parse(text.replace(/^data:/, '')); } catch { return false; }
  const choices = Array.isArray(o.choices) ? o.choices : [], says = (x, names) => Object.entries(x ?? {}).some(([key, value]) => names.test(key) && value && !good(value));
  if ([o, ...choices].some(x => says(x, /^(?:error|exception)/i)) || [o.type, o.status].some(x => /^(?:failed|(?:\w+_)?error)$/i.test(x)) || o.success === false || says(o.base_resp, /^status_code$/)) return true;
  const codes = [o.code, o.status, o.status_code, o.statusCode];
  if (codes.some(x => x >= 400 && x < 600)) return true;
  if (choices.length || o.success === true || [...codes, o.message, o.msg].some(good)) return false;
  return codes.some(x => x >= 400) || says(o, /^(?:message|msg|detail)$/i);
}

/**
 * Some servers end a whole reply with [DONE] and give no finish_reason, or an empty one. pi-ai takes that for a broken connection, and the same request goes out again and again.
 * So the reason is put in front of [DONE]. A reply that breaks off, holds nothing or reports an error is not whole: it stays as it is. `body` is the request.
 */
export function endReason(body = '{}') {
  const reader = callReader(body), form = inForm(), decoder = new TextDecoder(), encoder = new TextEncoder();
  let rest = '', call = false, some = false, ended = false;
  const line = text => {
    if (!ended && some && /^data:\s*\[DONE\]\s*$/.test(text)) {
      ended = true;
      return `data: ${JSON.stringify({ choices: [{ index: 0, delta: {}, finish_reason: call ? 'tool_calls' : 'stop' }] })}\n\n${text}`;
    }
    ended ||= /"finish_reason"\s*:\s*"[^"]/.test(text) || reportsError(text);
    call ||= /"tool_calls"\s*:\s*\[\s*\{/.test(text);
    some ||= call || /"(?:content|reasoning\w*)"\s*:\s*(?:"[^"]|\[\s*\{)/.test(text);
    return text;
  };
  const send = (out, text) => { if (text) out.enqueue(encoder.encode(text)); };
  return new TransformStream({
    transform(chunk, out) {
      const lines = (rest + decoder.decode(chunk, { stream: true })).split('\n');
      rest = lines.pop();
      send(out, lines.flatMap(text => reader.line(form(text))).map(text => line(text) + '\n').join(''));
    },
    flush(out) { send(out, [...reader.line(form(rest + decoder.decode())), ...reader.end()].map(line).join('\n')); },
  });
}

/** An answer that begins like a page or like JSON is no stream (a sign-in page, a whole answer), and asking again cannot help. */
export const NO_STREAM = 'This address did not answer like a model server. Check the address in Settings.';
export function onlyStream() {
  const decoder = new TextDecoder(); let start = '', other = null;
  return new TransformStream({
    transform(chunk, out) {
      if (other !== false) { start += decoder.decode(chunk, { stream: true }); other = start.trim() ? /^\s*[<{]/.test(start) : null; }
      out.enqueue(chunk);
    },
    flush(out) { if (other && !reportsError(start.trim())) out.error(new Error(NO_STREAM)); },
  });
}

export function apply(ctx) {
  ctx.on('llm/stream', (options, next) => repair(next()));
  // The global fetch is the one place where every address, forwarded or not, still shows its own answer.
  const send = globalThis.fetch;
  const mine = globalThis.fetch = async (url, init) => {
    if (typeof init?.body === 'string') init = { ...init, body: wholeSigns(init.body) };   // for example a text of a tool server that was cut inside an emoji
    const reply = await send(url, init), form = reply.ok && reply.body && /\/(chat\/completions|responses|messages)(?:$|\?)/.exec(String(url?.url ?? url))?.[1];
    const body = form && /"stream":\s*true/.test(init?.body) ? reply.body.pipeThrough(onlyStream()) : reply.body;
    return form === 'chat/completions' ? new Response(body.pipeThrough(endReason(init?.body)), reply) : body === reply.body ? reply : new Response(body, reply);
  };
  ctx.on('dispose', () => { if (globalThis.fetch === mine) globalThis.fetch = send; });
}

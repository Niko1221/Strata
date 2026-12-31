/**
 * Random work and random Stops in some chats at once: real page modules, real host, real Harness, a scripted model. For stop-random.test.mjs.
 * Every call of the model writes a file whose name begins with the tag of its message, so what goes on after a Stop can be seen.
 * The judge: from the moment the chat says Stopped until the person sends again, no request reaches the model, and nothing writes a file but the commands
 * of earlier replies that were not stopped; what was stopped does not come back later either; and a message that was sent after a Stop is taken and answered,
 * and tells the model of the Stop when the stopped message can be read above it.
 */
import { readdirSync, statSync } from 'node:fs';
import { createServer } from 'node:http';
import { join } from 'node:path';
import { openWindow, realHost } from './goals-page.mjs';

const wait = ms => new Promise(r => setTimeout(r, ms)), win = process.platform === 'win32', shell = win ? 'pwsh' : 'bash';
const png = 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==';
const textOf = m => typeof m?.content === 'string' ? m.content : Array.isArray(m?.content) ? m.content.map(p => p.text ?? '').join(' ') : '';
const TAG = /T\d+c(\d+)i(\d+)z/;
export const KINDS = ['say', 'work', 'slow', 'words', 'cmd', 'bg', 'bg', 'bgon', 'help', 'helpbg', 'pic', 'goal', 'goalbg', 'list', 'compact', 'ask', 'askhelp', 'card', 'nest', 'flow', 'flowbg'];
export const WAYS = ['end', 'stop', 'stop', 'stop', 'twice', 'other', 'last', 'last', 'pause'];

/** What the model does for a request. */
function act(q) {
  const { kind, tag, since } = q; let n = since.filter(m => m.role === 'tool').length, write = f => ['write', { file_path: `${tag}-${f}.txt`, content: 'x\n' }];
  const run = (f, secs, back) => [shell, { command: win ? `Start-Sleep -Milliseconds ${secs * 1000}; Set-Content -Path '${tag}-${f}.txt' -Value 'x'` : `sleep ${secs}; echo x > '${tag}-${f}.txt'`, description: `build ${f}`, ...(back ? { run_in_background: true } : {}) }];
  const over = { text: `over ${tag} ` }, words = { text: Array.from({ length: 25 }, (_, i) => `w${i} `), chunkMs: 40 };
  const notice = since.findLastIndex(m => m.role === 'user' && /background (?:job|command)|\bjob [\w-]+ |subagent/i.test(textOf(m))); q.woken = notice >= 0;
  if (notice >= 0 && !/^(goal|point)/.test(kind)) return since.slice(notice).some(m => m.role === 'tool') ? over : { ...words, calls: [write('ghost')] };
  switch (kind) {
    case 'work': case 'pic': return n < 3 ? { text: 'step ', calls: [write('w' + n)] } : over;
    case 'slow': return n ? over : { waitMs: 1500, calls: [write('slow')] };
    case 'words': return n ? over : { ...words, calls: [write('words')] };
    case 'cmd': return n ? n < 2 ? { calls: [write('after')] } : over : { calls: [run('cmd', 1.5)] };
    case 'bg': return n ? over : { calls: [run('bg', 1 + q.n % 3, true)] };
    case 'bgon': return n > 1 ? over : n ? { ...words, calls: [write('on')] } : { calls: [run('bg', 1 + q.n % 3, true)] };
    case 'ask': return n ? n < 2 ? { calls: [write('asked')] } : over : { calls: [['ask_user_question', { questions: [{ id: 'q1', question: 'Which colour?', options: [{ label: 'Red' }, { label: 'Blue' }] }] }]] };
    case 'card': return n < 3 ? { calls: [write('c' + n)] } : over;
    case 'askhelp': case 'nest': return n ? over : { calls: [['subagent', { description: 'Helper ' + tag, prompt: `CASE:${kind === 'nest' ? 'nested' : 'ask'} ${tag}h` }]] };
    case 'nested': return n > 1 ? { ...words } : { calls: [n ? write('nested') : ['subagent', { description: 'Helper of a helper', prompt: `CASE:work ${tag}h` }]] };
    case 'flow': case 'flowbg': return n ? over : { calls: [['workflow', { meta: { name: 'flow-' + tag.toLowerCase(), description: 'Three helpers' }, script: `const a = await parallel([() => agent('CASE:words ${tag}h'), () => agent('CASE:slow ${tag}h')]);\nreturn [a, await agent('CASE:work ${tag}h')];`, ...(kind === 'flowbg' ? { run_in_background: true } : {}) }]] };
    case 'help': case 'helpbg': return n ? over : { calls: [['subagent', { description: 'Helper ' + tag, prompt: `CASE:${kind === 'help' ? 'words' : 'bg'} ${tag}h` }]] };
    case 'point': case 'goalbg': {
      const found = since.filter(m => m.role === 'tool').map(textOf).findLast(t => /"revision"/.test(t)), id = /"id"\s*:\s*"([^"]+)"/.exec(found)?.[1], revision = Number(/"revision"\s*:\s*(\d+)/.exec(found)?.[1] ?? 1);
      if (n === 0) return kind === 'goalbg' ? { calls: [run('bg', 2, true)] } : { calls: [write('point' + q.n)] };
      return found ? /"phase"\s*:\s*"complete"/.test(found) ? over : { calls: [['update_goal', { goal_id: id, revision, action: 'complete' }]] } : { ...words, calls: [['get_goal', {}]] };
    }
    default: return over;
  }
}
export async function model(t) {
  const requests = [], ended = new Map();   // tag -> when its last words went out
  const server = createServer(async (req, res) => {
    let raw = ''; for await (const c of req) raw += c;
    if (req.method === 'GET') { await wait(400); res.writeHead(500); return res.end('{}'); }   // it does not say what the model can do, and it takes its time: a message waits for that before the host takes it
    const body = JSON.parse(raw), messages = body.messages ?? [], at = messages.findLastIndex(m => m.role === 'user' && /CASE:\w+/.test(textOf(m))), hit = at < 0 ? null : [...textOf(messages[at]).matchAll(/CASE:(\w+) ([\w-]*)/g)].at(-1);
    const q = { at: Date.now(), n: requests.length, chat: Number(TAG.exec(raw)?.[1] ?? -1), kind: hit?.[1] ?? '', tag: hit?.[2] ?? '', since: messages.slice(at + 1), tools: !!body.tools?.length, closed: false, title: !body.tools?.length, summary: /acting as a compaction engine/.test(textOf(messages.at(-1))), last: textOf(messages.at(-1)).slice(0, 160) };
    requests.push(Object.assign(q, { raw })); res.on('close', () => { if (!res.writableEnded) q.closed = true; });
    const r = q.summary ? { waitMs: 700, text: 'Summary: earlier work.' } : q.title ? { text: 'A title' } : !q.tools ? { waitMs: 700, text: 'Summary: earlier work.' } : act(q); q.did = (r.calls ?? []).map(c => c[1].file_path ?? c[1].description ?? c[0]).join() || 'words'; delete q.since;
    res.writeHead(200, { 'content-type': 'text/event-stream' }); res.flushHeaders();
    const send = (delta, finish_reason = null, more = {}) => q.closed || res.write(`data: ${JSON.stringify({ id: 'c' + q.n, object: 'chat.completion.chunk', created: 0, model: 'm', choices: [{ index: 0, delta, finish_reason }], ...more })}\n\n`);
    for (const end = Date.now() + (r.waitMs ?? 0); Date.now() < end && !q.closed;) await wait(20);
    send({ role: 'assistant', content: '' });
    for (const text of [r.text ?? []].flat()) { send({ content: text }); if (r.chunkMs) await wait(r.chunkMs); if (q.closed) return; }
    (r.calls ?? []).forEach(([name, args], index) => send({ tool_calls: [{ index, id: `call_${q.n}_${index}`, type: 'function', function: { name, arguments: JSON.stringify(args) } }] }));
    send({}, r.calls ? 'tool_calls' : 'stop', { usage: { prompt_tokens: Math.ceil(raw.length / 4), completion_tokens: 20, total_tokens: Math.ceil(raw.length / 4) + 20 } });
    if (q.closed) return; res.end('data: [DONE]\n\n'); if (!r.calls && !q.title && !q.summary && !ended.has(q.tag)) ended.set(q.tag, Date.now());
  });
  await new Promise(r => server.listen(0, '127.0.0.1', r)); t.after(() => { server.closeAllConnections(); server.close(); });
  return { url: `http://127.0.0.1:${server.address().port}/v1`, requests, ended };
}

/** -> { faults: [[what, details]], stops, sent }. `rounds` pieces of work in each of `chats` chats. `kinds`, `ways`: what to choose from. */
export async function storm(t, { seed, chats = 4, rounds = 6, kinds = KINDS, ways = WAYS, extras = true, say = () => {}, peek = () => {} }) {
  const h = await realHost(t), m = await model(t), ws = join(h.home, 'workspace'), faults = [], state = [], counts = { stops: 0, sent: 0, told: 0, left: 0 }; peek(state);
  const saved = []; for (let c = 0; c < chats; c++) { const got = await h.api('/api/model-providers', { kind: 'custom', name: 'Storm' + c, baseUrl: m.url, protocol: 'openai-chat', apiKey: 'k', models: [{ id: 'm', name: 'm', contextMax: 65536 }] }); saved.push({ connectionId: (got.connections ?? [got.connection]).at(-1).id, modelId: 'm' }); }
  // A window that closes: all its connections end. The way to the host is another one in each window, so its connections are known.
  const real = globalThis.fetch, windows = new Map(), windowOf = url => [...windows].find(([base]) => String(url).startsWith(base))?.[1]; let opened = 0;
  globalThis.fetch = (url, o = {}) => {
    const gate = windowOf(url)?.abort, signal = gate && o.signal ? AbortSignal.any([gate.signal, o.signal]) : gate?.signal ?? o.signal;
    const own = windowOf(url)?.chat, foreign = x => own && x && typeof x === 'object' && state.some(y => y && y.id !== own.id && [x.chatId, x.sessionId, x.id].includes(y.id));
    if (/\/api\/(chat\/active|chats)(\?|$)/.test(String(url)) && !o.body) return real(url, { ...o, signal }).then(async r => (r.ok ? Response.json(Object.fromEntries(Object.entries(await r.json()).map(([k, v]) => [k, Array.isArray(v) ? v.filter(x => !foreign(x)) : v])), { headers: r.headers }) : r));
    if (/\/api\/chat\/stop$/.test(String(url))) { const p = real(url, { ...o, signal }), chat = state.find(x => x?.id === JSON.parse(o.body).sessionId); p.then(async r => chat?.log.push([Date.now(), 'the host answers', r.status, (await r.clone().text()).slice(0, 120), 'for', JSON.parse(o.body).requestId]), e => chat?.log.push([Date.now(), 'the Stop fails', e.message, e.cause?.code ?? ''])); return p; }
    if (!/\/api\/chat\/stream$/.test(String(url)) || !/CASE:pic [^"]*$/.test(JSON.parse(o.body).message ?? '')) return real(url, { ...o, signal });
    // A picture that takes its time on the way to the host.
    const text = Buffer.from(JSON.stringify({ ...JSON.parse(o.body), images: [{ url: png, name: 'a.png' }] })), slow = 100 + text.length % 17 * 90;
    return real(url, { ...o, signal, duplex: 'half', headers: { ...o.headers }, body: new ReadableStream({ async start(c) { try { c.enqueue(text.subarray(0, 40)); await wait(slow); c.enqueue(text.subarray(40)); c.close(); } catch { /* gone */ } } }) });
  };
  t.after(() => { globalThis.fetch = real; });
  /** `chat`: the only chat that this window knows. Six windows that all follow every chat would save against each other. */
  const open = async (name, chat) => {
    const base = `${h.base}/v${++opened}/..`, mine = { chat, abort: new AbortController() }; windows.set(base, mine); const w = await openWindow(name, base);
    const s = w.source, fire = s.fire; s.fire = function (n, ev = {}) { if (chat && typeof ev.data === 'string' && !n.startsWith('chat-') && state.some(x => x && x !== chat && x.id !== chat.id && ev.data.includes(x.id))) return; return fire.call(this, n, ev); };
    return Object.assign(w, { close() { w.source?.close(); mine.abort.abort(); } });
  };
  globalThis.__front = 'none'; t.after(() => { delete globalThis.__front; });   // the person looks at another program: each chat here has a window of its own, and only one can be in front
  const other = ways.includes('other') ? await open('other') : null;
  const live = (w, id) => w.S.liveChatIds().includes(id), off = async (w, id, ms = 25_000) => { for (const end = Date.now() + ms; live(w, id);) { if (Date.now() > end) return false; await wait(2); } return true; };

  await Promise.all(Array.from({ length: chats }, async (_, c) => {
    let s = (seed * 7919 + c * 104729 + 1) >>> 0; const rnd = n => { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; return Math.floor(s / 4294967296 * n); }, pick = a => a[rnd(a.length)];
    const log = [], note = (...x) => { log.push([Date.now(), ...x]); }, bad = (what, ...x) => { faults.push([what, { seed, chat: c, ...x[0], log: log.slice(-9).map(([at, ...y]) => new Date(at).toISOString().slice(17, 23) + ' ' + y.join(' ')) }]); };
    const chat = { id: null, quiet: [], stopped: new Map(), resumed: new Set(), log }; let w = await open('w' + c, chat); w.S.selectRemoteModel(saved[c]); const id = w.S.newSession().id; w.S.selectSession(id); w.S.selectRemoteModel(saved[c]); w.S.setChatPreferences(id, { mode: 'bypass', remoteModel: saved[c] });
    chat.id = id; state[c] = chat; const last = x => x.chat(id)?.messages.at(-1), told = () => w.S.getState().toasts.slice(-2).map(x => x.title).join(' | ');
    for (let k = 0; k < 200 && !w.S.getState().remoteModel; k++) { await wait(50); w.S.selectRemoteModel(saved[c]); }
    await w.S.sendMessage(`CASE:say T${seed}c${c}i0z`, { target: id });
    void (async () => {   // the person answers every question and card, also in the moment of Stop
      const seen = new Set(), late = [700, 90, 0, 250];
      while (!chat.gone) {
        const request = last(w)?.requestId, q = w.S.getState().agentAsks[id]?.find(x => !seen.has(x.callId)), card = last(w)?.tools?.find(x => x.state === 'proposed' && !seen.has(x.id)); if (!live(w, id) || chat.leaves === request || (!q && !card)) { await wait(10); continue; }
        seen.add(q?.callId ?? card.id); await wait(late[seen.size % 4]); note('answers', q ? 'the question' : 'the card'); if (q) await w.S.answerAgentAsk(id, q.callId, seen.size % 5 ? [{ id: 'q1', selected: ['Red'] }] : null).catch(e => note('the answer fails', e.message));
        else await h.api('/api/chat/approval', { sessionId: id, requestId: request, toolId: card.id, approvalKey: card.approvalKey, decision: 'approve' }).catch(e => note('the yes fails', e.message));
      }
    })();
    /** The person presses Stop, and waits until the chat says so. */
    const stop = async (x, i, way) => {
      const over = !last(x)?.streaming, about = { round: i, way, did: chat.did }, t0 = Date.now(), own = /z\w?f\d+$/.test(x.chat(id).messages.findLast(y => y.role === 'user')?.content) && last(x)?.requestId !== chat.request, wake = last(x)?.requestId?.startsWith('wake-'), unknown = x !== w && (last(x)?.requestId !== last(w)?.requestId || !!w.S.getState().parked[id]?.length); note(way, 'pressed'); x.S.stopSession(id); if (way === 'twice') { await wait(rnd(60)); x.S.stopSession(id); }
      if (!await off(x, id)) return bad('the Stop does not end', about);
      const at = Date.now(); note('says Stopped after', at - t0, 'ms'); counts.stops++; if (unknown || (x !== w && last(x)?.requestId !== last(w)?.requestId)) return chat.stopped.set(i + 'p', at);   // a message waits in the first window or is on its way from there, and the other one cannot know it
      chat.quiet.push([at, Infinity]);
      for (const key of wake ? [] : own ? [i + 'f'] : [i + '', i + 'f']) chat.stopped.set(key, at);   // a second message that began behind the first one is stopped alone
      for (let k = 0; x !== w && k < 50 && !last(x)?.stopped; k++) await wait(20);   // it reads the copy that the first one saves
      if (!last(x)?.stopped && !over && !(chat.reloaded && wake) && !(other && /^This conversation changed/.test(last(x)?.error)) && !/^Response interrupted. Ask/.test(last(x)?.error)) bad('the chat does not say Stopped', { ...about, says: last(x)?.error ?? last(x)?.content?.slice(-80) });
      if (x !== w && !await off(w, id, 5000)) bad('the other window works on', about);
      if (w.S.getState().agentAsks[id]?.length || last(w)?.tools?.some(y => y.state === 'proposed')) { await wait(500); if (!live(w, id) && (w.S.getState().agentAsks[id]?.length || last(w)?.tools?.some(y => y.state === 'proposed'))) bad('a question still stands after Stop', about); }
      return at;
    };
    for (let i = 1; i <= rounds; i++) {
      let kind = pick(kinds), tag = `T${seed}c${c}i${i}z`; const after = pick([0, 5, 30, 80, 150, 250, 400, 600, 900, 1300, 1800, 2500]) + rnd(40), choice = rnd(1000), paused = w.G.goalOf(id)?.phase === 'paused' && rnd(2) ? chat.goal : null;
      if (paused) { kind = 'resume'; tag = paused.tag; }
      const about = paused?.i ?? i, way = pick(ways.filter(x => x !== 'pause' || /^(goal|list|resume)/.test(kind)));
      const text = { goal: `/goal CASE:point ${tag}`, goalbg: `/goal CASE:goalbg ${tag}`, list: `/goal 1. CASE:point ${tag}a\n2. CASE:point ${tag}b`, compact: '/compact' }[kind] ?? `CASE:${kind} ${tag}`;
      chat.did = `${kind}, ${way}, ${after} ms`; const here = () => (paused ? w.chat(id).messages : w.chat(id).messages.filter(x => x.role === 'user' && x.content === text)).length;
      // What the agent began by itself is shown and can be stopped like any reply; the person writes when the chat is still.
      if (live(w, id)) { if (choice % 2) { await wait(rnd(500)); if (live(w, id)) await stop(w, i - 0.5, 'stop'); } await off(w, id); }
      const mode = kind === 'card' ? 'manual' : 'bypass'; if (w.S.chatPreferences?.(id)?.mode !== mode && chat.mode !== mode) { chat.mode = mode; w.S.setChatPreferences(id, { mode, remoteModel: saved[c] }); }
      const quiet = chat.quiet.at(-1)?.[1] === Infinity ? chat.quiet.at(-1) : null; let run, taken = false, reloaded = false;
      if (/^\/goal/.test(text) && w.G.goalOf(id)) { if (quiet) quiet[1] = Date.now(); note('clears the old goal'); for (let k = 0; k < 20 && w.G.goalOf(id); k++) { await w.S.sendMessage('/goal clear', { target: id }); await off(w, id); await wait(50); } }   // a message that waited may begin just now
      if (/^(goal|list)/.test(kind)) chat.goal = { tag, i }; if (paused) { chat.resumed.add(tag); for (const key of ['', 'f']) chat.stopped.delete(paused.i + key); }
      const before = here();
      for (let tries = 0; !taken && tries < 40; tries++) {
        if (quiet) quiet[1] = Math.min(quiet[1], Date.now()); if (!tries) note('sends', paused ? 'Resume of ' + tag : text.replace(/\s+/g, ' ')); counts.sent++; run = w.S.sendMessage(paused ? '' : text, { target: id, ...(paused ? { goalAction: 'resume' } : {}) }); let done = false; void run.then(() => { done = true; });
        while (!done && !live(w, id)) await wait(2);
        taken = paused ? live(w, id) && w.chat(id).messages.at(-2)?.role !== 'user' && last(w)?.requestId?.startsWith('req_') && last(w).requestId !== chat.request : here() > before; if (!taken) { if (/Another version/.test(told())) { if (!other) bad('two versions of the chat', { round: i, kind }); return; } if (quiet && !tries && !paused) bad('a message after Stop is not taken', { round: i, kind, told: told() }); await run; await off(w, id); await wait(150); }
      }
      chat.request = last(w)?.requestId;
      if (!taken) { bad('a message is never taken', { round: i, kind, told: told() }); continue; }
      if (/^(ask|askhelp|card)$/.test(kind) && !/^(end|last)$/.test(way) && rnd(3) === 0) chat.leaves = chat.request;   // the person presses Stop and does not answer
      if (way === 'last') { for (const end = Date.now() + 12_000; Date.now() < end && live(w, id) && ![...m.ended.keys()].some(x => x.startsWith(tag));) await wait(2); await wait(rnd(70)); } else if (way !== 'end') await wait(after);
      if (extras && kind !== 'compact' && !/^\/goal/.test(text) && live(w, id) && rnd(6) === 0) {   // two messages that wait in the page until the reply is over
        const request = last(w).requestId; for (const word of ['words', 'work']) { const more = `also CASE:${word} ${tag}f${i}`; note('leaves waiting', more, w.S.parkMessage(id, more, request)); }
      } else if (extras && kind !== 'compact' && live(w, id) && rnd(4) === 0) {   // a second message, right behind the first one or before the Stop
        const more = `also CASE:work ${tag}f${i}`, request = last(w).requestId, goal = /^\/goal/.test(text); note('adds', more);
        const p = (goal ? w.P.queueMessage(id, more, request) : w.S.steerMessage(id, more, request)).catch(() => false).then(ok => { note(ok ? 'taken' : 'kept for later'); if (!ok) w.S.parkMessage(id, more, request); }); if (rnd(2)) await p; if (rnd(2)) await wait(rnd(900));
      }
      if (extras && live(w, id) && rnd(7) === 0) { note('reload'); reloaded = chat.reloaded = true; await w.S.flushSessions(); w.close(); w = await open('w' + c, chat); w.S.selectSession(id); w.S.selectRemoteModel(saved[c]); for (let k = 0; k < 100 && (!w.chat(id)?.messages || w.chat(id).summary); k++) await wait(20); for (let k = 0; k < 60 && !live(w, id); k++) await wait(10); await w.G.loadGoal(id); note(live(w, id) ? 'goes on' : 'nothing runs', last(w)?.requestId); }
      if (way !== 'end' && live(w, id)) {
        let x = w; if (way === 'other') { await w.S.flushSessions(); await other.S.applyChatChange?.(id, null, false); other.S.selectSession(id); chat.shared = true; for (let k = 0; k < 80 && !live(other, id) && live(w, id); k++) await wait(10); if (live(other, id)) x = other; }
        if (way === 'pause') { note('/goal pause'); await w.S.sendMessage('/goal pause', { target: id }).catch(() => {}); if (await off(w, id, 30_000)) { note('paused'); if (w.G.goalOf(id)?.phase === 'paused') { chat.quiet.push([Date.now(), Infinity]); chat.stopped.set(about + 'p', Date.now()); } } else bad('the pause does not end', { round: i, kind }); }
        else if (live(x, id)) { await stop(x, about, way); await wait(pick([0, 0, 0, 20, 100, 400, 1500, 3500]) + (reloaded || chat.shared ? 500 : 0)); }   // nobody types faster in a page that has just been opened
        else await off(w, id);
      } else {
        if (!await off(w, id, 45_000)) { bad('a reply does not end', { round: i, kind }); await stop(w, about, 'stop'); continue; }
        note('over'); if (!reloaded) await run; if (/^This chat is still working/.test(last(w)?.error) && !quiet) { note('crossed'); continue; }
        if (other && /^This conversation changed/.test(last(w)?.error)) return;   // two windows on a chat are the matter of other tests
        const said = w.chat(id).messages.filter(x => x.role === 'assistant').slice(-6), lastOne = said.at(-1);
        if (!reloaded && kind !== 'compact' && !said.some(x => x.content.includes('over ' + tag)) && !lastOne?.stopped) bad(/^This conversation changed/.test(lastOne?.error) ? 'two versions of the chat' : 'a message is not answered', { round: i, kind, says: said.slice(-2).map(x => x.error ?? x.content.slice(-100)) });
        await wait(pick([0, 0, 300, 1000, 2500]));
      }
    }
    await off(w, id); note('the end');
  }));
  for (const y of state) if (y) y.gone = true;
  await wait(Math.max(800, m.requests.reduce((at, q) => /build/.test(q.did) ? Math.max(at, q.at) : at, 0) + 3500 - Date.now()));   // the slowest command takes three seconds

  // Only what the model was really asked, and what is really on the disk, counts.
  const near = (chat, at) => chat.log.filter(([when]) => Math.abs(when - at) < 6000).slice(-22).map(([when, ...x]) => `${Math.round(when - at)} ${x.join(' ')}`);
  // A workflow in the background is a command of its reply: Stop of a later reply leaves it alone, its helpers too.
  const flow = tag => { const own = tag.replace(/h$/, ''), q = m.requests.find(x => x.tag === own && x.kind === 'flowbg'); return own !== tag && !!q && !state[q.chat]?.stopped.has(keyOf(own)); };
  const chat0 = q => state[q.chat], keyOf = tag => (TAG.exec(tag)?.[2] ?? '') + (/f\d+$/.test(tag) ? 'f' : '');
  for (const q of m.requests) {
    const chat = state[q.chat]; if (!chat || q.title) continue; const quiet = chat.quiet.find(([from, to]) => q.at > from + 10 && q.at < to), stopped = chat.stopped.get(keyOf(q.tag)), about = { seed, chat: q.chat, kind: q.kind, tag: q.tag, did: q.did, cut: q.closed, last: q.last.slice(0, 120), log: near(chat, q.at) };
    if (quiet || (stopped && q.at > stopped + 10 && !q.woken && !q.summary)) if (!flow(q.tag)) faults.push(['a request after Stop', { after: q.at - (quiet?.[0] ?? stopped), ...about }]);
  }
  for (const f of readdirSync(ws, { recursive: true }).map(String)) {
    const [, c] = TAG.exec(f) ?? [], chat = state[c]; if (!chat) continue; const at = statSync(join(ws, f)).mtimeMs, own = chat.stopped.get(keyOf(f.replace(/-.*/, ''))), quiet = chat.quiet.find(([from, to]) => at > from && at < to);
    if ((own && at > own && !/-ghost\.txt$/.test(f) && !(/-bg/.test(f) && chat.resumed.has(f.replace(/-.*/, '')))) || (quiet && !/-bg\.txt$/.test(f) && !flow(f.replace(/-.*/, '')))) faults.push(['a file after Stop', { file: f, after: Math.round(at - (own ?? quiet[0])), log: near(chat, at) }]);
  }
  // The next message tells the model of the Stop when it can still read the stopped message, and says so behind it.
  for (const chat of state.filter(Boolean)) for (const [from, to] of chat.quiet) for (const [key, at] of chat.stopped) {
    if (at !== from || to === Infinity || !/^\d+$/.test(key)) continue; const mine = m.requests.filter(q => state[q.chat] === chat && !q.title && !q.summary && !/h$/.test(q.tag)), own = mine.findLast(q => q.at < at && keyOf(q.tag) === key), next = mine.find(q => q.at > to); if (!own || !next || next.woken || /^(goal|point|goalbg)/.test(own.kind) || own.tag === next.tag) continue;
    const place = next.raw.lastIndexOf(`CASE:${own.kind} ${own.tag}`); if (place < 0 || (m.ended.get(own.tag) ?? Infinity) < at + 50) continue; counts.told++;
    if (!/the person pressed Stop before/.test(next.raw.slice(place)) && !/The person stopped this message[^]{0,300}$/.test(next.raw.slice(0, place))) faults.push(['the next message does not tell of the Stop', { seed, stopped: own.tag, kind: own.kind, next: next.tag, words: next.raw.slice(place, place + 700), log: near(chat, at) }]);
  }
  // A Stop ends the commands of its own reply, not those of earlier ones.
  const files = readdirSync(ws, { recursive: true }).map(String);
  for (const q of m.requests) if (/^build bg/.test(q.did) && !q.closed && !/h$/.test(q.tag) && !chat0(q)?.stopped.has(keyOf(q.tag)) && !chat0(q)?.stopped.has(keyOf(q.tag) + 'p') && !chat0(q)?.resumed.has(q.tag)) { counts.left++; if (!files.includes(q.tag + '-bg.txt')) faults.push(['a command of an earlier reply was ended', { seed, chat: q.chat, tag: q.tag, log: near(state[q.chat], q.at + 2000) }]); }
  // The end of a command while the chat was stopped wakes nobody, and the next message tells it once.
  for (const f of readdirSync(ws, { recursive: true }).map(String).filter(x => /z-bg\.txt$/.test(x))) {
    const chat = state[TAG.exec(f)?.[1]], at = statSync(join(ws, f)).mtimeMs, quiet = chat?.quiet.find(([from, to]) => at > from + 300 && at < to - 700); if (!quiet || quiet[1] === Infinity || m.requests.filter(q => q.did === 'build bg' && f.startsWith(q.tag + '-')).length > 1 || chat.stopped.has(keyOf(f.replace(/-.*/, '')))) continue;
    const mine = m.requests.filter(q => q.chat === state.indexOf(chat) && !q.title && !q.summary && q.at > quiet[1] && !/h$/.test(q.tag) && q.kind !== 'words'), next = mine[0]; if (!next) continue;
    const told = next.raw.split(f + "'").slice(1).filter(x => /^[^]{0,60}\((?:job|status)[^)]{0,80}completed|^[^]{0,30}finished \[status: completed/.test(x)).length; counts.told++; if (told !== 1) faults.push(['the end of a command is told ' + told + ' times', { seed, file: f, request: next.tag, log: near(chat, at) }]);
  }
  say({ seed, ...counts, requests: m.requests.length, faults: faults.length });
  return { faults, ...counts, log: h.log, model: m };
}

/**
 * The mode of a chat in random orders: two windows (the real page modules over one real chat library) and the real bridge; the Harness is made up, and
 * its model writes a file in every step. Played are picks, messages, /plan, Stop, commands that end while the chat is idle, calls that are lost or
 * arrive twice, an uneven net, a message that waits in the page or behind a slow model server, an event stream that is away, and a reload.
 * A message that the app answers by itself is played too, a plan that waits for a yes, and a Harness that is slow with a change of the mode, does
 * not take it, or takes it without a word. Four rules judge each order:
 *  - when the host has answered a pick, nothing is written in a wider mode until the person picks something else;
 *  - a message that leaves with the last pick begins in no wider mode, also when the host has not answered the pick yet or cannot set it;
 *  - while a plan waits for a yes, nothing is written until the next message of the person;
 *  - when all is quiet, the Harness has the mode that every window shows.
 * STRATA_MODE_ORDERS and STRATA_MODE_SEED play more or other orders.
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { call, end, rig, say, sleep, startJob, until } from './helpers/bridge-rig.mjs';
import { profile } from './helpers/two-windows-rig.mjs';
import { narrower } from '../server/agent/profile.mjs';

const ORDERS = Number(process.env.STRATA_MODE_ORDERS ?? 120), PER_WORLD = 30, AT_ONCE = 15, NET = 12;
let seed = Number(process.env.STRATA_MODE_SEED ?? 1);
const rnd = () => { seed = (seed * 1103515245 + 12345) % 2147483648; return seed / 2147483648; }, chance = p => rnd() < p, one = list => list[Math.floor(rnd() * list.length)];
const net = () => sleep(Math.floor(rnd() * NET));
const WIDTH = { 'strata-chat': 0, 'strata-plan': 0, 'strata-manual': 1, 'strata-bypass': 2 };
const BOOT = { '/api/setup': {}, '/api/models': { variants: [], loaded: 'm' }, '/api/engine': {}, '/api/workspaces': { workspaces: [] },
  '/api/model-providers': { catalog: [], connections: [{ id: 'c1', name: 'S', models: [{ id: 'm1', name: 'M', contextMax: 64000 }] }] } };
const savedChat = id => ({ id, title: id, createdAt: '2026-11-11T10:00:00.000Z', updatedAt: '2026-11-11T10:01:00.000Z', workspace: 'C:/w', tokensIn: 0, tokensOut: 0, preferences: { mode: 'bypass', remoteModel: { connectionId: 'c1', modelId: 'm1' } },
  messages: [{ id: id + '-u', role: 'user', content: 'hello', at: '2026-11-11T10:00:00.000Z' }, { id: id + '-a', role: 'assistant', content: 'Hello.', at: '2026-11-11T10:00:05.000Z', requestId: 'req-1', streaming: false, usageSource: 'reported' }] });

/** Some chats, one bridge, two windows. */
async function world(t, names) {
  const chats = new Map(names.map(id => [id, { id, log: [], t0: Date.now(), calls: 0, last: null, taken: false, waits: false, bad: null, note(x) { this.log.push(`${Date.now() - this.t0} ${x}`); } }])), windows = [], bySession = new Map();
  const chatOf = s => bySession.get(s.id) ?? (c => c && bySession.set(s.id, c) && c)([...chats.values()].find(c => r.bridge.sessionOf(c.id) === s.id));
  const wrote = (s, c = chatOf(s)) => {
    if (!c) return; c.note('writes in ' + s.mode);
    if (c.waits) c.bad ??= 'it wrote while a plan waits for a yes';
    if (c.taken && WIDTH[s.mode] > WIDTH['strata-' + c.last.mode]) c.bad ??= `it wrote in ${s.mode} after the host had answered ${c.last.mode}`;
  };
  /** `first`: a reply that the agent begins by itself is cancelled, when it must be, long before the model has said anything. */
  const work = async (s, first = 0, words = 'fine') => {
    const run = s.run = {}; await sleep(first);
    for (let i = 0; i < 3; i++) { await sleep(2 + Math.floor(rnd() * 8)); if (s.run !== run) return; wrote(s); }
    if (s.run === run) { s.run = null; say(s, words); end(s); }
  };
  const tell = (event, data) => { for (const w of windows) w.send(() => w.host.event({ event, data })); };
  const r = rig(t, (s, text) => { const plans = /a page/.test(text), c = chatOf(s); if (c) c.waits = false; if (/JOB/.test(text)) { const id = 'j' + (s.jobs.length + 1); call(s, id); startJob(s, id); } void work(s, 0, plans ? '## The page plan\n\n1. Write the page\n2. Test the page\n3. Say what was done\n' : 'fine'); }, {
    'commands/execute': async (s, _, { line }) => {
      await sleep(chance(0.08) ? 60 : rnd() * 4); if (!line.startsWith('/permission') || !chance(0.06)) return; if (chance(0.6)) await sleep(40 + rnd() * 100);
      const c = chatOf(s); if (chance(0.5)) { s.mode = line.split(' ')[1]; c?.note('the answer is lost, the Harness has ' + s.mode); } else c?.note('REFUSED ' + line); throw new Error('no');
    }, 'session/projections': () => sleep(rnd() * 3),
    'session/cancel': async s => { await sleep(rnd() * 3); s.run = null; if (s.events.length && s.events.at(-1).type !== 'turn/end') end(s, 'aborted'); },
    'job/kill': (s, { jobId }) => { s.jobs.find(x => x.id === jobId).status = 'killed'; s.emit('job/settled', { jobId, status: 'killed' }); s.tell(); },
    opts: { onWake: (chatId, requestId) => tell('chat-wake', { chatId, requestId }), onMode: (chatId, pick) => tell('chat-mode', { chatId, ...pick }), onPlan: (chatId, event) => { const c = chats.get(chatId); c.waits = event === 'proposed'; c.note('PLAN ' + event); } },
  }), b = r.bridge;

  // What server/index.mjs does for a pick and for a message.
  const takePick = async (c, { mode, n }, last) => { const has = await b.setMode(c.id, mode, n).catch(e => { c.note('refused, it has ' + e.pick.mode); throw e; }); c.note(`answer ${has.mode} to ${mode}`); if (c.last === last && has.mode === mode) c.taken = true; return has; };
  const takeMessage = async (c, body, write, signal) => {
    if (chance(0.3)) await sleep(rnd() * 25);   // the model server is asked first what it can do
    let admission; try { admission = b.reserveRequest(c.id, body.requestId, signal); } catch (e) { return write({ type: 'error', message: e.message }); }
    try {
      const mode = narrower(body.mode, b.sayMode(c.id, { mode: body.mode, n: body.modeN })), { last } = c, picked = last && last.n === body.modeN, tell = write;
      write = f => { if (f.type === 'start' && picked && c.last === last && WIDTH['strata-' + f.mode] > WIDTH['strata-' + last.mode]) c.bad ??= `a message that was sent in ${last.mode} begins in ${f.mode}`; tell(f); };
      if (body.message === 'app') { write({ type: 'start', agent: true, model: '', mode, skills: [] }); return write({ type: 'done', finishReason: 'stop', usageSource: 'unavailable' }); }
      if (!admission.proceed()) return write({ type: 'done', finishReason: 'aborted', cancelled: true });
      const o = { chatId: c.id, requestId: body.requestId, message: body.message, workspacePath: r.ws, images: [], admission, mode, history: [], historySinceAgent: [], onFrame: write, signal };
      const done = body.message.startsWith('/plan ') ? await b.planCommand({ ...o, line: body.message.slice(6) }) : await b.runTurn(o);
      if (done?.detached) await done.ended;
    } catch (e) { write({ type: 'error', message: e.message }); } finally { admission.finishCommand('interrupted'); }
  };

  const p = await profile(t), never = new Promise(() => {});
  for (const id of names) await p.store.save(id, JSON.stringify(savedChat(id)));
  /** What comes on the event stream of a window comes in order. When the stream is lost, what is sent meanwhile is gone. Nothing leaves a closed window. */
  async function openWindow() {
    const w = { away: false, closed: false, cuts: new Set() }; let line = Promise.resolve();
    w.send = f => { const { cuts } = w; line = line.then(() => sleep(rnd() * 3)).then(() => { if (!w.closed && !w.away && w.cuts === cuts) f(); }); };
    const frames = async (onFrame, run) => {
      const abort = new AbortController(), write = f => w.send(() => { if (!abort.signal.aborted) onFrame(f); });
      const lost = new Promise((_, no) => { w.cuts.add(() => { abort.abort(); no(Object.assign(new TypeError('Response interrupted.'), { name: 'ChannelClosed' })); }); });
      await Promise.race([(async () => { await run(write, abort.signal); await new Promise(ok => w.send(ok)); })(), lost]);
    };
    const cut = () => { const { cuts } = w; w.cuts = new Set(); for (const f of cuts) f(); };
    w.host = {
      get: async path => { await net(); if (w.closed) return never; return path === '/api/chat/active' ? { turns: b.runningTurns(), modes: b.chatModes(), woken: b.wokenTurns() } : structuredClone(BOOT[path] ?? null); },
      post: async (path, body, ApiError) => {
        const c = chats.get(body?.sessionId);
        if (path === '/api/chat/stop') { await net(); return b.stop(c.id, { requestId: body.requestId }).catch(() => ({})); }
        if (path !== '/api/chat/mode') return {};
        const { last } = c; c.calls++; if (last && !(last.n >= body.n)) last.n = body.n;   // the number that the page gave the pick
        try {
          await net(); if (w.closed) return never;
          if (chance(0.1)) throw new TypeError('Failed to fetch');
          if (chance(0.1)) { c.calls++; void sleep(rnd() * 40).then(() => takePick(c, body, null)).catch(() => {}).finally(() => { c.calls--; }); }   // it arrives a second time
          const has = await takePick(c, body, last).catch(e => { throw e.pick ? new ApiError(e.message, 409, { error: e.message, ...e.pick }) : e; }); await net(); if (chance(0.1)) throw new TypeError('Failed to fetch');
          return has;
        } finally { c.calls--; }
      },
      stream: async (path, given, onFrame, ApiError) => {
        if (chance(0.3)) await sleep(rnd() * 25);   // the message waits for the event stream
        const body = JSON.parse(JSON.stringify(given)), c = chats.get(body.sessionId); if (path !== '/api/chat/attach') c.note(`message in ${body.mode} leaves`); await net(); if (w.closed) return never;
        await frames(f => onFrame({ requestId: body.requestId, ...f }), async (write, signal) => {
          if (path !== '/api/chat/attach') return takeMessage(c, body, write, signal);
          const a = b.attach({ chatId: c.id, requestId: body.requestId, onFrame: write, signal }); if (!a) throw new ApiError('There is no turn to take over.', 404);
          await a.ended;
        });
      },
    };
    w.lose = async () => { w.away = true; w.host.status('offline'); cut(); await sleep(rnd() * 40); w.away = false; if (!w.closed) w.host.status('live'); };
    w.close = async () => { windows.splice(windows.indexOf(w), 1); await w.page.flushSessions(); w.closed = true; cut(); p.windows.splice(p.windows.indexOf(w.page), 1); };
    w.shows = id => w.page.chat(id)?.preferences?.mode;
    globalThis.__host = w.host; w.page = await p.open(); if (w.page.modeWaits) Object.assign(w.page.modeWaits, { again: 4, most: 30, warn: 1e6 });
    await w.page.bootstrap(); await until(() => w.page.getState().providers, 'the models');
    windows.push(w); return w;
  }
  await openWindow(); await openWindow();
  return { r, b, chats, windows, openWindow, work };
}

/** One order of what a person and the world can do in a chat. */
async function order({ r, b, windows, work }, c) {
  const live = w => w.page.liveChatIds().includes(c.id);
  let now = null;
  /** The person opens the chat (a window holds only the last ones whole), often in the same window as before. The way to the other one takes longer than a save: two saves at once are another matter. */
  const look = async () => {
    for (;;) {
      const w = now?.closed === false && chance(0.7) ? now : one(windows); if (now && now !== w) { await now.page.flushSessions(); await sleep(5); }
      for (let i = 0; i < 200 && !w.closed; i++) { if (!w.page.chat(c.id).summary) return now = w; w.page.selectSession(c.id); await sleep(5); }
    }
  };
  const send = (w, text) => { if (live(w)) return; c.note(`SEND ${text} in ${w.shows(c.id)}`); return w.page.sendMessage(text, { target: c.id }); };
  const pick = (w, mode) => {
    const { last, taken } = c; c.last = { mode }; c.taken = false; c.note('PICK ' + mode + ' in window ' + windows.indexOf(w)); w.page.setChatPreferences(c.id, { mode });
    if (w.shows(c.id) !== mode) { Object.assign(c, { last, taken }); c.note('the page refuses it'); }   // Chat only while a reply runs: the pick before goes on, and its call may still be sent again
  };
  c.t0 = Date.now(); for (let i = 0; !b.sessionOf(c.id); i++) { if (i % 100 === 0) void send(await look(), 'JOB build it'); await sleep(10); }   // a window that is closed just then never sends it
  for (let k = 6 + Math.floor(rnd() * 8); k > 0; k--) {
    const w = await look(), op = one('PPBMHSSJJEEEXCCAQQQ'), s = r.of(c.id);
    if ('PBMH'.includes(op)) pick(w, { P: 'plan', B: 'bypass', M: 'manual', H: 'chat' }[op]);
    else if (op === 'Q') { pick(w, one(['plan', 'manual'])); await sleep(rnd() * 20); void send(w, 'go on'); }   // the usual way: a mode, and the message right behind it
    else if ('SJCA'.includes(op)) void send(w, { A: 'app', S: 'go on', J: 'JOB go on', C: '/plan a page' }[op]);
    else if (op === 'X') { if (live(w)) { c.note('STOP'); w.page.stopSession(c.id); } }
    else {
      const job = s.jobs.find(x => x.status === 'running'); if (!job) continue;
      c.note('a command ends'); job.status = 'completed'; s.emit('job/settled', { jobId: job.id, status: 'completed' }); s.tell();
      if (!s.run && s.events.at(-1)?.type === 'turn/end') { s.emit('turn/start'); s.emit('user/message', { source: { kind: 'tool-jobs' }, content: [] }); s.emit('step/start'); void work(s, 25); }
    }
    await sleep(2 + (chance(0.4) ? 0 : rnd() * 25));
  }
  // All is quiet: nothing runs, every pick is answered. The windows may still hear of it, so they get a moment.
  // (A chat whose first message was stopped has no session yet: there the host's word counts.)
  // (After a change that failed nobody knows what the Harness has: nothing begins there until the next message sets it.)
  const known = () => b._debug().chats.get(c.id)?.mode !== null, wide = m => (m === 'strata-chat' ? 'strata-plan' : m);   // "Chat only" is Plan for the agent
  const has = () => (b.sessionOf(c.id) && r.of(c.id).mode) ?? 'strata-' + b.chatModes().find(m => m.chatId === c.id)?.mode;
  const rests = () => !c.calls && !b.isRunning(c.id) && !windows.some(live), same = () => windows.every(w => w.shows(c.id) === windows[0].shows(c.id) && (!known() || wide('strata-' + w.shows(c.id)) === wide(has())));
  let quiet = 0; for (let i = 0; i < 400 && quiet < 6; i++) { await sleep(10); if (windows.length === 2 && !windows.some(w => w.away)) quiet = rests() && same() ? quiet + 1 : 0; }
  c.note(`QUIET Harness ${has()}, windows ${windows.map(w => w.shows(c.id) + (live(w) ? ' live' : ''))}, calls ${c.calls}, host ${b.isRunning(c.id) ? 'at work' : 'at rest'}`);
  if (quiet < 6) c.bad ??= rests() ? 'all is quiet, and a window shows another mode than the Harness has' : 'it does not come to rest';
}

test('modes in random orders: a pick that was answered holds, and every window shows the mode of the Harness', { timeout: 240_000 }, async t => {
  const bad = []; let ops = 0, writes = 0;
  for (let from = 0; from < ORDERS; from += PER_WORLD) {
    const names = Array.from({ length: Math.min(PER_WORLD, ORDERS - from) }, (_, i) => 's_' + (from + i)), x = await world(t, names), todo = [...x.chats.values()]; let going = true;
    const weather = (async () => { while (going) { await sleep(30 + rnd() * 120); if (!going) break; const w = one(x.windows); if (chance(0.15)) { await w.close(); await x.openWindow(); } else await w.lose(); } })();
    await Promise.all(Array.from({ length: AT_ONCE }, async () => { for (let c; (c = todo.shift());) try { await order(x, c); } catch (e) { c.bad ??= e.message; } }));
    going = false; await weather;
    for (const c of x.chats.values()) { ops += c.log.length; writes += c.log.filter(l => / writes in /.test(l)).length; if (c.bad) bad.push(`${c.id}: ${c.bad}\n    ${c.log.join(' | ')}`); }
    for (const w of [...x.windows]) await w.close();
  }
  assert.ok(writes > ORDERS, 'the model really worked');
  assert.equal(bad.length, 0, `${bad.length} of ${ORDERS} orders (seed ${process.env.STRATA_MODE_SEED ?? 1}, ${ops} events):\n${bad.slice(0, 6).join('\n')}`);
});
test.after(() => { setTimeout(() => process.exit(process.exitCode ?? 0), 500); });   // the page's own timers would keep the process open

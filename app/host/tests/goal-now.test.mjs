// What the host tells the goals about a chat (chat-now.mjs): the local model that is chosen now, and the model picked in the saved chat.
import test from 'node:test';
import assert from 'node:assert/strict';
import { fileURLToPath } from 'node:url';
import { CHECK, READ, finish, lab, skip, startModel, until, write } from './helpers/goal-rig.mjs';
const opt = { skip, timeout: 400_000 }, files = { 'a.txt': '0', 't.mjs': CHECK };
let host = null; const up = () => (host ??= (async () => {
  const L = await lab({ host: fileURLToPath(new URL('./helpers/host-two-models.mjs', import.meta.url)) }), other = L.other = await startModel(async api => (api.goal ? api.call(...finish('stuck', 'the other model')) : api.say('OTHER ok'))), port = m => Number(new URL(m.url).port);
  L.env.STRATA_TEST_MODELS = JSON.stringify([{ id: 'one', port: port(L.model), apiModelId: 'scripted-model' }, { id: 'two', port: port(other), apiModelId: 'other-model' }]); return L.start();
})());
test.after(async () => { if (host) { const L = await host; await L.close(); await L.other.close(); } });
/** A chat whose first goal is done, and then a reply that runs until `free()`. */
async function typing(t, id, now) {
  const L = await up(), P = await L.open(id, { files }); L.play(new RegExp(`^${id}:`), [READ, write('a.txt', 1), finish()]); await P.send(`/goal ${id}: one\ncheck: node t.mjs 1`, now); assert.equal((await L.rests(id)).rows[0].state, 'reached'); await until(() => !P.live, 'the page is idle');
  let hold = true; t.after(() => { hold = false; L.talk = null; }); L.talk = async api => { await until(() => !hold || api.closed(), 'let go', 90_000); return api.say('TALK ok'); };
  const reply = P.send('SAY:x', now), turn = await until(async () => (await L.get('/api/chat/active')).turns.find(t => t.chatId === id && t.state === 'running'), 'the reply runs'), n = L.model.requests.length;
  return { L, P, async goal(words) { const r = await L.post('/api/chat/queue', { sessionId: id, requestId: turn.requestId, message: `/goal ${id}: ${words}` }); assert.match(JSON.stringify(r.body), /is set/); hold = false; await reply; await L.rests(id); const read = m => m.filter(r => r.raw.includes(words) && r.tools.includes('finish')).length; return { first: read(L.model.requests.slice(n)), other: read(L.other.requests) }; } };
}

test('a goal typed into a reply takes the local model that is chosen now, not the one that the reply began with', opt, async t => {
  const x = await typing(t, 'local', { remoteModel: null }); assert.equal((await x.L.post('/api/native/instances/two/default', {})).status, 200); t.after(() => x.L.post('/api/native/instances/one/default', {}));
  const got = await x.goal('LOCAL-WORDS'); assert.equal(got.first, 0); assert.ok(got.other > 0);
});

test('a goal typed into a reply takes the model that was picked in the chat since, without a message', opt, async t => {
  const x = await typing(t, 'saved'), { L } = x, remoteModel = { connectionId: (await L.post('/api/model-providers', { kind: 'custom', name: 'Private', baseUrl: L.other.url, protocol: 'openai-chat', apiKey: 'sk-two-0123456789', models: [{ id: 'private-model', name: 'Private', contextMax: 32768 }] })).body.connections.find(c => c.name === 'Private').id, modelId: 'private-model' };
  const at = new Date().toISOString(), saved = await fetch(L.base + '/api/chats/saved', { method: 'PUT', headers: { 'content-type': 'application/json', 'x-strata-client': 'ui', 'x-strata-window': 'w1', 'x-strata-library': '2' }, body: JSON.stringify({ id: 'saved', title: 'x', createdAt: at, updatedAt: at, messages: [], preferences: { remoteModel } }) }); assert.equal(saved.status, 200, await saved.text());
  const got = await x.goal('SAVED-WORDS'); assert.equal(got.first, 0); assert.ok(got.other > 0);
});

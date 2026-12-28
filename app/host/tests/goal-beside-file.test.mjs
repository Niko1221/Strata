// "/goal Sort the names in the attached file" with a numbered text file in the box: the lines of the file are no steps, and "/goal pause" beside one is a command. The real host, the real Harness,
// a played model; once with the goals of before and once with the new goal engine.
import test from 'node:test';
import assert from 'node:assert/strict';
import { HANG, lab, skip, sleep, until } from './helpers/goal-rig.mjs';

const FILE = '\n\nFile: names.txt\n\n1. Cara\n2. Adam\n3. Bea';
for (const on of ['', '1']) test(`the numbered lines of an attached file are no points of a goal, those that the person typed are (${on ? 'new engine' : 'as before'})`, { skip, timeout: 240_000 }, async () => {
  const L = await lab({ env: { STRATA_GOAL_ENGINE: on } }); L.talk = api => api.hang(); L.play(/./, [HANG]);
  try {
    await L.start();
    const go = async (id, words) => {
      const P = await L.open(id); void P.send(words + FILE, { words: words.length });
      const sent = await until(() => L.model.requests.find(x => x.tools.length && x.raw.includes('names.txt') && x.raw.includes(id)), 'the model is asked'); assert.match(sent.raw, /2\. Adam/, 'the model has the file');
      const steps = on ? (await L.goal(id)).open : (await L.get('/api/plan?sessionId=' + id)).plan?.steps.map(s => s.text) ?? [];
      await L.post(on ? '/api/goal/clear' : '/api/chat/stop', { chatId: id, sessionId: id }); return steps;
    };
    assert.deepEqual(await go('sort-them', '/goal Sort the names (sort-them) in the attached file'), on ? 1 : []);
    const P = await L.open('beside'), file = FILE + '\nCheck: node -e "process.exit(1)"', beside = words => Promise.race([P.send(words + file, { words: words.length }), sleep(30_000).then(() => ({ text: 'no answer' }))]);
    if (on) {
      const hung = L.hung; await P.send('/goal Do the first thing (beside)'); await until(() => L.hung > hung, 'it works');
      assert.match((await beside('/goal edit Sort the names (beside) in the attached file')).text, /^Changed\./, 'numbered lines of a file are not several goals');
      const card = await until(() => L.asked.find(a => /^Sort the names \(beside\)/.test(a.goal)), 'it goes on with the new words'); assert.match(card.rec.raw, /2\. Adam[^]*Check: node -e/, 'the file stands behind the words'); assert.match(card.rec.raw, /Check: none yet/, 'a line of the file is no check');
      await L.post('/api/goal/clear', { chatId: 'beside' });
    } else {
      assert.match((await beside('/goal pause')).text, /There is no goal in this chat yet/); assert.equal((await L.get('/api/goal?chatId=beside')).goal, null);
      void P.send('/goal Do the first thing (beside)'); await until(() => L.model.requests.find(x => x.tools.length && x.raw.includes('(beside)')), 'it works'); await L.post('/api/chat/stop', { sessionId: 'beside' }); await until(() => !P.live, 'it stopped');
      assert.match((await beside('/goal clear')).text, /The goal is cleared/); assert.equal((await L.get('/api/goal?chatId=beside')).goal, null);
    }
    assert.deepEqual(await go('read-first', '/goal For read-first: 1. read the attached file 2. sort the names'), on ? 2 : ['read the attached file', 'sort the names']);
  } finally { await L.close(); }
});

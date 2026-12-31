// Optional real browser coverage with an in-memory scheduler and no native folder dialog.
import test from 'node:test';
import assert from 'node:assert/strict';
import { once } from 'node:events';
import { createServer } from 'node:http';
import { fileURLToPath } from 'node:url';
import { createServer as createViteServer } from 'vite';
import { chromium } from 'playwright-core';
import { createTaskService } from '../server/tasks.mjs';

test('Back, lost acknowledgements, explicit retries and cancelled skill previews preserve user intent',
  { skip: !process.env.STRATA_TEST_CHROME && 'set STRATA_TEST_CHROME to run browser test' }, async t => {
    const vite = await createViteServer({
      root: fileURLToPath(new URL('..', import.meta.url)),
      server: { middlewareMode: true, hmr: false, ws: false, proxy: {} }, logLevel: 'error',
    });
    t.after(() => vite.close());
    const server = createServer(vite.middlewares).listen(0, '127.0.0.1');
    t.after(() => { server.close(); server.closeAllConnections(); });
    await once(server, 'listening');
    const browser = await chromium.launch({ executablePath: process.env.STRATA_TEST_CHROME });
    t.after(() => browser.close());
    const page = await browser.newPage();
    page.setDefaultTimeout(7500);
    // Vite injects its HMR client even when middleware mode has no HMR server.
    await page.routeWebSocket(/^ws:\/\/127\.0\.0\.1:\d+\/\?token=/, () => {});
    const errors = [], writes = [], requests = [];
    page.on('pageerror', e => errors.push(e.message));
    const tasks = createTaskService({ read: () => [], write() {} });
    const skill = { id: 'notes', name: 'Notes', description: 'Test skill', source: 'created',
      body: 'Review notes.', enabled: true, triggers: ['review notes'] };
    const preview = Promise.withResolvers();
    let dropRead = false;
    await page.route('**/api/**', async route => {
      const request = route.request(), path = new URL(request.url()).pathname;
      const respond = json => route.fulfill({ json });
      if (path === '/api/native') return respond({ available: true, jobs: [], defaultId: 'stale', instances: [
        { id: 'stale', status: 'ready', phase: 'unavailable' },
        { id: 'other', status: 'ready', phase: 'idle' },
      ] });
      if (path === '/api/tasks') {
        if (request.method() === 'GET') return dropRead ? route.abort() : respond({ tasks: tasks.list() });
        const saved = tasks.put(request.postDataJSON());
        requests.push(saved.id);
        dropRead = requests.length === 2;
        return requests.length < 3 ? route.abort() : respond(saved);
      }
      if (path === '/api/agent/pending') return respond({ chats: [] });
      if (path === '/api/skills') return respond([skill]);
      if (path === '/api/skills/preview') { await preview.promise; return respond({ token: 'late' }); }
      if (path === '/api/skills/notes') {
        writes.push(request.postDataJSON().enabled);
        if (writes.length === 2) return respond([null]); // malformed reply cannot replace the list
        skill.enabled = writes.at(-1);
        if (writes.length === 1) {
          // Simulate the event channel reporting the new value before PATCH fails.
          await page.evaluate(async list => (await import('/src/lib/store.ts')).setSkills(list), [skill]);
          return route.abort();
        }
        return respond([skill]);
      }
      return respond({});
    });
    const base = 'http://127.0.0.1:' + server.address().port + '/tests/fixtures/task-skills.html#/';
    const click = name => page.getByRole('button', { name, exact: true }).first().click();
    await page.goto(base + 'skills');
    await page.locator('.skill-row').waitFor();
    const native = page.waitForResponse(r => r.url().endsWith('/api/native'));
    await page.goto(base + 'tasks');
    await native;
    await page.locator('.board-actions').waitFor();
    await click('New task');
    const editor = page.locator('.task-editor');
    await editor.getByText('Load a model to draft with AI.').waitFor();
    const title = editor.locator('input').first();
    await title.fill('Draft');
    await editor.locator('textarea').fill('Review notes.');
    await page.goBack();
    await click('Keep editing');
    assert.equal(await title.inputValue(), 'Draft');
    await click('Choose schedule');
    const enabled = editor.getByRole('checkbox', {name:'Run on schedule'});
    const time = editor.locator('input[name=at]');
    await editor.locator('[name=enabled]:focus').waitFor();
    assert.equal(await time.count(), 0, 'paused tasks hide their timing fields');
    await enabled.check();
    await time.fill('13:47');
    await time.fill('');
    await click('Create and schedule');
    await editor.getByText('Choose a valid time.').waitFor();
    assert.equal(requests.length, 0, 'scheduled tasks need a valid time');
    await enabled.uncheck();
    await enabled.check();
    assert.equal(await time.inputValue(), '', 'incomplete timing survives toggles');
    await enabled.uncheck();
    await click('Save paused');
    await editor.waitFor({ state: 'hidden' });
    assert.equal(requests.length, 1, 'a successful read reconciles a lost response');
    assert.equal(tasks.list()[0].at, '13:47', 'paused save uses the last valid time');
    assert.equal(tasks.list()[0].enabled, false);
    await page.waitForURL(/view=schedule/);
    await click('New task');
    await title.fill('Another draft');
    await editor.locator('textarea').fill('Review other notes.');
    await click('Choose schedule');
    await click('Save paused');
    await editor.getByRole('button', { name: 'Try again' }).click();
    await editor.waitFor({ state: 'hidden' });
    assert.equal(requests.length, 3);
    assert.equal(requests[1], requests[2]);
    assert.equal(tasks.list().length, 2);

    await page.goto(base + 'skills');
    const example = page.locator('.skill-example summary');
    await example.focus();
    await page.keyboard.press('Enter');
    await page.getByText(/Try a message containing.*review notes/).waitFor();
    assert.deepEqual(writes, [], 'inspecting the example never changes the skill');
    assert.equal(await page.getByRole('dialog').count(), 0, 'example does not open the editor');
    const toggle = page.getByRole('switch');
    await toggle.click();
    await page.locator('.skill-row[aria-busy=false] [aria-checked=false]').waitFor();
    assert.equal(await page.locator('.skill-row .error-notice').count(), 0);
    assert.equal(await example.count(), 0, 'disabled skills do not suggest matching messages');
    await toggle.click();
    await click('Retry');
    await page.locator('.skill-row[aria-busy=false] [aria-checked=true]').waitFor();
    assert.deepEqual(writes, [false, true, true]);
    await click('Import…');
    const waiting = page.waitForRequest('**/api/skills/preview');
    await click('Choose folder');
    await waiting;
    await page.keyboard.press('Escape');
    await page.locator('.skill-import:focus').waitFor();
    preview.resolve();
    await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
    assert.equal(await page.getByRole('dialog').count(), 0);
    assert.deepEqual(errors, []);
  });

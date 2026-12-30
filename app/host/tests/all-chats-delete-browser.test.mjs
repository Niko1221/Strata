// #10857: a chat that is only listed under "View all chats" can be deleted there.
// Run with STRATA_TEST_CHROME set to a Chromium executable.
import test from 'node:test';
import assert from 'node:assert/strict';
import { once } from 'node:events';
import { createServer } from 'node:http';
import { fileURLToPath } from 'node:url';
import { createServer as createViteServer } from 'vite';
import { chromium } from 'playwright-core';

test('the chat search moves any chat it lists to the trash, and Restore brings it back', {skip: !process.env.STRATA_TEST_CHROME && 'set STRATA_TEST_CHROME to run browser test'}, async t => {
  const vite = await createViteServer({
    root: fileURLToPath(new URL('..', import.meta.url)),
    server: {middlewareMode: true, hmr: false, proxy: {}},
    logLevel: 'error',
  });
  t.after(() => vite.close());
  const server = createServer(vite.middlewares).listen(0, '127.0.0.1');
  t.after(() => { server.close(); server.closeAllConnections(); });
  await once(server, 'listening');
  const browser = await chromium.launch({executablePath: process.env.STRATA_TEST_CHROME, headless: true});
  t.after(() => browser.close());
  const page = await browser.newPage({viewport: {width: 1400, height: 900}});
  page.setDefaultTimeout(7500);
  const chats = Array.from({length: 25}, (_, i) => ({ id: `s${i}`, title: `Chat ${i}`, createdAt: '2026-12-01T00:00:00.000Z', updatedAt: new Date(Date.UTC(2026, 11, 25 - i)).toISOString(), messages: [], workspace: '', tokensIn: 0, tokensOut: 0 }));
  const trashed = [];
  await page.route('**/api/**', route => {
    const path = new URL(route.request().url()).pathname;
    if (path === '/api/workspaces') return route.fulfill({json: {id: 'root', name: 'Work', path: ''}});
    if (path !== '/api/chats/trash') return route.fulfill({status: 404, json: {}});
    const {sessionId, restore} = route.request().postDataJSON(); trashed.push(sessionId + (restore ? ' back' : ' away'));
    return route.fulfill({json: {rev: 1 + trashed.length, trashedAt: restore ? null : new Date().toISOString()}});
  });
  await page.addInitScript(rows => localStorage.setItem('strata.sessions.v1', JSON.stringify(rows)), chats);
  await page.goto(`http://127.0.0.1:${server.address().port}/tests/fixtures/all-chats.html`, {timeout: 60000});   // the first load compiles the app

  await page.getByRole('button', {name: 'View all chats'}).click();
  const all = page.getByRole('dialog', {name: 'Search chats'}), rows = all.locator('.recent-chat'), remove = all.getByRole('button', {name: 'Move to Trash', exact: true});
  await all.getByText('25 chats', {exact: true}).waitFor();
  assert.equal(await page.locator('button button').count(), 0);

  // An old chat, found by its name. The words stay in the box and the keyboard in it.
  const box = all.locator('input[type=search]'); await box.fill('Chat 24'); await page.waitForFunction(() => document.querySelectorAll('.recent-chat').length === 1);
  await remove.click();
  await page.waitForFunction(() => !document.querySelector('.recent-chat'));
  assert.deepEqual(trashed, ['s24 away']); assert.equal(await box.evaluate(el => el === document.activeElement), true);
  await box.fill(''); await all.getByText('24 chats', {exact: true}).waitFor(); assert.ok(await rows.count() > 1);
  assert.notEqual(await page.locator('output').textContent(), 's24', 'the open chat was the one');
  await all.getByRole('button', {name: 'Trash', exact: true}).click(); await all.getByText('1 chat', {exact: true}).waitFor();
  await all.getByRole('button', {name: 'Restore', exact: true}).click(); await all.getByText('Trash is empty').waitFor();
  await all.getByRole('button', {name: 'All', exact: true}).click(); await all.getByText('25 chats', {exact: true}).waitFor();
  assert.deepEqual(trashed, ['s24 away', 's24 back']);
  await page.keyboard.press('Escape');
  await all.waitFor({state: 'detached'});
});

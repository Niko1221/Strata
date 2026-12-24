// #10857: a chat that is only listed under "View all chats" can be deleted there.
// Run with STRATA_TEST_CHROME set to a Chromium executable.
import test from 'node:test';
import assert from 'node:assert/strict';
import { once } from 'node:events';
import { createServer } from 'node:http';
import { fileURLToPath } from 'node:url';
import { createServer as createViteServer } from 'vite';
import { chromium } from 'playwright-core';

test('the All chats dialog deletes any chat it lists', {skip: !process.env.STRATA_TEST_CHROME && 'set STRATA_TEST_CHROME to run browser test'}, async t => {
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
  const page = await browser.newPage({locale: 'en-US', viewport: {width: 1400, height: 900}});
  page.setDefaultTimeout(7500);
  await page.route('**/api/**', route => new URL(route.request().url()).pathname === '/api/workspaces'
    ? route.fulfill({json: {id: 'root', name: 'Work', path: ''}}) : route.fulfill({status: 404, json: {}}));
  await page.addInitScript(() => localStorage.setItem('strata.sessions.v1', JSON.stringify(Array.from({length: 25}, (_, i) => ({
    id: `s${i}`, title: `Chat ${i}`, createdAt: '2026-12-01T00:00:00.000Z', updatedAt: new Date(Date.UTC(2026, 11, 25 - i)).toISOString(), messages: [], workspace: '', tokensIn: 0, tokensOut: 0,
  })))));
  await page.goto(`http://127.0.0.1:${server.address().port}/tests/fixtures/all-chats.html`, {timeout: 60000});   // the first load compiles the app

  await page.getByRole('button', {name: 'View all chats'}).click();
  const all = page.getByRole('dialog', {name: 'All chats'}), confirm = page.getByRole('dialog', {name: 'Delete this chat?'});
  const remove = all.getByRole('button', {name: 'Delete Chat 24', exact: true});
  await remove.waitFor();
  assert.equal(await remove.count(), 1, 'an older chat has a delete button');
  assert.equal(await page.locator('button button').count(), 0);

  // Escape closes the question only, and the keyboard goes back to the row it came from.
  await remove.press('Enter');
  await confirm.getByRole('button', {name: 'Keep chat'}).waitFor();
  await page.waitForFunction(() => document.activeElement?.closest('[role="dialog"]')?.textContent.includes('Delete this chat?'));
  await page.keyboard.press('Escape');
  await confirm.waitFor({state: 'detached'});
  assert.equal(await remove.evaluate(el => el === document.activeElement), true);

  // A real click, so it fails if the question were behind the list.
  await remove.click();
  await confirm.getByRole('button', {name: 'Delete chat', exact: true}).click();
  await remove.waitFor({state: 'detached'});
  assert.equal(await all.locator('.recent-chat').count(), 24, 'only that chat is gone and the list stays open');
  assert.equal(await page.locator('output').textContent(), 's0', 'the open chat was deleted, so the newest one is open');
  await page.keyboard.press('Escape');
  await all.waitFor({state: 'detached'});
});

// Run against a local host with Muse configured and no model resident.
import assert from 'node:assert/strict';
import { chromium } from 'playwright-core';

const url = new URL(process.argv[2]);
assert.equal(url.hostname, '127.0.0.1');
const browser = await chromium.launch({ channel: process.env.STRATA_BROWSER_CHANNEL || 'msedge' });
try {
  const page = await browser.newPage();
  page.setDefaultTimeout(10000);
  const errors = [];
  page.on('pageerror', e => errors.push(e.message));
  await page.goto(url.href);
  const menu = page.locator('.floating-menu, [role="menu"]').filter({ has: page.getByRole('menuitemradio', {name:'API', exact:true}) }).last();
  await page.locator('.chat-model-picker').first().click();
  await menu.getByRole('menuitemradio', {name:/ローカルサーブ|Local server/i}).click();
  const muse = menu.getByRole('menuitem', { name: /Muse-Glimmer/ });
  await muse.waitFor({state:'visible'});
  assert.equal(await menu.locator('.model-picker-empty').count(), 0);
  await menu.getByRole('menuitemradio', {name:'API', exact:true}).click();
  assert.equal(await muse.count(), 0);
  await menu.getByRole('menuitemradio', {name:/ローカルサーブ|Local server/i}).click();
  await muse.click();
  await page.getByLabel(/Museのバージョン|Muse version/).first().waitFor();
  const load = page.getByRole('button', {name:/読み込んで常駐|Load for chat/});
  await load.waitFor();
  assert.ok(await load.isEnabled(), 'Load for chat disabled');
  // Opt in only on a dedicated host. Creates one new text-only chat.
  if (process.argv.includes('--chat')) {
    const state = async () => (await (await page.request.get(url.origin + '/api/muse/chat')).json()).resident;
    assert.equal(await state(), null);
    const started = page.waitForResponse(r => r.url().endsWith('/api/muse/chat') && r.request().method() === 'POST');
    await load.click();
    assert.ok((await started).ok());
    const models = page.url();
    let pid;
    try {
      await page.getByRole('button', {name:/チャットを開く|Open chat/}).and(page.locator(':enabled'))
        .or(page.locator('.native-choice [role="status"] .inline-error')).first().waitFor({timeout:420000});
      const ready = await state();
      assert.equal(ready.phase, 'ready');
      pid = ready.pid;
      assert.ok(Number.isSafeInteger(pid));
      await page.getByRole('button', {name:/チャットを開く|Open chat/}).click();
      await page.locator('.chat-model-picker').filter({hasText:/Muse-Glimmer/}).first().waitFor();
      const prompt = 'Reply with only the number: 19 + 23 =';
      await page.route('**/api/chat/stream', route => {
        const body = route.request().postDataJSON();
        return body.musePid === pid && body.message === prompt && !body.history.length ? route.continue() : route.abort();
      });
      const input = page.locator('.composer textarea:visible').first();
      await input.fill(prompt);
      const reply = page.waitForResponse(r => r.url().endsWith('/api/chat/stream'), {timeout:30000});
      await input.press('Enter');
      const response = await reply;
      assert.ok(response.ok());
      await response.finished();
      await page.getByText('42', {exact:true}).first().waitFor();
      const done = await state();
      assert.equal(done.pid, pid);
      assert.equal(done.turns, 1);
      console.log('PASS real Muse chat', done.key, done.last);
    } finally {
      const live = await state();
      if (live && (!pid || live.pid === pid)) {
        if (page.url() !== models) await page.goto(models);
        await page.getByRole('button', {name:/停止して解放|^Unload$/}).click();
        await load.waitFor({timeout:30000});
        assert.equal(await state(), null);
      }
    }
  }
  assert.deepEqual(errors, []);
  console.log('PASS Muse cold picker → GPU settings → Load for chat');
} finally {
  await browser.close();
}

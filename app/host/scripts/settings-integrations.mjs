/** Provider and tool settings against the disposable preview. Only synthetic writes. */
import assert from 'node:assert/strict';
import { chromium } from 'playwright-core';
import { requireChromium } from './browser.mjs';
const base = process.env.STRATA_SETTINGS_PREVIEW ?? 'http://127.0.0.1:5272';
assert.ok(/^http:\/\/127\.0\.0\.1:\d+$/.test(base));
assert.equal(
  (await (await fetch(base + '/api/native')).json()).instances[0]?.id,
  'onboarding-model',
  'Start the isolated preview first.',
);
const browser = await chromium.launch({ executablePath: requireChromium() });
const p = await browser.newPage({ viewport: { width: 1440, height: 920 }, reducedMotion: 'reduce' });
const errors = [],
  writes = [];
p.setDefaultTimeout(4500);
p.on('pageerror', e => errors.push(e.message));
const b = name => p.getByRole('button', { name, exact: true });
const choose = async (label, choice) => {
  await p.getByRole('combobox', { name: label, exact: true }).click();
  await p.getByRole('option', { name: choice, exact: true }).click();
};
const tab = name => p.getByRole('tab', { name, exact: true }).click();
const key = k => p.keyboard.press(k);
const wait = async () => await p.waitForTimeout(170);
const target = id => p.locator('[data-settings-target="' + id + '"]');
const checkWidths = async n => {
  await wait();
  for (const width of [320, 420]) {
    await p.setViewportSize({ width, height: 720 });
    await wait();
    const overflow = await p
      .locator('.settings-editor .dialog-body')
      .last()
      .evaluate(el => el.scrollWidth - el.clientWidth);
    if (overflow > 2) errors.push([n, width, overflow]);
  }
  await p.setViewportSize({ width: 1440, height: 920 });
  await wait();
};
const reject = (r, error) => r.fulfill({ status: 503, json: { error } });
const providers = await (await fetch(base + '/api/model-providers')).json();
const tools = await (await fetch(base + '/api/agent/tools')).json();
providers.connections = [];
let first = true;
await p.route('**/api/model-providers**', async r => {
  const req = r.request();
  if (req.method() !== 'GET') writes.push(req.url());
  if (req.url().endsWith('/discover'))
    return r.fulfill({ json: { models: Array.from({ length: 43 }, (_, i) => ({ id: 'm' + i, name: 'Sample ' + i })) } });
  if (req.method() === 'POST') {
    const { apiKey, ...saved } = req.postDataJSON();
    providers.connections = [{ ...saved, id: 'sample', apiKeySet: !!apiKey }];
  }
  if (req.method() === 'DELETE') providers.connections = [];
  return r.fulfill({ json: providers });
});
await p.route('**/api/agent/tools**', async r => {
  const req = r.request();
  if (req.method() !== 'GET') writes.push(req.url());
  if (req.method() === 'PUT') {
    const change = req.postDataJSON();
    if (change.search) {
      assert.deepEqual(change.search, { provider: 'exa', key: 'example' });
      if (first) {
        first = false;
        return reject(r, 'Unable to save.');
      }
      tools.search = { provider: 'exa', keySet: true };
    }
  }
  if (['POST', 'PATCH'].includes(req.method())) tools.custom = [{ ...req.postDataJSON(), id: 'sample', enabled: true }];
  if (req.method() === 'DELETE') tools.custom = [];
  return r.fulfill({ json: tools });
});
await p.addInitScript(() =>
  localStorage.setItem(
    'strata.prefs.v2',
    JSON.stringify({ language: 'en', theme: 'light', autoUpdateCheck: false, onboardingSeen: true }),
  ),
);
try {
  await p.goto(base + '/#/settings');
  await tab('Models');
  await b('Add model provider').click();
  await wait();
  await checkWidths('provider');
  await p.locator('.provider-dialog input[type=password]').fill('sample');
  assert.deepEqual(writes, []);
  await b('Fetch available models').click();
  await p.getByRole('searchbox', { name: 'Filter available models' }).fill('Sample 17');
  await p.locator('.provider-model-row input').first().check();
  await p.getByRole('searchbox', { name: 'Filter available models' }).focus();
  await key('Escape');
  assert.equal(await p.locator('.provider-model-row').count(), 24);
  await p.locator('.provider-options > summary').click();
  await p.getByLabel('Base URL', { exact: false }).first().fill('https://sample.invalid/v1');
  assert.ok(await b('Save connection').isDisabled());
  await b('Keep these model IDs').click();
  assert.ok(await b('Fetch available models').isDisabled());
  await p.locator('.provider-dialog input[type=password]').fill('new-sample');
  await b('Save connection').click();
  await p.locator('.provider-card').first().waitFor();
  assert.equal(providers.connections[0].models[0].id, 'm17');
  await b('Add model provider').click();
  await p.getByRole('radio', { name: 'Custom model API' }).click();
  await checkWidths('custom');
  assert.equal(await p.locator('.provider-editor .inline-error').count(), 0);
  await p.getByLabel('Display name', { exact: true }).fill('Sample');
  const url = p.locator('.provider-editor input[type=url]');
  await url.fill('https://sample.invalid/v1?query=value');
  await key('Tab');
  assert.equal(await url.getAttribute('aria-invalid'), 'true');
  assert.ok(await b('Fetch available models').isDisabled());
  await url.fill('http://127.0.0.1:1234/v1');
  assert.equal(await url.getAttribute('aria-invalid'), null);
  await p.getByLabel('Model ID', { exact: true }).fill('manual');
  await key('Enter');
  assert.ok(await p.locator('.provider-selected').isVisible());
  await p.locator('.provider-selected input[type=checkbox]').first().uncheck();
  await key('Escape');
  await wait();
  await b('Keep editing').click();
  await b('Save connection').click();
  await p.locator('.provider-dialog').waitFor({ state: 'hidden' });
  assert.equal(providers.connections[0].models[0].vision, false);
  await target('provider').click();
  await b('Remove connection').click();
  await wait();
  await p
    .getByRole('dialog', { name: /Remove Sample/ })
    .getByRole('button', { name: 'Remove connection' })
    .click();
  await p.locator('.provider-dialog').waitFor({ state: 'hidden' });
  assert.equal(providers.connections.length, 0);
  await tab('Tools');
  await target('web').waitFor();
  await target('web').click();
  await choose('Search provider', 'Exa (your own key)');
  assert.ok(await b('Save and switch').isDisabled());
  await p.getByLabel('Your key', { exact: false }).first().fill('example');
  assert.equal(tools.search.provider, 'builtin');
  await b('Save and switch').click();
  await p.locator('.settings-editor .error-notice').waitFor();
  assert.equal(tools.search.provider, 'builtin');
  await b('Save and switch').click();
  await p.locator('.settings-editor').waitFor({ state: 'hidden' });
  assert.equal(tools.search.provider, 'exa');
  await b('Add a tool').click();
  await checkWidths('tool');
  await p.getByLabel('Name', { exact: true }).fill('Test tool');
  await key('Escape');
  await wait();
  await b('Keep editing').click();
  assert.equal(await p.getByLabel('Name', { exact: true }).inputValue(), 'Test tool');
  await p.getByLabel('What it does', { exact: true }).fill('Test');
  await p.getByLabel('Instructions', { exact: true }).fill('Translate this.');
  await choose('How it works', 'Run a command');
  await p.getByLabel('Command to run', { exact: true }).fill('example');
  await key('Control+Enter');
  await p.locator('.settings-editor').waitFor({ state: 'hidden' });
  assert.equal(tools.custom[0].kind, 'command');
  assert.equal(tools.custom[0].instructions, undefined);
  await b('Edit Test tool').click();
  await choose('How it works', 'Connect a tool server (MCP)');
  await p.getByLabel('Web address or program').fill('https://tools.invalid');
  await b('Save tool').click();
  await p.locator('.settings-editor').waitFor({ state: 'hidden' });
  assert.equal(tools.custom[0].kind, 'server');
  await b('Remove Test tool').click();
  await p.getByRole('dialog', { name: 'Remove this tool?' }).getByRole('button', { name: 'Remove', exact: true }).click();
  await p.locator('.settings-tools .st-toggle[aria-label="Test tool"]').waitFor({ state: 'hidden' });
  assert.equal(tools.custom.length, 0);
  await p.getByText('Safety & advanced', { exact: true }).click();
  await target('blocked').fill('/example');
  await tab('Chat');
  await tab('Tools');
  assert.equal(await target('blocked').inputValue(), '/example');
  assert.deepEqual(errors, []);
  console.log(
    'Passed provider discovery, endpoint change, manual IDs, vision setting, staged provider/key failure and retry, custom tool edits, removal and draft retention.',
  );
} catch (e) {
  console.error(errors);
  throw e;
} finally {
  await browser.close();
}

import test from 'node:test';
import assert from 'node:assert/strict';
import { build } from 'esbuild';
import { chromium } from 'playwright-core';

test('cache controls read on demand and require keyboard confirmation for the reviewed version',
  { skip: !process.env.STRATA_TEST_CHROME && 'Requires Chrome' }, async t => {
  const bundle = await build({stdin:{loader:'tsx',resolveDir:process.cwd(),contents:`
    import {createRoot} from 'react-dom/client';
    import {ConversationCache} from './src/components/ConversationCache';
    createRoot(document.body).render(<ConversationCache model="test" running={false}/>);
  `},bundle:true,jsx:'automatic',write:false});
  const browser = await chromium.launch({executablePath:process.env.STRATA_TEST_CHROME,headless:true});
  t.after(() => browser.close());
  const page = await browser.newPage({ reducedMotion:'reduce' });
  page.setDefaultTimeout(7500);
  const actions = [], errors = [];
  let info = { location:'/cache', bytes:500, limitBytes:2**30, version:'reviewed',
    enabled:true, eligible:true, supported:null, activeBytes:null, busy:false, files:1 };
  page.on('pageerror', e => errors.push(e.message));
  await page.route('**/*', route => {
    const req = route.request();
    if (new URL(req.url()).pathname === '/') return route.fulfill({ contentType:'text/html', body:'<body></body>' });
    if (!req.url().endsWith('/api/native/models/test/conversation-cache')) return route.abort();
    const action = req.method() === 'GET' ? 'read' : req.postDataJSON();
    actions.push(action);
    if (action.mode === 'clear') info = {...info,bytes:0,files:0};
    return route.fulfill({json:info});
  });
  await page.goto('http://127.0.0.1/');
  await page.addScriptTag({ content:bundle.outputFiles[0].text });
  const button = name => page.getByRole('button',{name,exact:true});
  const summary = page.locator('summary');
  await summary.waitFor();
  assert.deepEqual(actions, []);
  await summary.press('Enter');
  await button('Clear saved cache').press('Enter');
  await button('Cancel').press('Space');
  assert.deepEqual(actions,['read']);
  await button('Clear saved cache').click();
  await button('Cancel').waitFor();
  await button('Clear saved cache').press('Enter');
  await page.getByText('Saved cache cleared. Your conversations are unchanged.').waitFor();
  assert.deepEqual(actions,['read',{mode:'clear',version:'reviewed'}]);
  assert.ok(await summary.evaluate(el => document.activeElement === el));
  assert.ok(await button('Clear saved cache').isDisabled());
  info = {...info, busy:true, supported:true, activeBytes:0, files:1};
  await button('Refresh').click();
  await page.getByText('Saved cache is inactive for this run.').waitFor();
  assert.ok(await page.getByRole('checkbox').isDisabled());
  assert.ok(await button('Clear saved cache').isDisabled());
  info = {...info, busy:false, overridden:true, enabled:false, supported:null, activeBytes:null};
  await button('Refresh').click();
  await page.getByText('Disabled by the environment.').waitFor();
  assert.ok(await page.getByRole('checkbox').isDisabled());
  assert.ok(await button('Clear saved cache').isEnabled());
  assert.deepEqual(errors,[]);
});

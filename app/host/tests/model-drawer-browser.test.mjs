// The drawer should keep temporary edits per build and serialize only effective choices.
import test from 'node:test';
import assert from 'node:assert/strict';
import { once } from 'node:events';
import { readFileSync } from 'node:fs';
import { createServer } from 'node:http';
import { fileURLToPath } from 'node:url';
import { createServer as createViteServer } from 'vite';
import { chromium } from 'playwright-core';

test('Run settings keeps quant edits isolated, guards JSON and only requests the displayed drafter',
  { skip: !process.env.STRATA_TEST_CHROME && 'set STRATA_TEST_CHROME for browser tests' }, async t => {
  const vite = await createViteServer({ root:fileURLToPath(new URL('..', import.meta.url)), logLevel:'error',
    server:{middlewareMode:true, hmr:false, ws:false, proxy:{}} });
  t.after(() => vite.close());
  const server = createServer(vite.middlewares).listen(0, '127.0.0.1');
  t.after(() => { server.close(); server.closeAllConnections(); });
  await once(server, 'listening');
  const browser = await chromium.launch({executablePath:process.env.STRATA_TEST_CHROME});
  t.after(() => browser.close());
  const page = await browser.newPage({viewport:{width:1400,height:840}});
  await page.routeWebSocket(/^ws:\/\/127\.0\.0\.1:\d+\/\?token=/, () => {});
  page.setDefaultTimeout(7500);
  const errors = [], writes = [];
  page.on('pageerror', e => errors.push(e.message));
  const native = JSON.parse(readFileSync(new URL('./fixtures/ui-preview-native.json', import.meta.url), 'utf8'));
  const q4 = {id:'qwen4-35b-a3b-compact', model:'Compact', installed:true, offered:true, fit_gb:18, download_gb:38,
    qwen4:{build:'Compact', backend:'cuda', engine_exists:true, mode:'resident', dflash2_ready:true, ple:'Q8', kv:'int8',context:131072, vram_need_gib:18,ram_need_gib:13}};
  const flash = native.catalog.families[0].sizes[0];
  Object.assign(flash, {installed:true,on_this_pc:'fits'});
  native.catalog.families.push({family:'qwen4-35b-a3b',title:'Qwen4-35B-A3B',images:true,sizes:[q4]});
  native.hardware = {ram_gb:128,gpus:[{name:'RTX 4090',vendor:'nvidia',vram_gb:24,usable:true,index:0}]};
  native.capabilities.dflash2 = true;
  function select(version, context) {
    native.defaultId = 'running';
    native.installed = {models:[{model:version.id,model_name:version.id,config:version.id+'.json',ready:true,context,kv:'int8',images:'off',visionPrepared:false,lingMtp:'auto',q4Loop:'off'}]};
    native.instances = [{id:'running',status:'ready',phase:'idle',loadedAt:'first',label:version.id,
      apiModelId:version.id,model:version.id,context,vision:false,gpus:[0]}];
  }
  await page.route('**/api/**', route => {
    const req = route.request(), path = new URL(req.url()).pathname;
    const respond = json => route.fulfill({ json });
    if (path === '/api/native') return respond(native);
    if (path.endsWith('/settings') && path.startsWith('/api/native/models/')) return respond({values:{parallel:1},mcp:{}});
    if (path === '/api/native/plan' || path === '/api/native/operations') {
      const body = req.postDataJSON();
      writes.push(body);
      if (path.endsWith('/plan')) return respond({plan:{model:body.model,family:body.family,download_gb:0}});
      return route.fulfill({status:409,json:{error:'Fixture intercepted the operation'}});
    }
    if (path === '/api/workspaces') return respond({workspaces:[]});
    if (path === '/api/chats') return respond({chats:[]});
    if (path === '/api/setup') return respond({complete:true,app:{version:'0.2.35'}});
    if (path === '/api/engine') return respond({engine:{version:'0.2.35'},beginner:{},expert:[]});
    if (path === '/api/events') return route.fulfill({contentType:'text/event-stream',body:'data: {}\n\n'});
    if (path === '/api/skills') return respond([]);
    if (path === '/api/models') return respond({variants:[],families:[]});
    if (path === '/api/chat/active') return respond({turns:[]});
    if (path === '/api/agent/pending') return respond({chats:[]});
    if (path === '/api/monitor' || path === '/api/hardware') return respond(null);
    return respond({});
  });
  const button = name => page.getByRole('button',{name,exact:true});
  const selectBox = name => page.getByRole('combobox',{name,exact:true});
  const pick = async (label, text) => {
    await selectBox(label).click();
    await page.getByRole('option',{name:text,exact:true}).click();
  };
  const open = async () => page.getByRole('button',{name:/^Configure/}).first().click();
  const version = async name => {
    await page.locator('[aria-label^="Model version"]').click();
    await page.getByText(/All \d+ versions/).click();
    await page.getByText(name,{exact:true}).first().click();
  };
  select(flash,32768);
  native.instances.push({...native.instances[0],id:'second',model:'other',phase:'unavailable',label:'Second model'});
  await page.goto('http://127.0.0.1:'+server.address().port+'/#/models');
  // Readiness includes a cold Vite transform. Keep the action timeout below.
  await page.getByRole('button',{name:/^Configure/}).first().waitFor({timeout:20000});
  await open();
  assert.match(await selectBox('Conversation context').innerText(),/32K/);
  await pick('Drafting','Off');
  await version('IQ1_M');
  assert.match(await selectBox('Drafting').innerText(),/Auto/);
  await version('Q2_0');
  assert.match(await selectBox('Drafting').innerText(),/Off/);
  assert.match(await selectBox('Conversation context').innerText(),/32K/);
  await button('Revert changes').click();
  assert.match(await selectBox('Drafting').innerText(),/Auto/);
  assert.deepEqual(writes,[]);
  await button('Expert mode').click();
  await page.getByRole('switch',{name:'Run multiple models'}).click();
  assert.ok(await button('Use in chat').isDisabled());
  assert.ok(await page.getByRole('dialog').getByText('Waiting for the local model to reconnect.').isVisible());
  await button('Engine settings').click();
  await page.getByRole('tab',{name:'JSON'}).click();
  const editor = page.getByRole('textbox',{name:'Native configuration JSON'});
  for (const edit of ['{"parallel":2}','{']) {
    await editor.selectText();
    await page.keyboard.insertText(edit);
    await page.keyboard.press('Escape');
    await button('Keep editing').click();
    assert.equal(await editor.inputValue(),edit);
  }
  select(q4,131072);
  for (const method of ['DFlash2','MTP']) {
    await page.reload();
    await open();
    await pick('Drafting',method);
    await pick('Loop (2 steps)','On');
    assert.match(await selectBox('Drafting').innerText(),/Off/);
    await pick('Loop (2 steps)','Off');
    assert.match(await selectBox('Drafting').innerText(),new RegExp(method));
    await pick('Loop (2 steps)','On');
    await button('Review files').click();
    assert.equal(await page.getByRole('checkbox',{name:'Load when finished'}).isChecked(),false);
    await Promise.all([page.waitForResponse(r => r.url().endsWith('/api/native/operations')),button('Prepare locally').click()]);
    assert.equal(writes.length,3);
    for (const request of writes.splice(0)) {
      const args = request.args ?? request;
      assert.equal(args.loop,'on');
      assert.equal(args.mtp,'off');
      assert.equal(args.drafting,undefined);
    }
  }
  // A Mac .strata tier supports MTP together with Loop.
  q4.qwen4.backend = 'metal';
  native.hardware = {ram_gb:64,gpus:[{name:'Apple GPU',vendor:'apple',index:0,unified_gb:64,vram_gb:64,usable:true}]};
  await page.reload();
  await open();
  await pick('Drafting','MTP');
  await pick('Loop (2 steps)','On');
  assert.match(await selectBox('Drafting').innerText(),/MTP/);
  assert.ok(await selectBox('Drafting').isEnabled());
  await button('Review files').click();
  await Promise.all([page.waitForResponse(r => r.url().endsWith('/api/native/operations')),button('Prepare locally').click()]);
  assert.equal(writes.length,3);
  assert.equal(writes[0].mtp,'on');
  assert.equal(writes[2].args.mtp,'on');
  assert.equal(writes[2].args.loadAfter,false);
  assert.deepEqual(errors,[]);
});

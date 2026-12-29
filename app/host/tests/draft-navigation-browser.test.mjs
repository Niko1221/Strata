import test from 'node:test';
import assert from 'node:assert/strict';
import { once } from 'node:events';
import { createServer } from 'node:http';
import { fileURLToPath } from 'node:url';
import { createServer as createViteServer } from 'vite';
import { chromium } from 'playwright-core';

const options = { skip: !process.env.STRATA_TEST_CHROME && 'set STRATA_TEST_CHROME to run browser test' };

async function openLibrary(t, ready = false) {
  const vite = await createViteServer({
    root: fileURLToPath(new URL('..', import.meta.url)), logLevel: 'error',
    server: { middlewareMode: true, hmr: false, ws: false, proxy: {} },
  });
  t.after(() => vite.close());
  const server = createServer(vite.middlewares).listen(0, '127.0.0.1');
  t.after(() => { server.close(); server.closeAllConnections(); });
  await once(server, 'listening');
  const browser = await chromium.launch({ executablePath: process.env.STRATA_TEST_CHROME });
  t.after(() => browser.close());
  const page = await browser.newPage({ viewport: { width:1280, height:820 } });
  page.setDefaultTimeout(7500);
  // Vite injects its HMR client even when middleware mode has no HMR server.
  await page.routeWebSocket(/^ws:\/\/127\.0\.0\.1:\d+\/\?token=/, () => {});
  const errors = [], searches = [];
  page.on('pageerror', e => errors.push(e.message));
  const now = new Date().toISOString();
  const chats = ['Alpha', 'Bravo'].map(title => ({
    title, id:title.toLowerCase(), createdAt:now, updatedAt:now, tokensIn:0, tokensOut:0,
    messages:[{role:'user', content:'Question', id:'m1', at:now},{role:'assistant',content:'Done',id:'m2',at:now}],
  }));
  await page.route('**/api/**', route => {
    const req = route.request(), path = new URL(req.url()).pathname;
    const respond = json => route.fulfill({ json });
    if (path === '/api/chats') return respond({incremental:true,chats:chats.map(({messages,...meta})=>({
      ...meta,rev:1,summary:{...meta,messageCount:messages.length,photoIds:[]},
    }))});
    if (path === '/api/chats/search') {
      searches.push(req.postDataJSON().term);
      return respond({matches:[]});
    }
    if (path.startsWith('/api/chats/')) return respond(req.method()==='GET' ?
      {session:chats.find(c=>c.id===path.split('/').pop()),rev:1}:{rev:2});
    if (path === '/api/workspaces') return respond({workspaces:[]});
    if (path === '/api/setup') return respond({complete:true,app:{version:'0.2.35'}});
    if (path === '/api/engine') return respond({engine:{version:'0.2.35'},beginner:{},expert:[]});
    if (path === '/api/events') return route.fulfill({ contentType:'text/event-stream', body:'data: {}\n\n' });
    if (path === '/api/skills') return respond([]);
    if (path === '/api/native') return respond({available:true,installed:{models:[]},catalog:{families:[]},jobs:[],
      defaultId:ready?'mock':undefined, instances:ready?[{id:'mock',status:'ready',model:'test',label:'Test',gpus:[0]}]:[]});
    if (path === '/api/models') return respond({variants:[],families:[]});
    if (path === '/api/chat/active') return respond({turns:[]});
    if (path === '/api/agent/pending') return respond({chats:[]});
    if (path === '/api/monitor' || path === '/api/hardware') return respond(null);
    return respond({});
  });
  await page.addInitScript(()=>sessionStorage.setItem('strata.chat-draft.bravo','Private cobalt note'));
  const button = name => page.getByRole('button',{name,exact:true});
  await page.goto('http://127.0.0.1:'+server.address().port+'/');
  // The cold Vite transform and the initial library fetch precede interaction.
  // Wait for this fixture's actual data, retaining the 7.5 s UI action budget.
  await page.getByRole('link',{name:/Bravo/}).first().waitFor({timeout:20000});
  return { page, button, errors, searches, chats };
}

test('refreshing a selected search excerpt cannot redirect Enter to a different chat', options, async t => {
  const { page, button, errors, chats } = await openLibrary(t);
  let rev = 1;
  const gate = Promise.withResolvers();
  await page.route('**/api/chats/search', async route => {
    const current = rev;
    if (current === 2) await gate.promise;
    await route.fulfill({ json: { matches: [{ id:'bravo', rev:current, messageId:'m1', excerpt:'alpha note ' + current }] } });
  });
  await button('Search chats').click();
  const search = page.getByRole('combobox', { name:'Search all chats' });
  await search.fill('alpha');
  await page.getByText('alpha note 1').waitFor();
  await search.press('ArrowDown');
  await page.getByRole('option', { name:/Bravo/, selected:true }).waitFor();
  rev = 2;
  await page.route('**/api/chats', route => route.fulfill({ json: {
    incremental:true, chats:chats.map(({messages,...meta}) => ({
      ...meta, rev:meta.id === 'bravo' ? rev : 1, summary:{...meta, messageCount:messages.length, photoIds:[]},
    })),
  }}));
  const refreshing = page.waitForRequest('**/api/chats/search');
  await page.evaluate(async () => (await import('/src/lib/store.ts')).loadChatsFromHost());
  await refreshing;
  try {
    await page.getByRole('option', { name:/Alpha/ }).waitFor();
    assert.equal(await search.getAttribute('aria-activedescendant'), null);
    await search.press('Enter');
    assert.equal(await search.isVisible(), true);
  } finally { gate.resolve(); }
  await page.getByText('alpha note 2').waitFor();
  await page.getByRole('option', { name:/Bravo/, selected:true }).waitFor();
  assert.equal(await search.evaluate(el => el === document.activeElement), true);
  assert.deepEqual(errors, []);
});

test('compact resize closes menus and draft search remains entirely local', options, async t => {
  const { page, button, errors, searches } = await openLibrary(t);
  await button('More').click();
  await page.getByRole('menuitem',{name:'Skills'}).waitFor();
  await page.setViewportSize({width:1279,height:820});
  await page.getByRole('menu').waitFor({state:'hidden'});
  await page.locator('.sidebar-opener button:focus').waitFor();
  await page.emulateMedia({ reducedMotion:'reduce' });
  await page.keyboard.press('Enter');
  await button('More').click();
  await page.getByRole('menuitem',{name:'Skills'}).waitFor();
  // Let the surface's 80 ms background-window focus fallback fire while
  // the user is still reading the menu. It must not move focus to the logo.
  await page.waitForTimeout(140);
  assert.equal(await page.locator('[role="menuitem"]:focus').count(),1);
  await page.setViewportSize({width:1280,height:820});
  await page.getByRole('menu').waitFor({state:'hidden'});
  await page.locator('.nav__more:focus').waitFor();
  for (const height of [759,760]) {
    await page.keyboard.press('Enter');
    await page.getByRole('menuitem',{name:'Skills'}).waitFor();
    await page.setViewportSize({width:1280,height});
    await page.getByRole('menu').waitFor({state:'hidden'});
    await page.locator('.nav__more:focus').waitFor();
  }
  await button('Hide sidebar').click();
  await page.locator('.sidebar-opener button:focus').waitFor();
  await page.keyboard.press('Enter');
  await page.locator('.nav__collapse:focus').waitFor();
  const marks = page.getByRole('img',{name:'Unsent draft'});
  await marks.first().waitFor();
  await button('Search chats').click();
  await button('Drafts').click();
  const search = page.getByRole('combobox',{name:'Search all chats'});
  await search.fill('cobalt');
  await page.getByRole('option',{name:/Bravo/}).waitFor();
  assert.equal(await page.getByRole('option').count(),1);
  assert.doesNotMatch(await page.getByRole('option').innerText(),/cobalt/i);
  await button('All').click();
  assert.equal(await search.inputValue(),'');
  // A normal search reaches the server, an unsent draft search never does.
  const posted = page.waitForRequest('**/api/chats/search');
  await search.fill('work');
  await posted;
  await button('Drafts').click();
  await search.fill('cobalt');
  await page.keyboard.press('Enter');
  const composer = page.getByRole('textbox',{name:'Message Strata'});
  await page.locator('.main textarea:focus').waitFor();
  assert.equal(await composer.inputValue(),'Private cobalt note');
  await button('Bravo · Return to search').click();
  assert.equal(await search.inputValue(),'cobalt');
  assert.equal(await button('Drafts').getAttribute('aria-pressed'),'true');
  await search.press('Escape');
  await search.waitFor({state:'hidden'});
  await composer.fill('');
  await marks.first().waitFor({state:'hidden'});
  await composer.fill('Draft in progress');
  await marks.first().waitFor();
  assert.equal(await marks.count(),1);
  assert.deepEqual(searches,['work']);
  assert.deepEqual(errors,[]);
});

test('opening a summary preserves inline previews, exclusions and duplicate attachment identity', options, async t => {
  const { page, button, errors } = await openLibrary(t);
  await page.setViewportSize({width:1860,height:1010});
  await page.getByRole('link',{name:/Bravo/}).first().click();
  const composer = page.getByRole('textbox',{name:'Message Strata'});
  await page.waitForFunction(()=>document.querySelector('.main textarea')?.value === 'Private cobalt note');
  await composer.fill('');
  const marks = page.getByRole('img',{name:'Unsent draft'});
  await marks.first().waitFor({state:'hidden'});
  const input = page.locator('input[type="file"][multiple][accept]').first();
  const csv = item => ({name:'Rates.csv',mimeType:'text/csv',buffer:Buffer.from('Item,Cost\n'+item+',20')});
  const photo = {name:'Proof.png',mimeType:'image/png',buffer:Buffer.from(
    'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+sR6gAAAAASUVORK5CYII=','base64')};
  const unsupported = name => ({name,mimeType:'application/octet-stream',buffer:Buffer.from('dummy')});
  await input.setInputFiles([csv('Pink'),csv('Blue'),photo,unsupported('Info.docx'),unsupported('Book.xlsx')]);
  await button('2 attached · Review 3 excluded').press('Enter');
  assert.equal(await page.locator('.artifact-kind-badge').count(),0);
  assert.match(await page.locator('.draft-files').innerText(),/Formulas and other sheets/);
  assert.match(await page.locator('.draft-files').innerText(),/Export a PDF/);
  await marks.first().waitFor();
  await button('Preview').click();
  await page.getByText('Preview only · Not sent',{exact:true}).waitFor();
  await button('Files in this chat · 3 · 2 attached · 1 preview only').waitFor();
  // Loading a summary temporarily unmounts the split. A wide window must
  // still let the user edit attachments alongside the active preview.
  assert.equal(await page.getByRole('dialog').count(),0);
  const tab = page.locator('.artifact-tab__select[aria-selected="true"]');
  await page.getByRole('button',{name:/Preview 2 · Rates.csv/}).click();
  await page.getByText('Blue',{exact:true}).first().waitFor();
  assert.equal(await tab.innerText(),'2 · Rates.csv');
  await button('Remove 1 · Rates.csv').press('Enter');
  await button('Remove Rates.csv').waitFor();
  await input.setInputFiles([csv('Gold')]);
  await page.getByRole('button',{name:/Preview 2 · Rates.csv/}).waitFor();
  assert.equal(await tab.innerText(),'1 · Rates.csv');
  assert.match(await page.locator('#artifact-content').innerText(),/Blue/);
  await page.getByRole('button',{name:/Preview 2 · Rates.csv/}).click();
  await page.getByText('Gold',{exact:true}).first().waitFor();
  await button('Remove 2 · Rates.csv').press('Enter');
  await button('Remove Rates.csv').press('Enter');
  await marks.first().waitFor({state:'hidden'});
  assert.deepEqual(errors,[]);
});

test('a rejected first question stays in its own composer and Retry save retains focus without inference', options, async t => {
  const { page, button, errors } = await openLibrary(t, true);
  let denied = true, attempts = 0, streams = 0, rev = 0;
  await page.route('**/api/chats/*', route => {
    if (route.request().method() !== 'PUT') return route.fallback();
    attempts++;
    return denied ? route.fulfill({ status:507, json:{code:'disk-full',error:'Disk full'} })
      : route.fulfill({ json:{ rev:++rev } });
  });
  await page.route('**/api/chat/stream', route => {
    streams++;
    return route.fulfill({ body:'{"type":"done"}\n' });
  });
  const box = page.getByRole('textbox',{name:'Message Strata'});
  await button('More').waitFor();
  await box.fill('Plan the morning meeting');
  await box.press('Enter');
  const retry = button('Retry save');
  await retry.waitFor();
  assert.equal(await box.inputValue(), 'Plan the morning meeting');
  await retry.press('Enter');
  await page.getByText('Still unable to save.').waitFor();
  assert.ok(attempts >= 2);
  assert.equal(await page.locator('.st-toast:visible').count(), 0);
  denied = false;
  await retry.press('Enter');
  await button('Review draft').waitFor();
  assert.equal(await button('Review draft').evaluate(el => el === document.activeElement), true);
  assert.equal(streams, 0);
  await page.keyboard.press('Enter');
  await box.evaluate(el => { if (el !== document.activeElement) throw Error('Composer lost focus'); });
  await box.press('Enter');
  await t.waitFor(() => assert.equal(streams, 1));
  assert.deepEqual(errors, []);
});

test('a chat link hands off the editor before the next paste, including compact navigation', options, async t => {
  const { page, button, errors } = await openLibrary(t, true);
  const link = name => page.locator('.navsession').filter({ hasText:name }).first();
  const box = page.getByRole('textbox',{name:'Message Strata'});
  await link('Bravo').click();
  await page.waitForFunction(()=>document.querySelector('.main textarea')?.value==='Private cobalt note');
  await link('Alpha').click();
  await page.waitForFunction(()=>document.querySelector('.main textarea')?.value==='');
  await box.fill('Keep this in Alpha');
  // No wait for hashchange or a paint. Read the editor at the end of the click
  // task, before the next input can be delivered to an outdated owner.
  const owner = await link('Bravo').evaluate(async a=>{
    a.click();
    await Promise.resolve();
    return document.querySelector('.main textarea')?.value;
  });
  assert.equal(owner,'Private cobalt note');
  await box.press('End');
  await page.keyboard.insertText(' pasted');
  await link('Alpha').click();
  assert.equal(await box.inputValue(),'Keep this in Alpha');
  await page.setViewportSize({width:1060,height:760});
  await button('Show sidebar').click();
  await link('Bravo').click();
  await page.locator('.main textarea:focus').waitFor();
  await page.keyboard.press('End');
  await page.keyboard.type(' with spaces');
  assert.equal(await box.inputValue(),'Private cobalt note pasted with spaces');
  await page.goBack();
  await page.waitForFunction(()=>document.querySelector('.main textarea')?.value==='Keep this in Alpha');
  assert.deepEqual(errors,[]);
});

test('reloading twice keeps a missing file visible until a deliberate keyboard send', options, async t => {
  const { page, button, errors } = await openLibrary(t, true);
  const box = page.getByRole('textbox',{name:'Message Strata'});
  const calls = [];
  await page.route('**/api/chat/stream', route => {
    calls.push(route.request().postDataJSON());
    return route.fulfill({ body:'{"type":"done"}\n' });
  });
  await page.locator('.navsession').filter({ hasText:'Alpha' }).first().click();
  await box.fill('Translate the attached clause');
  await page.locator('input[type="file"][multiple][accept]').first().setInputFiles({
    name:'terms.txt', mimeType:'text/plain', buffer:Buffer.from('Contract clause'),
  });
  await button('Remove terms.txt').waitFor();
  for (let i=0; i<2; i++) {
    await page.reload();
    await button('Add files again').waitFor();
    assert.equal(await box.inputValue(),'Translate the attached clause');
    assert.equal(await page.evaluate(()=>sessionStorage.getItem('strata.unsent-files.alpha')),'1');
  }
  await box.press('Enter');
  await page.locator('.draft-files__reattach:focus').waitFor();
  await button('Send').click();
  assert.equal(await button('Add files again').evaluate(el=>el === document.activeElement),true);
  assert.equal(calls.length,0);
  await page.keyboard.press('Tab');
  assert.equal(await button('Send without files').evaluate(el=>el === document.activeElement),true);
  await page.keyboard.press('Enter');
  await t.waitFor(() => assert.equal(calls.length,1));
  assert.equal(calls[0].message,'Translate the attached clause');
  assert.equal(await page.evaluate(()=>sessionStorage.getItem('strata.unsent-files.alpha')),null);
  assert.deepEqual(errors,[]);
});

test('a stale running plan never announces a live step in the composer', options, async t => {
  const { page, errors } = await openLibrary(t, true);
  const plan = {id:'plan', title:'Transit review', state:'running', source:'goal', updatedAt:new Date().toISOString(),
    steps:[{id:'one', text:'Check service updates', state:'running'}]};
  await page.route('**/api/plan?**', r=>r.fulfill({json:{plan}}));
  await page.locator('.navsession').filter({hasText:'Bravo'}).first().click();
  const toggle = page.locator('.plan-dock__toggle');
  await toggle.filter({hasText:'No active run'}).click();
  const steps = page.locator('.plan-dock__body');
  await steps.getByText('Last reported step',{exact:true}).waitFor();
  assert.equal(await steps.locator('[aria-current=step]').count(),0);
  assert.doesNotMatch(await steps.textContent(), /working on it/);
  await page.keyboard.press('Escape');
  await toggle.evaluate(el=>{ if (el !== document.activeElement) throw Error('Plan lost focus'); });
  assert.deepEqual(errors,[]);
});

test('replacing one of two lost attachments keeps the second warning and recovers duplicate names', options, async t => {
  const { page, button, errors } = await openLibrary(t, true);
  await page.locator('.navsession').filter({ hasText:'Bravo' }).first().click();
  const csv = cost => ({name:'rates.csv',mimeType:'text/csv',buffer:Buffer.from('Region,Cost\nWest,'+cost+'\nEast,400')});
  await page.locator('input[type="file"][multiple][accept]').first().setInputFiles([csv(100),csv(200)]);
  await button('Remove 2 · rates.csv').waitFor();
  await page.reload();
  await page.getByText('2 files were not restored.').waitFor();
  for (const cost of [100,200]) {
    const next = page.waitForEvent('filechooser');
    await button('Add files again').click();
    await (await next).setFiles([csv(cost)]);
    if (cost === 100) {
      await page.getByText('1 file was not restored.').waitFor();
      await button('Send with current files').waitFor();
    }
  }
  await button('Remove 2 · rates.csv').waitFor();
  // File rows appear during reading. A missing file is replaced only once
  // its read succeeds, never on the filechooser event itself.
  await button('Send with current files').waitFor({state:'detached'});
  assert.equal(await button('Send with current files').count(),0);
  await page.getByRole('button',{name:/Preview 2 · rates.csv/}).click();
  await page.getByPlaceholder('Filter rows…').fill('West');
  await page.getByText('Sending includes all rows.').waitFor();
  const sent = page.waitForRequest('**/api/chat/stream');
  await page.route('**/api/chat/stream',r=>r.fulfill({body:'{"type":"done"}\n'}));
  const box = page.getByRole('textbox',{name:'Message Strata'});
  const instruction = 'Compare the two regional rates.';
  await box.fill(instruction);
  await box.press('Enter');
  const body=(await sent).postDataJSON().message;
  const files = [100,200].map((cost,index)=>'File: '+(index+1)+' · rates.csv\n\n'+csv(cost).buffer.toString());
  assert.equal(body,[...files,instruction].join('\n\n'));
  await button('Preview 1 · rates.csv').waitFor();
  await button('Preview 2 · rates.csv').waitFor();
  assert.equal(await page.getByText('Sending includes all rows.').count(),0);
  await button('Rewind to here').last().click();
  await button('Remove 1 · rates.csv').waitFor();
  await button('Remove 2 · rates.csv').waitFor();
  assert.equal(await box.inputValue(),instruction);
  await button('Remove 1 · rates.csv').click();
  await button('Remove rates.csv').waitFor();
  const next = page.waitForRequest('**/api/chat/stream');
  await box.press('Enter');
  assert.equal((await next).postDataJSON().message,'File: rates.csv\n\n'+csv(200).buffer.toString()+'\n\n'+instruction);
  assert.deepEqual(errors,[]);
});

for (const partial of [false, true]) test(partial
  ? 'a partial API reply keeps its warning through discovery, reload and a linked retry'
  : 'a configured API model is selected until confirmed and Reconnect only lists models', options, async t => {
  const { page, button, errors } = await openLibrary(t);
  const remoteModel = {connectionId:'test-api',modelId:'local'};
  const connection = {id:'test-api',kind:'custom',name:'Local server',baseUrl:'http://127.0.0.1:1234/v1',
    protocol:'openai-chat',apiKeySet:false,models:[{id:'local',name:'Example'}]};
  const body = {id:'alpha',title:'Alpha',messages:[],preferences:{remoteModel},createdAt:new Date().toISOString()};
  let revision=1, checks=0;
  const requests = [];
  await page.route('**/api/model-providers', r=>r.fulfill({json:{catalog:[],connections:[connection]}}));
  await page.route('**/api/model-providers/discover', r=>{
    assert.equal(r.request().postDataJSON().id,'test-api');
    assert.equal('message' in r.request().postDataJSON(),false);
    checks++;
    return r.fulfill({json:{models:checks === 1 ? [] : connection.models}});
  });
  await page.route('**/api/chats/alpha',r=>{
    if (r.request().method()==='PUT') {
      const sent=r.request().postDataJSON();
      // Only the end of a chat is sent when the rest is saved already: from which message on, and those.
      if (sent.from !== undefined) Object.assign(body, sent.meta, { messages: [...body.messages.slice(0, sent.from), ...sent.messages] });
      else Object.assign(body,sent.session || sent);
      revision++;
    }
    return r.fulfill({json:{session:body,rev:revision}});
  });
  await page.route('**/api/chat/stream',r=>{
    const req=r.request().postDataJSON();
    requests.push(req);
    const requestId = partial ? 'serving-' + req.requestId : req.requestId;
    const start = {type:'start',remoteModel:true};
    const frames = requests.length === 2 ? [start, {type:'delta',text:'Worked'},{type:'done',finishReason:'stop'}]
      : [...(partial ? [start, {type:'delta',text:'The outcome is'}] : []),
        {type:'error',interrupted:partial,code:'remote-unavailable',
          message:'Could not reach the model API. Check the address and whether the server is running.'}];
    return r.fulfill({body:frames.map(f=>JSON.stringify({...f,requestId})).join('\n')+'\n'});
  });
  if (partial) await page.route('**/api/chat/attach',r=>{
    const { requestId } = r.request().postDataJSON();
    return r.fulfill({body:[{type:'start',resumed:true},{type:'resync',checkpoint:true,content:'The outcome is'}]
      .map(f=>JSON.stringify({...f,requestId})).join('\n')+'\n'});
  });
  const checkPartial = async () => {
    if (!partial) return;
    await page.getByText('The outcome is',{exact:true}).waitFor();
    await page.getByText(/Reply interrupted · Partial answer/).waitFor();
  };
  await page.reload();
  await page.locator('.navsession').filter({hasText:'Alpha'}).first().click();
  const meter=page.locator('.header-context-meter');
  await meter.filter({hasText:'Model selected'}).waitFor();
  const box=page.getByRole('textbox',{name:'Message Strata'});
  await box.fill('Do not replay this');
  await box.press('Enter');
  await button('Reconnect').waitFor();
  await meter.filter({hasText:'Server unavailable'}).waitFor();
  await checkPartial();
  assert.doesNotMatch(await page.locator('main').innerText(), /[Dd]ownload/);
  await t.waitFor(()=>assert.equal(body.messages.at(-1).errorCode,'remote-unavailable'));
  await page.reload();
  // A failure is historical. The new page has not checked the server yet.
  await meter.filter({hasText:'Model selected'}).waitFor();
  await checkPartial();
  await button('Reconnect').press('Enter');
  if (!partial) await page.getByText('The server responded but did not list this model. Check the model ID.').waitFor();
  await meter.filter({hasText:'Model unavailable'}).waitFor();
  await checkPartial();
  await button('Reconnect').press('Enter');
  await meter.filter({hasText:'Model available'}).waitFor();
  await button('Retry in new chat').waitFor();
  await checkPartial();
  assert.equal(checks,2);
  assert.equal(requests.length,1);
  await box.fill('Unsent next note');
  await page.reload();
  await meter.filter({hasText:'Model selected'}).waitFor();
  await button('Reconnect').click();
  await button('Retry in new chat').click();
  await page.getByText('Worked',{exact:true}).waitFor();
  assert.equal(checks,3);
  assert.equal(requests.length,2);
  assert.equal(requests[1].message,requests[0].message);
  assert.notEqual(requests[1].sessionId,requests[0].sessionId);
  await t.waitFor(()=>assert.equal(body.messages.at(-1).retriedIn, requests[1].sessionId));
  await page.locator('.navsession[href="#/chat/alpha"]').click();
  await button('Open retry').waitFor();
  await checkPartial();
  assert.equal(await box.inputValue(),'Unsent next note');
  assert.equal(await button('Retry in new chat').count(),0);
  await button('Open retry').click();
  await page.getByText('Worked',{exact:true}).waitFor();
  assert.equal(requests.length,2);
  assert.deepEqual(errors,[]);
});

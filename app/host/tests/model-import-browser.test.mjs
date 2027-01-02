// Isolated GUI with the real routes, import screens and dialogs. No engine or disk I/O.
import test from 'node:test';
import assert from 'node:assert/strict';
import { once } from 'node:events';
import { createServer } from 'node:http';
import { fileURLToPath } from 'node:url';
import { createServer as createViteServer } from 'vite';
import { chromium } from 'playwright-core';

const scan = (path, bytes = 12e9) => {
  const file = {path, name:path.split('/').pop(), role:'model', bytes, verified:'size'};
  const target = {family:'inkling-2-mini', model:'SQ-20'};
  return {path, kind:'file', folder:'/models', files:[file], problems:[], choices:[],
    use:{...target, gguf_dir:'/models', files:{model:path}},
    builds:[{...target, title:'Inkling-2-Mini', files:[file], can_start:true, missing:[], prepared:[{name:'weights'}]}]};
};

test('a late scan, a failed path, an old verifier and a stale plan cannot change an import',
  {skip: !process.env.STRATA_TEST_CHROME && 'set STRATA_TEST_CHROME to run browser test'}, async t => {
  const vite = await createViteServer({
    root: fileURLToPath(new URL('..', import.meta.url)),
    server: {middlewareMode:true, hmr:false, ws:false, proxy:{}}, logLevel:'error',
  });
  t.after(() => vite.close());
  const server = createServer(vite.middlewares).listen(0,'127.0.0.1');
  t.after(() => { server.close(); server.closeAllConnections(); });
  await once(server, 'listening');
  const browser = await chromium.launch({executablePath:process.env.STRATA_TEST_CHROME,headless:true});
  t.after(() => browser.close());
  const page = await browser.newPage({viewport:{width:900,height:640}});
  // This fixture has no Vite HMR socket. Leave application connections alone.
  await page.routeWebSocket(/^ws:\/\/127\.0\.0\.1:\d+\/\?token=/, () => {});
  page.setDefaultTimeout(7500);
  const a = '/models/A.strata', b = '/models/B.strata';
  const posts = [], errors = [];
  const queue = [];
  const card = {index:0, name:'AMD Radeon 890M', vendor:'amd', arch:'gfx1150', integrated:true, vram_gb:12, usable:true};
  const instance = {id:'running',model:'other',label:'Swift 1.5',status:'ready',gpus:[0],loadedAt:'first'};
  const state = {available:true,installed:{models:[]},jobs:[],catalog:{families:[]},instances:[instance],hardware:{gpus:[card],engine_vendor:'amd',ram_gb:32}};
  let verify, late, verifyingPath, bytes = 12e9, key = 'original';
  let missingCompanion = false;
  const verifier = new Promise(resolve => {verify=resolve});
  const slowScan = new Promise(resolve => {late=resolve});
  page.on('pageerror', e => errors.push(e.message));
  await page.route('**/api/**', async route => {
    const req = route.request(), path = new URL(req.url()).pathname;
    const respond = json => route.fulfill({json});
    const body = req.postDataJSON();
    if (path === '/api/native') return respond(state);
    if (path === '/api/native/downloads') {
      if (req.method() === 'POST') {
        const item = {id:'import-1', title:'Inkling', state:'paused', files:[{to:'/models/missing'}]};
        queue.push(item);
        return respond({item});
      }
      return respond({items:queue,active:0,worker:false});
    }
    if (path === '/api/native/files/scan') {
      if (body.path === '/missing') return route.fulfill({status:404,json:{error:'Missing input'}});
      if (body.path === '/slow') await slowScan;
      if (!body.path) return respond({cancelled:true});
      const result = scan(body.path,bytes);
      if (body.path === '/partial') {
        result.write_to = '/models';
        result.use = null;
        Object.assign(result.builds[0], {can_start:false, download_gb:1, missing:[{role:'model', name:'missing', bytes:1e9}]});
      }
      if (body.path === '/different-build') result.use.model = 'SQ-30';
      return respond({path:body.path,scan:result});
    }
    if (path === '/api/native/local/preview') return respond({path:body.path,preview:{
      file_set_status:'plausible', total_bytes:bytes, file_count:1, issues:[],files:[{name:'B.strata',bytes}],
      candidate_selection:{family:'inkling-2-mini',model:'SQ-20',custom:true,suggested_label:'My version'}}});
    if (path === '/api/native/files/verify') {
      verifyingPath = body.path;
      return respond({id:'job'});
    }
    if (path.endsWith('/verify/job')) {
      if (req.method() === 'DELETE') return respond({ok:true});
      await verifier;
      return respond({id:'job',state:'done',result:scan(verifyingPath,bytes)});
    }
    if (path === '/api/native/plan' && body.ownFiles === 'copy') return respond({
      plan:{model:body.model,family:body.family,download_left_gb:0,model_folder:'/models/Imported',disk_required_gb:12,
        copy_target:'/models/Imported/B.strata',install_names:['B.strata']},review:{ownFiles:'copy',key:'copy-proof',freeBytes:20e9}});
    if (path === '/api/native/plan' && body.ownFiles === 'link' && missingCompanion) return respond({
      plan:{model:body.model,family:body.family,download_left_gb:168 / 1e9,model_folder:'/models',install_names:['generation_config.json']},
      review:{ownFiles:'link',key:'companion-proof',freeBytes:20e9}});
    if (path === '/api/native/plan') return respond({plan:{model:body.model, family:body.family, download_left_gb:0, data_folder:'/models'},review:{key,ownFiles:body.ownFiles}});
    if (path === '/api/native/operations') {
      posts.push(body);
      return respond({id:'mock'});
    }
    return respond({});
  });
  const button = name => page.getByRole('button',{name, exact:true});
  const input = page.locator('input.st-input').first();
  const check = async path => { await input.fill(path); await input.press('Enter'); };
  const load = button('Review files'), modal = page.getByRole('dialog');
  const base = `http://127.0.0.1:${server.address().port}/tests/fixtures/model-import.html#/models/`;
  await page.goto(base+'local-import');
  await input.waitFor();
  assert.ok(await input.evaluate(el => el === document.activeElement));
  assert.equal(await page.getByText('AMD Radeon 890M · Shared memory').count(),1);
  const firstScan = page.waitForRequest(r => r.url().endsWith('/scan'));
  await check('/slow');
  await firstScan;
  await check(a);
  await load.waitFor();
  late();
  await check('/missing');
  await page.getByText('Missing input').first().waitFor();
  assert.equal(await load.count(),0);
  await check('/different-build');
  await page.getByText('The files changed. Check them again.').first().waitFor();
  assert.equal(await load.count(),0);
  await check(a);
  await load.waitFor();
  await button('Choose folder').click();
  await page.getByRole('button',{name:'Choose folder',disabled:false}).waitFor();
  assert.equal(await load.count(),0);
  await check(a);
  await page.getByRole('checkbox').check();
  const poll = page.waitForRequest(r => r.url().endsWith('/verify/job') && r.method() === 'GET');
  await button('Verify files').click();
  await poll;
  const cancelled = page.waitForRequest(r => r.url().endsWith('/verify/job') && r.method() === 'DELETE');
  await page.evaluate(path => window.dispatchEvent(new CustomEvent('strata:model-drop',{detail:path})),b);
  await cancelled;
  await load.waitFor();
  const old = page.waitForResponse(r => r.url().endsWith('/verify/job') && r.request().method() === 'GET');
  verify();
  await old;
  assert.equal(await page.getByRole('checkbox').isChecked(),false);
  assert.equal(await input.inputValue(),b);
  await page.getByRole('checkbox').check();
  const completed = page.waitForResponse(r => r.url().endsWith('/verify/job'));
  await button('Verify files').click();
  await completed;
  await button('Verify files').waitFor();
  assert.equal(await page.getByRole('checkbox').isChecked(),true);
  await page.getByRole('checkbox').uncheck();
  await load.click();
  await modal.getByText('Use files where they are').waitFor();
  assert.equal(await modal.getByRole('checkbox').isChecked(),false);
  await page.keyboard.press('Escape');
  await modal.waitFor({state:'hidden'});
  assert.equal(posts.length,0);
  await load.click();
  const confirm = modal.getByRole('button',{name:'Prepare locally'});
  await confirm.waitFor();
  const refresh = async () => page.evaluate(async () => (await import('/src/lib/native.ts')).refreshNative(true));
  state.instances = [{...instance, loadedAt:'second'}];
  await refresh();
  key = 'revised';
  await confirm.click();
  await modal.getByText(/download changed/).waitFor();
  assert.equal(posts.length,0);
  const loaded = page.waitForResponse(r => r.url().endsWith('/operations'));
  await confirm.click();
  await loaded;
  assert.equal(posts.length,1);
  assert.equal(posts[0].args.gguf_dir,b);
  assert.equal(posts[0].args.prepared_beside,undefined);
  assert.deepEqual(posts[0].args.confirmedUnloadIds,[]);
  assert.equal(posts[0].args.loadAfter,false);
  assert.equal(posts[0].args.reviewKey,'revised');
  assert.deepEqual(posts[0].args.confirmedUnloads,[]);
  state.instances = [];
  await refresh();
  await check(a);
  await load.waitFor();
  bytes++;
  await load.click();
  await page.getByText('The files changed. Check them again.').first().waitFor();
  assert.equal(await load.count(),0);
  assert.equal(posts.length,1);
  await page.goto(base+'local-builds');
  await button('Check files').waitFor();
  await check(a);
  const label = page.getByRole('textbox',{name:'Display name'});
  await label.waitFor();
  await input.fill(b);
  assert.equal(await label.count(),0);
  assert.equal(await button('Review files').count(),0);
  await input.press('Enter');
  await label.fill('B custom');
  missingCompanion = true;
  await load.click();
  await modal.getByText('168 B left to download').waitFor();
  await modal.locator('summary').click();
  await modal.getByText('generation_config.json').waitFor();
  await page.keyboard.press('Escape');
  await modal.waitFor({state:'hidden'});
  missingCompanion = false;
  const install = page.waitForResponse(r => r.url().endsWith('/operations'));
  await label.press('Enter');
  await modal.getByRole('checkbox',{name:'Load when finished'}).check();
  await confirm.click();
  await install;
  assert.equal(posts[1].args.loadAfter,true);
  assert.equal(posts[1].args.gguf_dir,b);
  assert.deepEqual(posts[1].args.confirmedUnloadIds,[]);
  assert.equal(posts[1].args.custom_label,'B custom');
  assert.equal(posts[1].args.ownFiles,'link');
  state.hardware.gpus = [];
  await refresh();
  await page.locator('.native-model-actions button:disabled').waitFor();
  assert.equal(posts.length,2);
  state.hardware.gpus = [card];
  state.catalog.families = [{family:'inkling-2-mini',title:'Inkling',sizes:[{id:'inkling-sq-20',model:'SQ-20'}]}];
  await page.goto(base+'local-import?from=chat');
  await input.waitFor();
  await check('/partial');
  await page.getByRole('button',{name:/Download the missing/}).click();
  await page.waitForFunction(()=>!!localStorage.getItem('strata.chat-model-work.v1'));
  const [record] = await page.evaluate(()=>JSON.parse(localStorage.getItem('strata.chat-model-work.v1')));
  assert.deepEqual([record.id, record.family, record.modelId, record.build, record.folder],
    ['import-1', 'inkling-2-mini','inkling-sq-20','SQ-20','/models']);
  assert.match(record.owner,/^strata\.chat-draft\./);
  await page.goto(base+'local-builds');
  await input.waitFor();
  await check(b);
  const copy = page.getByRole('checkbox',{name:/Copy into my models folder/});
  await copy.waitFor();
  assert.equal(await copy.isChecked(),false);
  await copy.check();
  await button('Review copy').click();
  await modal.getByText('/models/Imported').waitFor();
  assert.equal(await modal.getByRole('checkbox',{name:'Load when finished'}).count(),0);
  await Promise.all([page.waitForResponse(r=>r.url().endsWith('/operations')),button('Copy files').click()]);
  assert.equal(posts.at(-1).args.ownFiles,'copy');
  assert.equal(posts.at(-1).args.loadAfter,false);
  assert.equal(posts.at(-1).args.reviewKey,'copy-proof');
  state.installed.models = [{model:'exact-version',canRelink:true,display_name:'B custom',custom:true,
    base_family:'inkling-2-mini',base_model:'SQ-20',readiness:{action:'locate',revision:'detached'}}];
  await refresh();
  await page.goto(base+'local-import?relink=exact-version');
  await page.getByText('Locate files for B custom').waitFor();
  await check(b);
  await button('Review files').click();
  await button('Verify and reconnect').waitFor();
  assert.equal(await modal.getByRole('checkbox',{name:'Load when finished'}).count(),0);
  await Promise.all([page.waitForResponse(r=>r.url().endsWith('/operations')),button('Verify and reconnect').click()]);
  assert.equal(posts.at(-1).args.ownFiles,'relink');
  assert.equal(posts.at(-1).args.expectedRevision,'detached');
  assert.equal(posts.at(-1).args.relinkId,'exact-version');
  assert.deepEqual(errors,[]);
});

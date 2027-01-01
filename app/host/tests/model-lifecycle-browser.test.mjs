import test from 'node:test';
import assert from 'node:assert/strict';
import { once } from 'node:events';
import { readFileSync } from 'node:fs';
import { createServer } from 'node:http';
import { fileURLToPath } from 'node:url';
import { createServer as createViteServer } from 'vite';
import { chromium } from 'playwright-core';

test('library, Chat and Discover keep launch, preparation and transfer approvals separate', {
  skip: !process.env.STRATA_TEST_CHROME && 'set STRATA_TEST_CHROME to run browser tests',
}, async t => {
  const vite = await createViteServer({root:fileURLToPath(new URL('..', import.meta.url)), logLevel:'error',
    server:{middlewareMode:true, hmr:false, ws:false, proxy:{}}});
  t.after(() => vite.close());
  const server = createServer((req,res) => {
    if (req.url.startsWith('/api/events')) {
      res.writeHead(200,{'Content-Type':'text/event-stream'});
      return res.write(': live\n\n');
    }
    vite.middlewares(req,res);
  }).listen(0,'127.0.0.1');
  t.after(() => { server.close(); server.closeAllConnections(); });
  await once(server,'listening');
  const browser = await chromium.launch({executablePath:process.env.STRATA_TEST_CHROME});
  t.after(() => browser.close());
  const page = await browser.newPage({viewport:{width:1180,height:840},reducedMotion:'reduce'});
  page.setDefaultTimeout(7500);
  await page.routeWebSocket(/^ws:\/\/127\.0\.0\.1:\d+\/\?token=/, () => {});
  const errors = [], operations = [], plans = [], transfers = [];
  page.on('pageerror', e => errors.push(e.message));
  const native = JSON.parse(readFileSync(new URL('./fixtures/ui-preview-native.json',import.meta.url),'utf8'));
  const family = native.catalog.families[0];
  const [local,remote,missing] = family.sizes;
  for (const v of family.sizes) v.on_this_pc='fits';
  const installed = (v, readiness) => ({model:v.id,model_name:v.id,config:v.id+'.json',ready:true,context:32768,
    kv:'int8',images:'off',visionPrepared:false,readiness:{revision:v.id+'-v1',...readiness}});
  native.hardware = {ram_gb:128,gpus:[{name:'RTX 4090',vendor:'nvidia',vram_gb:24,usable:true,index:0}]};
  native.engine = {usable:true};
  native.downloadDirectory = '/Models/Strata';
  native.downloadFreeBytes = 250e9;
  native.installed = {models:[installed(local,{action:'load',optional:['vision']}),
    installed(missing,{action:'repair',missing:'vision',reason:'Add vision files or load once without images.'})]};
  const transfer = {id:'exact-job',title:'Qwen3.8-Flash-Next',state:'failed',error:'HTTP 404',
    source:'huggingface',sources:['auto','huggingface','modelscope'],done_bytes:1e9,total_bytes:3e9,
    files:[{name:'weights-00002-of-00005.gguf',to:'/Models/Strata/weights-00002-of-00005.gguf',
      locate_key:'a'.repeat(64),source:'huggingface',state:'failed',done_bytes:1e9,total_bytes:3e9}]};
  const located = [];
  await page.route('**/api/**', route => {
    const req = route.request(), path = new URL(req.url()).pathname, body = req.postDataJSON();
    const respond = json => route.fulfill({json});
    if (path === '/api/events') return route.continue();
    if (path === '/api/native') return respond(native);
    if (path === '/api/native/downloads') return respond({items:[transfer],active:0,worker:false});
    if (path === '/api/native/download-source') return respond({source:'auto',choices:transfer.sources});
    if (path === '/api/native/downloads/exact-job/source') {
      transfers.push(body);
      transfer.source = body.source;
      return respond({});
    }
    if (path === '/api/native/downloads/exact-job/locate') {
      located.push(body);
      if (!body.confirm) return respond({review:{source:body.path,destination:transfer.files[0].to,
        key:'b'.repeat(64),bytes:3e9,copy_bytes:3e9}});
      Object.assign(transfer.files[0],{state:'done',done_bytes:3e9,locate_key:undefined});
      Object.assign(transfer,{state:'done',done_bytes:3e9,error:null});
      return respond({item:transfer});
    }
    if (path === '/api/native/plan') {
      plans.push(body);
      const images = body.vision === 'yes';
      return respond({plan:{model:body.model,family:body.family,download_left_gb:images ? 11 : 10,
        disk_required_gb:14,data_folder:native.downloadDirectory,install_names:['weights.gguf', ...(images ? ['mmproj.gguf'] : [])]},
        drafting:body.drafting==='off' ? {} : {needed:true,drafter:'mtp',gb:1},
        review:{directory:native.downloadDirectory,key:'proof',freeBytes:native.downloadFreeBytes}});
    }
    if (path === '/api/native/operations') {
      operations.push(body);
      return route.fulfill({status:409,json:{error:'Fixture intercepted operation'}});
    }
    if (path === '/api/workspaces') return respond({workspaces:[]});
    if (path === '/api/chats' || path === '/api/agent/pending') return respond({chats:[]});
    if (path === '/api/setup') return respond({complete:true,app:{version:'0.2.35'}});
    if (path === '/api/engine') return respond({engine:{version:'0.2.35'},beginner:{},expert:[]});
    if (path === '/api/serving') return respond({requests:[],stats:{running:0,waiting:0}});
    if (path === '/api/skills') return respond([]);
    if (path === '/api/models') return respond({variants:[],families:[]});
    if (path === '/api/chat/active') return respond({turns:[]});
    if (path === '/api/monitor' || path === '/api/hardware') return respond(null);
    return respond({});
  });
  const button = name => page.getByRole('button',{name,exact:true});
  const base = 'http://127.0.0.1:'+server.address().port+'/tests/fixtures/model-lifecycle.html#/';
  async function press(locator) {
    await Promise.all([page.waitForResponse(r => r.url().endsWith('/operations')),locator.click()]);
    return operations.at(-1);
  }
  async function capture(name) {
    if (!process.env.STRATA_MODEL_SCREENSHOTS) return;
    for (const theme of ['dark','light']) {
      await page.evaluate(theme => {document.documentElement.dataset.theme = theme; return document.fonts.ready;},theme);
      await page.screenshot({path:process.env.STRATA_MODEL_SCREENSHOTS+'/'+name+'-'+theme+'.png',animations:'disabled'});
    }
  }
  await page.goto(base+'models');
  await button('Review missing file').waitFor();
  await capture('library');
  const load = await press(page.getByRole('button',{name:/^Load /}).first());
  assert.equal(load.kind,'load');
  assert.equal(load.args.localOnly,true);
  assert.equal(load.args.expectedRevision,local.id+'-v1');
  await button('Review missing file').click();
  await button('Load once without pictures').waitFor();
  await capture('missing');
  const without = await press(button('Load once without pictures'));
  assert.equal(without.args.onceWithout,'vision');
  assert.equal(without.args.expectedRevision,missing.id+'-v1');
  assert.deepEqual(plans,[]);
  await page.goto(base+'chat');
  await page.reload();
  const chat = await press(button('Load'));
  assert.equal(chat.kind,'load');
  assert.equal(chat.args.localOnly,true);
  assert.equal(chat.args.expectedRevision,local.id+'-v1');
  assert.deepEqual(plans,[]);
  native.installed.models = [];
  family.sizes = [remote];
  native.catalog.families = [family];
  native.instances = [{id:'existing',model:'other',label:'Other model',loadedAt:'start',status:'ready',gpus:[0],metrics:{live:{running:1}}}];
  await page.goto(base+'models?view=discover');
  await page.reload();
  const open = page.getByRole('button',{name:/^Download ·/}).first();
  const after = page.getByRole('checkbox',{name:'Load when finished'});
  await open.click();
  await after.waitFor();
  await page.getByRole('button',{name:/^Download 12/}).waitFor();
  await capture('review');
  assert.equal(await after.isChecked(),false);
  await page.getByRole('checkbox',{name:'Read pictures'}).uncheck();
  await page.getByRole('button',{name:/^Download 11/}).waitFor();
  await page.getByRole('checkbox',{name:'Faster replies'}).uncheck();
  const install = await press(page.getByRole('button',{name:/^Download 10/}));
  assert.equal(install.kind,'install');
  assert.equal(install.args.vision,'no');
  assert.equal(install.args.drafting,'off');
  assert.equal(install.args.loadAfter,false);
  assert.equal(install.args.reviewKey,'proof');
  assert.deepEqual(install.args.confirmedUnloads,[]);
  await open.click();
  await after.check();
  const explicit = await press(page.getByRole('button',{name:/^Download 12/}));
  assert.equal(explicit.args.loadAfter,true);
  assert.deepEqual(explicit.args.confirmedUnloads,[]);
  await button('Downloads').click();
  await page.getByRole('button',{name:/File details for/}).click();
  await page.getByText(/2.0 GB left/).first().waitFor();
  const source = page.getByRole('combobox',{name:'Change source'});
  await source.waitFor();
  await capture('downloads');
  await source.click();
  await page.getByRole('option',{name:'ModelScope'}).click();
  await page.waitForFunction(()=>document.querySelector('[aria-label="Change source"]')?.textContent.includes('ModelScope'));
  assert.deepEqual(transfers,[{source:'modelscope'}]);
  await page.getByRole('button',{name:/^Locate file · weights-/}).click();
  await page.getByRole('textbox',{name:'Full path'}).fill('/external/my shard.gguf');
  await button('Review files').click();
  await page.getByText('Source · /external/my shard.gguf').waitFor();
  await page.getByText('Destination · '+transfer.files[0].to).waitFor();
  const request = {index:0,path:'/external/my shard.gguf',key:'a'.repeat(64)};
  assert.deepEqual(located,[request]);
  await button('Verify and copy').click();
  await page.getByText('Downloaded',{exact:true}).waitFor();
  assert.deepEqual(located,[request,{...request,confirm:'b'.repeat(64)}]);
  native.jobs = [{id:'interrupted',kind:'install',state:'error',catalogId:remote.id,model:remote.model,
    family:family.family,summary:'Interrupted',error:'Check the download.'}];
  await page.evaluate(async ()=>(await import('/src/lib/native.ts')).refreshNative(true));
  const count = operations.length;
  await button('Review and retry').click();
  await page.getByRole('combobox',{name:'Conversation context'}).waitFor();
  assert.equal(new URL(page.url()).hash,'#/models/'+encodeURIComponent(remote.id));
  assert.equal(operations.length,count);
  assert.deepEqual(errors,[]);
});

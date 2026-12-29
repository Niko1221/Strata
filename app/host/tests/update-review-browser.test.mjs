import test from 'node:test';
import assert from 'node:assert/strict';
import { once } from 'node:events';
import { createServer } from 'node:http';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { join } from 'node:path';
import { createServer as createViteServer } from 'vite';
import { chromium } from 'playwright-core';

test('desktop updates and tray preferences in both themes, with all API calls intercepted', {
  skip: !process.env.STRATA_TEST_CHROME && 'set STRATA_TEST_CHROME for browser tests',
}, async t => {
  const vite = await createViteServer({ root:fileURLToPath(new URL('..',import.meta.url)), logLevel:'error',
    server:{middlewareMode:true,hmr:false,ws:false,proxy:{}} });
  t.after(() => vite.close());
  const server = createServer(vite.middlewares).listen(0,'127.0.0.1');
  t.after(() => { server.close(); server.closeAllConnections(); });
  await once(server,'listening');
  const browser=await chromium.launch({executablePath:process.env.STRATA_TEST_CHROME});
  t.after(()=>browser.close());
  const native=JSON.parse(readFileSync(new URL('./fixtures/ui-preview-native.json',import.meta.url),'utf8'));
  Object.assign(native,{packaged:true,version:'0.1.74',instances:[],jobs:[],engine:{usable:true,updateAvailable:{app:'0.2.36'}}});
  const result={checkedAt:new Date().toISOString(),strata:{status:'available',message:'A new version of Strata is available.',canInstall:true,latestVersion:'0.2.36',review:{
    id:'test',target:'0.2.36',component:'app',app:{current:'0.2.35',offered:'0.2.36'},control:{current:'0.1.74'},bytes:85000000,
    changes:['Keep your chosen engine version when updating Strata.','Review downloads before changing model files.','Open the latest finished chat from the menu bar.'],
    issues:[],notes:'<button>Plain release notes</button>',required:[],
  }},engine:{status:'current',message:'The engine is up to date.'}};
  const shots=process.env.STRATA_DESKTOP_SHOTS;
  for (const theme of ['light','dark']) {
    const page=await browser.newPage({viewport:{width:1440,height:940},colorScheme:theme,reducedMotion:'reduce'});
    page.setDefaultTimeout(7500);
    await page.routeWebSocket(/^ws:\/\/127\.0\.0\.1:\d+\/\?token=/, () => {});
    await page.addInitScript(() => {
      localStorage.setItem('strata.tray.notice','1');
      window.EventSource = class extends EventTarget {
        constructor() { super(); queueMicrotask(() => this.dispatchEvent(new Event('open'))); }
        close() {}
      };
    });
    const errors=[], writes=[];
    page.on('pageerror',e=>errors.push(e.message));
    const shell={desktop:true,menuBar:true,tray:true,minimize:true,minimizeToTray:false,port:47831,pinnedPort:null,defaultPort:47831};
    let schedule={state:'none'};
    let action=null;
    await page.route('**/api/**',route=>{
      const req=route.request(), path=new URL(req.url()).pathname;
      const send=json=>route.fulfill({ json });
      if(path==='/api/native')return send(native);
      if(path==='/api/shell')return send(shell);
      if(path==='/api/shell/prefs'){ Object.assign(shell,req.postDataJSON());return send(shell); }
      if(path==='/api/app/mode')return send({mode:'window',canQuit:false});
      if(path==='/api/shell/tray'){const current=action;action=null;return send({available:true,action:current});}
      if(path==='/api/updates/check')return send(result);
      if(path==='/api/updates/blocker')return send({reason:''});
      if(path==='/api/updates/status')return send(schedule);
      if(path==='/api/updates/stage'){writes.push(req.postDataJSON());schedule={id:'test',state:'waiting',idle:true};return send(schedule);}
      if(path==='/api/updates/cancel'){schedule={state:'none'};return send(schedule);}
      if(path==='/api/native/operations'){writes.push(req.postDataJSON());return send({});}
      if(path==='/api/chats')return send({chats:[]});
      if(path==='/api/workspaces')return send({workspaces:[]});
      if(path==='/api/setup')return send({complete:true,app:{version:'0.2.35'}});
      if(path==='/api/engine')return send({engine:{version:'0.1.74'},beginner:{},expert:[]});
      if(path==='/api/events')return route.fulfill({contentType:'text/event-stream',body:'data: {}\n\n'});
      if(path==='/api/skills')return send([]);
      if(path==='/api/models')return send({variants:[],families:[]});
      if(path==='/api/chat/active')return send({turns:[]});
      if(path==='/api/agent/pending')return send({chats:[]});
      if(path==='/api/native/downloads')return send({items:[],active:0,worker:false});
      if(path==='/api/monitor'||path==='/api/hardware')return send(null);
      if(path==='/api/serving')return send({requests:[],stats:{}});
      return send({});
    });
    const button=name=>page.getByRole('button',{name,exact:true});
    const shot=async label=>{if(shots){await page.waitForTimeout(300);await page.screenshot({path:join(shots,label+'-'+theme+'.png')});}};
    try {
      await page.goto('http://127.0.0.1:'+server.address().port+'/#/settings');
      const toggle=page.getByRole('switch',{name:'Minimize to menu bar'});
      await toggle.waitFor();
      await toggle.scrollIntoViewIfNeeded();
      await shot('tray-settings');
      await toggle.click();
      await page.waitForFunction(()=>document.querySelector('[aria-label="Minimize to menu bar"]')?.getAttribute('aria-checked')==='false');
      assert.equal(shell.minimizeToTray,false);
      await page.getByRole('tab',{name:'Updates'}).click();
      await button('Check for updates').click();
      await button('Review update').waitFor();
      await shot('settings-updates');
      await button('Review update').click();
      await button('Update now').waitFor();
      await shot('review');
      assert.deepEqual(writes,[]);
      await page.getByText('Release notes',{exact:true}).click();
      assert.equal(await button('Plain release notes').count(),0);
      await button('Later').click();
      assert.deepEqual(writes,[]);
      await page.keyboard.press('Escape');
      await page.locator('.nav-update-btn').click();
      await button('Update when idle').click();
      await page.getByText('Waiting until idle',{exact:true}).first().waitFor();
      assert.deepEqual(writes,[{id:'test',idle:true}]);
      action=['updates',''];
      await page.evaluate(()=>window.dispatchEvent(new Event('strata:tray')));
      await button('Cancel update').click();
      await button('Later').click();
      assert.equal(schedule.state,'none');
      assert.deepEqual(errors,[]);
    } catch (e) {
      console.error(errors,(await page.locator('body').innerText()).slice(0,1200));
      throw e;
    } finally { await page.close(); }
  }
});

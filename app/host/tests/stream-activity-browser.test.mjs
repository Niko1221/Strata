import test from 'node:test';
import assert from 'node:assert/strict';
import { build } from 'esbuild';
import { chromium } from 'playwright-core';

const options = { skip: !process.env.STRATA_TEST_CHROME && 'set STRATA_TEST_CHROME to run browser test' };
test('a chat and its meters agree on timing, pauses, resumed reasoning and residency', options, async t => {
  const app = await build({ stdin: { loader: 'tsx', resolveDir: process.cwd(), contents: `
    import {createRoot} from 'react-dom/client';
    import {HeaderContextMeter} from './src/components/TelemetryPopover';
    import {PerformancePanel} from './src/components/PerformancePanel';
    import {StatusLine} from './src/components/StatusLine';
    import {ReasoningBlock} from './src/components/ReasoningBlock';
    import {useStore, loadChatsFromHost, newSession, sendMessage, getState} from './src/lib/store';
    import {applyNativeEvent} from './src/lib/native';
    let stream, now = Date.now(), rev = 0;
    Date.now = () => now;
    window.fetch = async path => {
      if (path === '/api/chat/active') return Response.json({turns:[],woken:[]});
      if (path === '/api/chat/stream') return new Response(new ReadableStream({ start(c) { stream = c; } }));
      return Response.json(path === '/api/chats' ? {chats:[]} : {rev:++rev});
    };
    window.advance = ms => now += ms;
    window.eventBatch = (...events) => {
      for (const f of events) for (const b of new TextEncoder().encode(JSON.stringify(f)+'\\n'))
        stream.enqueue(Uint8Array.of(b));
    };
    window.load = phase => applyNativeEvent({available:true,jobs:[],defaultId:'a',
      instances:[{id:'a',model:'test',context:8192,status:'ready',phase,gpus:[]}]});
    window.load('idle');
    window.ready = () => !!stream;
    window.reply = () => getState().sessions[0].messages.at(-1);
    function Fixture() {
      const session = useStore(s => s.sessions[0]);
      const last = session.messages.at(-1);
      return <>
        <HeaderContextMeter session={session} open inline pinned={false} onToggle={()=>{}}/>
        <button onClick={()=>sendMessage('test')}>Send</button>
        {last?.reasoning && <ReasoningBlock message={last}/>}
        {last?.streaming && <StatusLine sessionId={session.id} requestId={last.requestId} showingDraft={!!last.drafts?.length}/>}
        <PerformancePanel session={session} inline pinned={false} onClose={()=>{}} onPin={()=>{}} onLatest={()=>{}}/>
      </>;
    }
    loadChatsFromHost().then(()=>{ newSession(); createRoot(document.body).render(<Fixture/>); });
  ` }, write:false, bundle:true, jsx:'automatic', loader:{'.css':'empty'}, define:{'process.env.NODE_ENV':'"production"'} });
  const browser = await chromium.launch({executablePath:process.env.STRATA_TEST_CHROME});
  t.after(() => browser.close());
  const page = await browser.newPage({ reducedMotion:'reduce' });
  page.setDefaultTimeout(5000);
  const errors = [];
  page.on('pageerror', e => errors.push(e.stack));
  await page.route('**/*', route => route.fulfill({ contentType:'text/html', body:'<body></body>' }));
  await page.goto('http://127.0.0.1/');
  await page.addScriptTag({ content:app.outputFiles[0].text });
  const meter = page.locator('.header-context-meter');
  const check = async text => {
    await page.waitForFunction(value => document.querySelector('.header-context-meter')?.title.includes(value), text);
    await page.locator('.perf-heading h3').first().filter({hasText:text}).waitFor();
  };
  await check('Model ready');
  await page.evaluate(() => window.load('unloaded'));
  await check('Unloaded · Loads on send');
  await page.getByText('Send', {exact:true}).click();
  await page.waitForFunction(() => window.ready());
  await check('Loading model');
  await page.evaluate(() => {
    window.load('idle');
    window.eventBatch({type:'start',agent:true}, {type:'status',seq:1,phase:'thinking',tokens:8},
      {type:'reasoning',text:'first thought'}, {type:'stats',elapsedMs:1000,tokensOut:60,tps:20,promptTps:120,source:'stream'});
  });
  await check('Thinking');
  await page.locator('.rz summary').focus();
  await page.keyboard.press('Enter');
  await page.locator('.rz[open]').waitFor();
  await page.evaluate(() => {
    window.advance(2500);
    window.eventBatch({type:'status',seq:2,phase:'preparing',code:'preparing-tool',args:{tool:'write',target:'game.js'}},
      {type:'agent-tool-draft',draft:{id:'f',name:'write',target:'game.js',bytes:870,lines:15}});
  });
  await check('Writing file game.js');
  assert.equal(await page.locator('.live-status__verb').count(), 0, 'the draft row already names this operation');
  assert.match(await meter.innerText(), /tok\/s.*ppts/s);
  await page.getByText('Thought for 3s').waitFor();
  await page.evaluate(() => window.advance(48000));
  await check('No new output for 48s');
  await page.locator('.live-status[data-stalled=true]').waitFor();
  assert.doesNotMatch(await meter.innerText(), /tok\/s/);
  const code = '```html\n<think>🎮</think>\n```';
  await page.evaluate(code => {
    window.eventBatch({type:'agent-tool-draft',draft:{id:'f',done:true}},
      {type:'delta',text:code.slice(0,2)}, {type:'delta',text:code.slice(2)});
  },code);
  await check('Writing');
  await page.waitForFunction(code => window.reply().content === code, code);
  assert.equal(await page.evaluate(() => window.reply().tokens),60);
  await page.evaluate(() => window.eventBatch({type:'stats',tokensOut:80,elapsedMs:52000,tps:21,source:'stream'},
    {type:'status',seq:3,phase:'thinking',tokens:2}, {type:'reasoning',text:'second thought'},
    {type:'status',seq:2,phase:'answering'}, {type:'done',requestId:'another',finishReason:'stop'}));
  await check('Thinking');
  await page.locator('.rz[open][data-live=true]').waitFor();
  assert.equal(await page.evaluate(() => window.reply().tokens),80);
  await page.evaluate(() => { window.advance(1500); window.eventBatch({type:'done',finishReason:null}); });
  await page.waitForFunction(() => window.reply().interrupted);
  const reply = await page.evaluate(() => window.reply());
  assert.equal(reply.reasoningMs,4000);
  assert.equal(reply.completedAt,null);
  assert.deepEqual(errors,[]);
});

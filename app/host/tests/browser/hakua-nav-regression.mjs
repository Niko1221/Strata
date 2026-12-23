/** Hakua nav regression: the Sidebar Hakua memory button renders only with capabilities.hakuaChatbot (the marker file / STRATA_HAKUA_CHATBOT decision), stays rendered while the default instance is in error with nothing loaded, and clicking it opens the memory dialog and chat over /api/hakua/access. No user profile, DB, model or GPU. */
import assert from 'node:assert/strict';
import {createServer} from 'node:http';
import {existsSync} from 'node:fs';
import {fileURLToPath} from 'node:url';
import {build} from 'esbuild';
import {chromium} from 'playwright-core';

const executable=process.env.STRATA_BROWSER_EXECUTABLE??'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe';
if(!existsSync(executable))throw new Error('Set STRATA_BROWSER_EXECUTABLE to an installed Chromium browser.');
const host=fileURLToPath(new URL('../../',import.meta.url));
const output=await build({stdin:{contents:`
 import {createRoot} from 'react-dom/client';
 import {useRef} from 'react';
 import {Sidebar} from './src/app/Sidebar';
 import {getState} from './src/lib/store';
 import {applyNativeEvent,nativeSettled} from './src/lib/native';
 import {setTranslationLanguage} from './src/lib/i18n';
 import './src/styles/kit/tokens.css';
 import './src/styles/kit/components.css';
 await setTranslationLanguage('en');
 // The marker-file / STRATA_HAKUA_CHATBOT decision belongs to the host; the fixture reads the flags the mock host injects into this page.
 const hakua=globalThis.__HAKUA_CAPS__===true,errored=globalThis.__FIXTURE_ERRORED__===true,loaded=globalThis.__FIXTURE_LOADED__!==false;
 const synthetic={id:'synthetic',local:true,name:'Synthetic managed model',quant:'synthetic'};
 getState().library=loaded?{loaded:'synthetic',variants:[synthetic]}:{loaded:null,variants:[synthetic]};
 const erroredInstance={id:'native-errored',apiModelId:'synthetic-native',model:'synthetic-native',label:'Synthetic native',port:8080,gpus:[],status:'error',phase:'failed',loadedAt:'2026-12-07T00:00:00.000Z',error:'synthetic load failure',metrics:null};
 applyNativeEvent({available:true,jobs:[],instances:errored?[erroredInstance]:[],defaultId:errored?'native-errored':null,capabilities:hakua?{hakuaChatbot:true}:{},catalog:{families:[]}});
 globalThis.__nativeSettled=nativeSettled;
 function Fixture(){const ref=useRef(null);return <aside ref={ref}><Sidebar containerRef={ref}/></aside>;}
 createRoot(document.getElementById('root')).render(<Fixture/>);
`,resolveDir:host,loader:'tsx'},bundle:true,format:'esm',write:false,outfile:host+'/bridge-smoke.js',
define:{'process.env.NODE_ENV':'"production"'},jsx:'automatic',external:['/fonts/*'],logLevel:'silent'});
const javascript=output.outputFiles.find(file=>file.path.endsWith('.js')).contents;
const css=output.outputFiles.find(file=>file.path.endsWith('.css'))?.contents??'';
// What the marker file / STRATA_HAKUA_CHATBOT decides on the real host, plus the instance state; flipped between pages.
let hakuaOn=true,erroredOn=false,loadedOn=true,accessCount=0;
const erroredInstance={id:'native-errored',apiModelId:'synthetic-native',model:'synthetic-native',label:'Synthetic native',port:8080,gpus:[],status:'error',phase:'failed',loadedAt:'2026-12-07T00:00:00.000Z',error:'synthetic load failure',metrics:null};
const accessCalls=[],chatCalls=[],errors=[];
const server=createServer(async(req,res)=>{
  const path=new URL(req.url,'http://127.0.0.1').pathname;
  const send=value=>{res.setHeader('content-type','application/json');res.end(JSON.stringify(value));};
  if(path==='/'){res.setHeader('content-type','text/html');return res.end('<!doctype html><html lang="en"><head><link rel="stylesheet" href="/style.css"></head><body><div id="root"></div><script>window.__HAKUA_CAPS__='+hakuaOn+';window.__FIXTURE_ERRORED__='+erroredOn+';window.__FIXTURE_LOADED__='+loadedOn+'</script><script type="module" src="/app.js"></script></body></html>');}
  if(path==='/app.js'){res.setHeader('content-type','text/javascript');return res.end(javascript);}
  if(path==='/style.css'){res.setHeader('content-type','text/css');return res.end(css);}
  if(path==='/icons/sprite.svg'){res.setHeader('content-type','image/svg+xml');return res.end('<svg xmlns="http://www.w3.org/2000/svg"/>');}
  if(path.startsWith('/fonts/')){res.statusCode=204;return res.end();}
  if(path==='/api/native')return send({available:true,jobs:[],instances:erroredOn?[erroredInstance]:[],defaultId:erroredOn?'native-errored':null,capabilities:hakuaOn?{hakuaChatbot:true}:{},catalog:{families:[]}});
  if(path==='/api/app/mode')return send({mode:'window',canQuit:false,appUpdate:'unavailable'});
  if(path==='/api/agent/memory')return send({enabled:true});
  if(path==='/api/native/downloads')return send({items:[],active:0,worker:false});
  if(path==='/api/workspaces')return send({workspaces:[{id:'synthetic-a',name:'Synthetic A'},{id:'synthetic-b',name:'Synthetic B'}]});
  if(path==='/api/hakua/access'){
    let text='';for await(const part of req)text+=part;
    accessCalls.push(text?JSON.parse(text):{});
    // The real host answers 404 'Hakua memory chat is off.' without the capability (server/index.mjs).
    if(!hakuaOn){res.statusCode=404;return send({error:'Hakua memory chat is off.'});}
    return send({profileKey:'synthetic-profile-key',profileRoot:'H:/synthetic/hakua-profile',runtimeId:'12345',memorySessionId:'synthetic-session-'+(++accessCount)});
  }
  if(path==='/api/hakua/chat'){
    let text='';for await(const part of req)text+=part;
    chatCalls.push(JSON.parse(text));
    res.setHeader('content-type','application/x-ndjson');
    return res.end(JSON.stringify({event:{choices:[{delta:{content:'Synthetic answer'}}]}})+'\n'+JSON.stringify({done:true,memory:'not-requested'})+'\n');
  }
  return send({});
});
let browser;
try{
  await new Promise(resolve=>server.listen(0,'127.0.0.1',resolve));
  const url='http://127.0.0.1:'+server.address().port;
  browser=await chromium.launch({executablePath:executable,headless:true,args:['--disable-gpu','--disable-background-networking']});
  const newPage=async()=>{
    const page=await browser.newPage({viewport:{width:1440,height:950},locale:'en-US'});
    page.setDefaultTimeout(10000);
    page.on('pageerror',e=>{errors.push(e.message);console.error('Synthetic Sidebar fixture page error:',e.message);});
    return page;
  };

  // A. capabilities.hakuaChatbot true: the nav button renders and opens the memory chat.
  const page=await newPage();
  const nativeSeen=page.waitForResponse(response=>response.url().includes('/api/native'));
  await page.goto(url);
  assert.equal((await (await nativeSeen).json()).capabilities?.hakuaChatbot,true);
  await page.waitForFunction(()=>globalThis.__nativeSettled());
  const button=page.getByRole('button',{name:'Hakua memory chat',exact:true});
  await button.waitFor();
  assert.equal(await button.isEnabled(),true,'the synthetic model is loaded, so the button is ready');
  assert.equal(await page.locator('[role="dialog"]').count(),0);
  assert.equal(accessCalls.length,0);
  const dialog=page.getByRole('dialog');
  await button.click();
  await dialog.waitFor();
  assert.equal(accessCalls.length,1,'the click asked the host for Hakua access');
  assert.deepEqual(accessCalls[0],{},'no ready native instance, so the managed local path is used');
  await dialog.getByText('Read Agent memory in this chat').waitFor();
  const [chatResponse]=await Promise.all([
    page.waitForResponse(response=>response.url().endsWith('/api/hakua/chat')),
    (async()=>{await dialog.getByRole('textbox',{name:'Message',exact:true}).fill('Regression question');await dialog.getByRole('button',{name:'Send',exact:true}).click();})(),
  ]);
  assert.equal(chatResponse.request().headers().authorization,'Bearer synthetic-profile-key');
  assert.equal(chatCalls[0].runtimeId,'12345');
  assert.deepEqual(chatCalls[0].messages,[{role:'user',content:'Regression question'}]);
  assert.equal(chatCalls[0].strata_memory.read,false);
  assert.equal(chatCalls[0].strata_memory.store_summary,false);
  assert.equal(typeof chatCalls[0].strata_memory.turn_id,'string');
  assert.equal(chatCalls[0].agent_memory,undefined);
  await dialog.getByText('Synthetic answer').waitFor();
  await dialog.getByRole('button',{name:'Close',exact:true}).click();
  await page.waitForFunction(()=>!document.querySelector('[role="dialog"]'));
  await button.waitFor();

  // C. The state seen on the real app (47831, 2026-12-07): a default instance in status 'error' and nothing loaded
  // must still render the button, disabled — a missing button here is what the first probe run recorded.
  erroredOn=true;loadedOn=false;
  const page3=await newPage();
  const nativeSeen3=page3.waitForResponse(response=>response.url().includes('/api/native'));
  await page3.goto(url);
  const erroredState=await (await nativeSeen3).json();
  assert.equal(erroredState.capabilities?.hakuaChatbot,true);
  assert.equal(erroredState.instances[0]?.status,'error');
  await page3.waitForFunction(()=>globalThis.__nativeSettled());
  const button3=page3.getByRole('button',{name:'Hakua memory chat',exact:true});
  await button3.waitFor();
  assert.equal(await button3.isEnabled(),false,'nothing is loaded and the default instance errored, so the button is disabled');
  assert.equal(await page3.locator('[role="dialog"]').count(),0);

  // B. capabilities.hakuaChatbot missing (the bug this regression guards): the nav button never renders.
  hakuaOn=false;erroredOn=false;loadedOn=true;
  const page2=await newPage();
  const nativeSeen2=page2.waitForResponse(response=>response.url().includes('/api/native'));
  await page2.goto(url);
  assert.equal((await (await nativeSeen2).json()).capabilities?.hakuaChatbot,undefined);
  await page2.waitForFunction(()=>globalThis.__nativeSettled());
  await page2.getByRole('button',{name:'New chat',exact:true}).waitFor();
  assert.equal(await page2.locator('.nav-hakua').count(),0);
  assert.equal(await page2.getByRole('button',{name:'Hakua memory chat',exact:true}).count(),0);
  assert.equal(accessCalls.length,1,'no Hakua access call happens without the button');

  assert.deepEqual(errors,[]);
  console.log('PASS nav-hakua renders with capabilities.hakuaChatbot (also while the default instance is errored), is absent without it, and clicking it opens the Hakua memory dialog and streams a chat turn over /api/hakua/access; no page errors.');
}finally{
  await browser?.close();server.closeAllConnections();await new Promise(resolve=>server.close(resolve));
}

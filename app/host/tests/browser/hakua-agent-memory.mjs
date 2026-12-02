/** Isolated Sidebar -> managed Hakua dialog smoke. No user profile, DB, model or GPU. */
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
 import {applyNativeEvent} from './src/lib/native';
 import {setTranslationLanguage} from './src/lib/i18n';
 import './src/styles/kit/tokens.css';
 import './src/styles/kit/components.css';
 await setTranslationLanguage('en');
 getState().library={loaded:'synthetic',variants:[{id:'synthetic',local:true,name:'Synthetic managed model',quant:'synthetic'}]};
 applyNativeEvent({available:true,jobs:[],instances:[],defaultId:null,capabilities:{hakuaChatbot:true},catalog:{families:[]}});
 function Fixture(){const ref=useRef(null);return <><button onClick={async()=>{getState().library.loaded=null;applyNativeEvent(await (await fetch('/fixture/native',{method:'POST'})).json());}}>Use synthetic native</button><aside ref={ref}><Sidebar containerRef={ref}/></aside></>;}
 createRoot(document.getElementById('root')).render(<Fixture/>);
 `,resolveDir:host,loader:'tsx'},bundle:true,format:'esm',write:false,outfile:host+'/bridge-smoke.js',
 define:{'process.env.NODE_ENV':'"production"'},jsx:'automatic',external:['/fonts/*'],logLevel:'silent'});
const javascript=output.outputFiles.find(file=>file.path.endsWith('.js')).contents;
const css=output.outputFiles.find(file=>file.path.endsWith('.css'))?.contents??'';
const requests=[],nativeAccessCalls=[],transports=[];let accessCount=0;
let native={available:true,jobs:[],instances:[],defaultId:null,capabilities:{hakuaChatbot:true},catalog:{families:[]}};
const server=createServer(async(req,res)=>{
  const path=new URL(req.url,'http://127.0.0.1').pathname;
  const send=value=>{res.setHeader('content-type','application/json');res.end(JSON.stringify(value));};
  if(path==='/') {res.setHeader('content-type','text/html');return res.end('<!doctype html><html lang="en"><head><link rel="stylesheet" href="/style.css"></head><body><div id="root"></div><script type="module" src="/app.js"></script></body></html>');}
  if(path==='/app.js'){res.setHeader('content-type','text/javascript');return res.end(javascript);}
  if(path==='/style.css'){res.setHeader('content-type','text/css');return res.end(css);}
  if(path==='/icons/sprite.svg'){res.setHeader('content-type','image/svg+xml');return res.end('<svg xmlns="http://www.w3.org/2000/svg"/>');}
  if(path.startsWith('/fonts/')){res.statusCode=204;return res.end();}
  if(path==='/fixture/native'){
    native={...native,defaultId:'native-owned',instances:[{id:'native-owned',label:'Synthetic native',model:'synthetic-native',gpus:[],status:'ready',phase:'idle'}]};
    return send(native);
  }
  if(path==='/api/native')return send(native);
  if(path==='/api/app/mode')return send({mode:'window',canQuit:false,appUpdate:'unavailable'});
  if(path==='/api/agent/memory')return send({enabled:true});
  if(path==='/api/workspaces')return send({workspaces:[{id:'synthetic-a',name:'Synthetic A'},{id:'synthetic-b',name:'Synthetic B'}]});
  if(path==='/api/hakua/access')return send({profileKey:'synthetic-profile-key',runtimeId:'12345',memorySessionId:'synthetic-session-'+(++accessCount)});
  if(path==='/api/native/hakua-chat'){
    let text='';for await(const part of req)text+=part;
    const body=JSON.parse(text);nativeAccessCalls.push(body);
    return send(body.mode==='app'?{profileKey:'synthetic-profile-key',runtimeId:'native-runtime',memorySessionId:'synthetic-session-'+(++accessCount),transport:'native'}:{opened:true});
  }
  if(path==='/api/hakua/chat'||path==='/api/hakua/native-chat'){
    let text='';for await(const part of req)text+=part;
    requests.push(JSON.parse(text));
    transports.push(path);
    res.setHeader('content-type','application/x-ndjson');
    if(requests.at(-1).agent_memory)res.write(JSON.stringify({type:'agent-memory',status:'used',count:1})+'\n');
    return res.end(JSON.stringify({event:{choices:[{delta:{content:'Synthetic answer'}}]}})+'\n'+JSON.stringify({done:true,memory:path==='/api/hakua/native-chat'?'unreported':'not-requested'})+'\n');
  }
  return send({});
});
let browser;
try{
  await new Promise(resolve=>server.listen(0,'127.0.0.1',resolve));
  browser=await chromium.launch({executablePath:executable,headless:true,args:['--disable-gpu','--disable-background-networking']});
  const page=await browser.newPage({viewport:{width:1440,height:950},locale:'en-US'}),errors=[];
  page.setDefaultTimeout(10000);
  page.on('pageerror',e=>{errors.push(e.message);console.error('Synthetic Sidebar fixture page error:',e.message);});
  await page.goto('http://127.0.0.1:'+server.address().port);
  await page.getByRole('button',{name:'Hakua memory chat',exact:true}).click({timeout:10000}).catch(async error=>{
    console.error('Synthetic fixture text:',await page.locator('body').innerText());throw error;
  });
  const dialog=page.getByRole('dialog'),agent=dialog.getByRole('checkbox',{name:'Read Agent memory notes for this turn only'});
  await agent.waitFor();assert.equal(await agent.isChecked(),false);
  const workspace=dialog.getByRole('combobox',{name:'Agent memory workspace'});
  await workspace.selectOption('synthetic-a');
  const save=dialog.getByRole('checkbox',{name:'Save a summary after this answer completes'});
  await save.check();await agent.check();assert.equal(await save.isChecked(),true);assert.equal(await save.isEnabled(),true);
  await dialog.getByRole('textbox',{name:'Message',exact:true}).fill('Synthetic first question');
  await dialog.getByRole('button',{name:'Send',exact:true}).click();
  await dialog.getByText('Agent memory notes used for this turn: 1').waitFor();
  assert.deepEqual(requests[0].agent_memory,{read:true,workspace_id:'synthetic-a',session_id:'synthetic-session-1'});
  assert.equal(requests[0].strata_memory.store_summary,true);
  assert.equal(await agent.isChecked(),false);assert.equal(await save.isChecked(),false);
  assert.equal(await workspace.isDisabled(),true);
  await dialog.getByRole('textbox',{name:'Message',exact:true}).fill('Synthetic second question');
  await dialog.getByRole('button',{name:'Send',exact:true}).click();
  await page.waitForFunction(()=>document.querySelector('[role="dialog"] [role="log"]')?.textContent?.includes('Synthetic second question'));
  await dialog.getByRole('button',{name:'Send',exact:true}).waitFor();
  assert.equal(requests[1].agent_memory,undefined);
  assert.equal(requests[1].messages.some(m=>m.role==='system'),false);
  await dialog.getByRole('button',{name:'Close',exact:true}).click();
  await page.getByRole('button',{name:'Hakua memory chat',exact:true}).click();
  await agent.waitFor();assert.equal(await agent.isChecked(),false);
  assert.equal(await workspace.inputValue(),'');assert.equal(await workspace.isEnabled(),true);
  assert.equal(await dialog.locator('[role="log"]').textContent(),'');
  await workspace.selectOption('synthetic-b');await agent.check();
  await dialog.getByRole('textbox',{name:'Message',exact:true}).fill('Synthetic reopened question');
  await dialog.getByRole('button',{name:'Send',exact:true}).click();
  await dialog.getByText('Agent memory notes used for this turn: 1').waitFor();
  assert.equal(requests[2].agent_memory.session_id,'synthetic-session-2');
  assert.equal(requests[2].agent_memory.workspace_id,'synthetic-b');assert.equal(requests[2].messages.length,1);
  await dialog.getByRole('button',{name:'Close',exact:true}).click();
  await page.getByRole('button',{name:'Use synthetic native',exact:true}).click();
  await page.getByRole('button',{name:'Hakua memory chat',exact:true}).click();
  await agent.waitFor();await workspace.selectOption('synthetic-a');await agent.check();await save.check();
  await dialog.getByRole('textbox',{name:'Message',exact:true}).fill('Synthetic native question');
  await dialog.getByRole('button',{name:'Send',exact:true}).click();
  await dialog.getByText('The answer is complete. Summary saving was requested, but the native server did not report whether it was saved.').waitFor();
  assert.equal(nativeAccessCalls[0].mode,'app');assert.equal(nativeAccessCalls[0].instanceId,'native-owned');
  assert.equal(transports[3],'/api/hakua/native-chat');
  assert.equal(requests[3].runtimeId,'native-runtime');assert.equal(requests[3].agent_memory.session_id,'synthetic-session-3');
  assert.equal(await dialog.getByText('Summary saved to Hakua-memory.').count(),0);
  await Promise.all([
    page.waitForResponse(response=>response.url().endsWith('/api/native/hakua-chat')&&response.request().postDataJSON().mode===undefined),
    dialog.getByRole('button',{name:'Open native memory page',exact:true}).click(),
  ]);
  assert.deepEqual(nativeAccessCalls[1],{instanceId:'native-owned'});
  assert.deepEqual(errors,[]);
  console.log('PASS actual Sidebar: managed/native session handoff, per-turn consent/reset, independent saving, clean history, close/reopen workspace isolation, native unreported receipt and external-page action; no page errors.');
}finally{
  await browser?.close();server.closeAllConnections();await new Promise(resolve=>server.close(resolve));
}

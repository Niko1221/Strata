/** The chat model picker lists both sources in tabs: the models on the GPUs now (instances,
 *  their GPU captions and the Custom tag) and the API models of the connected providers.
 *  No engine, no Control, no user profile. */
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
  import {ChatModelPicker} from './src/components/ChatModelPicker';
  import {getState} from './src/lib/store';
  import {applyNativeEvent} from './src/lib/native';
  import {setTranslationLanguage} from './src/lib/i18n';
  import './src/styles/kit/tokens.css';
  import './src/styles/kit/components.css';
  await setTranslationLanguage('en');
  getState().library={loaded:null,variants:[],mode:'real'};
  applyNativeEvent({
    available:true,jobs:[],defaultId:'inst-q4',
    capabilities:{multipleModels:true,deviceAssignment:true,hakuaChatbot:true},
    catalog:{families:[]},
    instances:[
      {id:'inst-q4',apiModelId:'q4',model:'qwen4-35b-q4_k_m',label:'Qwen4-35B-A3B Uncensored Q4_K_M',gpus:[0,1],status:'ready',custom:true},
      {id:'inst-flash',apiModelId:'flash',model:'q2_0',label:'Qwen3.8-Flash-Next',gpus:[0],status:'ready'}
    ]
  });
  getState().providers={connections:[{id:'conn-1',name:'OpenAI-compatible',models:[{id:'gpt-x',name:'Cloud GPT-X'},{id:'gpt-y',name:'Cloud GPT-Y'}]}]};
  window.__store=()=>getState();
  createRoot(document.getElementById('root')).render(<ChatModelPicker/>);
`,resolveDir:host,loader:'tsx'},bundle:true,format:'esm',write:false,outfile:host+'/picker-both-sources.js',
define:{'process.env.NODE_ENV':'"production"'},jsx:'automatic',external:['/fonts/*'],logLevel:'silent'});
const javascript=output.outputFiles.find(file=>file.path.endsWith('.js')).contents;
const css=output.outputFiles.find(file=>file.path.endsWith('.css'))?.contents??'';
let native={available:true,jobs:[],defaultId:'inst-q4',
  capabilities:{multipleModels:true,deviceAssignment:true,hakuaChatbot:true},catalog:{families:[]},
  instances:[
    {id:'inst-q4',apiModelId:'q4',model:'qwen4-35b-q4_k_m',label:'Qwen4-35B-A3B Uncensored Q4_K_M',gpus:[0,1],status:'ready',custom:true},
    {id:'inst-flash',apiModelId:'flash',model:'q2_0',label:'Qwen3.8-Flash-Next',gpus:[0],status:'ready'}
  ]};
const server=createServer(async(req,res)=>{
  const path=new URL(req.url,'http://127.0.0.1').pathname;
  const send=value=>{res.setHeader('content-type','application/json');res.end(JSON.stringify(value));};
  if(path==='/'){res.setHeader('content-type','text/html');return res.end('<!doctype html><html lang="en"><head><link rel="stylesheet" href="/style.css"></head><body><div id="root"></div><script type="module" src="/app.js"></script></body></html>');}
  if(path==='/app.js'){res.setHeader('content-type','text/javascript');return res.end(javascript);}
  if(path==='/style.css'){res.setHeader('content-type','text/css');return res.end(css);}
  if(path==='/icons/sprite.svg'){res.setHeader('content-type','image/svg+xml');return res.end('<svg xmlns="http://www.w3.org/2000/svg"/>');}
  if(path.startsWith('/fonts/')){res.statusCode=204;return res.end();}
  if(path==='/api/native')return send(native);
  if(path==='/api/app/mode')return send({mode:'window',canQuit:false,appUpdate:'unavailable'});
  if(path==='/api/agent/memory')return send({enabled:true});
  if(path==='/api/workspaces')return send({workspaces:[{id:'synthetic-a',name:'Synthetic A'}]});
  if(path==='/api/model-providers')return send({connections:[{id:'conn-1',name:'OpenAI-compatible',models:[{id:'gpt-x',name:'Cloud GPT-X'},{id:'gpt-y',name:'Cloud GPT-Y'}]}]});
  res.statusCode=404;return res.end('{}');
});
await new Promise(resolve=>server.listen(0,'127.0.0.1',resolve));
const base=`http://127.0.0.1:${server.address().port}`;
const rows=[];
const note=(id,ok,detail)=>{rows.push({id,ok,detail});console.log(`${ok?'PASS':'FAIL'}  ${id}  ${detail}`);};
const browser=await chromium.launch({executablePath:executable,headless:true});
try{
  const page=await browser.newPage();
  await page.goto(base);
  await page.waitForSelector('.chat-model-picker',{timeout:15000});
  const trigger=page.locator('.chat-model-picker');
  const triggerText=await trigger.textContent();
  note('trigger shows the GPU-loaded model',/Qwen4-35B-A3B Uncensored Q4_K_M/.test(triggerText??''),(triggerText??'').trim());
  await trigger.click();
  await page.waitForSelector('.model-picker-opt, .menu__item',{timeout:5000});
  const body=await page.locator('body').innerText();
  note('the second GPU-loaded model is listed',body.includes('Qwen3.8-Flash-Next'),'both instances in one menu');
  note('the first instance carries its GPU captions',/GPU 0 \+ GPU 1/.test(body),'gpus [0,1] -> "GPU 0 + GPU 1"');
  const single = page.getByRole('menuitemradio', {name:/Qwen3\.8-Flash-Next/});
  note('the single-GPU instance carries its caption',await single.locator('small').innerText()==='GPU 0','gpus [0] -> "GPU 0"');
  note('the custom build carries the Custom tag',await page.locator('.version-tag--custom').count()===1,'custom instance marked');
  note('the current instance is aria-checked',await page.locator('[role="menuitemradio"][aria-checked="true"]').count()>=1,'the loaded model is the selected one');
  await page.getByRole('menuitemradio', {name:'API', exact:true}).click();
  const provider = page.locator('.model-picker-heading', {hasText:'OpenAI-compatible'}).locator('..');
  const models = await provider.getByRole('menuitemradio').allTextContents();
  note('both API models are grouped under their connection', ['Cloud GPT-X','Cloud GPT-Y'].every(name => models.some(m => m.includes(name))), 'OpenAI-compatible');
  await page.locator('.menu__item',{hasText:'Cloud GPT-X'}).first().click();
  await page.waitForTimeout(300);
  const remote=await page.evaluate(()=>window.__store()?.remoteModel??null);
  note('choosing an API model selects it in the store',remote?.connectionId==='conn-1'&&remote?.modelId==='gpt-x',JSON.stringify(remote));
}catch(e){
  note('the test ran',false,String(e));
}finally{
  await browser.close();
  server.close();
}
const failed=rows.filter(r=>!r.ok);
console.log(`\n${rows.length-failed.length}/${rows.length} held`);
process.exit(failed.length?1:0);

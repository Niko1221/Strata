import test from 'node:test';
import assert from 'node:assert/strict';
import http from 'node:http';
import {nativeGateway} from '../server/native-gateway.mjs';
import {looksLikeStrataModelId, sameModelName} from '../server/model-ids.mjs';
const listen=server=>new Promise(r=>server.listen(0,'127.0.0.1',()=>r(server.address().port)));
const close=server=>new Promise(r=>{server.closeAllConnections();server.close(r);});

test('which names are Strata catalog ids (#6778)',()=>{
  for(const n of ['iq3_s','IQ2_XS','q2_0','ud-q4_k_xl','UD-IQ4_XS-v31','sq-15','gyro-s','inkling-2-mini-sq-10','hy4-flash-sq-64','qwen3.8-flash-next-iq3_s'])assert.equal(looksLikeStrataModelId(n),true,n);
  for(const n of ['gpt-4o','claude-5-5-sonnet','x','local-model','llama-3.1-8b','', undefined, null, 5])assert.equal(looksLikeStrataModelId(n),false,String(n));
  assert.equal(sameModelName('Qwen3.8-Flash-Next-IQ3_S','iq3_s'),true);
  assert.equal(sameModelName('ud-iq3_xxs','iq3_xxs'),false);
  assert.equal(sameModelName('iq3_s','iq2_xs'),false);
});

test('cross-family model IDs sharing a variant suffix do not match; same-family aliases and bare suffixes still work (#11829)',()=>{
  for(const n of ['gsq-rco-iq3_xxs','gsq-rco-q4_k_s','gsq-rco-chips-iq3_xxs','qwen4-35b-a3b-gsq-rco-iq3_xxs','nemochonk-gsq-rco-iq3_xxs'])assert.equal(looksLikeStrataModelId(n),true,n);
  // Cross-family collisions must never match
  assert.equal(sameModelName('qwen4-35b-a3b-gsq-rco-iq3_xxs','nemochonk-gsq-rco-iq3_xxs'),false);
  assert.equal(sameModelName('qwen4-35b-a3b-ultra','nemochonk-ultra'),false);
  assert.equal(sameModelName('glimmer-gsq-rco-iq3_s','qwen4-35b-a3b-gsq-rco-iq3_s'),false);
  assert.equal(sameModelName('ornith-1.5-35b-a3b-q4_k_m','qwen3.6-35b-a3b-q4_k_m'),false);
  assert.equal(sameModelName('hy4-flash-sq-64','ling-3.2-air-sq-64'),false);
  assert.equal(sameModelName('qwen3.8-flash-next-ud-q4_k_xl','qwen4-35b-a3b-ud-q4_k_xl'),false);
  // Same-family spelling variants still match
  assert.equal(sameModelName('nemochonk-nano-95b-a7b-gsq-rco-iq3_xxs','nemochonk-gsq-rco-iq3_xxs'),true);
  assert.equal(sameModelName('muse-glimmer-1.5-30b-gsq-rco-iq3_s','glimmer-gsq-rco-iq3_s'),true);
  assert.equal(sameModelName('deepseek-v4.1-flash-1214-gsq-rco-iq1_s','deepseek-v4.1-flash-gsq-rco-iq1_s'),true);
  assert.equal(sameModelName('deepseek41-gsq-rco-iq1_s','deepseek-v4.1-flash-gsq-rco-iq1_s'),true);
  // Bare requested suffix still matches a qualified loaded ID
  assert.equal(sameModelName('gsq-rco-iq3_xxs','nemochonk-gsq-rco-iq3_xxs'),true);
  // Bare loaded alias evaluated in its instance family context rejects other families
  assert.equal(sameModelName('qwen4-35b-a3b-gsq-rco-iq3_xxs','gsq-rco-iq3_xxs','nemochonk'),false);
  assert.equal(sameModelName('nemochonk-nano-95b-a7b-gsq-rco-iq3_xxs','gsq-rco-iq3_xxs','nemochonk'),true);
});

test('a request for another Strata size is a 404 naming the loaded model, on all three routes; placeholders and the loaded name still work (#6778)',{timeout:10000},async()=>{
  const received=[];const engine=http.createServer(async(req,res)=>{let text='';for await(const chunk of req)text+=chunk;received.push(JSON.parse(text));res.writeHead(200,{'content-type':'application/json'});res.end(JSON.stringify({type:'message',content:[{type:'text',text:'Hi'}],usage:{input_tokens:1,output_tokens:1}}));});
  const port=await listen(engine);const records=[];
  const serving={open:value=>{const r={...value,id:String(records.length)};records.push(r);return r;},mark:(id,value)=>Object.assign(records[Number(id)],value),finish:(id,value)=>Object.assign(records[Number(id)],value)};
  const loaded={id:'only',apiModelId:'iq2_xs',aliases:['iq2_xs'],status:'ready',port,key:'k',gpus:[0]};
  const control={readyInstances:()=>[loaded],resolveInstance:id=>{const found=id===loaded.id||id===loaded.apiModelId||loaded.aliases.includes(id)||(!id)?loaded:undefined;if(!found)throw new Error('Choose a loaded model ID.');return found;}};
  const gateway=http.createServer(async(req,res)=>{let text='';for await(const chunk of req)text+=chunk;await nativeGateway({req,res,path:req.url,body:JSON.parse(text),control,serving});});
  const p=await listen(gateway);
  const call=(path,body)=>fetch(`http://127.0.0.1:${p}${path}`,{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify(body)});
  try{
    for(const [path,extra] of [['/v1/chat/completions',{messages:[]}],['/v1/messages',{messages:[],max_tokens:5}],['/v1/responses',{input:'Hi'}]]){
      const before=received.length;
      const r=await call(path,{model:'iq3_s',...extra});assert.equal(r.status,404,path);
      const e=(await r.json()).error;assert.equal(e.code,'model_not_found');assert.equal(e.param,'model');assert.match(e.message,/"iq3_s" is not loaded/);assert.match(e.message,/"iq2_xs"/);
      assert.equal(received.length,before,'nothing reached the engine');
    }
    let r=await call('/v1/chat/completions',{model:'gpt-4o',messages:[]});assert.equal(r.status,200);await r.text();assert.equal(received.at(-1).model,'iq2_xs');
    r=await call('/v1/chat/completions',{model:'Qwen3.8-Flash-Next-IQ2_XS',messages:[]});assert.equal(r.status,200);await r.text();assert.equal(received.at(-1).model,'iq2_xs');
    r=await call('/v1/chat/completions',{model:'iq2_xs',messages:[]});assert.equal(r.status,200);await r.text();
  }finally{await close(gateway);await close(engine);}
});

test('requesting qwen4-35b-a3b-gsq-rco-iq3_xxs while only nemochonk-gsq-rco-iq3_xxs is loaded returns 404 even with a bare alias (#11829)',{timeout:10000},async()=>{
  const received=[];const engine=http.createServer(async(req,res)=>{let text='';for await(const chunk of req)text+=chunk;received.push(JSON.parse(text));res.writeHead(200,{'content-type':'application/json'});res.end(JSON.stringify({model:received.at(-1).model,choices:[{message:{role:'assistant',content:'OK'}}],usage:{prompt_tokens:1,completion_tokens:1}}));});
  const port=await listen(engine);const records=[];
  const serving={open:value=>{const r={...value,id:String(records.length)};records.push(r);return r;},mark:(id,value)=>Object.assign(records[Number(id)],value),finish:(id,value)=>Object.assign(records[Number(id)],value)};
  try{
    for(const [label,loaded] of [
      ['qualified-only',{id:'only',apiModelId:'nemochonk-gsq-rco-iq3_xxs',aliases:['nemochonk-gsq-rco-iq3_xxs'],status:'ready',port,key:'k',gpus:[0]}],
      ['with-bare-alias',{id:'only',apiModelId:'nemochonk-gsq-rco-iq3_xxs',aliases:['nemochonk-gsq-rco-iq3_xxs','gsq-rco-iq3_xxs'],status:'ready',port,key:'k',gpus:[0]}],
      ['arch-context',{id:'only',apiModelId:'custom-nemo',arch:'nemochonk',aliases:['custom-nemo','gsq-rco-iq3_xxs'],status:'ready',port,key:'k',gpus:[0]}],
    ]){
      const control={readyInstances:()=>[loaded],resolveInstance:id=>{const found=id===loaded.id||id===loaded.apiModelId||loaded.aliases.includes(id)||(!id)?loaded:undefined;if(!found)throw new Error('Choose a loaded model ID.');return found;}};
      const gateway=http.createServer(async(req,res)=>{let text='';for await(const chunk of req)text+=chunk;await nativeGateway({req,res,path:req.url,body:JSON.parse(text),control,serving});});
      const p=await listen(gateway);
      const call=(path,body)=>fetch(`http://127.0.0.1:${p}${path}`,{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify(body)});
      try{
        for(const [path,extra] of [['/v1/chat/completions',{messages:[{role:'user',content:'Reply with exactly OK'}],max_tokens:1,reasoning_effort:'off'}],['/v1/messages',{messages:[{role:'user',content:'OK'}],max_tokens:5}],['/v1/responses',{input:'OK'}]]){
          const before=received.length;
          const r=await call(path,{model:'qwen4-35b-a3b-gsq-rco-iq3_xxs',...extra});
          assert.equal(r.status,404,`${path} (${label})`);
          const e=(await r.json()).error;
          assert.equal(e.code,'model_not_found');
          assert.equal(e.param,'model');
          assert.match(e.message,/"qwen4-35b-a3b-gsq-rco-iq3_xxs" is not loaded/);
          assert.match(e.message,new RegExp(`"${loaded.apiModelId}"`));
          assert.equal(received.length,before,'nothing reached the engine');
        }
        // Different bare GSQ-RCO size is also a 404, not served via placeholder fallback
        const beforeOther=received.length;
        let r=await call('/v1/chat/completions',{model:'gsq-rco-iq3_s',messages:[]});
        assert.equal(r.status,404);
        assert.equal((await r.json()).error.code,'model_not_found');
        assert.equal(received.length,beforeOther);
        // Long same-family spelling, bare suffix, and unknown placeholders still reach NemoChonk
        for(const allowed of ['nemochonk-nano-95b-a7b-gsq-rco-iq3_xxs','gsq-rco-iq3_xxs','gpt-4o','claude-5-5-sonnet']){
          r=await call('/v1/chat/completions',{model:allowed,messages:[]});
          assert.equal(r.status,200,`${allowed} (${label})`);
          assert.equal((await r.json()).model,loaded.apiModelId);
          assert.equal(received.at(-1).model,loaded.apiModelId);
        }
      }finally{await close(gateway);}
    }
  }finally{await close(engine);}
});

test('two loaded families sharing a variant suffix route qualified names independently and reject ambiguous bare suffixes (#11829)',{timeout:10000},async()=>{
  const received=[];const engine=http.createServer(async(req,res)=>{let text='';for await(const chunk of req)text+=chunk;received.push(JSON.parse(text));res.writeHead(200,{'content-type':'application/json'});res.end(JSON.stringify({model:received.at(-1).model,choices:[],usage:{prompt_tokens:1,completion_tokens:1}}));});
  const port=await listen(engine);const records=[];
  const serving={open:value=>{const r={...value,id:String(records.length)};records.push(r);return r;},mark:(id,value)=>Object.assign(records[Number(id)],value),finish:(id,value)=>Object.assign(records[Number(id)],value)};
  const nemo={id:'nemo',apiModelId:'nemochonk-gsq-rco-iq3_xxs',model:'nemochonk-gsq-rco-iq3_xxs',arch:'nemochonk',aliases:['nemochonk-gsq-rco-iq3_xxs'],status:'ready',port,key:'k',gpus:[0]};
  const qwen4={id:'q4',apiModelId:'qwen4-35b-a3b-gsq-rco-iq3_xxs',model:'qwen4-35b-a3b-gsq-rco-iq3_xxs',arch:'qwen4exp_q4_lite',aliases:['qwen4-35b-a3b-gsq-rco-iq3_xxs'],status:'ready',port,key:'k',gpus:[1]};
  const instances=[nemo,qwen4];
  const control={readyInstances:()=>instances,resolveInstance:id=>{const found=instances.find(i=>i.id===id||i.apiModelId===id||i.aliases.includes(id));if(!found)throw new Error('Choose a loaded model ID.');return found;}};
  const gateway=http.createServer(async(req,res)=>{let text='';for await(const chunk of req)text+=chunk;await nativeGateway({req,res,path:req.url,body:JSON.parse(text),control,serving});});
  const p=await listen(gateway);
  const call=(path,body)=>fetch(`http://127.0.0.1:${p}${path}`,{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify(body)});
  try{
    let r=await call('/v1/chat/completions',{model:'nemochonk-nano-95b-a7b-gsq-rco-iq3_xxs',messages:[]});
    assert.equal(r.status,200);assert.equal((await r.json()).model,'nemochonk-gsq-rco-iq3_xxs');
    r=await call('/v1/chat/completions',{model:'qwen4-35b-a3b-gsq-rco-iq3_xxs',messages:[]});
    assert.equal(r.status,200);assert.equal((await r.json()).model,'qwen4-35b-a3b-gsq-rco-iq3_xxs');
    const before=received.length;
    r=await call('/v1/chat/completions',{model:'glimmer-gsq-rco-iq3_xxs',messages:[]});
    assert.equal(r.status,404);assert.equal((await r.json()).error.code,'model_not_found');
    r=await call('/v1/chat/completions',{model:'gsq-rco-iq3_xxs',messages:[]});
    assert.equal(r.status,400);
    const err=(await r.json()).error;
    assert.equal(err.param,'model');
    assert.match(err.message,/nemochonk-gsq-rco-iq3_xxs/);
    assert.match(err.message,/qwen4-35b-a3b-gsq-rco-iq3_xxs/);
    assert.equal(received.length,before,'neither missing family nor ambiguous bare suffix reached the engine');
  }finally{await close(gateway);await close(engine);}
});

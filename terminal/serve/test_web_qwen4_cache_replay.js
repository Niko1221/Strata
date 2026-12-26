"use strict";
const assert = require("node:assert/strict");
const {readFileSync}=require("node:fs");
const vm=require("node:vm");
const src=readFileSync(process.argv[2] || require("node:path").join(__dirname, "web", "app.js"), "utf8");
const start=src.includes("const qwen4CacheReplies =") ? src.indexOf("const qwen4CacheReplies =") : src.indexOf("function apiMessages()");
const end=src.indexOf("function busyHint()",start);
const gen=src.indexOf("const reasoningScopes =");
const genEnd=src.indexOf('$("composer").onsubmit',gen);
assert.ok(start>=0&&end>start&&gen>=0&&genEnd>gen);
function harness(){
 const sent=[];
 let term="stop",done=true;
 const ctxt={crypto:require("node:crypto").webcrypto,messages:[],busy:null,health:{family:"qwen4",model:"test-ultra"},settings:{temperature:0,thinking:"high",mcp:false},
  mcpInfo:{tools:0},thinkingForFamily:v=>v,renderChat(){},appendReply:()=>({}),refreshAfterReply(){},$:()=>({lastElementChild:{}}),
  AbortController,TextEncoder,TextDecoder,performance,setTimeout:()=>1,clearTimeout(){},window:{addEventListener(){},removeEventListener(){}},document:{addEventListener(){},removeEventListener(){}},
  setBusy(){},paintLive(){},projectionLoaded:()=>false,headers:()=>({}),requestAnimationFrame:()=>1,cancelAnimationFrame(){},
  updateAssistant(){},scrollDown(){},saveChat(){},settlePending(){},toast(){},fmt:String,tr:(_k,s)=>s,userText:m=>m.text,
  fetch:async (_u,o)=>{
   sent.push(JSON.parse(o.body));
   const events=[{choices:[{delta:{reasoning_content:"Synthetic reasoning"}}]},{choices:[{delta:{content:"Answer"}}]}, {choices:[{delta:{},finish_reason:term}],usage:{completion_tokens:5}}];
   const data=events.map(x=>"data: "+JSON.stringify(x)+"\n").join("")+(done?"data: [DONE]\n":"");
   let read=false;return {ok:true,body:{getReader:()=>({read:async ()=>read?{done:true}:(read=true,{value:new TextEncoder().encode(data),done:false}),cancel:async ()=>{}})}};
  }};
 vm.createContext(ctxt);
 vm.runInContext(src.slice(start,end)+"\n"+src.slice(gen,genEnd),ctxt);
 return {ctxt,sent, reply:async(t="stop",d=true)=>{term=t;done=d;ctxt.messages.push({role:"user",text:"Synthetic question"});await ctxt.generateReply();}};
}
(async ()=>{
 let passed=0;
 const check=async(name,set,expected)=>{
  const h=harness();
  let phase={};if(set?.before)phase=await set.before(h)||{};
  await h.reply(phase.term,phase.done);
  if(set?.after) await set.after(h);
  await h.reply();
  assert.equal(h.sent[1].messages[1].reasoning_content,expected,name);
  passed++;
 };
 await check("completed same-model high-thinking turn",null,"Synthetic reasoning");
 await check("model switched",{after:({ctxt})=>ctxt.health.model="another-ultra"},undefined);
 await check("effort switched",{after:({ctxt})=>ctxt.settings.thinking="low"},undefined);
 await check("non-Qwen4 generation",{before:({ctxt})=>{ctxt.health.family="inkling2"}},undefined);
 await check("thinking off",{before:({ctxt})=>{ctxt.settings.thinking="none"}},undefined);
 await check("truncated",{before:()=>({term:"length"})},undefined);
 await check("stream ended without DONE",{before:()=>({done:false})},undefined);
 await check("edited visible answer",{after:({ctxt})=>ctxt.messages[1].text="Edited"},undefined);
 await check("edited rationale",{after:({ctxt})=>ctxt.messages[1].reasoning="Edited"},undefined);
 await check("imported or restored JSON",{after:({ctxt})=>ctxt.messages[1]=JSON.parse(JSON.stringify(ctxt.messages[1]))},undefined);
 await check("interrupted",{after:({ctxt})=>ctxt.messages[1].interrupted=true},undefined);
 await check("reply with skipped tool event",{after:({ctxt})=>ctxt.messages[1].tools=[{state:"skipped"}]},undefined);
 const h=harness();await h.reply();await h.reply();await h.reply();
 assert.equal(h.sent[2].messages[1].reasoning_content,"Synthetic reasoning");
 assert.equal(h.sent[2].messages[3].reasoning_content,"Synthetic reasoning");
 assert.equal(h.sent[2].reasoning_effort,"high");
 assert.match(h.sent[0].strata_conversation_id, /^[a-f0-9]{32}$/);
 assert.equal(h.sent[0].strata_conversation_id, h.sent[2].strata_conversation_id);
 const previous=h.ctxt.messages;
 h.ctxt.messages=[];
 await h.reply();
 assert.notEqual(h.sent[0].strata_conversation_id,h.sent[3].strata_conversation_id);
 h.ctxt.messages=previous;
 await h.reply();
 assert.equal(h.sent[0].strata_conversation_id,h.sent[4].strata_conversation_id);
 console.log((passed+1)+" Qwen4 stream-to-next-request cases passed");
})().catch(e=>{console.error(e);process.exitCode=1;});

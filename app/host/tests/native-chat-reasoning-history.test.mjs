import test from 'node:test';
import assert from 'node:assert/strict';
import http from 'node:http';
import {proxyCompletion} from '../server/inference.mjs';
const history=[
 {role:'user',content:'Capital of Italy?',reasoning:'a user message has no reasoning to send'},
 {role:'assistant',content:'Rome.',reasoning:'The user asks for the capital of Italy.',model:'Qwen4 local'},
 {role:'user',content:'Thanks.'},
 {role:'assistant',content:'You are welcome.',reasoning:'',model:'Qwen4 local'},
 {role:'assistant',content:'From an API connection.',reasoning:'remote reasoning',model:'Qwen4 local',remoteModel:true},
 {role:'assistant',content:'From another local model.',reasoning:'other reasoning',model:'Other local'},
 {role:'assistant',content:'Older answer, no reasoning kept.',model:'Qwen4 local'},
];
async function sent(options){
 let received;
 const server=http.createServer(async(req,res)=>{let text='';for await(const c of req)text+=c;received=JSON.parse(text);res.writeHead(200,{'content-type':'text/event-stream'});res.end('data: {"choices":[{"delta":{"content":"Paris."}}]}\n\ndata: [DONE]\n\n');});
 await new Promise(r=>server.listen(0,'127.0.0.1',r));
 try{
  await proxyCompletion({baseUrl:`http://127.0.0.1:${server.address().port}/v1`,modelId:'qwen4',message:'And of France?',history,onFrame:()=>{},signal:new AbortController().signal,...options});
  return received.messages;
 }finally{server.closeAllConnections();await new Promise(r=>server.close(r));}
}
const plain=[
 {role:'user',content:'Capital of Italy?'},
 {role:'assistant',content:'Rome.'},
 {role:'user',content:'Thanks.'},
 {role:'assistant',content:'You are welcome.'},
 {role:'assistant',content:'From an API connection.'},
 {role:'assistant',content:'From another local model.'},
 {role:'assistant',content:'Older answer, no reasoning kept.'},
 {role:'user',content:'And of France?'},
];
test('native chat sends an earlier answer of the same local model back with its reasoning, so the engine can continue from the tokens it generated',async()=>{
 const expected=structuredClone(plain);
 expected[1].reasoning_content='The user asks for the capital of Italy.';
 assert.deepEqual(await sent({reasoningOf:'Qwen4 local'}),expected);
});
test('without a model to replay reasoning to, the history goes as role and content only',async()=>{
 assert.deepEqual(await sent({}),plain);
});

import test from 'node:test';
import assert from 'node:assert/strict';
import {displayReading,isStale,retainReadings,requestStatus} from '../src/lib/monitor-display.ts';

const last={state:'done',tps:19,promptTps:505};
const data={phase:'idle',queue:{running:0,waiting:0},requests:[last],outputTps:0,promptTps:320};
test('only idle shows previous throughput, including when a new rate is missing',()=>{
 assert.equal(displayReading(data).rate,19);
 assert.equal(displayReading({...data,phase:'reading'}).rate,320);
 assert.equal(displayReading({...data,phase:'generating'}).rate,0);
 assert.equal(displayReading({...data,phase:'generating',telemetry:{throughput:'unavailable'}}).rate,null);
 assert.equal(displayReading({...data,phase:'thinking'}).status,'Thinking');
 assert.equal(displayReading({...data,queue:{waiting:1}}).rate,null);
 assert.equal(displayReading({...data,queue:{running:1}}).status,'Active');
});
test('failed and interrupted requests are never the last completed reply',()=>{
 for(const [finishReason,status] of [['error','Error'],['cancel','Stopped'],['disconnect','Stopped'],['length','Max tokens']]){
  const request={state:'done',finishReason,tps:10};
  assert.equal(requestStatus(request),status);
  assert.equal(displayReading({...data,requests:[request,last]}).rate,finishReason==='length'?10:19);
 }
});
test('engine age has a hard boundary, an unknown time cannot be treated as an age',()=>{
 assert.equal(isStale(1000,10999),false);
 assert.equal(isStale(1000,11000),true);
 assert.equal(isStale(NaN,11000),false);
});
test('a transient poll loss retains a reading only for the same model, load and device set',()=>{
 const prior={id:'a',loadedAt:'initial',gpus:[1],model:'q',metrics:{time:1},status:'ready',phase:'thinking'};
 const lost={...prior,phase:'unavailable',metrics:null};
 const merge=extra=>retainReadings({instances:[{...lost,...extra}]},[prior]);
 assert.equal(merge({}).native.instances[0].phase,'thinking');
 assert.ok(merge({}).interrupted.has('a'));
 assert.equal(lost.metrics,null);
 for(const change of [{model:'z'},{id:'b'},{loadedAt:'new'},{status:'loading'},{gpus:[2]}])assert.equal(merge(change).native.instances[0].metrics,null);
 assert.equal(merge(prior).interrupted.size,0);
});

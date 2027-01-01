import test from 'node:test';
import assert from 'node:assert/strict';

test('confirmed attach misses are scoped to one window, chat and request, capped and short lived', async t => {
  const values = new Map();
  const prior = Object.getOwnPropertyDescriptor(globalThis, 'sessionStorage');
  Object.defineProperty(globalThis,'sessionStorage',{configurable:true,value:{
    getItem:k=>values.get(k),setItem:(k,v)=>values.set(k,v),
  }});
  t.after(()=>prior ? Object.defineProperty(globalThis,'sessionStorage',prior) : Reflect.deleteProperty(globalThis,'sessionStorage'));
  t.mock.timers.enable({apis:['Date'],now:1000});
  const a = await import('../src/lib/attach-misses.ts');
  for(let i=0;i<80;i++) a.recordAbsent('Alpha',String(i));
  a.saveAbsent();
  const b = await import('../src/lib/attach-misses.ts?reloaded');
  assert.equal(b.recentlyAbsent('Alpha','0'),false);
  assert.equal(b.recentlyAbsent('Alpha','79'),true);
  assert.equal(b.recentlyAbsent('Beta','79'),false);
  t.mock.timers.tick(60_000);
  assert.equal(b.recentlyAbsent('Alpha','79'),false);
});

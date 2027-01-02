import test from 'node:test';
import assert from 'node:assert/strict';
import http from 'node:http';
import { once } from 'node:events';
import { libraryStartup } from '../server/chat-startup.mjs';
import { projectSearch } from '../server/project-search.mjs';
import { readFileSync } from 'node:fs';
import { mkdtemp, mkdir, writeFile, readFile, rm } from 'node:fs/promises';
import { join } from 'node:path';
import { tmpdir } from 'node:os';

test('startup responds during migration, withholds mutations, and offers a retry without exposing raw errors',async t=>{
  const host='127.0.0.1';
  const s=http.createServer();
  t.after(()=>s.close());
  const startup=libraryStartup(s,{port:0,host,packaged:true});
  startup.progress({phase:'copy',done:32,total:76});
  await once(s,'listening');
  const get=(path,method='GET')=>new Promise((resolve,reject)=>{
    const req=http.request({hostname:host,port:s.address().port,path,method,headers:{host:host+':0'}},res=>{
      let text='';res.on('data',d=>text+=d);res.on('end',()=>resolve({status:res.statusCode,text}));
    });
    req.on('error',reject);req.end();
  });
  assert.match((await get('/')).text,/32 of 76/);
  assert.equal(JSON.parse((await get('/api/health')).text).ready,false);
  assert.equal((await get('/api/chats/demo','PUT')).status,503);
  const pending=startup.retry({code:'disk-full',message:'sensitive-file-path'});
  const doc=(await get('/')).text;
  assert.match(doc,/Free some space/);assert.doesNotMatch(doc,/sensitive-file-path/);
  assert.equal((await get(doc.match(/action="([^"]+)"/)[1],'POST')).status,303);
  await pending;
  const held=startup.retry({code:'EBUSY',message:'x'}), busy=(await get('/')).text;
  assert.match(busy,/Another program is using the file with your chats/);
  await get(busy.match(/action="([^"]+)"/)[1],'POST'); await held;
  startup.finish((req,res)=>res.end('Ready'),()=>{});
  assert.equal((await get('/')).text,'Ready');
});

test('the look at the hardware, about 3 s on Windows, runs beside the opening of the chats and not behind it',()=>{
  const host=readFileSync(new URL('../server/index.mjs',import.meta.url),'utf8');
  const look=host.indexOf('= hardware.detect({ force: true });'),chats=host.indexOf('await openLibrary();'),use=host.indexOf('const boot = await ');
  assert.ok(look>0&&look<chats&&chats<use,[look,chats,use].join(' '));
});

test('cancelled searches and clearing rebuildable indexes keep the workspace intact',async t=>{
  const dir=await mkdtemp(join(tmpdir(),'strata-project-'));
  const api=projectSearch(dir);
  t.after(async()=>{await api.close();await rm(dir,{recursive:true,force:true});});
  const folder=join(dir,'a');
  await mkdir(folder);
  const file=join(folder,'sample.js'), source='export function exampleBanana() { return 7 }';
  await writeFile(file,source);
  await writeFile(join(folder,'large.md'),'x'.repeat(530000));
  const request={workspacePath:folder,query:'exampleBanana'};
  const controller=new AbortController();
  const cancelled=api.searchWorkspace(request,controller.signal);
  controller.abort();
  await assert.rejects(cancelled,/cancelled/);
  const report=await api.searchWorkspace(request);
  assert.equal(report.stats.partial,true);
  assert(report.results.length);
  assert((await api.usage([folder])).indexes.bytes>0);
  await api.removeWorkspace(folder);
  assert.equal((await api.usage([folder])).indexes.bytes,0);
  assert.equal(await readFile(file,'utf8'),source);
  assert((await api.searchWorkspace(request)).results.length);
});

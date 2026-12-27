/** On-demand worker. No scans, polling or open database until a request. */
import { Worker, workerData, parentPort, isMainThread } from 'node:worker_threads';
import { join } from 'node:path';
import { readdirSync, lstatSync } from 'node:fs';

function usage({dataDir, projects}) {
  function measure(path, deep = false) {
    let count = 0, bytes = 0, partial = false;
    function walk(dir, level) {
      if (level > 12 || count >= 20000) { partial = true; return; }
      let children;
      try { children = readdirSync(dir, {withFileTypes:true}); }
      catch (err) { if (err.code !== 'ENOENT') partial = true; return; }
      for (const entry of children) {
        if (++count > 20000) { partial = true; break; }
        const file = join(dir,entry.name);
        if (deep && entry.isDirectory()) walk(file,level+1);
        if (!entry.isFile()) continue;
        try { bytes += lstatSync(file).size; } catch { partial = true; }
      }
    }
    walk(path,0);
    return {bytes,partial};
  }
  const staged = [...new Set(projects)].map(root=>measure(join(root,'.strata','attachments')));
  return {
    history: measure(join(dataDir,'history'),true),
    uploads: measure(join(dataDir,'uploads')),
    attachments: { bytes:staged.reduce((sum,n)=>sum+n.bytes,0), partial:staged.some(n=>n.partial) },
    indexes: measure(join(dataDir,'memory','workspaces')),
  };
}

if (!isMainThread && workerData?.strataSearch) {
  const {createWorkspaceIndexManager} = await import('./workspace-index.mjs');
  const manager = createWorkspaceIndexManager({dataDir:workerData.dataDir});
  parentPort.on('message', ({key, method, args, flag}) => {
    try {
      if (method === 'searchWorkspace') args.cancelled = () => Atomics.load(flag,0) !== 0;
      const result = method === 'usage' ? usage({dataDir:workerData.dataDir,projects:args}) : manager[method](args);
      parentPort.postMessage({key,result});
    } catch (e) { parentPort.postMessage({key,error:e.message}); }
  });
}

export function projectSearch(dataDir) {
  let worker, sequence=0;
  const calls = new Map();
  function start() {
    const thread = new Worker(new URL(import.meta.url), {
      workerData:{strataSearch:true,dataDir},execArgv: [],
    });
    function fail(err) {
      if (worker !== thread) return;
      worker = undefined;
      for (const callback of [...calls.values()]) callback(err);
    }
    thread.on('error',fail);
    thread.on('exit',()=>fail(new Error('Workspace search ended. Try again.')));
    thread.on('message',({key,result,error})=>calls.get(key)?.(error ? new Error(error) : null,result));
    return thread;
  }
  function call(method,args,signal) {
    signal?.throwIfAborted();
    worker ??= start();
    worker.ref();
    return new Promise((resolve,reject)=>{
      const key = ++sequence;
      const flag = new Int32Array(new SharedArrayBuffer(4));
      const cancel = () => Atomics.store(flag,0,1);
      signal?.addEventListener('abort',cancel,{once:true});
      calls.set(key,(err,value)=>{
        calls.delete(key);
        signal?.removeEventListener('abort',cancel);
        if (!calls.size) worker?.unref();
        if (err) reject(err); else resolve(value);
      });
      worker.postMessage({key,method,args,flag});
    });
  }
  return {
    searchWorkspace:(query,signal)=>call('searchWorkspace',query,signal),
    removeWorkspace:root=>call('removeWorkspace',root),
    usage:roots=>call('usage',roots),
    async close() {
      if (!worker) return;
      await call('close');
      await worker?.terminate();
    },
  };
}

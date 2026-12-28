/** On-demand worker. No scans, polling or open database until a request. */
import './safe-rm.mjs';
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
  const {normalizeWorkspaceKey} = await import('./cognitive-memory.mjs');
  const manager = createWorkspaceIndexManager({dataDir:workerData.dataDir});
  const jobs = new Set();     // the searches that run, one per folder
  const last = new Map();     // folder -> its newest call; calls of one folder follow each other
  /** One turn of about 30 ms for the search that has worked least. One that was stopped or whose time is over counts from 0 again, once: it soon ends, and a small folder does not wait behind many of them. */
  function turn() {
    for (const job of jobs) if (!job.due && (job.args.cancelled() || Date.now() > job.args.until)) { job.due = true; job.used = 0; }
    const job = [...jobs].sort((a,b)=>a.used-b.used)[0], from = performance.now();
    try {
      let step;
      do step = job.steps.next(); while (!step.done && performance.now()-from < 30);
      job.used += performance.now()-from;
      if (step.done) { jobs.delete(job); job.resolve(step.value); }
    } catch (e) { jobs.delete(job); job.reject(e); }
    if (jobs.size) setImmediate(turn);
  }
  const search = args => new Promise((resolve,reject)=>{
    jobs.add({args,resolve,reject,used:0,steps:manager.searchSteps(args)});
    if (jobs.size === 1) setImmediate(turn);
  });
  async function inOrder(root, work) {
    const folder = normalizeWorkspaceKey(root), before = last.get(folder);
    const own = (async()=>{ await before?.catch(()=>{}); return work(); })();
    last.set(folder,own);
    try { return await own; } finally { if (last.get(folder) === own) last.delete(folder); }
  }
  parentPort.on('message', async ({key, method, args, flag}) => {
    try {
      let result;
      if (method === 'usage') result = usage({dataDir:workerData.dataDir,projects:args});
      else if (method === 'removeWorkspace') result = await inOrder(args,()=>manager.removeWorkspace(args));
      else if (method === 'close') { await Promise.allSettled(last.values()); manager.close(); }
      else {
        args.cancelled = () => Atomics.load(flag,0) !== 0;
        result = await inOrder(args.workspacePath,()=>search(args));
      }
      parentPort.postMessage({key,result});
    } catch (e) { parentPort.postMessage({key,error:e.message}); }
  });
}

/** The answer of workspace_search as the model reads it. */
export function searchText({stats, results}) {
  const of = stats.foundFiles > stats.indexedFiles ? ` of at least ${stats.foundFiles}` : '';
  const coverage = stats.unfinished
    ? ` The index is not complete yet: ${stats.indexedFiles}${of} files are read so far, so code can be missing here. Search again: the next search goes on reading. For an exact name you can also use grep.`
    : stats.left?.length ? ` Not in the index: ${stats.left.slice(0, 3).join(', ')}${stats.left.length > 3 ? ' and more' : ''} (too big, unreadable, or too many files). Use grep there.` : '';
  if (!results.length) return `No matching code excerpts in ${stats.indexedFiles} indexed files.${coverage}`;
  const formatted = results.map((r, idx) => `[#${idx + 1}] ${r.header} (score ${r.score})\n${r.snippet}`).join('\n\n---\n\n');
  return `Found ${results.length} hybrid match(es) across ${stats.indexedFiles} indexed files.${coverage}\n\n${formatted}`;
}

/** After this time a search stops reading files and answers from what is read. It must stay well below the wait in strata-memory-mcp.mjs. */
export const SEARCH_MS = 25_000;

export function projectSearch(dataDir, {limitMs = SEARCH_MS} = {}) {
  let worker, sequence=0;
  const calls = new Map(), cancels = new Set();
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
      cancels.add(cancel);
      calls.set(key,(err,value)=>{
        calls.delete(key); cancels.delete(cancel);
        signal?.removeEventListener('abort',cancel);
        if (!calls.size) worker?.unref();
        if (err) reject(err); else resolve(value);
      });
      worker.postMessage({key,method,args,flag});
    });
  }
  return {
    searchWorkspace:(query,signal)=>call('searchWorkspace',{...query,until:Date.now()+limitMs},signal),
    removeWorkspace:root=>call('removeWorkspace',root),
    usage:roots=>call('usage',roots),
    async close() {
      if (!worker) return;
      for (const cancel of cancels) cancel();
      await call('close');
      await worker?.terminate();
    },
  };
}

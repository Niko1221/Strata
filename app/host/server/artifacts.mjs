import { execFile } from 'node:child_process';
import { promisify } from 'node:util';
import { existsSync, lstatSync, readdirSync, rmSync, statSync } from 'node:fs';
import { mkdir, mkdtemp, realpath, stat, writeFile } from 'node:fs/promises';
import { basename, dirname, extname, join, resolve, sep } from 'node:path';
import { externalEnvironment } from './external-env.mjs';
const run=(command,args)=>promisify(execFile)(command,args,{env:externalEnvironment()});   // xdg-open and the apps it starts: the environment the AppImage was started from
const extensions=new Set(['.md','.txt','.pdf','.html','.htm','.png','.jpg','.jpeg','.webp','.gif','.svg','.csv','.ts','.tsx','.js','.jsx','.py','.json','.css','.rs','.go','.sh','.mp4','.webm']);
/** A request this opener will not carry out (a scheme other than http(s), a file outside the previews): a 400 with its reason, not a server error. */
const refused=message=>Object.assign(new Error(message),{status:400});
export async function openArtifact(body,{examplesDir,previewsDir,platform=process.platform,launch=run}) {
  if(!['open','reveal'].includes(body.action))throw refused('Choose Open or Show in file explorer.');
  if(typeof body.url==='string') {
    // #4721: a web address goes to the person's default browser (the app window drops window.open: WebView2 has no new-window handler). http and https only, no shell.
    if(body.action!=='open')throw refused('A web address can only be opened.');
    let address;try{address=new URL(body.url);}catch{throw refused('This is not a web address.');}
    if(!['http:','https:'].includes(address.protocol)||body.url.length>4096)throw refused('Only http and https addresses can be opened.');
    if(platform==='darwin')await launch('open',[address.href]);
    else if(platform==='win32')await launch('rundll32.exe',['url.dll,FileProtocolHandler',address.href]);
    else await launch('xdg-open',[address.href]);
    return {ok:true};
  }
  let file;
  if(typeof body.path==='string') {
    // Only public example assets can be addressed by path. Never accept host paths.
    if(!body.path.startsWith('/examples/'))throw refused('This file is not a local preview.');
    const base=await realpath(examplesDir);
    file=await realpath(resolve(base,body.path.slice('/examples/'.length)));
    if(!file.startsWith(base+sep)||!(await stat(file)).isFile())throw refused('This file is not a local preview.');
  } else {
    const name=basename(String(body.name??'document.txt')).replace(/[^\w. -]/g,'_').slice(0,120);
    if(!extensions.has(extname(name).toLowerCase()))throw refused('This file type cannot be opened from a preview.');
    if(typeof body.content!=='string'&&typeof body.base64!=='string')throw refused('No file content was supplied.');
    const bytes=typeof body.base64==='string'?Buffer.from(body.base64,'base64'):Buffer.from(body.content,'utf8');
    if(bytes.length>20*1024*1024)throw refused('Choose a file smaller than 20 MB.');
    await mkdir(previewsDir,{recursive:true});const folder=await mkdtemp(join(previewsDir,'preview-'));
    file=join(folder,name);await writeFile(file,bytes,{flag:'wx',mode:0o600});
  }
  if(!extensions.has(extname(file).toLowerCase()))throw refused('This file type cannot be opened from a preview.');
  if(platform==='darwin')await launch('open',body.action==='reveal'?['-R',file]:[file]);
  else if(platform==='win32')await launch('explorer.exe',body.action==='reveal'?[`/select,${file}`]:[file]);
  else await launch('xdg-open',[body.action==='reveal'?dirname(file):file]);
  return {ok:true};
}

/**
 * Whole outputs of tools in the system's temp folder: dsh-subprocess (the Harness never removes them) and dsh-spill (one folder per session; the
 * Harness keeps them for 30 days). The folders stay, an agent may be using them. A link inside is never followed.
 */
export function sweepShellOutputs(temp, { keepMs = 7 * 864e5, now = Date.now() } = {}) {
  let removed = 0;
  const sweep = dir => {
    try {
      for (const entry of readdirSync(dir, { withFileTypes: true })) {
        const path = join(dir, entry.name);
        if (entry.isDirectory()) sweep(path);
        else if (entry.isFile()) try { if (now - lstatSync(path).mtimeMs > keepMs) { rmSync(path, { force: true }); removed++; } } catch { /* still in use */ }
      }
    } catch { /* another owner */ }
  };
  for (const entry of readdirSync(temp, { withFileTypes: true })) if (entry.isDirectory() && /^dsh-(?:subprocess|spill)-[A-Za-z0-9]{6}$/.test(entry.name)) sweep(join(temp, entry.name));
  return removed;
}

/** Delete temporary preview folders in `previewsDir` older than `maxAgeMs` (default 24h). */
export function sweepPreviews(previewsDir, maxAgeMs = 24 * 3600_000, { now = Date.now } = {}) {
  if (!previewsDir || !existsSync(previewsDir)) return 0;
  const cutoff = now() - maxAgeMs;
  let removed = 0;
  let entries;
  try { entries = readdirSync(previewsDir, { withFileTypes: true }); } catch { return 0; }
  for (const entry of entries) {
    if (!entry.name.startsWith('preview-')) continue;
    const full = join(previewsDir, entry.name);
    try {
      const st = statSync(full);
      if (st.mtimeMs <= cutoff) {
        rmSync(full, { recursive: true, force: true });
        removed++;
      }
    } catch { /* ignore race */ }
  }
  return removed;
}

/** Delete abandoned incoming engine upload files in `incomingDir` older than `maxAgeMs` (default 6h). */
export function sweepIncomingEngines(incomingDir, maxAgeMs = 6 * 3600_000, { now = Date.now } = {}) {
  if (!incomingDir || !existsSync(incomingDir)) return 0;
  const cutoff = now() - maxAgeMs;
  let removed = 0;
  let entries;
  try { entries = readdirSync(incomingDir, { withFileTypes: true }); } catch { return 0; }
  for (const entry of entries) {
    const full = join(incomingDir, entry.name);
    try {
      const st = statSync(full);
      if (st.mtimeMs <= cutoff) {
        rmSync(full, { recursive: true, force: true });
        removed++;
      }
    } catch { /* ignore race */ }
  }
  return removed;
}

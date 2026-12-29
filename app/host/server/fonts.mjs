import {execFile} from 'node:child_process';
import {promisify} from 'node:util';
import {win32BridgeRequest} from './win32-bridge.mjs';
const execute=promisify(execFile);
let cached=null;

function parseWindowsRegistryFonts(raw){
 const names=[];
 for(const line of String(raw??'').split(/\r?\n/)){
  const m=/^\s+(.+?)\s+REG_SZ\s+/i.exec(line);
  if(!m)continue;
  const base=m[1].replace(/\s*\((?:TrueType|OpenType|All res)\)\s*$/i,'').replace(/\s+(?:Bold|Italic|Oblique|Light|Medium|Semibold|SemiBold|Black|Thin|ExtraLight|ExtraBold|Regular|Condensed|Narrow)+$/gi,'').trim();
  if(base&&!/&/.test(base))names.push(base);
 }
 return names;
}

export async function systemFonts({platform=process.platform,run=execute,bridge=win32BridgeRequest}={}){
 if(cached&&platform===process.platform&&run===execute&&bridge===win32BridgeRequest)return cached;
 const read=(cmd,args)=>run(cmd,args,{timeout:20000,maxBuffer:16*1024*1024,windowsHide:true});
 try{
  let names=[];
  if(platform==='darwin'){
   const {stdout}=await read('/usr/sbin/system_profiler',['SPFontsDataType','-json','-detailLevel','mini']);
   const collect=value=>{if(!value||typeof value!=='object')return;if(typeof value.family==='string')names.push(value.family);for(const nested of Object.values(value))if(typeof nested==='object')collect(nested);};collect(JSON.parse(stdout));
  }else if(platform==='win32'){
   // Prefer native DirectWrite enumeration via the Tauri desktop bridge (zero PowerShell, #12270).
   const direct=bridge?await bridge('/shell/win32/fonts',{timeoutMs:5000}):null;
   if(direct?.ok&&Array.isArray(direct.fonts)){
    names=direct.fonts;
   }else{
    const {stdout}=await read('reg.exe',['query','HKLM\\SOFTWARE\\Microsoft\\Windows NT\\CurrentVersion\\Fonts']);
    names=parseWindowsRegistryFonts(stdout);
   }
  }else{
   const {stdout}=await read('fc-list',['-f','%{family}\n']);names=stdout.split(/[\n,]/);
  }
  const fonts=[...new Set(names.filter(name=>typeof name==='string').map(name=>name.trim()).filter(Boolean))].sort((a,b)=>a.localeCompare(b));
  const result={fonts,available:fonts.length>0};if(platform===process.platform&&run===execute&&bridge===win32BridgeRequest)cached=result;return result;
 }catch{return{fonts:[],available:false};}
}

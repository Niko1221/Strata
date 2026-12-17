import {execFileSync} from 'node:child_process';
import {createHash} from 'node:crypto';
import {existsSync,lstatSync,mkdirSync,mkdtempSync,readFileSync,readdirSync,renameSync,rmSync,writeFileSync} from 'node:fs';
import {basename,join,resolve} from 'node:path';
import {pathToFileURL} from 'node:url';

const ledger=readFileSync(new URL('./irodori-source.json',import.meta.url));
const spec=JSON.parse(ledger);
const binaries=['irodori-cpu-worker.exe','irodori-cpu-say.exe'];
const payload=['LICENSE','NOTICE.md',...binaries.map(name=>'bin/'+name)];

function checked(path,name) {
  if(!lstatSync(path).isFile()) throw new Error('Not a regular file: '+name);
  const bytes=readFileSync(path);
  if(createHash('sha256').update(bytes).digest('hex')!==spec.sha256[name])
    throw new Error('Irodori SHA256 mismatch: '+name);
  return bytes;
}
function exact(dir,names) {
  if(!lstatSync(dir).isDirectory() || JSON.stringify(readdirSync(dir).sort())!==JSON.stringify([...names].sort()))
    throw new Error('Unexpected Irodori contents: '+dir);
}
export function verifyIrodori(dir) {
  exact(dir,['bin','SOURCE.json','LICENSE','NOTICE.md']);
  exact(join(dir,'bin'),binaries);
  const receipt=join(dir,'SOURCE.json');
  if(!lstatSync(receipt).isFile() || !readFileSync(receipt).equals(ledger)) throw new Error('Unexpected Irodori ledger');
  for(const name of payload) checked(join(dir,name),name);
}
export function stageIrodori(source,build,harness) {
  const git=(...args)=>execFileSync('git',args,{cwd:source,encoding:'utf8'}).trim();
  if(git('rev-parse','HEAD')!==spec.commit || git('status','--porcelain')) throw new Error('Unexpected Irodori source');
  const dest=join(harness,'irodori-cpu');
  if(existsSync(dest)) return verifyIrodori(dest);
  mkdirSync(harness,{recursive:true});
  const temp=mkdtempSync(join(harness,'.irodori-'));
  try {
    mkdirSync(join(temp,'bin'));
    for(const name of payload) {
      const input=join(name.startsWith('bin/')?build:source,basename(name));
      writeFileSync(join(temp,name),checked(input,name));
    }
    writeFileSync(join(temp,'SOURCE.json'),ledger);
    verifyIrodori(temp);
    renameSync(temp,dest);
  } finally { rmSync(temp,{recursive:true,force:true}); }
}
if(process.argv[1] && import.meta.url===pathToFileURL(process.argv[1]).href) {
  const [source,build,out]=process.argv.slice(2);
  if(!source || !build) throw new Error('Usage: stage-irodori.mjs <clean checkout> <Ninja build> [harness]');
  stageIrodori(source,build,out??resolve(import.meta.dirname,'../src-tauri/resources/harness'));
}

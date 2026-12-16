import {spawn} from 'node:child_process';
import {existsSync} from 'node:fs';
import {resolve} from 'node:path';

function wave(rate, chunks, size) {
  const h = Buffer.alloc(44);
  h.write('RIFF'); h.writeUInt32LE(size+36,4); h.write('WAVEfmt ',8);
  h.writeUInt32LE(16,16); h.writeUInt16LE(1,20); h.writeUInt16LE(1,22);
  h.writeUInt32LE(rate,24); h.writeUInt32LE(rate*2,28);
  h.writeUInt16LE(2,32); h.writeUInt16LE(16,34);
  h.write('data',36); h.writeUInt32LE(size,40);
  return Buffer.concat([h,...chunks]);
}

// Windows launcher at 2e1cc463: CPU only, no --device or --add-voice.
export async function runPdd(model,text,signal,launch=spawn) {
  const binary = ['../../harness','../../desktop/src-tauri/resources/harness']
    .map(root=>resolve(import.meta.dirname,root,'irodori-cpu/bin/irodori-cpu-worker.exe')).find(existsSync);
  if (!binary && launch===spawn) throw new Error('Irodori PDD startup failed: irodori-cpu-worker.exe missing.');
  signal.throwIfAborted();
  return new Promise((resolveAudio,reject)=>{
    const child = launch(binary,['worker',model,'--threads','2','--precision','int8','--low-memory'],
      {windowsHide:true,stdio:['pipe','pipe','ignore']});
    const chunks=[];
    let rate=0, size=0, ended=false, failure, pending='';
    function fail(reason) {
      failure ??= new Error(`Irodori PDD ${rate?'synthesis':'startup'} failed: ${reason}`);
      child.kill();
    }
    const abort=()=>fail('cancelled or timed out');
    signal.addEventListener('abort',abort,{once:true});
    child.on('error',e=>fail(e.code || 'worker unavailable'));
    child.stdin.on('error',()=>fail('worker input closed'));
    child.stdout.on('error',()=>fail('worker output closed'));
    function accept(m) {
      if (m.type==='fatal' || m.type==='error') return fail('worker reported '+m.type);
      if (!rate) {
        if (m.type!=='ready' || m.protocol!==4 || !Number.isInteger(m.model?.sample_rate) ||
            m.model.sample_rate<8000 || m.model.sample_rate>192000 || !/PDD/i.test(m.model.name))
          return fail('expected a PDD model and JSONL v4 ready');
        rate=m.model.sample_rate;
        child.stdin.write(JSON.stringify({type:'synthesize',id:'1',voice:'none',text,steps:4})+'\n');
        return;
      }
      if (ended || m.id!=='1') return fail('unexpected response');
      if (m.type==='chunk' && m.seq===chunks.length && typeof m.pcm==='string') {
        const pcm=Buffer.from(m.pcm,'base64');
        size+=pcm.length;
        if (!pcm.length || pcm.length%2 || pcm.toString('base64')!==m.pcm || size>64*1024*1024-44)
          return fail('invalid PCM');
        chunks.push(pcm);
      } else if (m.type==='end' && size && m.samples===size/2 && m.stop==='complete') {
        ended=true;
        child.stdin.end();
      } else fail('invalid chunk or incomplete audio');
    }
    child.stdout.setEncoding('utf8').on('data',data=>{
      pending+=data;
      if (pending.length>2*1024*1024) return fail('oversized JSON line');
      let pos;
      while (!failure && (pos=pending.indexOf('\n'))>=0) {
        try { accept(JSON.parse(pending.slice(0,pos))); }
        catch { fail('invalid JSONL v4'); }
        pending=pending.slice(pos+1);
      }
    });
    child.once('close',code=>{
      signal.removeEventListener('abort',abort);
      if (failure) reject(failure);
      else if (code!==0 || !ended || pending.trim()) reject(new Error(`Irodori PDD ${rate?'synthesis':'startup'} failed (exit ${code}).`));
      else resolveAudio(wave(rate,chunks,size));
    });
  });
}

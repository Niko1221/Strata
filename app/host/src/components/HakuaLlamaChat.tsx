import {useReadAloud} from '../lib/read-aloud';
import {useEffect,useRef,useState} from 'react';
import {tr} from '../lib/i18n';
import {api} from '../lib/client';
import {Btn,Dialog,ErrorNotice} from './ui';
import './HakuaLlamaChat.css';

export interface LlamaMemoryAccess {profileKey:string;profileRoot?:string;runtimeId:string;memorySessionId?:string;transport?:'native';nativeInstanceId?:string}
type Message={role:'user'|'assistant';content:string};

/** Memory conversation and credentials stay in this dialog's RAM, outside chat history. */
export function HakuaLlamaChat({access,onClose,onOpenNativePage}:{access:LlamaMemoryAccess;onClose:()=>void;onOpenNativePage?:()=>void}) {
  const [messages,setMessages]=useState<Message[]>([]);
  const [input,setInput]=useState(''),[problem,setProblem]=useState(''),[status,setStatus]=useState('');
  const [read,setRead]=useState(false),[save,setSave]=useState(false),[busy,setBusy]=useState(false);
  const [readAgent,setReadAgent]=useState(false),[agentNote,setAgentNote]=useState('');
  const [agentAvailable,setAgentAvailable]=useState(false);
  const [workspaces,setWorkspaces]=useState<{id:string;name:string}[]>([]);
  const [workspaceId,setWorkspaceId]=useState(''),[workspaceLocked,setWorkspaceLocked]=useState(false);
  const controller=useRef<AbortController|null>(null);
  const speaker=useReadAloud(access.runtimeId);
  const log=useRef<HTMLDivElement>(null);
  useEffect(()=>()=>controller.current?.abort(),[]);
  useEffect(()=>{
    let live=true;
    if(access.memorySessionId)void Promise.all([
      api.get<{enabled:boolean}>('/api/agent/memory'),
      api.get<{workspaces:{id:string;name:string}[]}>('/api/workspaces'),
    ]).then(([memory,folders])=>{if(live){setAgentAvailable(memory.enabled===true);setWorkspaces(folders.workspaces);}},()=>{});
    return()=>{live=false;};
  },[access.memorySessionId]);
  useEffect(()=>{log.current?.scrollTo({top:log.current.scrollHeight});},[messages,status]);
  const close=()=>{controller.current?.abort();onClose();};
  async function send(){
    if(busy||!input.trim()||(readAgent&&!workspaceId))return;
    const abort=new AbortController();controller.current=abort;
    const history=[...messages,{role:'user' as const,content:input.trim()}].slice(-31);
    const consent={read,store_summary:save,turn_id:crypto.randomUUID()};
    const agentConsent=readAgent?{read:true,workspace_id:workspaceId,session_id:access.memorySessionId}:undefined;
    if(readAgent)setWorkspaceLocked(true);
    setReadAgent(false);setAgentNote('');setRead(false);setSave(false);setInput('');setProblem('');setStatus(tr('Generating…'));setBusy(true);
    setMessages([...history,{role:'assistant',content:''}]);
    let answer='',done=false;
    try{
      const response=await fetch(access.transport==='native'?'/api/hakua/native-chat':'/api/hakua/chat',{method:'POST',signal:abort.signal,headers:{
        'content-type':'application/json',authorization:'Bearer '+access.profileKey,
      },body:JSON.stringify({runtimeId:access.runtimeId,messages:history,strata_memory:consent,
        ...(agentConsent?{agent_memory:agentConsent}:{}),stream:true,max_tokens:512})});
      if(!response.ok){const data=await response.json();throw new Error(typeof data.error==='string'?data.error:'Memory chat could not start.');}
      if(!response.body)throw new Error('The model returned no response.');
      const reader=response.body.getReader(),decoder=new TextDecoder();let pending='';
      const apply=(line:string)=>{
        if(!line.trim())return;
        const value=JSON.parse(line);
        if(value.error)throw new Error(value.error);
        if(value.type==='agent-memory')setAgentNote(value.status==='used'
          ?tr('Agent memory notes used for this turn: {0}',[value.count])
          :tr(value.status==='empty'?'No matching Agent memory notes were found.':
            value.status==='disabled'?'Agent memory is off. This turn continued without its notes.':
            'Agent memory was unavailable. This turn continued without its notes.'));
        const text=value.event?.choices?.[0]?.delta?.content;
        if(typeof text==='string'){
          answer+=text;
          setMessages([...history,{role:'assistant',content:answer}]);
        }
        if(value.response){answer=value.response.choices?.[0]?.message?.content??'';setMessages([...history,{role:'assistant',content:answer}]);}
        if(value.done){
          done=true;
          setStatus(tr(value.memory==='stored'?'Summary saved to Hakua-memory.':
            value.memory==='no-summary'?'The model did not return a useful summary. No memory was saved.':
            value.memory==='uncertain'?'Memory write is uncertain. This turn will not be saved again.':
            value.memory==='write-failed'?'The answer is complete, but its summary could not be saved.':
            value.memory==='unreported'?'The answer is complete. Summary saving was requested, but the native server did not report whether it was saved.':
            'This turn did not save a memory.'));
        }
      };
      try{
        while(true){
          const chunk=await reader.read();
          pending+=decoder.decode(chunk.value,{stream:!chunk.done});
          if(pending.length>2*1024*1024)throw new Error('The memory response was too large.');
          let end:number;
          while((end=pending.indexOf('\n'))>=0){apply(pending.slice(0,end));pending=pending.slice(end+1);}
          if(chunk.done){apply(pending);break;}
        }
        if(!done)throw new Error('The memory turn ended before completion.');
        if(answer && !abort.signal.aborted) void speaker.speak(answer);
      }finally{await reader.cancel().catch(()=>{});reader.releaseLock();}
    }catch(error){
      if(abort.signal.aborted)setStatus(tr('Stopped. A completed summary may already have been saved.'));
      else{setProblem(error instanceof Error?error.message:String(error));setStatus('');}
    }finally{if(controller.current===abort)controller.current=null;setBusy(false);}
  }
  return <Dialog open title={tr('Hakua memory chat')} onClose={close} wide className="hakua-memory-dialog"
    actions={<><Btn onClick={close}>{tr('Close')}</Btn>{onOpenNativePage?<Btn disabled={busy} onClick={onOpenNativePage}>{tr('Open native memory page')}</Btn>:null}{busy?<Btn onClick={()=>controller.current?.abort()}>{tr('Stop')}</Btn>:
      <Btn variant="primary" disabled={!input.trim()||(readAgent&&!workspaceId)} onClick={()=>void send()}>{tr('Send')}</Btn>}</>}>
    {speaker.reading && <button type="button" className="st-btn st-btn--sm" onClick={speaker.stop}>{tr('Stop reading aloud')}</button>}
      {speaker.problem && <span className="inline-error small" role="alert">{speaker.problem}</span>}
    <p>{tr('Choose read and save consent separately for each turn. This conversation stays in this window; only a consented summary enters Hakua-memory.')}</p>
    <div ref={log} className="hakua-memory-log" role="log" aria-label={tr('Memory conversation')} aria-busy={busy}>
      {messages.map((message,index)=><section key={index} className="hakua-memory-turn">
        <strong>{tr(message.role==='user'?'You':'Hakua')}</strong><p>{message.content}</p>
      </section>)}
    </div>
    {problem?<ErrorNotice message={problem}/>:null}
    <p className="small muted" role="status">{status}</p>
    {agentNote?<p className="small muted" role="status">{agentNote}</p>:null}
    <label className="input-field"><span>{tr('Message')}</span><textarea className="st-input" rows={4} maxLength={16384}
      value={input} disabled={busy} onChange={event=>setInput(event.target.value)}/></label>
    <div className="hakua-memory-consent">
      <label><input type="checkbox" checked={read} disabled={busy} onChange={event=>setRead(event.target.checked)}/>{tr('Read my saved memories for this turn')}</label>
      <label><input type="checkbox" checked={save} disabled={busy} onChange={event=>setSave(event.target.checked)}/>{tr('Save a summary after this answer completes')}</label>
    </div>
    {access.memorySessionId?<fieldset className="hakua-agent-memory" disabled={busy}>
      <legend>{tr('Read Agent memory in this chat')}</legend>
      {agentAvailable?<>
        <label className="input-field"><span>{tr('Agent memory workspace')}</span><select className="st-select" value={workspaceId}
          disabled={workspaceLocked} onChange={event=>setWorkspaceId(event.target.value)}>
          <option value="">{tr('Choose a workspace')}</option>
          {workspaces.map(workspace=><option key={workspace.id} value={workspace.id}>{workspace.name}</option>)}
        </select></label>
        <label><input type="checkbox" checked={readAgent} disabled={!workspaceId} onChange={event=>setReadAgent(event.target.checked)}/>{tr('Read Agent memory notes for this turn only')}</label>
        <p className="small muted">{tr('Only this workspace’s notes are read. Global notes are excluded. Saving still follows your separate choice. Answers and summaries you choose to save may reflect these notes.')}</p>
        {workspaceLocked?<p className="small muted">{tr('Close and reopen this chat to choose another memory workspace.')}</p>:null}
      </>:<p className="small muted">{tr('Enable Agent memory in Settings → Tools, then reopen this chat to read its notes.')}</p>}
    </fieldset>:null}
  </Dialog>;
}

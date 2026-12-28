import { useEffect, useLayoutEffect, useRef, useState } from 'react';
import { tr } from '../lib/i18n';
import { inWords } from '../lib/app-lines';
import { repairSession } from '../lib/session-repair';
import { recoverChatCopy, reviewChat, useStore } from '../lib/store';
import type { Session } from '../lib/types';
import { Btn, Dialog, Select } from './ui';

type Version = { token: string; rev: number; savedAt: string; kind: 'previous' | 'rejected'; messages: number };

async function read<T>(path: string, signal: AbortSignal): Promise<T> {
  const base = (globalThis as { __STRATA_HOST__?: string }).__STRATA_HOST__ ?? '';
  const result = await fetch(base + path, { signal, headers: { 'x-strata-client': 'ui' } });
  if (!result.ok) throw new Error('Unavailable');
  return result.json();
}

function Preview({ label, chat }: { label: string; chat: Session }) {
  const preview = useRef<HTMLDivElement>(null);
  useLayoutEffect(() => {
    const pane = preview.current;
    if (pane) pane.scrollTop = pane.scrollHeight;
  }, [chat.id, chat.updatedAt]);
  // Plain text only. Old versions must never run tools or load embedded media.
  return <section><strong>{label}</strong>
    <p>{chat.title} · {tr('{0} messages', [chat.messages.length])}</p>
    <div ref={preview} tabIndex={0} role="region" aria-label={label}>{chat.messages.slice(-6).map(inWords).map(m =>
      <p key={m.id}><b>{tr(m.role === 'user' ? 'You' : 'Assistant')}</b>{m.content.slice(0, 360)}{m.content.length > 360 ? '…' : ''}</p>)}</div>
  </section>;
}

/** Load only when requested. A conflict always preserves the local side before reloading the saved file. */
export function ChatVersions({ id }: { id: string }) {
  const local = useStore(s => s.sessions.find(chat => chat.id === id));
  const disputed = useStore(s => s.sessionSave?.reason === 'conflict' && s.sessionSave.failedIds.includes(id));
  const [versions, setVersions] = useState<Version[]>([]);
  const [token, setToken] = useState('');
  const [other, setOther] = useState<Session>();
  const [failed, setFailed] = useState(false);
  const [retry, setRetry] = useState(0);
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState('');
  const close = () => { if (!busy) reviewChat(null); };
  useEffect(() => {
    const controller = new AbortController();
    const path = '/api/chats/' + encodeURIComponent(id);
    const signal = controller.signal;
    const timeout = setTimeout(() => { controller.abort(); setFailed(true); }, 15_000);
    setFailed(false);
    setOther(undefined);
    void (async () => {
      let endpoint = path;
      if (!disputed) {
        const list = await read<{ versions: Version[] }>(path + '/conflicts', signal);
        if (signal.aborted) return;
        setVersions(list.versions);
        const selected = token || list.versions[0]?.token;
        if (!selected || !list.versions.some(v => v.token === selected)) throw new Error('Unavailable');
        endpoint += '/conflicts/' + encodeURIComponent(selected);
      }
      const result = await read<{ session: Session }>(endpoint, signal);
      if (result.session.id !== id) throw new Error('Mismatched chat');
      if (!signal.aborted) setOther(repairSession(result.session));
    })().catch(() => { if (!signal.aborted) setFailed(true); }).finally(() => clearTimeout(timeout));
    return () => { clearTimeout(timeout); controller.abort(); };
  }, [id, disputed, token, retry]);

  const expired = !!token && !versions.some(v => v.token === token);
  const source = disputed ? local : other;
  const save = async () => {
    if (!source || busy) return;
    setProblem(''); setBusy(true);
    try { await recoverChatCopy(source, disputed); }
    catch { setProblem(tr('Couldn’t save a separate copy. Both versions are unchanged.')); }
    finally { setBusy(false); }
  };
  return <Dialog open title={tr('Compare versions')} onClose={close} className="chat-versions"
    actions={<><Btn disabled={busy} onClick={close}>{tr('Cancel')}</Btn>
      <Btn variant="primary" disabled={!source || busy || !!local?.messages.at(-1)?.streaming} onClick={() => void save()}>
        {tr(busy ? 'Saving…' : disputed ? 'Save my changes separately' : 'Recover as new chat')}</Btn></>}>
    <p className="small muted">{tr(disputed
      ? 'This chat changed elsewhere. Saving a copy keeps your messages in a separate chat and reloads the original.'
      : 'Compare recent messages. Recovering a version leaves this chat unchanged.')}</p>
    {!disputed && (versions.length > 1 || (expired && versions.length > 0)) && <Select ariaLabel={tr('Saved version')} disabled={busy} translateLabels={false}
      value={token || versions[0].token}
      onChange={next => {
        if (next === (token || versions[0].token)) return;
        setOther(undefined);
        setProblem('');
        setToken(next);
      }}
      options={[
        ...(expired ? [{value:token, label:tr('Saved version unavailable.'), disabled:true}] : []),
        ...versions.map(v => ({
        value: v.token,
        label: [tr(v.kind === 'rejected' ? 'Other copy' : 'Earlier copy'), new Date(v.savedAt).toLocaleString(), tr('{0} messages', [v.messages])].join(' · '),
      }))]}/>}
    <div className="chat-versions__panes">
      {local && <Preview label={tr(disputed ? 'This window' : 'Current chat')} chat={local}/>}
      {other ? <Preview key={token} label={tr(disputed ? 'Saved chat' : 'Saved version')} chat={other}/> :
        failed ? <p role="status">{tr('Saved version unavailable.')} <Btn size="sm" onClick={() => setRetry(n => n + 1)}>{tr('Retry')}</Btn></p>
          : <p role="status">{tr('Loading…')}</p>}
    </div>
    {problem && <p role="alert">{problem}</p>}
  </Dialog>;
}

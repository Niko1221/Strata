import { useEffect, useState } from 'react';
import { api } from '../lib/client';
import { tr } from '../lib/i18n';
import type { ChatMessage, MemoryReference } from '../lib/types';
import { Btn, Dialog, IconBtn } from './ui';

interface Rule extends MemoryReference {
  title: string;
  content: string;
  kind: string;
  confirmed: boolean;
}
interface Review { enabled: boolean; workspacePath: string; memories: Rule[] }

export function ContextDisclosure({ message, sessionId }: { message: ChatMessage; sessionId: string }) {
  const limits = message.handoffLimits;
  return <div className="small muted">
    {!!message.memoriesUsed?.length && <WorkspaceRules sessionId={sessionId} used={message.memoriesUsed}/>}
    {limits && <details>
      <summary>{tr(limits.omitted && !limits.clipped && !limits.pictures && !limits.files
        ? 'Some earlier messages left out · Review' : 'Partial conversation carried over · Review')}</summary>
      {!!limits.omitted && <p>{tr('Messages left out: {0}', [limits.omitted])}</p>}
      {!!limits.clipped && <p>{tr('Messages shortened: {0}', [limits.clipped])}</p>}
      {!!limits.pictures && <p>{tr('Earlier pictures left out: {0}', [limits.pictures])}</p>}
      {!!limits.files && <p>{tr('Earlier file contents left out: {0}', [limits.files])}</p>}
      <p>{tr('The original messages are still in this chat. Repeat important details or attach the files again if needed.')}</p>
    </details>}
  </div>;
}

/** An explicit action on a message opens a review, never a write. Keep
 * the message body out of durable rules until the person confirms it. */
export function WorkspaceRules({ sessionId, prompt, used }: {
  sessionId: string; prompt?: string; used?: MemoryReference[];
}) {
  const [open, setOpen] = useState(false);
  return <>
    {used ? <Btn size="sm" variant="ghost" icon="pin" onClick={() => setOpen(true)}>
      {tr(used.length === 1 ? 'Used 1 saved rule' : 'Used {0} saved rules', [used.length])}
    </Btn> : <IconBtn name="pin" title={tr('Save or review workspace rules')} onClick={() => setOpen(true)}/>}
    {open && <RuleReview key={sessionId} sessionId={sessionId} prompt={prompt} used={used} close={() => setOpen(false)}/>}
  </>;
}

function RuleReview({ sessionId, prompt, used = [], close }: {
  sessionId: string; prompt?: string; used?: MemoryReference[]; close: () => void;
}) {
  const [review, setReview] = useState<Review>();
  const [edit, setEdit] = useState<Rule>();
  const [remove, setRemove] = useState<Rule>();
  const [text, setText] = useState(prompt ?? '');
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);
  const scope = edit?.scope ?? 'workspace';
  const matches = (rule: Rule) => used.some(m => m.id === rule.id && m.updatedAt === rule.updatedAt);
  useEffect(() => {
    const controller = new AbortController();
    const query = new URLSearchParams({ sessionId, review: '1', limit: '1000' });
    api.get<Review>('/api/memory?' + query, controller.signal).then(setReview).catch(e => {
      if (!controller.signal.aborted) setError(e.message);
    });
    return () => controller.abort();
  }, [sessionId]);

  async function submit() {
    if (!review || busy) return;
    setBusy(true);
    setError('');
    try {
      const expectedFolder = review.workspacePath;
      if (remove) {
        const query = new URLSearchParams({ sessionId, expectedFolder, scope: remove.scope, expectedUpdate: remove.updatedAt });
        await api.del('/api/memory/' + encodeURIComponent(remove.id) + '?' + query);
      } else {
        await api.post('/api/memory', {
          sessionId, expectedFolder, scope, confirmed: true, content: text.trim(),
          kind: edit?.kind, replaceId: edit?.id, expectedUpdate: edit?.updatedAt,
        });
      }
      close();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
      setBusy(false);
    }
  }

  const rules = review ? [...review.memories].sort((a, b) => Number(matches(b)) - Number(matches(a))) : [];
  const editing = !!edit || prompt !== undefined;
  return <Dialog open title={tr('Workspace rules')} onClose={() => { if (!busy) close(); }}
    actions={<>
      <Btn disabled={busy} onClick={close}>{tr(remove || editing ? 'Cancel' : 'Close')}</Btn>
      {remove ? <Btn disabled={busy} variant="danger" onClick={() => void submit()}>{tr('Forget rule')}</Btn>
        : editing && <Btn variant="primary" disabled={busy || !review || !text.trim() || text.trim().length > 4000} onClick={() => void submit()}>
          {tr(scope === 'global' ? 'Save for all workspaces' : 'Save for this workspace')}
        </Btn>}
    </>}>
    {!review && !error && <p>{tr('Loading…')}</p>}
    {error && <p role="alert" className="small inline-error">{tr(error)}</p>}
    {review && <div className="stack stack--sm" style={{ overflowWrap: 'anywhere' }}>
      <strong>{review.workspacePath}</strong>
      <p className="small muted">{tr(review.enabled
        ? 'New agent chats can use saved rules. Changes won’t erase earlier conversation history.'
        : 'Workspace memory is turned off. New agent chats won’t use these rules.')}</p>
      {remove ? <>
        <strong>{tr(remove.scope === 'global' ? 'Forget this rule in all workspaces?' : 'Forget this rule in this workspace?')}</strong>
        <p>{remove.content}</p>
      </> : <>
        {editing && <label className="input-field">
          <span>{tr(edit ? 'Review and replace this rule' : 'Review the text to save')}</span>
          <textarea className="st-input" data-initial-focus rows={4} readOnly={busy} value={text} onChange={e => setText(e.target.value)}/>
          {text.trim().length > 4000 && <span className="small inline-error">{tr('Shorten this rule to 4,000 characters or fewer.')}</span>}
        </label>}
        {used.some(m => !rules.some(r => r.id === m.id && r.updatedAt === m.updatedAt)) &&
          <p className="small">{tr('A rule used here has since changed or is no longer available in this workspace.')}</p>}
        {!edit && rules.map(rule => <div key={rule.id} className="stack stack--sm">
          <span className="small muted">
            {matches(rule) && <strong>{tr('Used here')} · </strong>}
            {tr(rule.scope === 'global' ? 'All workspaces' : 'This workspace')} · {tr(!rule.confirmed
              ? 'Unconfirmed · excluded until you save it' : rule.source === 'approved-tool' ? 'Approved in chat' : 'Saved by you')}
          </span>
          {rule.title !== rule.content && <strong>{rule.title}</strong>}
          <p style={{ whiteSpace: 'pre-wrap' }}>{rule.content}</p>
          <div className="row">
            <Btn size="sm" disabled={busy} onClick={() => { setText(rule.content); setEdit(rule); }}>
              {tr(rule.confirmed ? 'Replace' : 'Review')}
            </Btn>
            <Btn size="sm" disabled={busy} onClick={() => setRemove(rule)}>{tr('Forget')}</Btn>
          </div>
        </div>)}
      </>}
    </div>}
  </Dialog>;
}

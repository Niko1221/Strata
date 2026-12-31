import { useCallback, useRef, useState, useSyncExternalStore } from 'react';
import { draftText, observeDraftText } from '../lib/draft-index';
import { useDraftFiles } from '../lib/draft-files';
import { useChatPhotos } from '../lib/chat-photos';
import { tr } from '../lib/i18n';
import { visiblePrompt } from '../lib/chat-visible';
import { parseQuoted } from '../lib/quotes';
import { flushSessions, getState, unsavedSessionsJson, useStore } from '../lib/store';
import { Btn, Icon } from './ui';
import { CopyBtn } from './CopyBtn';

export function UnsentMessage({ owner, messageId, last, onReview }: {
  owner: string; messageId: string; last: boolean; onReview: (text: string) => void;
}) {
  // Reload preserves the unsent message, but its window-local failure map is
  // new. A refused revision still belongs to this editor until it is resolved.
  const reason = useStore(s => s.unsentFailures.get(messageId)?.reason ??
    (s.sessionSave?.reason === 'conflict' && s.sessionSave.failedIds.includes(owner) ? 'conflict' : undefined));
  const card = useRef<HTMLElement>(null);
  const { files } = useDraftFiles(owner);
  const photos = useChatPhotos(owner);
  const [saving, setSaving] = useState(false);
  const [failed, setFailed] = useState(false);
  const messages = getState().sessions.find(s => s.id === owner)?.messages;
  const question = messages?.[(messages.findIndex(m => m.id === messageId)) - 1];
  const text = question?.role === 'user' ? visiblePrompt(question, parseQuoted(question.content)?.reply) : '';
  const edited = useSyncExternalStore(
    useCallback(fn => last ? observeDraftText(owner, fn) : () => {}, [last, owner]),
    () => last && !!draftText(owner) && draftText(owner) !== text,
  );
  if (question?.role !== 'user') return null;
  const missing = question.attachments?.some(a => !files.some(f => f.id === a.id))
    || question.photos?.some(a => !photos.some(f => f.id === a.id));
  const detail = reason === 'conflict' ? 'This conversation changed. Review both versions before sending.'
    : reason === 'disk-full' ? 'Free up disk space, then retry saving.'
    : reason === 'permission' ? 'Check write access to the chat folder, then retry saving.'
    : 'Keep this window open and retry saving when Strata reconnects.';
  async function retry() {
    if (saving || getState().activeSession !== owner) return;
    setSaving(true);
    try {
      const result = await flushSessions();
      setFailed(result.failed.some(f => f.id === owner) || getState().unsentFailures.has(messageId));
    } finally {
      setSaving(false);
      requestAnimationFrame(() => {
        if (card.current?.contains(document.activeElement))
          card.current.scrollIntoView({block:'nearest'});
      });
    }
  }
  return <section ref={card} className="unsent-message" data-message-id={messageId} data-unsaved={!!reason || undefined}>
    <div role="status"><Icon name={reason ? 'warning' : 'check'} size={15}/>
      <strong>{tr(!reason ? 'Saved · Not sent' : failed && !saving ? 'Still unable to save.' : 'Not saved or sent')}</strong>
      {reason && <span>{tr(detail)}</span>}
      {last && missing && <span>{tr('Check attachments before sending. Some files need to be added again.')}</span>}
    </div>
    <div>
      {reason && reason !== 'conflict'
        ? <Btn size="sm" icon="refresh" aria-disabled={saving} onClick={() => void retry()}>{tr(saving ? 'Saving…' : edited ? 'Save original' : 'Retry save')}</Btn>
        : last && !reason && <Btn size="sm" icon="pencil" onClick={() => onReview(text)}>{tr(edited ? 'Focus edited draft' : 'Review draft')}</Btn>}
      {text && <CopyBtn text={text} size={14} showLabel title="Copy message" label="Message" buttonLabel="Copy message"/>}
      {reason && <details><summary>{tr('Details')}</summary>
        <CopyBtn text={() => unsavedSessionsJson() ?? ''} label="Chats" title="Copy unsaved chats" showLabel buttonLabel="Copy unsaved chats" size={14}/>
      </details>}
    </div>
  </section>;
}

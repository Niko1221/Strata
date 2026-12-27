import { memo, useState } from 'react';
import { Icon, IconBtn } from './ui';
import { fileSize } from '../lib/format';
import { tr } from '../lib/i18n';
import { getState, pushToast, useStore } from '../lib/store';
import { nativeState } from '../lib/native';
import { pictureStatus } from '../lib/pictures';
import { folderOf } from '../lib/chat-folder';
import { numberedNames, addDraftFiles, dismissFileIssue, draftPreview, localPreview, removeDraftFile, useDraftFiles } from '../lib/draft-files';
import type { PreviewArtifact } from '../lib/artifacts';
import '../styles/draft-files.css';

export const DraftAttachments = memo(function DraftAttachments({ owner, onPreview, textarea, streaming, onReattach, onSendWithout, canSendWithout, hasSelection }: {
  owner: string;
  onPreview: (item: PreviewArtifact) => void;
  textarea: React.RefObject<HTMLTextAreaElement | null>;
  streaming: boolean;
  onReattach: () => void;
  onSendWithout: () => void;
  canSendWithout: boolean;
  hasSelection: boolean;
}) {
  useStore(s => s.language);
  const { files, issues, missing } = useDraftFiles(owner);
  const [expanded, setExpanded] = useState(false);
  if (!files.length && !issues.length && !missing) return null;
  const ready = files.filter(f => f.state === 'ready').length;
  const pending = files.length - ready;
  const names = numberedNames(files);
  const compact = files.length + issues.length > 4 || issues.length > 1;
  const summary = [
    tr('{0} attached', [ready]),
    pending && tr('{0} pending', [pending]),
    issues.length && (expanded ? tr('{0} excluded', [issues.length]) : tr('Review {0} excluded', [issues.length])),
  ].filter(Boolean).join(' · ');
  function focus() { textarea.current?.focus({ preventScroll: true }); }

  async function preview(file: File, id: string) {
    try {
      const item = await localPreview(file, id);
      if (getState().activeSession === owner && textarea.current?.isConnected) onPreview(item);
      else if (item.url) URL.revokeObjectURL(item.url);
    } catch { pushToast('error', tr('Could not read the file.')); }
  }
  function retry(id: string, file: File) {
    const { remoteModel, providers } = getState();
    dismissFileIssue(owner, id);
    void addDraftFiles(owner, [file], pictureStatus(nativeState(), remoteModel, providers), false, folderOf(owner)?.path);
    focus();
  }

  return <section className="draft-files" aria-label={tr('In this message')}>
    {!!missing && <div className="draft-files__issue">
      <Icon name="attach" size={16}/>
      <span role="status" id="missing-files-status">{tr(missing === 1 ? '1 file was not restored.' : '{0} files were not restored.', [missing])}</span>
      <button type="button" className="draft-files__reattach" aria-describedby="missing-files-status"
        disabled={streaming || !!pending} onClick={onReattach}>{tr('Add files again')}</button>
      {canSendWithout && <button type="button" disabled={streaming || !!pending}
        onClick={onSendWithout}>{tr(hasSelection ? 'Send with current files' : 'Send without files')}</button>}
    </div>}
    {compact && <div className="draft-files__summary">
      <button type="button" aria-label={summary} aria-expanded={expanded} aria-controls="draft-list" onClick={() => setExpanded(!expanded)}>
        <Icon name="attach" size={16}/><span className="draft-first" dir="auto">{files[0]?.name ?? issues[0]?.name}</span>
        <span role="status">{summary}</span><Icon name="chevron" size={13}/>
      </button>
      {issues.length > 0 && expanded && <button type="button" onClick={() => { dismissFileIssue(owner); focus(); }}>{tr('Dismiss notices')}</button>}
    </div>}
    <div id="draft-list" className="composer-attachments" onFocus={e => {
      e.target.closest('.draft-files__issue, .composer-att')?.scrollIntoView?.({ block: 'nearest', inline: 'nearest' });
    }} hidden={(!files.length && !issues.length) || (compact && !expanded)}>
      {files.map(file => {
        const { id, kind, state } = file;
        const name = names.get(id) ?? file.name;
        const label = tr(state === 'ready' ? 'Ready to send' : state === 'reading' ? 'Reading…' : 'Uploading…');
        const format = kind === 'pdf' ? 'PDF' : name.split('.').at(-1)?.toUpperCase().slice(0,8) ?? tr('Text');
        const size = file.size > 0 ? fileSize(file.size / 1024) : '';
        const details = <><Icon name={state !== 'ready' ? 'clock' : 'file'} size={15}/><span dir="auto">{name}</span>{size && <small>{size}</small>}</>;
        return <div key={id} className="composer-att" data-kind={kind} data-state={state}>
          {state === 'ready' ?
            <button type="button" className="composer-att__btn" title={[name,format,size,label].filter(Boolean).join(' · ')} aria-label={[tr('Preview {0}', [name]),format,size,label].filter(Boolean).join(' · ')} onClick={() => onPreview({ ...draftPreview(file), title: name })}>
              {details}<Icon name="check" size={14}/>
            </button> :
            <span className="composer-att__btn" title={name} role="status">{details}<small>{label}</small></span>}
          <IconBtn name="x" size={14} title={tr('Remove {0}', [name])} onClick={() => { removeDraftFile(owner, id); focus(); }}/>
        </div>;
      })}
      {issues.map(({ id, name, reason, preview: source, retry: file }) =>
        <div key={id} className="draft-files__issue" data-preview={source ? true : undefined}>
          <Icon name={source ? 'info' : 'warning'} size={16}/>
          <span role="status"><strong dir="auto">{name}</strong> · {tr(reason)}
            {reason === 'Unsupported file type.' && (/\.docx?$/i.test(name)
              ? <small>{tr('Export a PDF or paste the text.')}</small>
              : /\.xlsx?$/i.test(name) && <small>{tr('Export this sheet as CSV. Formulas and other sheets won’t be included.')}</small>)}
          </span>
          {source && <button type="button" onClick={() => void preview(source, id)}>{tr('Preview')}</button>}
          {file && <button type="button" disabled={streaming || !!pending} onClick={() => retry(id, file)}>{tr('Retry')}</button>}
          <IconBtn name="x" size={14} title={tr('Dismiss {0}', [name])} onClick={() => { dismissFileIssue(owner, id); focus(); }}/>
        </div>)}
    </div>
  </section>;
});


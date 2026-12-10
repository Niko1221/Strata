import { useEffect, useState } from 'react';
import { tr } from '../lib/i18n';
import { useFolderPrompt, type FolderPrompt } from '../lib/folder-pick';
import { Btn, Dialog } from './ui';

export function FolderPathDialog() {
  const prompt = useFolderPrompt();
  const [path, setPath] = useState('');
  const [browseStatus, setBrowseStatus] = useState<{ prompt: FolderPrompt; error?: string } | null>(null);
  useEffect(() => { if (prompt) setPath(''); }, [prompt]);
  const status = browseStatus?.prompt === prompt ? browseStatus : null;
  const browsing = !!status && status.error === undefined;
  const message = status?.error ?? prompt?.message;
  const submit = () => { const text = path.trim(); if (text && !browsing) prompt?.resolve(text); };
  const browse = async () => {
    if (!prompt?.browse || browsing) return;
    setBrowseStatus({ prompt });
    try {
      const picked = await prompt.browse();
      if (picked) prompt.resolve(picked);
      setBrowseStatus(status => status?.prompt === prompt ? null : status);
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error);
      setBrowseStatus(status => status?.prompt === prompt ? { prompt, error: message } : status);
    }
  };
  return <Dialog open={!!prompt} compact title={prompt?.browse ? tr("Select a folder") : tr("Type the folder path")} onClose={() => prompt?.resolve(null)}
    actions={<>
      <Btn onClick={() => prompt?.resolve(null)}>{tr("Cancel")}</Btn>
      {prompt?.browse && <Btn disabled={browsing} onClick={() => void browse()}>{tr("Choose folder")}</Btn>}
      <Btn variant="primary" disabled={!path.trim() || browsing} onClick={submit}>{tr("Use this folder")}</Btn>
    </>}>
    <form className="stack" onSubmit={event => { event.preventDefault(); submit(); }}>
      {message && <p className="small" role="status">{tr(message)}</p>}
      <label className="input-field"><span>{tr("Folder path")}</span>
        <input className="st-input" autoFocus data-initial-focus value={path} onChange={event => setPath(event.target.value)} placeholder={prompt?.browse ? undefined : tr("/home/you/Documents")} spellCheck={false} aria-label={tr("Folder path")}/>
      </label>
    </form>
  </Dialog>;
}

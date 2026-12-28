import { useSettingLoad } from './SettingLoad';
import { useSettingsDraft } from '../lib/settings-drafts';
import { useEffect, useState } from 'react';
import { api } from '../lib/client';
import { tr } from '../lib/i18n';
import { Select } from './ui';

interface DownloadSourceState { source: 'auto' | 'huggingface' | 'modelscope'; choices: string[] }

const WORDS: Record<string, string> = { auto: 'Automatic (the faster source)', huggingface: 'Hugging Face', modelscope: 'ModelScope' };

/** Where model files come from when Hugging Face and ModelScope hold the same pinned file (A20). Automatic measures both for a few seconds and takes the faster one; Control keeps the choice
 *  in download-source.json beside the app's settings and checks every file against the same SHA-256 whichever host it came from. Applies to the next download. */
export function DownloadSourceSetting() {
  const [state, setState] = useState<DownloadSourceState | null>(null), [pending, setPending] = useState(false), [error, setError] = useState('');
  const { attempt, setFailed, error: loadError } = useSettingLoad();
  useEffect(() => {
    let active = true;
    api.get<DownloadSourceState>('/api/native/download-source').then(value => { if (active) setState(value); }).catch(() => { if (active) setFailed(true); });
    return () => { active = false; };
  }, [attempt, setFailed]);
  useSettingsDraft(false, pending, !!error);
  if (loadError) return loadError;
  if (!state) return <span className="xs muted" role="status">{tr('Loading…')}</span>;
  async function pick(source: string) {
    if (pending) return;
    setPending(true); setError('');
    try { setState(await api.post<DownloadSourceState>('/api/native/download-source', { source })); }
    catch (e) { setError(e instanceof Error ? e.message : String(e)); }
    finally { setPending(false); }
  }
  return <span className="stack stack--sm">
    <Select ariaLabel={tr('Download source')} value={state?.source ?? 'auto'} disabled={!state || pending} options={(state?.choices ?? ['auto', 'huggingface', 'modelscope']).map(value => ({ value, label: WORDS[value] ?? value }))} onChange={value => void pick(value)}/>
    {error ? <span className="small inline-error" role="alert">{tr(error)}</span> : null}
  </span>;
}

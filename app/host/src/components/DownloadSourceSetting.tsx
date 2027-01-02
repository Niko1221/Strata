import { useSettingLoad } from './SettingLoad';
import { useSettingsDraft } from '../lib/settings-drafts';
import { useEffect, useState } from 'react';
import { api } from '../lib/client';
import { tr } from '../lib/i18n';
import { Btn, Select } from './ui';

interface DownloadSourceState {
  source: 'auto' | 'huggingface' | 'modelscope' | 'hf-mirror';
  choices: string[];
  updateFeed?: string;
}

const WORDS: Record<string, string> = {
  auto: 'Automatic (the faster source)',
  huggingface: 'Hugging Face / Official',
  modelscope: 'ModelScope (China)',
  'hf-mirror': 'HF Mirror',
};

/** Where model files and Strata updates come from (A20 + #12098). Control keeps the choice in download-source.json beside app-settings.json
 *  and verifies every file against the same SHA-256 / minisign signature regardless of host. Applies to the next download and update check. */
export function DownloadSourceSetting() {
  const [state, setState] = useState<DownloadSourceState | null>(null);
  const [feedDraft, setFeedDraft] = useState('');
  const [pending, setPending] = useState(false);
  const [error, setError] = useState('');
  const [savedNote, setSavedNote] = useState('');
  const { attempt, setFailed, error: loadError } = useSettingLoad();

  useEffect(() => {
    let active = true;
    api.get<DownloadSourceState>('/api/native/download-source')
      .then(value => {
        if (!active) return;
        setState(value);
        setFeedDraft(value.updateFeed ?? '');
      })
      .catch(() => { if (active) setFailed(true); });
    return () => { active = false; };
  }, [attempt, setFailed]);

  const feedDirty = state !== null && feedDraft.trim() !== (state.updateFeed ?? '');
  useSettingsDraft(feedDirty, pending, !!error);
  if (loadError) return loadError;
  if (!state) return <span className="xs muted" role="status">{tr('Loading…')}</span>;

  async function pick(source: string) {
    if (pending) return;
    setPending(true); setError(''); setSavedNote('');
    try {
      const next = await api.post<DownloadSourceState>('/api/native/download-source', { source });
      setState(next);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setPending(false);
    }
  }

  async function saveFeed(nextFeed: string) {
    if (pending || !state) return;
    setPending(true); setError(''); setSavedNote('');
    try {
      const next = await api.post<DownloadSourceState>('/api/native/download-source', {
        source: state.source,
        updateFeed: nextFeed.trim(),
      });
      setState(next);
      setFeedDraft(next.updateFeed ?? '');
      setSavedNote(next.updateFeed ? tr('Custom update mirror saved.') : tr('Using default update feed.'));
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setPending(false);
    }
  }

  return <span className="stack stack--sm">
    <Select
      ariaLabel={tr('Download source')}
      value={state?.source ?? 'auto'}
      disabled={!state || pending}
      options={(state?.choices ?? ['auto', 'huggingface', 'modelscope', 'hf-mirror']).map(value => ({ value, label: WORDS[value] ?? value }))}
      onChange={value => void pick(value)}
    />
    <span className="row">
      <input
        type="url"
        className="st-input"
        aria-label={tr('Custom update feed or mirror URL')}
        placeholder={tr('Optional custom update feed URL (https://…)')}
        value={feedDraft}
        disabled={pending}
        onChange={e => { setFeedDraft(e.target.value); setSavedNote(''); setError(''); }}
      />
      {feedDirty && <Btn size="sm" variant="primary" disabled={pending} onClick={() => void saveFeed(feedDraft)}>{tr('Save')}</Btn>}
      {!!state.updateFeed && !feedDirty && <Btn size="sm" variant="ghost" disabled={pending} onClick={() => void saveFeed('')}>{tr('Reset')}</Btn>}
    </span>
    {savedNote ? <span className="xs muted" role="status">{savedNote}</span> : null}
    {error ? <span className="small inline-error" role="alert">{tr(error)}</span> : null}
  </span>;
}

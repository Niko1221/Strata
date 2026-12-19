import { useEffect, useState } from 'react';
import { api } from '../lib/client';
import { tr } from '../lib/i18n';
import { Select } from './ui';
import { helperModelKey, type HelperModelChoice } from '../lib/helper-model';

/** Settings > Helpers & subagents > Default helper model: the model a helper starts on when no model is named. Automatic (the default) keeps the model of the current chat. */
export function HelperModelSetting() {
  const [value, setValue] = useState<string | null>(null);
  const [options, setOptions] = useState<{ value: string; label: string }[]>([]);
  const [problem, setProblem] = useState('');
  useEffect(() => {
    let alive = true;
    api.get<{ helperModel: HelperModelChoice | null; options: { value: string; label: string }[] }>('/api/agent/helper-model')
      .then(v => {
        if (!alive) return;
        const key = helperModelKey(v.helperModel);
        // A saved choice whose model is gone falls back to Automatic rather than showing an empty selection.
        setValue(key === 'inherit' || (v.options ?? []).some(o => o.value === key) ? key : 'inherit');
        setOptions(v.options ?? []);
      })
      .catch(() => { if (alive) setValue('inherit'); });
    return () => { alive = false; };
  }, []);
  if (value === null) return <span className="xs muted">{tr("Loading…")}</span>;
  const save = async (next: string) => {
    try { setProblem(''); await api.post<{ helperModel: HelperModelChoice | null }>('/api/agent/helper-model', { value: next === 'inherit' ? null : next }); setValue(next); }
    catch (error) { setProblem(error instanceof Error ? error.message : tr("The choice was not saved.")); }
  };
  return <span className="stack">
    <Select ariaLabel={tr("Default helper model")} value={value} options={[{ value: 'inherit', label: 'Automatic' }, ...options]} onChange={v => void save(v)}/>
    {problem ? <span className="xs" role="alert">{problem}</span> : null}
  </span>;
}
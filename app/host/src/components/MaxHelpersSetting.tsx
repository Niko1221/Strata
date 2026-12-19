import { useEffect, useState } from 'react';
import { api } from '../lib/client';
import { tr } from '../lib/i18n';
import { Select } from './ui';
import { validMaxHelpers } from '../lib/max-helpers';

/** Settings > Helpers & subagents > Helpers at once: Automatic (the default), 2, 4, 8 or 16. The host reads it when it makes the profile, so a change applies on the next message. */
export function MaxHelpersSetting() {
  const [value, setValue] = useState<string | null>(null);
  const [problem, setProblem] = useState('');
  useEffect(() => {
    let alive = true;
    api.get<{ maxHelpers: number | null }>('/api/agent/max-helpers').then(v => { if (alive) setValue(String(validMaxHelpers(v.maxHelpers) ?? 'auto')); }).catch(() => { if (alive) setValue('auto'); });
    return () => { alive = false; };
  }, []);
  if (value === null) return <span className="xs muted">{tr("Loading…")}</span>;
  const save = async (next: string) => {
    try { setProblem(''); const saved = await api.post<{ maxHelpers: number | null }>('/api/agent/max-helpers', { maxHelpers: next === 'auto' ? null : Number(next) }); setValue(String(validMaxHelpers(saved.maxHelpers) ?? 'auto')); }
    catch (error) { setProblem(error instanceof Error ? error.message : tr("The choice was not saved.")); }
  };
  return <span className="stack">
    <Select ariaLabel={tr("Helpers at once")} value={value} options={[{ value: 'auto', label: 'Automatic' }, { value: '2', label: '2' }, { value: '4', label: '4' }, { value: '8', label: '8' }, { value: '16', label: '16' }]} onChange={v => void save(v)}/>
    {problem ? <span className="xs" role="alert">{problem}</span> : null}
  </span>;
}
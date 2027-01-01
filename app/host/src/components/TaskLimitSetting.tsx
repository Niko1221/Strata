import { useEffect, useState } from 'react';
import { api } from '../lib/client';
import { tr } from '../lib/i18n';
import { useSettingsDraft } from '../lib/settings-drafts';
import { TASK_DEFAULT_TIMEOUT_MS, TASK_TIMEOUT_CHOICES, taskTimeoutLabel } from '../lib/tasks';
import { useSettingLoad } from './SettingLoad';
import { Select } from './ui';

/** Settings > General > Scheduled task time limit (#10171 / #10937): default timeout for scheduled runs. Individual tasks may override it. */
export function TaskLimitSetting() {
  const [value, setValue] = useState<string | null>(null);
  const [problem, setProblem] = useState('');
  const { attempt, setFailed, error } = useSettingLoad();
  const [saving, setSaving] = useState(false);
  useSettingsDraft(false, saving, !!problem);

  useEffect(() => {
    let alive = true;
    api.get<{ defaultTimeoutMs: number }>('/api/tasks/limit')
      .then(v => {
        if (!alive) return;
        const ms = typeof v.defaultTimeoutMs === 'number' && TASK_TIMEOUT_CHOICES.includes(v.defaultTimeoutMs as typeof TASK_TIMEOUT_CHOICES[number])
          ? v.defaultTimeoutMs
          : TASK_DEFAULT_TIMEOUT_MS;
        setValue(String(ms));
      })
      .catch(() => { if (alive) setFailed(true); });
    return () => { alive = false; };
  }, [attempt, setFailed]);

  if (error) return error;
  if (value === null) return <span className="xs muted" role="status">{tr('Loading…')}</span>;

  const save = async (next: string) => {
    if (saving) return;
    setSaving(true);
    try {
      setProblem('');
      const saved = await api.post<{ defaultTimeoutMs: number }>('/api/tasks/limit', { defaultTimeoutMs: Number(next) });
      setValue(String(saved.defaultTimeoutMs));
    } catch (e) {
      setProblem(e instanceof Error ? e.message : tr('The choice was not saved.'));
    } finally {
      setSaving(false);
    }
  };

  return <span className="stack">
    <Select
      disabled={saving}
      ariaLabel={tr('Scheduled task time limit')}
      value={value}
      options={TASK_TIMEOUT_CHOICES.map(ms => ({ value: String(ms), label: taskTimeoutLabel(ms) }))}
      onChange={v => void save(v)}
    />
    {saving && <span className="xs muted" role="status">{tr('Saving…')}</span>}
    {problem ? <span className="xs" role="alert">{tr(problem)}</span> : null}
  </span>;
}

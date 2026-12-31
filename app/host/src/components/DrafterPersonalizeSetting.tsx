import { useEffect, useRef, useState } from 'react';
import { api } from '../lib/client';
import { tr } from '../lib/i18n';
import { ErrorNotice } from './ui';

interface PersonalizeConfig {
  enabled: boolean;
  dutyCycle: number;
  minIdleMinutes: number;
  backend: string;
}

interface PersonalizeResponse {
  config: PersonalizeConfig;
  telemetry: {
    samples: number;
    meanAcceptPct: number | null;
    baselineAcceptPct: number | null;
    deltaPp: number | null;
    driftAlert: boolean;
  };
  empiricalNote: string;
}

const DEFAULT_CONFIG: PersonalizeConfig = {
  enabled: false,
  dutyCycle: 0.5,
  minIdleMinutes: 10,
  backend: 'logit-kl-pending',
};

export function DrafterPersonalizeSetting() {
  const [config, setConfig] = useState<PersonalizeConfig>(DEFAULT_CONFIG);
  const configRef = useRef<PersonalizeConfig>(DEFAULT_CONFIG);
  const [telemetry, setTelemetry] = useState<PersonalizeResponse['telemetry'] | null>(null);
  const [note, setNote] = useState('');
  const [saving, setSaving] = useState(false);
  const [savedNotice, setSavedNotice] = useState('');
  const [error, setError] = useState('');

  const updateConfig = (next: PersonalizeConfig) => {
    configRef.current = next;
    setConfig(next);
  };

  useEffect(() => {
    let alive = true;
    api.get<PersonalizeResponse>('/api/drafter-personalize')
      .then(res => {
        if (!alive || !res) return;
        updateConfig(res.config ?? DEFAULT_CONFIG);
        setTelemetry(res.telemetry ?? null);
        setNote(res.empiricalNote ?? '');
      })
      .catch(err => {
        if (alive) setError(err instanceof Error ? err.message : String(err));
      });
    return () => { alive = false; };
  }, []);

  async function save(next: PersonalizeConfig) {
    configRef.current = next;
    setConfig(next);
    setSaving(true);
    setError('');
    setSavedNotice('');
    try {
      const res = await api.post<PersonalizeResponse>('/api/drafter-personalize', next);
      if (res?.config) updateConfig(res.config);
      if (res?.telemetry) setTelemetry(res.telemetry);
      if (res?.empiricalNote) setNote(res.empiricalNote);
      setSavedNotice(tr('Saved'));
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setSaving(false);
    }
  }

  return (
    <div className="stack stack--xs">
      <div className="row" style={{ gap: '10px', alignItems: 'center' }}>
        <button
          type="button"
          className="st-toggle"
          role="switch"
          aria-checked={config.enabled}
          aria-label={tr('Personalize drafter when idle')}
          disabled={saving}
          onClick={() => void save({ ...configRef.current, enabled: !configRef.current.enabled })}
        />
        <span className="small">{tr(config.enabled ? 'Scheduled (awaiting logit-KL backend)' : 'Off')}</span>
        {savedNotice && <span className="xs muted" role="status">{savedNotice}</span>}
      </div>
      <div className="row" style={{ gap: '12px', flexWrap: 'wrap', alignItems: 'center' }}>
        <label className="row xs" style={{ gap: '6px' }}>
          <span>{tr('Max idle duty')}</span>
          <input
            type="range"
            className="st-slider"
            min={10}
            max={60}
            step={5}
            value={Math.round(config.dutyCycle * 100)}
            disabled={saving}
            onChange={e => updateConfig({ ...configRef.current, dutyCycle: Number(e.target.value) / 100 })}
            onMouseUp={() => void save(configRef.current)}
            onTouchEnd={() => void save(configRef.current)}
            onKeyUp={() => void save(configRef.current)}
            onBlur={() => void save(configRef.current)}
          />
          <output>{Math.round(config.dutyCycle * 100)}%</output>
        </label>
        <label className="row xs" style={{ gap: '6px' }}>
          <span>{tr('Min idle (min)')}</span>
          <input
            type="number"
            className="st-input"
            style={{ width: '70px' }}
            min={1}
            max={120}
            value={config.minIdleMinutes}
            disabled={saving}
            onChange={e => updateConfig({ ...configRef.current, minIdleMinutes: Math.max(1, Math.min(120, Number(e.target.value) || 10)) })}
            onBlur={() => void save(configRef.current)}
          />
        </label>
      </div>
      {telemetry && telemetry.samples > 0 && (
        <p className="xs muted" role="status">
          {tr('Acceptance')}: {telemetry.meanAcceptPct}% ({telemetry.samples} {tr('samples')})
          {telemetry.deltaPp !== null ? ` · Δ ${telemetry.deltaPp > 0 ? '+' : ''}${telemetry.deltaPp} pp` : ''}
          {telemetry.driftAlert ? ` · ${tr('Drift detected')}` : ''}
        </p>
      )}
      {note && <p className="xs muted">{tr(note)}</p>}
      {error && <ErrorNotice message={error} onDismiss={() => setError('')} />}
    </div>
  );
}

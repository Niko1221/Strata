import { useEffect, useRef, useState } from 'react';
import { api } from '../lib/client';
import { tr } from '../lib/i18n';
import { ErrorNotice, Select } from './ui';

interface AdapterPrefs {
  enabled: boolean;
  adapterPath: string | null;
  scale: number;
  effortGate: 'off' | 'high-xhigh' | 'always';
}

interface AdapterResponse {
  prefs: AdapterPrefs;
  discovered: { name: string; path: string; sizeBytes: number }[];
  sm120Status: { isSm120: boolean; profiles: { name: string; sm120Qwen4Ops: string }[]; note: string };
}

const DEFAULT_PREFS: AdapterPrefs = {
  enabled: false,
  adapterPath: null,
  scale: 1.0,
  effortGate: 'high-xhigh',
};

export function ReasoningAdapterSetting() {
  const [prefs, setPrefs] = useState<AdapterPrefs>(DEFAULT_PREFS);
  const prefsRef = useRef<AdapterPrefs>(DEFAULT_PREFS);
  const [discovered, setDiscovered] = useState<AdapterResponse['discovered']>([]);
  const [sm120, setSm120] = useState<AdapterResponse['sm120Status'] | null>(null);
  const [saving, setSaving] = useState(false);
  const [savedNotice, setSavedNotice] = useState('');
  const [error, setError] = useState('');

  const updatePrefs = (next: AdapterPrefs) => {
    prefsRef.current = next;
    setPrefs(next);
  };

  useEffect(() => {
    let alive = true;
    api.get<AdapterResponse>('/api/adapters')
      .then(res => {
        if (!alive || !res) return;
        updatePrefs(res.prefs ?? DEFAULT_PREFS);
        setDiscovered(Array.isArray(res.discovered) ? res.discovered : []);
        setSm120(res.sm120Status ?? null);
      })
      .catch(err => {
        if (alive) setError(err instanceof Error ? err.message : String(err));
      });
    return () => { alive = false; };
  }, []);

  async function save(next: AdapterPrefs) {
    prefsRef.current = next;
    setPrefs(next);
    setSaving(true);
    setError('');
    setSavedNotice('');
    try {
      const res = await api.post<AdapterResponse>('/api/adapters', next);
      if (res?.prefs) updatePrefs(res.prefs);
      if (Array.isArray(res?.discovered)) setDiscovered(res.discovered);
      if (res?.sm120Status) setSm120(res.sm120Status);
      setSavedNotice(tr('Saved'));
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setSaving(false);
    }
  }

  const adapterOptions = [
    { value: '', label: 'None' },
    ...discovered.map(d => ({ value: d.path, label: d.name })),
  ];

  return (
    <div className="stack stack--xs">
      <div className="row" style={{ gap: '10px', flexWrap: 'wrap', alignItems: 'center' }}>
        <button
          type="button"
          className="st-toggle"
          role="switch"
          aria-checked={prefs.enabled}
          aria-label={tr('Enable rank-1 reasoning adapter')}
          disabled={saving}
          onClick={() => void save({ ...prefsRef.current, enabled: !prefsRef.current.enabled })}
        />
        <span className="small">{tr(prefs.enabled ? 'Enabled for Muse-Glimmer' : 'Off')}</span>
        {savedNotice && <span className="xs muted" role="status">{savedNotice}</span>}
      </div>
      {prefs.enabled && (
        <div className="stack stack--xs">
          <Select
            ariaLabel={tr('Adapter effort gate')}
            value={prefs.effortGate}
            disabled={saving}
            options={[
              { value: 'off', label: 'Off' },
              { value: 'high-xhigh', label: 'High & XHigh only (recommended)' },
              { value: 'always', label: 'Always' },
            ]}
            onChange={v => void save({ ...prefsRef.current, effortGate: v as AdapterPrefs['effortGate'] })}
          />
          {discovered.length > 0 && (
            <Select
              ariaLabel={tr('Discovered adapter file')}
              value={discovered.some(d => d.path === prefs.adapterPath) ? (prefs.adapterPath ?? '') : ''}
              disabled={saving}
              options={adapterOptions}
              onChange={v => void save({ ...prefsRef.current, adapterPath: v || null })}
            />
          )}
          <div className="row" style={{ gap: '8px', alignItems: 'center', flexWrap: 'wrap' }}>
            <input
              type="text"
              className="st-input"
              style={{ flex: 1, minWidth: '220px' }}
              aria-label={tr('Adapter safetensors path')}
              placeholder={tr('Path to adapter_model.safetensors')}
              value={prefs.adapterPath ?? ''}
              disabled={saving}
              onChange={e => updatePrefs({ ...prefsRef.current, adapterPath: e.target.value || null })}
              onBlur={() => void save(prefsRef.current)}
            />
            <input
              type="number"
              className="st-input"
              style={{ width: '80px' }}
              aria-label={tr('Adapter scale')}
              min={0}
              max={2}
              step={0.1}
              value={prefs.scale}
              disabled={saving}
              onChange={e => updatePrefs({ ...prefsRef.current, scale: Number(e.target.value) })}
              onBlur={() => void save(prefsRef.current)}
            />
          </div>
        </div>
      )}
      {sm120 && (sm120.isSm120 || sm120.profiles.length > 0) && (
        <div className="xs muted" role="status">
          <strong>{tr('SM120 Qwen4 ABBA (read-only)')}:</strong>{' '}
          {sm120.profiles.length > 0
            ? sm120.profiles.map(p => `${p.name} = ${p.sm120Qwen4Ops}`).join(' · ')
            : tr('No Qwen4 profiles found.')}
        </div>
      )}
      {error && <ErrorNotice message={error} onDismiss={() => setError('')} />}
    </div>
  );
}

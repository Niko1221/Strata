import { useEffect, useState } from 'react';
import { Btn, Select } from './ui';
import { tr } from '../lib/i18n';
import { api } from '../lib/client';

type ScVector = {
  name: string;
  path: string;
  bytes: number;
  mtime: string;
};

type ScModel = {
  model: string;
  label: string;
  configPath: string;
  nativeGguf: string;
  activeVector: string | null;
  activeScale: number | null;
};

type ScStatus = {
  installed: boolean;
  scriptPath: string;
  controlRoot: string;
  vectorDir: string;
  vectors: ScVector[];
  models: ScModel[];
};

type ScRunReport = {
  task?: string | null;
  confidence?: number;
  reason?: string;
  layers: number[];
  written: boolean;
  outPath: string | null;
};

export function SafeConstellationsCard() {
  const [status, setStatus] = useState<ScStatus | null>(null);
  const [open, setOpen] = useState(false);
  const [modelId, setModelId] = useState('');
  const [samples, setSamples] = useState('');
  const [trajectory, setTrajectory] = useState('');
  const [allowTasks, setAllowTasks] = useState('translation');
  const [threshold, setThreshold] = useState('0.85');
  const [outName, setOutName] = useState('');
  const [scale, setScale] = useState('1.0');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [report, setReport] = useState<ScRunReport | null>(null);
  const [notice, setNotice] = useState('');

  async function loadStatus() {
    try {
      const next = await api.get<ScStatus>('/api/native/safe-constellations');
      setStatus(next);
      if (!modelId && next.models.length > 0) {
        setModelId(next.models[0].model);
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  }

  useEffect(() => {
    void loadStatus();
  }, []);

  const selectedModel = status?.models.find(m => m.model === modelId) ?? status?.models[0] ?? null;

  async function runEvaluate(write: boolean) {
    if (!selectedModel?.nativeGguf) {
      setError('Select an installed Qwen4 model with a trunk40 GGUF.');
      return;
    }
    setBusy(true);
    setError('');
    setNotice('');
    try {
      const res = await api.post<ScRunReport>('/api/native/safe-constellations/run', {
        modelGguf: selectedModel.nativeGguf,
        samples: samples.trim(),
        trajectory: trajectory.trim(),
        allowTasks: allowTasks.split(',').map(s => s.trim()).filter(Boolean),
        threshold: Number(threshold),
        outName: outName.trim(),
        write,
      });
      setReport(res);
      if (res.written) {
        setNotice(`Generated control vector: ${res.outPath ?? ''}`);
        await loadStatus();
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  async function applyVector(vectorPath: string | null) {
    if (!selectedModel) return;
    setBusy(true);
    setError('');
    setNotice('');
    try {
      const res = await api.post<{ ok: boolean; status: ScStatus }>('/api/native/safe-constellations/apply', {
        model: selectedModel.model,
        vectorPath: vectorPath ?? '',
        scale: Number(scale),
        clear: vectorPath === null,
      });
      setStatus(res.status);
      setNotice(vectorPath === null
        ? `Cleared SafeConstellations vector from ${selectedModel.label}.`
        : `Attached ${vectorPath} (scale ${scale}, --cvec-mode add) to ${selectedModel.label}. Reload model to apply.`);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  return <section className="st-card safe-constellations" aria-label={tr('SafeConstellations')}>
    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8 }}>
      <div>
        <strong>{tr('SafeConstellations')}</strong>
        <div className="xs muted">
          {status?.installed
            ? tr('Installed · {0} Qwen4 models · {1} control vectors', [String(status.models.length), String(status.vectors.length)])
            : tr('Not installed in Strata Control')}
        </div>
      </div>
      <Btn size="sm" variant="ghost" aria-expanded={open} onClick={() => setOpen(v => !v)}>
        {tr(open ? 'Hide' : 'Configure')}
      </Btn>
    </div>

    {open ? <div className="stack stack--sm" style={{ marginTop: 12 }}>
      {status?.models.length ? <>
        <label className="small">
          <span>{tr('Target Qwen4 model')}</span>
          <Select
            ariaLabel={tr('Target Qwen4 model')}
            value={selectedModel?.model ?? ''}
            options={status.models.map(m => ({ value: m.model, label: m.label }))}
            onChange={v => setModelId(String(v))}
          />
        </label>
        {selectedModel?.activeVector ? <div className="xs muted" style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 8 }}>
          <span>{tr('Active vector: {0} (scale {1})', [selectedModel.activeVector, String(selectedModel.activeScale ?? 1)])}</span>
          <Btn size="sm" variant="ghost" disabled={busy} onClick={() => void applyVector(null)}>{tr('Clear vector')}</Btn>
        </div> : <div className="xs muted">{tr('No SafeConstellations control vector attached to this model.')}</div>}
      </> : <p className="small muted">{tr('No Qwen4 models installed yet.')}</p>}

      <div className="stack stack--xs">
        <label className="small">
          <span>{tr('Samples (.npz)')}</span>
          <input className="input" type="text" value={samples} onChange={e => setSamples(e.target.value)} placeholder="H:\Strata\constellations\samples.npz" disabled={busy} />
        </label>
        <label className="small">
          <span>{tr('Trajectory (.npy)')}</span>
          <input className="input" type="text" value={trajectory} onChange={e => setTrajectory(e.target.value)} placeholder="H:\Strata\constellations\trajectory.npy" disabled={busy} />
        </label>
        <div style={{ display: 'grid', gridTemplateColumns: '1fr 110px 1fr', gap: 8 }}>
          <label className="small">
            <span>{tr('Allowed tasks (comma-separated)')}</span>
            <input className="input" type="text" value={allowTasks} onChange={e => setAllowTasks(e.target.value)} disabled={busy} />
          </label>
          <label className="small">
            <span>{tr('Threshold')}</span>
            <input className="input" type="number" min="0.85" max="1" step="0.01" value={threshold} onChange={e => setThreshold(e.target.value)} disabled={busy} />
          </label>
          <label className="small">
            <span>{tr('Output filename (.gguf)')}</span>
            <input className="input" type="text" value={outName} onChange={e => setOutName(e.target.value)} placeholder="translation.gguf" disabled={busy} />
          </label>
        </div>
        <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
          <Btn size="sm" disabled={busy || !status?.installed || !selectedModel?.nativeGguf} onClick={() => void runEvaluate(false)}>{tr('Dry run')}</Btn>
          <Btn size="sm" variant="primary" disabled={busy || !status?.installed || !selectedModel?.nativeGguf} onClick={() => void runEvaluate(true)}>{tr('Generate GGUF')}</Btn>
        </div>
      </div>

      {report ? <div className="xs muted">
        <strong>{tr('Last evaluation:')}</strong>{' '}
        {report.reason
          ? report.reason
          : `task=${report.task ?? 'none'} · confidence=${typeof report.confidence === 'number' ? report.confidence.toFixed(3) : 'n/a'} · layers=${report.layers.length} · written=${String(report.written)}`}
      </div> : null}

      {status?.vectors.length ? <div className="stack stack--xs">
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 8 }}>
          <span className="small"><strong>{tr('Saved control vectors')}</strong></span>
          <label className="xs muted" style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
            <span>{tr('Scale')}</span>
            <input className="input" style={{ width: 68 }} type="number" min="0.1" max="4" step="0.1" value={scale} onChange={e => setScale(e.target.value)} disabled={busy} />
          </label>
        </div>
        {status.vectors.map(v => <div key={v.path} style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 8 }}>
          <span className="xs" title={v.path}>{v.name} <span className="muted">({Math.round(v.bytes / 1024)} KB)</span></span>
          <Btn size="sm" variant="ghost" disabled={busy || !selectedModel} onClick={() => void applyVector(v.path)}>{tr('Attach to model')}</Btn>
        </div>)}
      </div> : null}

      {notice ? <p role="status" className="small">{notice}</p> : null}
      {error ? <p role="alert" className="small inline-error">{error}</p> : null}
    </div> : null}
  </section>;
}

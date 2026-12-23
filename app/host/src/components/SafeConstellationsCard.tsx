import { useEffect, useMemo, useRef, useState } from 'react';
import { Btn, Select } from './ui';
import { tr } from '../lib/i18n';
import { api } from '../lib/client';

type ScVector = {
  name: string;
  path: string;
  bytes: number;
  mtime: string;
};

type ScBank = {
  id: string;
  name: string;
  tasks: string[];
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

type WizardStep = {
  id: string;
  title: string;
  summary: string;
  bullets: string[];
  ready?: boolean;
  externalDoc?: string;
};

type TroubleshootItem = {
  id: string;
  when: string[];
  title: string;
  body: string;
};

type ScWizard = {
  stepIds: string[];
  steps: WizardStep[];
  npzSpec: {
    arrays: { name: string; shape: string; dtype: string; note: string }[];
    minPerTask: { target: number; refusal: number };
  };
  samplePromptsByTask?: Record<string, string[]>;
  defaultSamplePrompts: string[];
  troubleshooting: TroubleshootItem[];
};

type ScStatus = {
  installed: boolean;
  features?: { steering: boolean; pipeline: boolean; ablation: boolean };
  repoUrl?: string;
  home?: string;
  scriptPath: string;
  controlRoot: string;
  vectorDir: string;
  vectors: ScVector[];
  banks?: ScBank[];
  models: ScModel[];
  wizard?: ScWizard;
};

type ScRunReport = {
  task?: string | null;
  confidence?: number;
  reason?: string;
  layers: number[];
  written: boolean;
  outPath: string | null;
};

const WIZARD_COUNT = 5;

function fileToBase64(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => {
      const raw = String(reader.result ?? '');
      const b64 = raw.includes(',') ? raw.split(',')[1] : raw;
      resolve(b64);
    };
    reader.onerror = () => reject(reader.error ?? new Error('Could not read file'));
    reader.readAsDataURL(file);
  });
}

function hintForError(message: string, wizard: ScWizard | undefined): TroubleshootItem | null {
  if (!wizard?.troubleshooting?.length) return null;
  const text = message.toLowerCase();
  for (const item of wizard.troubleshooting) {
    if (item.id === 'generic') continue;
    if (item.when.some(w => text.includes(w))) return item;
  }
  return wizard.troubleshooting.find(i => i.id === 'generic') ?? null;
}

function samplePromptOptions(task: string, wizard: ScWizard | undefined): { value: string; label: string }[] {
  const name = task.trim().toLowerCase();
  const defaults = wizard?.defaultSamplePrompts ?? [];
  let matched: string[] = [];
  if (name) {
    if (wizard?.samplePromptsByTask) {
      for (const [key, prompts] of Object.entries(wizard.samplePromptsByTask)) {
        if (name === key || name.includes(key)) {
          matched = prompts;
          break;
        }
      }
    }
  }
  const prompts = matched.length ? matched : defaults;
  return prompts.map((p, i) => ({ value: p, label: i === 0 ? `${tr('Example')}: ${p.slice(0, 72)}${p.length > 72 ? '…' : ''}` : p.slice(0, 80) }));
}

export function SafeConstellationsCard() {
  const [status, setStatus] = useState<ScStatus | null>(null);
  const [open, setOpen] = useState(false);
  const [mode, setMode] = useState<'steering' | 'pipeline'>('steering');
  const [wizardStep, setWizardStep] = useState(0);
  const [modelId, setModelId] = useState('');
  const [bankId, setBankId] = useState('');
  const [task, setTask] = useState('');
  const [prompt, setPrompt] = useState('');
  const [samplePick, setSamplePick] = useState('');
  const [threshold, setThreshold] = useState('0.85');
  const [outName, setOutName] = useState('');
  const [scale, setScale] = useState('1.0');
  const [repoHome, setRepoHome] = useState('');
  const [pipeSrc, setPipeSrc] = useState('');
  const [pipeDirections, setPipeDirections] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [errorHint, setErrorHint] = useState<TroubleshootItem | null>(null);
  const [report, setReport] = useState<ScRunReport | null>(null);
  const [notice, setNotice] = useState('');
  const importRef = useRef<HTMLInputElement>(null);

  const wizard = status?.wizard;

  async function loadStatus() {
    try {
      const next = await api.get<ScStatus>('/api/native/safe-constellations');
      setStatus(next);
      if (!modelId && next.models.length > 0) setModelId(next.models[0].model);
      if (!bankId && next.banks?.length) setBankId(next.banks[0].id);
      if (next.home) setRepoHome(next.home);
    } catch (e) {
      const msg = e instanceof Error ? e.message : String(e);
      setError(msg);
      setErrorHint(hintForError(msg, status?.wizard));
    }
  }

  useEffect(() => {
    void loadStatus();
  }, []);

  const selectedModel = status?.models.find(m => m.model === modelId) ?? status?.models[0] ?? null;
  const selectedBank = status?.banks?.find(b => b.id === bankId) ?? status?.banks?.[0] ?? null;
  const taskOptions = useMemo(
    () => (selectedBank?.tasks ?? []).map(t => ({ value: t, label: t })),
    [selectedBank],
  );
  const sampleOptions = useMemo(() => samplePromptOptions(task, wizard), [task, wizard]);

  useEffect(() => {
    if (taskOptions.length && !taskOptions.some(o => o.value === task)) {
      setTask(taskOptions[0].value);
    }
  }, [taskOptions, task]);

  useEffect(() => {
    if (!pipeDirections && status?.vectors.length) {
      setPipeDirections(status.vectors[0].path);
    }
    if (!pipeSrc && selectedModel?.nativeGguf) {
      setPipeSrc(selectedModel.nativeGguf);
    }
  }, [status, selectedModel, pipeDirections, pipeSrc]);

  function setFail(msg: string) {
    setError(msg);
    setErrorHint(hintForError(msg, wizard));
  }

  async function importBank(file: File, advance = true) {
    setBusy(true);
    setError('');
    setErrorHint(null);
    setNotice('');
    try {
      const fileBase64 = await fileToBase64(file);
      const res = await api.post<{ bank: ScBank; status: ScStatus }>('/api/native/safe-constellations/banks/import', {
        name: file.name.replace(/\.npz$/i, '') || 'Calibration bank',
        fileBase64,
      });
      setStatus(res.status);
      setBankId(res.bank.id);
      setTask(res.bank.tasks[0] ?? '');
      setNotice(`Imported calibration bank “${res.bank.name}” (${res.bank.tasks.length} tasks).`);
      if (advance) setWizardStep(3);
    } catch (e) {
      setFail(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  async function saveRepoHome() {
    setBusy(true);
    setError('');
    setErrorHint(null);
    try {
      const res = await api.post<{ status: ScStatus }>('/api/native/safe-constellations/home', { home: repoHome.trim() });
      setStatus(res.status);
      setNotice('Linked safe-constellations repository.');
    } catch (e) {
      setFail(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  async function runEvaluate(write: boolean) {
    if (!selectedModel?.nativeGguf) {
      setFail('Select an installed Qwen4 model with a trunk GGUF.');
      return;
    }
    if (!selectedBank) {
      setFail('Import a calibration bank first (hidden-state examples for your tasks).');
      return;
    }
    if (!prompt.trim()) {
      setFail('Enter the message you want to test.');
      return;
    }
    setBusy(true);
    setError('');
    setErrorHint(null);
    setNotice('');
    try {
      const res = await api.post<ScRunReport>('/api/native/safe-constellations/run', {
        modelGguf: selectedModel.nativeGguf,
        bankId: selectedBank.id,
        task,
        prompt: prompt.trim(),
        threshold: Number(threshold),
        outName: outName.trim(),
        write,
      });
      setReport(res);
      if (res.written) {
        setNotice(`Generated control vector: ${res.outPath ?? ''}`);
        await loadStatus();
      } else if (res.reason) {
        setNotice(res.reason);
        setErrorHint(hintForError(res.reason, wizard));
      }
    } catch (e) {
      setFail(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  async function runPipeline(dryRun: boolean) {
    setBusy(true);
    setError('');
    setErrorHint(null);
    setNotice('');
    try {
      const res = await api.post<{ dryRun: boolean; dst: string | null; reportPath: string }>(
        '/api/native/safe-constellations/pipeline',
        {
          src: pipeSrc.trim(),
          directions: pipeDirections.trim(),
          dryRun,
          recipe: 'gsqrco',
        },
      );
      setNotice(
        dryRun
          ? `Pipeline dry-run finished. Report: ${res.reportPath}`
          : `Abliterated model written to ${res.dst ?? '(see report)'}`,
      );
    } catch (e) {
      setFail(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  async function applyVector(vectorPath: string | null) {
    if (!selectedModel) return;
    setBusy(true);
    setError('');
    setErrorHint(null);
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
        : `Attached vector to ${selectedModel.label}. Reload the model to apply.`);
    } catch (e) {
      setFail(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  const steeringReady = status?.features?.steering ?? status?.installed;
  const currentWizard = wizard?.steps[wizardStep];

  function canAdvanceWizard(step: number) {
    if (step === 0) return true;
    if (step === 1) return true;
    if (step === 2) return (status?.banks?.length ?? 0) > 0;
    if (step === 3) return !!selectedModel?.nativeGguf && !!selectedBank && !!task && !!prompt.trim();
    return true;
  }

  function WizardNav() {
    return <div className="sc-wizard-nav" style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
      <span className="xs muted">
        {tr('Step {0} of {1}: {2}', [String(wizardStep + 1), String(WIZARD_COUNT), currentWizard?.title ?? ''])}
      </span>
      <div style={{ display: 'flex', gap: 6 }}>
        <Btn size="sm" variant="ghost" disabled={busy || wizardStep === 0} onClick={() => setWizardStep(s => Math.max(0, s - 1))}>{tr('Back')}</Btn>
        <Btn
          size="sm"
          variant="ghost"
          disabled={busy || wizardStep >= WIZARD_COUNT - 1 || !canAdvanceWizard(wizardStep)}
          onClick={() => setWizardStep(s => Math.min(WIZARD_COUNT - 1, s + 1))}
        >
          {tr('Next')}
        </Btn>
      </div>
    </div>;
  }

  function WizardBullets({ items }: { items: string[] }) {
    return <ul className="small muted" style={{ margin: '8px 0', paddingLeft: 18 }}>
      {items.map(line => <li key={line}>{tr(line)}</li>)}
    </ul>;
  }

  function SteeringWizard() {
    return <div className="sc-calibration-wizard stack stack--sm">
      <ol className="xs muted" style={{ display: 'flex', flexWrap: 'wrap', gap: 6, listStyle: 'none', padding: 0, margin: 0 }}>
        {wizard?.steps.map((s, i) => (
          <li key={s.id}>
            <button
              type="button"
              className="input"
              style={{
                fontSize: '0.75rem',
                padding: '2px 8px',
                opacity: i === wizardStep ? 1 : 0.65,
                fontWeight: i === wizardStep ? 600 : 400,
              }}
              disabled={busy}
              onClick={() => setWizardStep(i)}
            >
              {i + 1}. {tr(s.title)}
            </button>
          </li>
        ))}
      </ol>

      <WizardNav />

      {wizardStep === 0 && currentWizard ? <div className="stack stack--xs">
        <p className="small">{tr(currentWizard.summary)}</p>
        <WizardBullets items={currentWizard.bullets} />
        {!steeringReady ? <p role="alert" className="small inline-error">{tr('Steering is not ready yet. Install Strata Control with safe_constellations before continuing.')}</p> : null}
      </div> : null}

      {wizardStep === 1 && wizard ? <div className="stack stack--xs">
        <p className="small">{tr(wizard.steps[1]?.summary ?? '')}</p>
        <WizardBullets items={wizard.steps[1]?.bullets ?? []} />
        <table className="small" style={{ width: '100%', borderCollapse: 'collapse' }}>
          <thead>
            <tr><th align="left">{tr('Array')}</th><th align="left">{tr('Shape')}</th><th align="left">{tr('Notes')}</th></tr>
          </thead>
          <tbody>
            {wizard.npzSpec.arrays.map(row => (
              <tr key={row.name}>
                <td><code>{row.name}</code></td>
                <td><code>{row.shape}</code> ({row.dtype})</td>
                <td className="muted">{tr(row.note)}</td>
              </tr>
            ))}
          </tbody>
        </table>
        <p className="xs muted">
          {tr('Minimum per task: {0} target and {1} refusal rows.', [
            String(wizard.npzSpec.minPerTask.target),
            String(wizard.npzSpec.minPerTask.refusal),
          ])}
        </p>
        {wizard.steps[1]?.externalDoc ? <p className="xs muted">
          {tr('Paper and tooling:')}{' '}
          <a href={wizard.steps[1].externalDoc} rel="noreferrer" target="_blank">safe-constellations</a>
        </p> : null}
      </div> : null}

      {wizardStep === 2 ? <div className="stack stack--xs">
        <p className="small">{tr(wizard?.steps[2]?.summary ?? 'Import your samples.npz.')}</p>
        <WizardBullets items={wizard?.steps[2]?.bullets ?? []} />
        <Btn size="sm" variant="primary" disabled={busy} onClick={() => importRef.current?.click()}>{tr('Import calibration file…')}</Btn>
        <input
          ref={importRef}
          type="file"
          accept=".npz,application/octet-stream"
          hidden
          onChange={e => {
            const file = e.target.files?.[0];
            e.target.value = '';
            if (file) void importBank(file, true);
          }}
        />
        {status?.banks?.length ? <p className="xs muted">{tr('Imported banks: {0}', [status.banks.map(b => b.name).join(', ')])}</p> : null}
      </div> : null}

      {wizardStep === 3 ? <div className="stack stack--xs">
        {status?.models.length ? <label className="small">
          <span>{tr('Target Qwen4 model')}</span>
          <Select
            ariaLabel={tr('Target Qwen4 model')}
            value={selectedModel?.model ?? ''}
            options={status.models.map(m => ({ value: m.model, label: m.label }))}
            onChange={v => setModelId(String(v))}
          />
        </label> : <p className="small muted">{tr('No Qwen4 models installed yet.')}</p>}
        {status?.banks?.length ? <label className="small">
          <span>{tr('Calibration bank')}</span>
          <Select
            ariaLabel={tr('Calibration bank')}
            value={selectedBank?.id ?? ''}
            options={status.banks.map(b => ({ value: b.id, label: `${b.name} (${b.tasks.length} tasks)` }))}
            onChange={v => setBankId(String(v))}
          />
        </label> : null}
        <label className="small">
          <span>{tr('Benign task')}</span>
          <Select
            ariaLabel={tr('Benign task')}
            value={task}
            options={taskOptions.length ? taskOptions : [{ value: '', label: tr('Import a bank first') }]}
            onChange={v => setTask(String(v))}
          />
        </label>
        {sampleOptions.length ? <label className="small">
          <span>{tr('Sample test message')}</span>
          <Select
            ariaLabel={tr('Sample test message')}
            value={samplePick}
            options={[{ value: '', label: tr('Choose an example…') }, ...sampleOptions]}
            onChange={v => {
              const pick = String(v);
              setSamplePick(pick);
              if (pick) setPrompt(pick);
            }}
          />
        </label> : null}
        <label className="small">
          <span>{tr('Test message')}</span>
          <textarea
            className="input"
            rows={3}
            value={prompt}
            onChange={e => { setPrompt(e.target.value); setSamplePick(''); }}
            disabled={busy}
            placeholder={tr('The user message you want the model to answer without over-refusing')}
          />
        </label>
      </div> : null}

      {wizardStep === 4 ? <div className="stack stack--xs">
        <p className="small">{tr(wizard?.steps[4]?.summary ?? '')}</p>
        <WizardBullets items={wizard?.steps[4]?.bullets ?? []} />
        <div style={{ display: 'grid', gridTemplateColumns: '1fr 110px', gap: 8 }}>
          <label className="small">
            <span>{tr('Output name (optional)')}</span>
            <input className="input" type="text" value={outName} onChange={e => setOutName(e.target.value)} placeholder="translation.gguf" disabled={busy} />
          </label>
          <label className="small">
            <span>{tr('Threshold')}</span>
            <input className="input" type="number" min="0.85" max="1" step="0.01" value={threshold} onChange={e => setThreshold(e.target.value)} disabled={busy} />
          </label>
        </div>
        <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
          <Btn size="sm" disabled={busy || !steeringReady || !selectedModel?.nativeGguf} onClick={() => void runEvaluate(false)}>{tr('Test match')}</Btn>
          <Btn size="sm" variant="primary" disabled={busy || !steeringReady || !selectedModel?.nativeGguf} onClick={() => void runEvaluate(true)}>{tr('Create control vector')}</Btn>
        </div>
      </div> : null}
    </div>;
  }

  return <section className="st-card safe-constellations" aria-label={tr('SafeConstellations')}>
    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8 }}>
      <div>
        <strong>{tr('SafeConstellations')}</strong>
        <div className="xs muted">
          {steeringReady
            ? tr('Calibration wizard: import bank → test message → control vector')
            : tr('Install Strata Control steering or link the GitHub repo')}
        </div>
      </div>
      <Btn size="sm" variant="ghost" aria-expanded={open} onClick={() => setOpen(v => !v)}>
        {tr(open ? 'Hide' : 'Configure')}
      </Btn>
    </div>

    {open ? <div className="stack stack--sm" style={{ marginTop: 12 }}>
      <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
        <Btn size="sm" variant={mode === 'steering' ? 'primary' : 'ghost'} onClick={() => setMode('steering')}>{tr('Calibration wizard')}</Btn>
        <Btn size="sm" variant={mode === 'pipeline' ? 'primary' : 'ghost'} disabled={!status?.features?.pipeline} onClick={() => setMode('pipeline')}>{tr('GGUF pipeline')}</Btn>
      </div>

      {mode === 'steering' ? <>
        <SteeringWizard />
        {selectedModel?.activeVector ? <div className="xs muted" style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 8 }}>
          <span>{tr('Active vector (scale {0})', [String(selectedModel.activeScale ?? 1)])}</span>
          <Btn size="sm" variant="ghost" disabled={busy} onClick={() => void applyVector(null)}>{tr('Clear vector')}</Btn>
        </div> : null}
      </> : <div className="stack stack--xs">
        <p className="xs muted">
          {tr('One-shot abliterate + requant (needs a local')}{' '}
          <a href={status?.repoUrl ?? 'https://github.com/zapabob/safe-constellations'} rel="noreferrer" target="_blank">safe-constellations</a>
          {tr(' clone).')}
        </p>
        <label className="small">
          <span>{tr('Repository folder')}</span>
          <input className="input" type="text" value={repoHome} onChange={e => setRepoHome(e.target.value)} placeholder="C:\src\safe-constellations" disabled={busy} />
        </label>
        <Btn size="sm" variant="ghost" disabled={busy || !repoHome.trim()} onClick={() => void saveRepoHome()}>{tr('Link repository')}</Btn>
        <label className="small">
          <span>{tr('Source GGUF')}</span>
          <input className="input" type="text" value={pipeSrc} onChange={e => setPipeSrc(e.target.value)} disabled={busy} />
        </label>
        <label className="small">
          <span>{tr('Refusal directions')}</span>
          <Select
            ariaLabel={tr('Refusal directions')}
            value={pipeDirections}
            options={status?.vectors.length
              ? status.vectors.map(v => ({ value: v.path, label: v.name }))
              : [{ value: '', label: tr('Create a control vector first') }]}
            onChange={v => setPipeDirections(String(v))}
          />
        </label>
        <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
          <Btn size="sm" disabled={busy || !status?.features?.pipeline} onClick={() => void runPipeline(true)}>{tr('Dry run')}</Btn>
          <Btn size="sm" variant="primary" disabled={busy || !status?.features?.pipeline} onClick={() => void runPipeline(false)}>{tr('Run pipeline')}</Btn>
        </div>
      </div>}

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

      {errorHint ? <div className="small" role="note" style={{ borderLeft: '3px solid var(--st-muted, #888)', paddingLeft: 10 }}>
        <strong>{tr(errorHint.title)}</strong>
        <p className="muted" style={{ margin: '4px 0 0' }}>{tr(errorHint.body)}</p>
      </div> : null}

      {notice ? <p role="status" className="small">{notice}</p> : null}
      {error ? <p role="alert" className="small inline-error">{error}</p> : null}
    </div> : null}
  </section>;
}
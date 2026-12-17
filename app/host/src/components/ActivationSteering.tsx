import { useState } from 'react';
import { api } from '../lib/client';
import { tr } from '../lib/i18n';
import type { LocalModelFolder } from '../lib/types';
import type { RefusalProjectionSettings } from '../lib/refusal-projection';
import { Btn } from './ui';

type Steering = { enabled: boolean; path: string; mode: 'project' | 'add'; scale: number; start: number; end: number };
type Capability = { supported: boolean; reason?: string | null; width?: number; hiddenSize?: number; embeddingLength?: number; maxLayer?: number; layers?: number; maxLayers?: number; minScale?: number; maxScale?: number };
export interface SteeringMetadata {
  activationSteering?: Capability;
  refusalProjection?: RefusalProjectionSettings;
}
const defaults: Steering = { enabled: false, path: '', mode: 'project', scale: 1, start: 1, end: 1 };
const limit = (cap?: Capability) => cap?.maxLayer ?? cap?.maxLayers ?? cap?.layers;
const unavailable = 'The engine has not reported support or the layer limit.';
const exclusive = 'Turn off the other vector before enabling this one.';
const mismatch = 'The bundled vector requires width 2560 and layers 4–44. Choose a custom GGUF matching this model’s width and layers.';
function presetProblem(meta: SteeringMetadata) {
  const cap = meta.activationSteering;
  const width = cap?.width ?? cap?.hiddenSize ?? cap?.embeddingLength;
  const max = limit(cap);
  if ((width != null && width !== 2560) || (max != null && max < 44)) return mismatch;
  return meta.refusalProjection?.supported ? '' : meta.refusalProjection?.reason || unavailable;
}
export function steeringError(values: Record<string, unknown>, meta: SteeringMetadata) {
  const v = values.activation_steering as Steering | undefined;
  if (values.refusal_projection === true && presetProblem(meta)) return presetProblem(meta);
  if (v === undefined) return '';
  if (!v || typeof v.enabled !== 'boolean') return 'Invalid steering settings.';
  if (!v.enabled) return '';
  if (values.refusal_projection ?? meta.refusalProjection?.requested) return exclusive;
  const cap = meta.activationSteering;
  const max = limit(cap);
  if (!cap?.supported || !max || !Number.isSafeInteger(max)) return cap?.reason || unavailable;
  if (typeof v.path !== 'string' || !/\.gguf$/i.test(v.path)) return 'Choose a GGUF control vector.';
  if (!Number.isSafeInteger(v.start) || !Number.isSafeInteger(v.end) || v.start < 1 || v.start > v.end || v.end > max) return 'Check the first and last layers.';
  if (!Number.isFinite(v.scale) || v.scale < (cap.minScale ?? -Infinity) || v.scale > (cap.maxScale ?? Infinity)) return 'Check the strength.';
  return v.mode === 'add' || v.mode === 'project' ? '' : 'Invalid steering settings.';
}

function VectorPicker({ choose }: { choose: (path: string) => void }) {
  const [folder, setFolder] = useState<LocalModelFolder>();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  async function browse(directory?: string) {
    setBusy(true);
    setError('');
    try {
      setFolder(await api.get<LocalModelFolder>('/api/local-models/browse' + (directory ? '?directory=' + encodeURIComponent(directory) : '')));
    } catch (e) { setError(e instanceof Error ? e.message : String(e)); }
    finally { setBusy(false); }
  }
  return <>
    <Btn size="sm" disabled={busy} onClick={() => folder ? setFolder(undefined) : void browse()}>{tr(folder ? 'Close' : 'Choose GGUF')}</Btn>
    {error && <p role="alert">{error}</p>}
    {folder && <div className="local-model-browser">
      {folder.shortcuts.map(s => <Btn key={s.path} size="sm" disabled={busy} onClick={() => void browse(s.path)}>{tr(s.name)}</Btn>)}
      <Btn size="sm" disabled={busy || !folder.parent} onClick={() => void browse(folder.parent!)}>{tr('Up a folder')}</Btn>
      <p className="small muted">{folder.directory}</p>
      <div className="local-model-browser__list">{folder.entries.filter(e => e.kind === 'folder' || /\.gguf$/i.test(e.name)).map(e =>
        <button type="button" className="local-model-file" key={e.path} disabled={busy} onClick={() => {
          if (e.kind === 'folder') void browse(e.path);
          else { choose(e.path); setFolder(undefined); }
        }}><span>{e.name}</span></button>)}</div>
    </div>}
  </>;
}

export function ActivationSteering({ values, saved, meta, change, pending, reload }: {
  values: Record<string, unknown>; saved: Record<string, unknown>; meta: SteeringMetadata;
  change: (id: string, value: unknown) => void; pending: boolean; reload: boolean;
}) {
  const cap = meta.activationSteering, preset = meta.refusalProjection;
  const max = limit(cap);
  const supported = cap?.supported && Number.isSafeInteger(max) && Number(max) > 0;
  const fixed = Boolean(values.refusal_projection ?? preset?.requested);
  const v = { ...defaults, ...values.activation_steering as Partial<Steering> };
  const update = (patch: Partial<Steering>) => change('activation_steering', { ...v, ...patch });
  const dirty = JSON.stringify(values.activation_steering) !== JSON.stringify(saved.activation_steering) || values.refusal_projection !== saved.refusal_projection;
  const problem = steeringError(values, meta);
  return <section className="native-settings-group">
    <h3 className="h4">{tr('Activation Steering')}</h3>
    {preset && <label className="native-setting-row"><span><strong>{tr('Refusal-direction removal')} · 4–44</strong>
      <small>{tr(presetProblem(meta) || 'Fixed preset · project · layers 4–44')}</small></span>
      <input type="checkbox" checked={fixed} disabled={pending || (!fixed && (!!presetProblem(meta) || v.enabled))} onChange={e => change('refusal_projection', e.target.checked)}/></label>}
    <label className="native-setting-row"><span><strong>{tr('Custom control vector')}</strong>
      <small>{tr(!supported ? cap?.reason || unavailable : fixed || v.enabled && preset?.supported ? exclusive : 'Off by default')}</small></span>
      <input type="checkbox" checked={v.enabled} disabled={pending || (!v.enabled && (!supported || fixed))} onChange={e => e.target.checked ? update({ enabled: true }) : update({ enabled: false, scale: Number.isFinite(v.scale) ? v.scale : 1, start: Number.isSafeInteger(v.start) ? v.start : 1, end: Number.isSafeInteger(v.end) ? v.end : 1 })}/></label>
    {cap && <p className="small muted">{tr('Model width: {0}. Non-MTP layers: {1}. Choose a matching GGUF.', [String(cap.width ?? cap.hiddenSize ?? cap.embeddingLength ?? '—'), String(max ?? '—')])}</p>}
    {v.enabled && supported && <fieldset disabled={pending} className="stack">
      <legend>{tr('Layers 1–{0}, inclusive. MTP layers excluded.', [String(max)])}</legend>
      <label className="native-setting-row">{tr('GGUF control vector')}<input className="st-input" value={v.path ?? ''} onChange={e => update({ path: e.target.value })}/></label>
      <VectorPicker choose={path => update({ path })}/>
      <label className="native-setting-row">{tr('Mode')}<select className="st-input" value={v.mode} onChange={e => update({ mode: e.target.value as Steering['mode'] })}><option value="project">project</option><option value="add">add</option></select></label>
      {(['scale','start','end'] as const).map(key => <label className="native-setting-row" key={key}>
        {tr(key === 'scale' ? 'Strength' : key === 'start' ? 'First layer' : 'Last layer')}
        <input className="st-input" type="number" min={key === 'scale' ? cap.minScale : 1} max={key === 'scale' ? cap.maxScale : max} step={key === 'scale' ? 'any' : 1} value={Number.isFinite(v[key]) ? v[key] : ''} onChange={e => update({ [key]: e.target.valueAsNumber })}/>
      </label>)}
      {problem && <p role="alert">{tr(problem)}</p>}
    </fieldset>}
    <p className="small muted" role="status">{tr(dirty ? 'Unsaved changes' : reload ? 'Saved · model restart pending. Application not confirmed.' : 'Saved settings do not confirm runtime application.')}</p>
  </section>;
}

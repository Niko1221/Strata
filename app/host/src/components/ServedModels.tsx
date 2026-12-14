import { SpeechPanel } from './SpeechPanel';
import { useState } from 'react';
import { Btn, Dialog, IconBtn } from './ui';
import { tr } from '../lib/i18n';
import { isNativeJobBusy, nativeAction, refreshNative, useNative, loadNativeChatModel, selectNativeChatInstance } from '../lib/native';
import { forgetServedModel, go, loadVariant, selectRemoteModel, setSettingsSection, unloadModel, useLifecycle, useStore } from '../lib/store';
import { pickerNativeName } from '../lib/model-picker';

type Entry = {
  source: 'gguf' | 'native'; id: string; apiModelId?: string; label: string; at: string;
  running: boolean; available: boolean; instance?: string; loadedAt?: string;
};

export function ServedModels() {
  const native = useNative(), library = useStore(s => s.library), remote = useStore(s => s.remoteModel);
  const providers = useStore(s => s.providers);
  const lifecycle = useLifecycle();
  const [mode,setMode] = useState<'local' | 'api' | 'speech'>(remote ? 'api' : 'local');
  const [pending,setPending] = useState(false), [error,setError] = useState('');
  const [confirm,setConfirm] = useState<{row: Entry; forget: boolean} | null>(null);
  const busy = pending || !lifecycle.allowed || native?.jobs.some(isNativeJobBusy) ||
    native?.instances.some(i => ['loading','unloading'].includes(i.status));
  const rows: Entry[] = [];
  for (const i of native?.instances ?? []) if (!i.external && i.status === 'ready') {
    rows.push({source:'native', id:i.model, apiModelId:i.apiModelId || i.model, label:i.label, at:i.loadedAt, running:true, available:true, instance:i.id, loadedAt:i.loadedAt});
  }
  for (const item of native?.served ?? []) {
    if (rows.some(row => row.id === item.id)) continue;
    const installed = native?.installed?.models.find(m => m.model === item.id);
    rows.push({source:'native',id:item.id,apiModelId:item.id,at:item.servedAt,label:installed ? pickerNativeName(installed) : item.id,
      running:false,available:!!installed?.ready && !installed.retired});
  }
  for (const item of library?.served ?? []) {
    const model = library?.variants.find(v => v.id === item.id);
    if (!model?.local) continue;
    rows.push({source:'gguf',id:item.id,label:model.name,at:item.servedAt,running:library?.loaded === item.id,available:!!model.installedAt});
  }
  rows.sort((a,b) => Number(b.running)-Number(a.running) || b.at.localeCompare(a.at));
  async function apply(row: Entry, forget = false) {
    if (pending) return;
    setPending(true); setError('');
    try {
      if (forget) {
        await forgetServedModel(row.source,row.id);
        if (row.source === 'native') await refreshNative(true);
      } else if (row.running) {
        if (row.source === 'native') await nativeAction('instances/' + row.instance + '/unload',{loadedAt:row.loadedAt});
        else if (!(await unloadModel())) return;
      } else {
        if (row.source === 'native') await selectNativeChatInstance(await loadNativeChatModel(row.id));
        else if (!(await loadVariant(row.id))) return;
        selectRemoteModel(null);
      }
    } catch (e) { setError(e instanceof Error ? e.message : String(e)); }
    finally { setPending(false); setConfirm(null); }
  }
  return <section className="st-card served-models" aria-label={tr('Model catalog')}>
    <div className="serve-tabs" role="group" aria-label={tr('Model source')}>
      <Btn size="sm" aria-pressed={mode === 'local'} onClick={() => setMode('local')}>{tr('Local server')}</Btn>
      <Btn size="sm" aria-pressed={mode === 'api'} onClick={() => setMode('api')}>API</Btn>
      <Btn size="sm" aria-pressed={mode === 'speech'} onClick={() => setMode('speech')}>{tr('Speech synthesis')}</Btn>
    </div>
    {mode === 'speech' ? <SpeechPanel/> : mode === 'local' ? <>
      <div className="xs muted">{tr('Previously served models. Switch off to release RAM and VRAM.')}</div>
      {!rows.length ? <p className="small muted">{tr('Load a model successfully to add it here.')}</p> : null}
      <div className="served-list">
      {rows.map(row => <div className="served-row" key={row.source + ':' + (row.instance ?? row.id)}>
        <span className="served-row__label" title={row.apiModelId && row.apiModelId !== row.label ? `${row.label} (API: ${row.apiModelId})` : row.label}>{row.label}<small>{row.source === 'native' ? 'Strata' : 'GGUF'}{row.apiModelId && row.apiModelId !== row.label ? ` · API: ${row.apiModelId}` : ''} · {tr(row.running ? 'Running' : row.available ? 'Stopped' : 'Unavailable')}</small></span>
        <button type="button" className="serve-switch" role="switch" aria-checked={row.running}
          aria-label={tr('Serve {0}',[row.label])} title={tr(row.running ? 'Release RAM and VRAM' : 'Serve again')}
          disabled={busy || !row.available} onClick={() => {
            if (!row.running && rows.some(other => other.running)) setConfirm({row,forget:false});
            else void apply(row);
          }}><span/></button>
        <IconBtn name="trash" title={tr('Remove {0} from catalog',[row.label])} disabled={pending || row.running} onClick={() => setConfirm({row,forget:true})}/>
      </div>)}
      </div>
      {busy && lifecycle.reason ? <p role="status" className="small muted">{tr(lifecycle.reason)}</p> : null}
    </> : <>
      {(providers?.connections ?? []).flatMap(c => c.models.map(m =>
        <button className="menu__item" key={c.id + '/' + m.id} disabled={busy}
          aria-pressed={remote?.connectionId === c.id && remote.modelId === m.id}
          onClick={() => { selectRemoteModel({connectionId:c.id, modelId:m.id}); go('chat'); }}>{m.name} · {c.name}</button>))}
      <Btn size="sm" onClick={() => { setSettingsSection('Models'); go('settings'); }}>{tr('Manage API models')}</Btn>
    </>}
    {error ? <p role="alert" className="inline-error small">{error}</p> : null}
    <Dialog compact open={!!confirm} title={tr(confirm?.forget ? 'Remove from catalog?' : 'Switch local models?')}
      noClose={pending} onClose={() => setConfirm(null)} actions={<>
        <Btn disabled={pending} onClick={() => setConfirm(null)}>{tr('Cancel')}</Btn>
        <Btn variant={confirm?.forget ? 'danger' : 'primary'} disabled={pending || (!confirm?.forget && busy)}
          onClick={() => confirm && void apply(confirm.row,confirm.forget)}>{tr(confirm?.forget ? 'Remove' : 'Switch model')}</Btn>
      </>}>
      <p>{confirm?.row.label}</p>
      <p>{tr(confirm?.forget ? 'The original model files stay on disk.' : 'The active local model will be unloaded first.')}</p>
    </Dialog>
  </section>;
}

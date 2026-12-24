import { api } from '../lib/client';
import { MUSE_GLIMMER_FAMILY } from '../lib/native-catalog';
import { useMuseChat, museTitle, phaseName, museControl, museText } from '../lib/muse-run';
import { tr } from '../lib/i18n';
import { offersExternalBackends } from '../lib/strata-engine-backend';
import { modelFamilyIcon } from '../lib/model-icons';
import { useEffect, useId, useRef, useState } from 'react';
import { FloatingMenu } from './FloatingMenu';
import { HfHubBrowser, HubDownloads, HUB_SEARCH_TERMS } from './HfHubBrowser';
import { Bar, Btn, Dialog, ErrorNotice, Icon } from './ui';
import { go, useLifecycle, loadVariant, selectRemoteModel, setSettingsSection, useStore } from '../lib/store';
import { pickerGroups, pickerNativeModels, pickerNativeName, pickerVersionState } from '../lib/model-picker';
import { versionFit } from '../lib/model-versions';
import type { ModelVariant } from '../lib/types';
import { sizeGb } from '../lib/format';
import { contextTokens } from '../lib/experience';
import { isNativeJobBusy, loadNativeChatModel, selectNativeChatInstance, useNative } from '../lib/native';
/** The loaded model is shared by all chats; switching uses the existing lifecycle gates. */
export function ChatModelPicker() {
    const native = useNative();
    const resident = useMuseChat();
    const library = useStore(s => s.library), hardware = useStore(s => s.hardware), engine = useStore(s => s.engine);
    const providers = useStore(s => s.providers), remote = useStore(s => s.remoteModel), streaming = useStore(s => s.streaming);
    const localMuse = resident && !remote ? museTitle(resident.key)+" · "+phaseName(resident) : null;
    const connection = providers?.connections.find(c => c.id === remote?.connectionId);
    const apiModel = connection?.models.find(m => m.id === remote?.modelId);
    const lifecycle = useLifecycle();
    const [open, setOpen] = useState(false), [selected, setSelected] = useState<string | null>(null);
    const [pending, setPending] = useState(false), [error, setError] = useState('');
    const [expanded, setExpanded] = useState<string[]>([]);
    const groupsId = useId();
    const trigger = useRef<HTMLButtonElement>(null);
    const running = library?.variants.find(v => v.id === library.loaded);
    const version = library?.variants.find(v => v.id === selected);
    const [apiTab, setApiTab] = useState(!!remote);
    const [hubSearch, setHubSearch] = useState<string | null>(null);
    const [museAvailable, setMuseAvailable] = useState<boolean | null>(null);
    const discoverMuse = open && !apiTab && !resident && !!native;
    useEffect(() => {
        if (!discoverMuse) return;
        const request = new AbortController();
        api.get<string[]>('/api/benchmarks/muse', request.signal).then(keys => {
            if (!request.signal.aborted) setMuseAvailable(keys.length > 0);
        }).catch(() => { if (!request.signal.aborted) setMuseAvailable(false); });
        return () => { request.abort(); setMuseAvailable(null); };
    }, [discoverMuse]);
    const current = native?.instances.find(i => i.id === native.defaultId && i.status === 'ready');
    const backend = engine?.expert?.find(field => field.id === 'runtime.backend')?.value;
    const explicitBackend = offersExternalBackends(engine) && (backend === 'PrismML' || backend === 'TurboQuant');
    const groups = library ? pickerGroups(library.mode !== 'real' ? library : {
        ...library, variants: library.variants.filter(v => v.local && (v.id === library.loaded ||
            (explicitBackend && library.served?.some(item => item.id === v.id))))
    }) : [];
    const busy = pending || streaming || !lifecycle.allowed || native?.jobs.some(isNativeJobBusy)
        || native?.instances.some(i => i.status === 'loading' || i.status === 'unloading');
    async function chooseNative(model: string, instance?: string) {
        if (busy) return;
        setPending(true);
        setError('');
        try {
            const id = instance ?? await loadNativeChatModel(model);
            await selectNativeChatInstance(id);
            selectRemoteModel(null);
            setOpen(false);
        } catch (e) {
            setError(e instanceof Error ? e.message : String(e));
        } finally {
            setPending(false);
        }
    }
    const installedNative = pickerNativeModels(native?.installed?.models, native?.instances)
        .filter(m => !m.retired && !native?.forgotten?.includes(m.model)
            && !native?.instances.some(i => i.model === m.model && i.status !== 'error'));
    const status = version ? pickerVersionState(version, library?.loaded ?? null) : null;
    const tooBig = !!version && library?.mode === 'real' && versionFit(version, hardware, contextTokens(engine?.beginner.contextLength ?? '32K')).zone === 'too-big';
    async function apply() {
        if (!version)
            return;
        setPending(true);
        setError('');
        try {
            const success = await loadVariant(version.id);
            if (!success)
                throw new Error('The version could not load. Try again when the engine is ready.');
            selectRemoteModel(null);
            setSelected(null);
        }
        catch (e) {
            setError(e instanceof Error ? e.message : String(e));
        }
        finally {
            setPending(false);
        }
    }
    function chooseVersion(v: ModelVariant) {
        setOpen(false);
        if (pickerVersionState(v, library?.loaded ?? null).running)
            selectRemoteModel(null);
        else {
            setSelected(v.id);
            setError('');
        }
    }
    function versionOption(v: ModelVariant) {
        const state = pickerVersionState(v, library?.loaded ?? null);
        return <button key={v.id} role="menuitemradio" disabled={pending || streaming || state.busy} aria-checked={state.running && !apiModel} className="menu__item model-picker-option" onClick={() => chooseVersion(v)}>
      <span><strong>{tr(v.name)}</strong><span className="model-picker-spec"> · {tr(v.quant)} · {tr(sizeGb(v.diskGb))}</span></span>
      <span className="model-picker-state">{tr(state.label)}</span>
    </button>;
    }
    return <>
    <button ref={trigger} className="chat-model-badge chat-model-picker" aria-label={tr("Choose model: {0}", [localMuse ?? apiModel?.name ?? current?.label ?? (running?.local ? running.name : running?.family) ?? 'No model loaded'])} title={tr(apiModel ? `${connection?.name} · ${apiModel.id}` : 'View and switch models')} disabled={pending || (!library && !providers && !native)} aria-haspopup="menu" aria-expanded={open} onClick={() => { setApiTab(!!remote); setError(''); setOpen(v => !v); }}><Icon name={apiModel ? 'link' : modelFamilyIcon(running?.family ?? groups[0]?.family)} size={16}/><span>{tr(localMuse ?? apiModel?.name ?? current?.label ?? (running?.local ? running.name : running?.family) ?? groups[0]?.family ?? 'No model loaded')}</span><Icon name="chevron" size={12}/></button>
    {tr(open ? <FloatingMenu anchor={trigger.current} title={tr("Models")} width={380} onClose={() => setOpen(false)}>
      {resident && <><button className="menu__item" disabled={streaming || resident.phase!=='ready'} onClick={()=>{selectRemoteModel(null);setOpen(false);}}>{museTitle(resident.key)}</button>
      <button className="menu__item" disabled={streaming} onClick={()=>{void museControl('stop');setOpen(false);}}>{museText('ローカルモデルを停止して解放','Unload local model')}</button></>}
      <div role="group" aria-label={tr('Models')} style={{display:'flex'}}>
        <button className="menu__item" role="menuitemradio" aria-checked={!apiTab} onClick={() => setApiTab(false)}>{tr('Local server')}{!apiTab && <Icon name="check"/>}</button>
        <button className="menu__item" role="menuitemradio" aria-checked={apiTab} onClick={() => setApiTab(true)}>API{apiTab && <Icon name="check"/>}</button>
      </div>
      {!apiTab ? <>
      {!resident && museAvailable && <button role="menuitem" className="menu__item" disabled={pending}
        onClick={() => { setOpen(false); go('models', MUSE_GLIMMER_FAMILY); }}>
        <Icon name="models"/><span>Muse-Glimmer<small>{museText('GPU設定と読み込み', 'GPU settings and load')}</small></span>
      </button>}
      {native?.instances.filter(i => i.status !== 'error').map(i => <button key={i.id} className="menu__item" role="menuitemradio" aria-checked={!remote && current?.id === i.id} disabled={busy || i.external || i.status !== 'ready'} onClick={() => void chooseNative(i.model, i.id)}>
        <Icon name="models"/><span>{i.label}{i.custom && <span className="version-tag version-tag--custom">{tr('Custom')}</span>}<small>{i.gpus.map(g => `GPU ${g}`).join(' + ') || tr('Automatic GPU')}</small></span>
      </button>)}
      {installedNative.map(m => <button key={m.config || m.model} className="menu__item model-picker-option model-picker-api" role="menuitem" disabled={busy}
        onClick={() => {
            if (native?.servingPolicies?.[m.model] || native?.served?.some(item => item.id === m.model)) void chooseNative(m.model);
            else { setOpen(false); go('models', m.model); }
        }}><span><strong>{pickerNativeName(m)}</strong><small>{m.custom && `${tr('Custom')} · `}{tr('Downloaded')}</small></span></button>)}
      <HubDownloads closePicker={() => setOpen(false)}
        showEmpty={!resident && (!native || museAvailable === false) && !native?.instances.some(i => i.status !== 'error') && !groups.length && !installedNative.length}/>
      {tr(groups.map(({ family, versions }, index) => {
                const main = versions[0], state = pickerVersionState(main, library!.loaded);
                const others = versions.slice(1), isExpanded = expanded.includes(family), id = `${groupsId}-${index}`;
                return <div key={family} role="group" aria-label={tr(family)} className="model-picker-group">
          <div className="model-picker-family-row">
            <button role="menuitemradio" disabled={pending || streaming || state.busy} aria-checked={state.running && !apiModel} className="menu__item model-picker-family" onClick={() => chooseVersion(main)}>
              <Icon name={modelFamilyIcon(family)} size={20}/>
              <span className="model-picker-family-copy"><strong>{tr(family)}</strong><small><span>{tr(main.name)}</span><span>{tr(main.quant)} · {tr(sizeGb(main.diskGb))}</span></small></span>
              <span className="model-picker-state">{tr(state.running && !apiModel ? <Icon name="check" size={14}/> : null)}{tr(state.label)}</span>
            </button>
            {tr(others.length ? <button role="menuitem" className="menu__item model-picker-expand" aria-label={tr("Downloaded versions for {0}", [family])} aria-expanded={isExpanded} aria-controls={isExpanded ? id : undefined} onClick={() => setExpanded(current => isExpanded ? current.filter(f => f !== family) : [...current, family])}><Icon name="chevron" size={14}/></button> : null)}
          </div>
          {tr(isExpanded && others.length ? <div id={id} className="model-picker-versions">{tr(others.map(versionOption))}</div> : null)}
        </div>;
            }))}
      {HUB_SEARCH_TERMS.map(term => <button key={term} role="menuitem" className="menu__item model-picker-manage"
        onClick={() => { setOpen(false); setHubSearch(term); }}>
        <Icon name="search" size={16}/>{term ? term + ' · HF Hub' : tr('Browse HF Hub')}
      </button>)}
      <button role="menuitem" className="menu__item model-picker-manage" onClick={() => { setOpen(false); go('models'); }}>{tr('Manage models')}</button>
      </> : <>
      {tr(providers?.connections.map(c => <div key={c.id}><p className="model-picker-heading">{c.name}</p>{tr(c.models.map(m => <button key={m.id} role="menuitemradio" disabled={pending || streaming} aria-checked={remote?.connectionId === c.id && remote.modelId === m.id} className="menu__item model-picker-option model-picker-api" onClick={() => { selectRemoteModel({ connectionId: c.id, modelId: m.id }); setOpen(false); }}><span><strong>{m.name}</strong><small>{tr(m.id)}</small></span><span className="model-picker-state">{tr(remote?.connectionId === c.id && remote.modelId === m.id ? <Icon name="check" size={15}/> : 'API')}</span></button>))}</div>))}
      <button role="menuitem" className="menu__item model-picker-manage" onClick={() => { setOpen(false); setSettingsSection('Models'); go('settings'); }}><Icon name="plus" size={16}/>{tr("Manage API models")}</button>
      </>}
    </FloatingMenu> : null)}
    {hubSearch !== null && <HfHubBrowser open initialSearch={hubSearch} onClose={() => setHubSearch(null)}/>}
    {pending && !version && <span role="status">{tr('Loading…')}</span>}
    {error && !version && <ErrorNotice message={error}/>}
    <Dialog open={!!version} compact title={tr(status?.busy ? `${status.label} ${version?.name}` : `Switch to ${version?.name}?`)} onClose={() => !pending && setSelected(null)} actions={<><Btn disabled={pending} onClick={() => setSelected(null)}>{tr("Cancel")}</Btn><Btn variant="primary" disabled={pending || status?.busy || !status?.installed || tooBig || !lifecycle.allowed} onClick={() => void apply()}>{tr(pending ? 'Working…' : status?.busy ? status.label : status?.action)}</Btn></>}>
      {tr(version ? <div className="stack stack--sm"><p><strong>{tr(version.family)}</strong><br /><span className="small muted">{tr(version.name)} · {tr(version.quant)} · {tr(sizeGb(version.diskGb))}</span></p>
        <p className="small">{tr("This switches the model version for all chats. Your conversations stay saved.")}</p>
        {tr(status?.busy ? <Bar value={version.progress?.pct ?? 0} label={tr(version.progress?.stage ?? status.label)}/> : null)}
        {tr(tooBig ? <p className="small inline-error">{tr("This version needs more memory at the current context. Choose a smaller version or reduce context in Engine.")}</p> : null)}
        {tr(!lifecycle.allowed ? <p className="small muted">{tr(lifecycle.reason)}</p> : null)}
        {tr(error || version.error ? <ErrorNotice message={error || version.error!}/> : null)}
      </div> : null)}
    </Dialog>
  </>;
}

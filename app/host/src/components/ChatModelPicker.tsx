import { tr } from '../lib/i18n';
import { navigate } from '../lib/router';
import { requestConnection } from '../lib/connect-only';
import { ModelLogo } from './ModelLogo';
import { useChatChoice } from '../lib/use-chat-choice';
import { useId, useRef, useState } from 'react';
import { FloatingMenu } from './FloatingMenu';
import { Bar, Btn, Dialog, ErrorNotice, Icon } from './ui';
import { go, openModelHelp, useLifecycle, loadVariant, selectRemoteModel, setSettingsSection, useStore } from '../lib/store';
import { pickerGroups, pickerNativeModels, pickerNativeName, pickerVersionState } from '../lib/model-picker';
import { versionFit } from '../lib/model-versions';
import type { ModelVariant } from '../lib/types';
import { sizeGb } from '../lib/format';
import { contextTokens } from '../lib/experience';
import { type NativeInstance, useNative } from '../lib/native';
import { chatInstance, instanceReady, noModelNotice } from '../lib/no-model';
import { chosenRemote, remoteReadiness } from '../lib/composer-model';
function connect() {
    requestConnection();
    setSettingsSection('Models');
    go('settings');
}

export function ModelLinks({ close }: { close?: () => void }) {
    const props = close ? { role: 'menuitem', className: 'menu__item model-picker-manage' } : {};
    const links = <>
        <button type="button" {...props} className={close ? props.className : 'welcome-browse'} onClick={() => { close?.(); navigate('models', undefined, {view:'discover'}); }}>
            <Icon name="models" size={16}/>{tr('Browse models')}
        </button>
        <button type="button" {...props} onClick={() => { close?.(); navigate('models', 'local-import', {from:'chat'}); }}>
            <Icon name="folder" size={16}/>{tr('Import model')}
        </button>
        <button type="button" {...props} onClick={() => { close?.(); connect(); }}>
            <Icon name="link" size={16}/>{tr('Connect an API')}
        </button>
        {close && <button type="button" {...props} onClick={() => { close(); openModelHelp(true); }}>
            <Icon name="info" size={16}/>{tr('Model help')}
        </button>}
    </>;
    return close ? links : <div className="welcome-links">{links}</div>;
}

/** The loaded model is shared by all chats; switching uses the existing lifecycle gates. */
export function ChatModelPicker() {
    const hasInstances = useNative(n => !!n?.instances.length), remote = useStore(s => s.remoteModel);
    return hasInstances && !remote ? <NativeChatModelPicker /> : <LegacyChatModelPicker />;
}
function useNativeChoice(close: () => void) {
    const { choose, blocked, switching } = useChatChoice(close);
    const option = (i: NativeInstance, current: boolean) => (
        <button className="menu__item chat-model-option" role="menuitemradio" key={i.id} aria-checked={current}
            aria-busy={switching === i.id || undefined} disabled={blocked || !instanceReady(i)} onClick={() => void choose(i)}>
            <ModelLogo title={i.label} size={29}/>
            <span><strong>{i.label}</strong>{i.custom && <span className="version-tag version-tag--custom">{tr("Custom")}</span>}
                <small>{tr(switching === i.id ? 'Working…' : i.status === 'loading' ? 'Loading…' : i.status === 'unloading' ? 'Unloading…' :
                    !instanceReady(i) ? 'Status unavailable' : i.gpus.map(g => `GPU ${g + 1}`).join(" + ") || "Automatic GPU")}</small>
            </span>
            {current && <Icon name="check" size={16} className="menu__check"/>}
        </button>
    );
    return { option, blocked, switching };
}

function NativeChatModelPicker() {
    const native = useNative(), providers = useStore(s => s.providers);
    const [open, setOpen] = useState(false);
    const { option, blocked, switching } = useNativeChoice(() => setOpen(false));
    const ref = useRef<HTMLButtonElement>(null);
    const selected = chatInstance(native);
    const current = selected?.status === 'error' ? null : selected;
    return <>
        <button className="chat-model-badge chat-model-picker" ref={ref} aria-label={tr("Choose model: {0}", [current?.label ?? tr('Choose model')])}
            title={tr("View and switch models")} aria-haspopup="menu" aria-expanded={open} onClick={() => setOpen(v => !v)}>
            {current ? <ModelLogo title={current.label} size={21}/> : <Icon name="models" size={16}/>}
            <span>{current?.label ?? tr('Choose model')}</span><Icon name="chevron" size={12}/>
        </button>
        {open && <FloatingMenu anchor={ref.current} title={tr("Chat model")} width={340} onClose={() => setOpen(false)}>
            {blocked && !switching && <p className="model-picker-empty" role="status">{tr('Finish or stop the current reply to switch.')}</p>}
            {native?.instances.filter(i => i.status !== 'error').map(i => option(i, current?.id === i.id))}
            {providers?.connections.flatMap(c => c.models.map(m => <button className="menu__item chat-model-option" role="menuitem" disabled={blocked} key={`${c.id}-${m.id}`}
                onClick={() => { selectRemoteModel({ connectionId: c.id, modelId: m.id }); setOpen(false); }}>
                <ModelLogo family={c.name} title={m.name} size={29}/><span><strong>{m.name}</strong><small>{c.name}</small></span>
            </button>))}
            <button className="menu__item model-picker-manage" role="menuitem" onClick={() => { setOpen(false); go('models'); }}>
                <Icon name="models" size={16}/>{tr("Manage models")}
            </button>
            <ModelLinks close={() => setOpen(false)}/>
        </FloatingMenu>}
    </>;
}
function LegacyChatModelPicker() {
    const native = useNative();
    const library = useStore(s => s.library), hardware = useStore(s => s.hardware), engine = useStore(s => s.engine);
    const providers = useStore(s => s.providers), remote = useStore(s => s.remoteModel);
    const selection = chosenRemote(providers, remote);
    const connection = selection?.connection, apiModel = selection?.model;
    const readiness = remoteReadiness(providers, remote, useStore(s => s.providersLoading));
    const issue = remote && noModelNotice(null, { remote: readiness });
    const lifecycle = useLifecycle();
    const [open, setOpen] = useState(false), [selected, setSelected] = useState<string | null>(null);
    const { option, blocked } = useNativeChoice(() => setOpen(false));
    const [pending, setPending] = useState(false), [error, setError] = useState('');
    const [expanded, setExpanded] = useState<string[]>([]);
    const groupsId = useId();
    const trigger = useRef<HTMLButtonElement>(null);
    const running = remote ? undefined : library?.variants.find(v => v.id === library.loaded);
    const modelName = issue ? remote.modelId : apiModel?.name ?? (running?.local ? running.name : running?.family) ?? tr('Choose model');
    const version = library?.variants.find(v => v.id === selected);
    const groups = open && library && library.mode !== 'real' ? pickerGroups(library) : [];   // real engine: its own models (installedNative) only
    const installedNative = open ? pickerNativeModels(native?.installed?.models, native?.instances) : [];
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
        return <button key={v.id} role="menuitemradio" disabled={blocked || state.busy} aria-checked={state.running && !remote} className="menu__item model-picker-option" onClick={() => chooseVersion(v)}>
      <span><strong>{tr(v.name)}</strong><span className="model-picker-spec"> · {tr(v.quant)} · {tr(sizeGb(v.diskGb))}</span></span>
      <span className="model-picker-state">{tr(state.label)}</span>
    </button>;
    }
    return <>
    <button ref={trigger} className="chat-model-badge chat-model-picker" aria-label={tr("Choose model: {0}", [modelName])}
        title={issue ? tr(issue.message) : apiModel ? `${connection?.name} · ${apiModel.id}` : tr('View and switch models')}
        aria-haspopup="menu" aria-expanded={open} onClick={() => setOpen(v => !v)}>
        {apiModel || running ? <ModelLogo family={apiModel ? connection?.name : running?.family} title={apiModel?.name ?? running?.name} size={21}/> : <Icon name="models" size={16}/>}
        <span>{modelName}</span><Icon name="chevron" size={12}/>
    </button>
    {tr(open ? <FloatingMenu anchor={trigger.current} title={tr("Models")} width={380} onClose={() => setOpen(false)}>
      <p className="model-picker-heading">{tr("Local models")}</p>
      {native?.instances.filter(i => i.status !== 'error').map(i => option(i, false))}
      {tr(installedNative.map(m => <button key={m.config || m.model} className="menu__item model-picker-option model-picker-api" role="menuitem" disabled={blocked} onClick={() => { setOpen(false); go('models', m.model); }}><span><strong>{tr(pickerNativeName(m))}</strong><small>{tr(m.custom ? "Custom · Not loaded. Open Models to load it." : "Downloaded, not loaded. Open Models to load it.")}</small></span></button>))}
      {tr(!groups.length && !installedNative.length && !native?.instances.length && native?.installed ? <p className="model-picker-empty">{tr("No local models downloaded yet.")}</p> : null)}
      {tr(groups.map(({ family, versions }, index) => {
                const main = versions[0], state = pickerVersionState(main, library!.loaded);
                const others = versions.slice(1), isExpanded = expanded.includes(family), id = `${groupsId}-${index}`;
                return <div key={family} role="group" aria-label={tr(family)} className="model-picker-group">
          <div className="model-picker-family-row">
            <button role="menuitemradio" disabled={blocked || state.busy} aria-checked={state.running && !remote} className="menu__item model-picker-family" onClick={() => chooseVersion(main)}>
              <ModelLogo title={family} size={25}/>
              <span className="model-picker-family-copy"><strong>{tr(family)}</strong><small><span>{tr(main.name)}</span><span>{tr(main.quant)} · {tr(sizeGb(main.diskGb))}</span></small></span>
              <span className="model-picker-state">{tr(state.running && !remote ? <Icon name="check" size={14}/> : null)}{tr(state.label)}</span>
            </button>
            {tr(others.length ? <button role="menuitem" className="menu__item model-picker-expand" aria-label={tr("Downloaded versions for {0}", [family])} aria-expanded={isExpanded} aria-controls={isExpanded ? id : undefined} onClick={() => setExpanded(current => isExpanded ? current.filter(f => f !== family) : [...current, family])}><Icon name="chevron" size={14}/></button> : null)}
          </div>
          {tr(isExpanded && others.length ? <div id={id} className="model-picker-versions">{tr(others.map(versionOption))}</div> : null)}
        </div>;
            }))}
      {tr(providers?.connections.map(c => <div key={c.id}><p className="model-picker-heading">{c.name}</p>{tr(c.models.map(m => <button key={m.id} role="menuitemradio" disabled={blocked} aria-checked={remote?.connectionId === c.id && remote.modelId === m.id} className="menu__item model-picker-option model-picker-api" onClick={() => { selectRemoteModel({ connectionId: c.id, modelId: m.id }); setOpen(false); }}><span><strong>{m.name}</strong><small>{tr(m.id)}</small></span><span className="model-picker-state">{tr(remote?.connectionId === c.id && remote.modelId === m.id ? <Icon name="check" size={15}/> : 'API')}</span></button>))}</div>))}
      <button role="menuitem" className="menu__item model-picker-manage" onClick={() => { setOpen(false); go('models'); }}><Icon name="models" size={16}/>{tr("Manage models")}</button>
      <button role="menuitem" className="menu__item model-picker-manage" onClick={() => { setOpen(false); setSettingsSection('Models'); go('settings'); }}><Icon name="plus" size={16}/>{tr("Manage API models")}</button>
      {remote && !native?.instances.some(instanceReady) &&
        <button className="menu__item model-picker-manage" role="menuitem" disabled={blocked}
          onClick={() => { selectRemoteModel(null); setOpen(false); }}><Icon name="computer" size={16}/>{tr('Use a local model')}</button>}
      <ModelLinks close={() => setOpen(false)}/>
    </FloatingMenu> : null)}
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

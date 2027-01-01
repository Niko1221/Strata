import { tr } from '../lib/i18n';
import { navigate } from '../lib/router';
import { requestConnection } from '../lib/connect-only';
import { ModelLogo } from './ModelLogo';
import { useChatChoice } from '../lib/use-chat-choice';
import { useId, useMemo, useRef, useState } from 'react';
import { FloatingMenu } from './FloatingMenu';
import { Bar, Btn, Dialog, ErrorNotice, Icon } from './ui';
import { go, openModelHelp, useLifecycle, loadVariant, selectRemoteModel, setSettingsSection, useStore } from '../lib/store';
import { pickerGroups, pickerNativeModels, pickerVersionState } from '../lib/model-picker';
import { chatLocalModelDisplay, type LocalModelLike } from '../lib/chat-model-display';
import { versionFit } from '../lib/model-versions';
import type { ModelVariant } from '../lib/types';
import { sizeGb } from '../lib/format';
import { contextTokens } from '../lib/experience';
import { isTp2Active, type NativeInstance, type NativeState, useNative } from '../lib/native';
import { chatInstance, instanceReady, noModelNotice } from '../lib/no-model';
import { chosenRemote, remoteReadiness } from '../lib/composer-model';

const COLLAPSE_THRESHOLD = 2;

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

function collectLocalModels(native: NativeState | null): LocalModelLike[] {
    const out: LocalModelLike[] = [];
    for (const i of native?.instances ?? []) {
        if (i.status !== 'error') out.push(i);
    }
    for (const m of pickerNativeModels(native?.installed?.models, native?.instances)) {
        out.push(m);
    }
    return out;
}

function useNativeChoice(close: () => void, native: NativeState | null, allLocal: readonly LocalModelLike[]) {
    const { choose, chooseDownloaded, blocked, switching, loadingSwitch } = useChatChoice(close);
    const families = native?.catalog?.families;
    const option = (i: NativeInstance, current: boolean) => {
        const display = chatLocalModelDisplay(i, families, allLocal);
        const busyLabel = switching === i.id ? tr('Working…')
            : i.status === 'loading' ? tr('Loading…')
            : i.status === 'unloading' ? tr('Unloading…')
            : !instanceReady(i) ? tr('Status unavailable') : null;
        return (
            <button className="menu__item chat-model-option" role="menuitemradio" key={i.id} aria-checked={current}
                aria-busy={switching === i.id || i.status === 'loading' || undefined} disabled={blocked || !instanceReady(i)}
                title={display.quantLabel ? `${display.title} · ${display.quantLabel}` : display.title}
                onClick={() => void choose(i, display.title)}>
                <ModelLogo title={display.logoTitle} size={24}/>
                <span className="model-picker-simple">
                    <strong>{display.title}</strong>
                    {isTp2Active(i) && <span className="version-tag version-tag--tp">TP=2</span>}
                    {i.custom && <span className="version-tag version-tag--custom">{tr("Custom")}</span>}
                    {busyLabel ? <small>{busyLabel}</small> : display.subtitle ? <small>{display.subtitle}</small> : null}
                </span>
                {current ? <Icon name="check" size={15} className="menu__check"/>
                    : instanceReady(i) ? <span className="model-picker-state model-picker-state--loaded"><i className="model-picker-dot" aria-hidden="true"/>{tr('Loaded')}</span> : null}
            </button>
        );
    };
    const downloadedOption = (m: NonNullable<NativeState['installed']>['models'][number]) => {
        const display = chatLocalModelDisplay(m, families, allLocal);
        const isLoading = loadingSwitch?.model === m.model || switching === m.model;
        return (
            <button key={m.config || m.model} className="menu__item chat-model-option" role="menuitem"
                aria-busy={isLoading || undefined} disabled={blocked}
                title={display.quantLabel ? `${display.title} · ${display.quantLabel}` : display.title}
                onClick={() => void chooseDownloaded(m, display.title)}>
                <ModelLogo title={display.logoTitle} size={24}/>
                <span className="model-picker-simple">
                    <strong>{display.title}</strong>
                    {m.custom && <span className="version-tag version-tag--custom">{tr("Custom")}</span>}
                    {display.subtitle ? <small>{display.subtitle}</small> : null}
                </span>
                <span className="model-picker-state">
                    {isLoading ? <><Icon name="refresh" size={12} className="model-picker-spin"/>{tr('Loading…')}</> : tr('Downloaded')}
                </span>
            </button>
        );
    };
    return { option, downloadedOption, blocked, switching, loadingSwitch };
}

function PickerSection({ label, count, collapsible, open, onToggle, id, children }: {
    label: string;
    count: number;
    collapsible: boolean;
    open: boolean;
    onToggle: () => void;
    id: string;
    children: React.ReactNode;
}) {
    if (!collapsible) {
        return <div className="model-picker-section">
            <p className="model-picker-heading">{tr(label)}</p>
            {children}
        </div>;
    }
    return <div className="model-picker-section">
        <button type="button" className="menu__item model-picker-collapse" aria-expanded={open} aria-controls={open ? id : undefined} onClick={onToggle}>
            <span>{tr(label)}</span>
            <span className="model-picker-collapse__count">{count}</span>
            <Icon name="chevron" size={14} className={open ? 'is-open' : ''}/>
        </button>
        {open && <div id={id} className="model-picker-collapse__body">{children}</div>}
    </div>;
}

function NativeChatModelPicker() {
    const native = useNative(), providers = useStore(s => s.providers);
    const [open, setOpen] = useState(false);
    const [localOpen, setLocalOpen] = useState(false);
    const [cloudOpen, setCloudOpen] = useState(false);
    const localId = useId(), cloudId = useId();
    const allLocal = useMemo(() => collectLocalModels(native), [native]);
    const { option, downloadedOption, blocked, switching, loadingSwitch } = useNativeChoice(() => setOpen(false), native, allLocal);
    const ref = useRef<HTMLButtonElement>(null);
    const selected = chatInstance(native);
    const current = selected?.status === 'error' ? null : selected;
    const currentDisplay = current ? chatLocalModelDisplay(current, native?.catalog?.families, allLocal) : null;
    const chipLabel = loadingSwitch ? tr('Loading {0}…', [loadingSwitch.label])
        : current?.status === 'loading' && currentDisplay ? tr('Loading {0}…', [currentDisplay.title])
        : currentDisplay?.title ?? tr('Choose model');
    const isChipLoading = !!loadingSwitch || current?.status === 'loading';
    const installedNative = open ? pickerNativeModels(native?.installed?.models, native?.instances) : [];
    const activeRows = native?.instances.filter(i => i.status !== 'error').map(i => option(i, current?.id === i.id)) ?? [];
    const localTotal = activeRows.length + installedNative.length;
    const cloudModels = (providers?.connections ?? []).flatMap(c => c.models.map(m => ({ c, m })));
    return <>
        <button className="chat-model-badge chat-model-picker" ref={ref} data-loading={isChipLoading || undefined}
            aria-label={tr("Choose model: {0}", [chipLabel])}
            title={currentDisplay?.quantLabel ? `${currentDisplay.title} · ${currentDisplay.quantLabel}` : tr("View and switch models")}
            aria-haspopup="menu" aria-expanded={open} onClick={() => setOpen(v => !v)}>
            {isChipLoading ? <Icon name="refresh" size={15} className="model-picker-spin"/>
                : currentDisplay ? <ModelLogo title={currentDisplay.logoTitle} size={21}/> : <Icon name="models" size={16}/>}
            <span>{chipLabel}</span>{isTp2Active(current) && <span className="version-tag version-tag--tp">TP=2</span>}<Icon name="chevron" size={12}/>
        </button>
        {open && <FloatingMenu anchor={ref.current} title={tr("Chat model")} width={316} onClose={() => setOpen(false)}>
            {blocked && !switching && !loadingSwitch && <p className="model-picker-empty" role="status">{tr('Finish or stop the current reply to switch.')}</p>}
            <PickerSection label="Local models" count={localTotal} collapsible={localTotal > COLLAPSE_THRESHOLD}
                open={localOpen} onToggle={() => setLocalOpen(v => !v)} id={localId}>
                {activeRows}
                {installedNative.map(m => downloadedOption(m))}
                {!localTotal && <p className="model-picker-empty">{tr("No local models downloaded yet.")}</p>}
            </PickerSection>
            {cloudModels.length > 0 && <PickerSection label="Cloud models" count={cloudModels.length} collapsible={cloudModels.length > COLLAPSE_THRESHOLD}
                open={cloudOpen} onToggle={() => setCloudOpen(v => !v)} id={cloudId}>
                {cloudModels.map(({ c, m }) => <button className="menu__item chat-model-option" role="menuitem" disabled={blocked} key={`${c.id}-${m.id}`}
                    onClick={() => { selectRemoteModel({ connectionId: c.id, modelId: m.id }); setOpen(false); }}>
                    <ModelLogo family={c.name} title={m.name} size={24}/>
                    <span className="model-picker-simple"><strong>{m.name}</strong><small>{c.name}</small></span>
                </button>)}
            </PickerSection>}
            <div className="model-picker-footer">
                <button className="menu__item" role="menuitem" onClick={() => { setOpen(false); go('models'); }}>
                    <Icon name="models" size={15}/>{tr("Manage models")}
                </button>
                <button className="menu__item" role="menuitem" onClick={() => { setOpen(false); connect(); }}>
                    <Icon name="link" size={15}/>{tr("Connect an API")}
                </button>
            </div>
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
    const [localOpen, setLocalOpen] = useState(false);
    const [cloudOpen, setCloudOpen] = useState(false);
    const allLocal = useMemo(() => collectLocalModels(native), [native]);
    const { option, downloadedOption, blocked, loadingSwitch } = useNativeChoice(() => setOpen(false), native, allLocal);
    const [pending, setPending] = useState(false), [error, setError] = useState('');
    const localId = useId(), cloudId = useId();
    const trigger = useRef<HTMLButtonElement>(null);
    const running = remote ? undefined : library?.variants.find(v => v.id === library.loaded);
    const baseName = issue ? remote.modelId : apiModel?.name ?? (running?.local ? running.name : running?.family) ?? tr('Choose model');
    const modelName = loadingSwitch ? tr('Loading {0}…', [loadingSwitch.label]) : baseName;
    const version = library?.variants.find(v => v.id === selected);
    const groups = open && library && library.mode !== 'real' ? pickerGroups(library) : [];   // real engine: its own models (installedNative) only
    const installedNative = open ? pickerNativeModels(native?.installed?.models, native?.instances) : [];
    const status = version ? pickerVersionState(version, library?.loaded ?? null) : null;
    const tooBig = !!version && library?.mode === 'real' && versionFit(version, hardware, contextTokens(engine?.beginner.contextLength ?? '32K')).zone === 'too-big';
    const activeRows = native?.instances.filter(i => i.status !== 'error').map(i => option(i, false)) ?? [];
    const legacyVariants = groups.flatMap(g => g.versions);
    const localTotal = activeRows.length + installedNative.length + legacyVariants.length;
    const cloudModels = (providers?.connections ?? []).flatMap(c => c.models.map(m => ({ c, m })));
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
    return <>
    <button ref={trigger} className="chat-model-badge chat-model-picker" data-loading={!!loadingSwitch || undefined}
        aria-label={tr("Choose model: {0}", [modelName])}
        title={issue ? tr(issue.message) : apiModel ? `${connection?.name} · ${apiModel.id}` : tr('View and switch models')}
        aria-haspopup="menu" aria-expanded={open} onClick={() => setOpen(v => !v)}>
        {loadingSwitch ? <Icon name="refresh" size={15} className="model-picker-spin"/>
            : apiModel || running ? <ModelLogo family={apiModel ? connection?.name : running?.family} title={apiModel?.name ?? running?.name} size={21}/> : <Icon name="models" size={16}/>}
        <span>{modelName}</span><Icon name="chevron" size={12}/>
    </button>
    {tr(open ? <FloatingMenu anchor={trigger.current} title={tr("Models")} width={316} onClose={() => setOpen(false)}>
      <PickerSection label="Local models" count={localTotal} collapsible={localTotal > COLLAPSE_THRESHOLD}
          open={localOpen} onToggle={() => setLocalOpen(v => !v)} id={localId}>
        {activeRows}
        {installedNative.map(m => downloadedOption(m))}
        {legacyVariants.map(v => {
            const state = pickerVersionState(v, library!.loaded);
            const isCurrent = state.running && !remote;
            return <button key={v.id} role="menuitemradio" disabled={blocked || state.busy} aria-checked={isCurrent} className="menu__item chat-model-option" onClick={() => chooseVersion(v)}>
                <ModelLogo title={v.family} size={24}/>
                <span className="model-picker-simple"><strong>{tr(v.name)}</strong></span>
                {isCurrent ? <Icon name="check" size={15} className="menu__check"/> : <span className="model-picker-state">{tr(state.label)}</span>}
            </button>;
        })}
        {!localTotal && <p className="model-picker-empty">{tr("No local models downloaded yet.")}</p>}
      </PickerSection>
      {cloudModels.length > 0 && <PickerSection label="Cloud models" count={cloudModels.length} collapsible={cloudModels.length > COLLAPSE_THRESHOLD}
          open={cloudOpen} onToggle={() => setCloudOpen(v => !v)} id={cloudId}>
        {cloudModels.map(({ c, m }) => {
            const isCurrent = remote?.connectionId === c.id && remote.modelId === m.id;
            return <button key={`${c.id}-${m.id}`} role="menuitemradio" disabled={blocked} aria-checked={isCurrent} className="menu__item chat-model-option"
                onClick={() => { selectRemoteModel({ connectionId: c.id, modelId: m.id }); setOpen(false); }}>
                <ModelLogo family={c.name} title={m.name} size={24}/>
                <span className="model-picker-simple"><strong>{m.name}</strong><small>{c.name}</small></span>
                {isCurrent && <Icon name="check" size={15} className="menu__check"/>}
            </button>;
        })}
      </PickerSection>}
      <div className="model-picker-footer">
        <button role="menuitem" className="menu__item" onClick={() => { setOpen(false); go('models'); }}><Icon name="models" size={15}/>{tr("Manage models")}</button>
        <button role="menuitem" className="menu__item" onClick={() => { setOpen(false); connect(); }}><Icon name="link" size={15}/>{tr("Connect an API")}</button>
      </div>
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

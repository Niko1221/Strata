import { GLIMMER_EFFORT_MENU, GLIMMER_DEFAULT_EFFORT_MENU } from '../lib/glimmer-catalog';
import { DSV41_EFFORT_MENU, DSV41_DEFAULT_EFFORT_MENU } from '../lib/dsv41-catalog';
import { tr } from '../lib/i18n';
import { modelFamilyIcon } from '../lib/model-icons';
import { useEffect, useLayoutEffect, useRef, useState } from 'react';
import { FloatingMenu } from './FloatingMenu';
import { DictationControl } from './DictationControl';
import { ModeDuotoneIcon } from './ModeDuotoneIcon';
import { Btn, Dialog, Icon, ErrorNotice, type IconName } from './ui';
import { MOD } from '../lib/commands';
import { pushToast, setChatPreferences, useStore } from '../lib/store';
import { artifactFromUrl, type PreviewArtifact } from '../lib/artifacts';
import type { ChatMode, Session } from '../lib/types';
import { folderOf } from '../lib/chat-folder';
import { addDraftFiles, draftFiles, localPreview } from '../lib/draft-files';
import { FILE_ACCEPT } from '../lib/chat-attach-file';
import { useNative } from '../lib/native';
import { chatInstance, instanceReady } from '../lib/no-model';
import { chosenRemote } from '../lib/composer-model';
import { QWEN4_EFFORT_MENU, QWEN4_DEFAULT_EFFORT_MENU, isQwen4Model } from '../lib/qwen4';
import { pictureStatus } from '../lib/pictures';
import { busyDropKind } from '../lib/busy-drop';
const modes: {
    value: ChatMode;
    icon: IconName;
    label: string;
    hint: string;
}[] = [
    { value: 'chat', icon: 'chat', label: 'Chat only', hint: 'Just talk — cannot read your files or run commands' },
    { value: 'manual', icon: 'shield', label: 'Ask first', hint: 'Asks your permission before running commands or editing files' },
    { value: 'plan', icon: 'search', label: 'Read only', hint: 'Reads files and plans steps without changing anything' },
    { value: 'bypass', icon: 'bolt', label: 'Auto', hint: 'Reads, edits files, and runs commands automatically' },
];
const efforts = ['Off', 'Low', 'Medium', 'High', 'Max'];
const hy4Efforts = ['Off', 'High', 'Max'];
const hy41Efforts = ['Off', 'Low', 'High', 'Max'];
/** Official `tencent/Hy4.1-flash`, `ISTA-DASLab` GSQ-RCO, and `Xylolabs` template supports exactly Off (`no_think`) and High. */
const hy41OfficialEfforts = ['Off', 'High'];
/** Ling-3.2-Air has no thinking levels (any level thinks): Off, or On (sent as High). It does not think in a chat that never chose. */
const lingEfforts = ['Off', 'High'];
/** NemoChonk-Nano-95B-A7B has three effort levels, low / high / max (its tekken.json settings), and an Off that leaves the setting out. A chat that never chose starts on High, the model's own default. */
const nemoEfforts = ['Off', 'Low', 'High', 'Max'];
/** Qwen4-35B-A3B has four effort levels, never collapsed: Off, Low, High, X-High (src/lib/qwen4.ts). A chat that never chose starts on High, the model's own default. */
const qwen4Efforts = QWEN4_EFFORT_MENU;
/** The most tokens a reply may spend thinking (the server's reasoning_budget_tokens); 0 = no limit. */
const THINKING_BUDGETS: [number, string][] = [[0, 'No limit'], [2048, '2K'], [8192, '8K'], [32768, '32K']];
export function ComposerControls({ preparing, chooseFolder, session, ensureChat, onPreview, onError, onSlash, streaming, reading, draft, onDraft, fileInput }: {
    fileInput?: React.RefObject<HTMLInputElement | null>;
    preparing: boolean;
    chooseFolder: () => Promise<unknown>;
    draft: string;
    onDraft: (text: string) => void;
    session: Session | null;
    ensureChat: () => string;
    onPreview: (a: PreviewArtifact) => void;
    streaming: boolean;
    reading: boolean;
    onError: (error: string) => void;
    onSlash: () => void;
}) {
    const remoteModel = useStore(s => s.remoteModel);
    const defaultMode = useStore(s => s.chatDefaults.mode);
    const defaultThinking = useStore(s => s.chatDefaults.thinking);
    const native = useNative();
    const nativeModel = remoteModel ? undefined : chatInstance(native);
    const [toolsOpen, setToolsOpen] = useState(false);
    const library = useStore(s => s.library);
    const loaded = remoteModel || native?.instances.length ? undefined : library?.variants.find(v => v.id === library.loaded);
    const providers = useStore(s => s.providers);
    const apiModel = chosenRemote(providers, remoteModel)?.model;
    const [menu, setMenu] = useState(false), [preferences, setPreferences] = useState<'mode' | 'thinking' | null>(null);

    // Numeric shortcuts operate on this chat only, just like clicking the rows.
    useEffect(() => {
        if (preferences !== 'mode')
            return;
        const onKey = (event: KeyboardEvent) => {
            if (event.isComposing || event.defaultPrevented || event.metaKey || event.ctrlKey || event.altKey)
                return;
            const option = modes[Number(event.key) - 1];
            if (!option)
                return;
            event.preventDefault();
            setChatPreferences(ensureChat(), { mode: option.value });
            setPreferences(null);
        };
        window.addEventListener('keydown', onKey);
        return () => window.removeEventListener('keydown', onKey);
    }, [preferences, ensureChat]);
    const [urlOpen, setUrlOpen] = useState(false), [url, setUrl] = useState(''), [error, setError] = useState('');
    const fallbackInput = useRef<HTMLInputElement>(null), files = fileInput ?? fallbackInput, folder = useRef<HTMLInputElement>(null), previewFile = useRef<HTMLInputElement>(null);
    const trigger = useRef<HTMLButtonElement>(null), modeTrigger = useRef<HTMLButtonElement>(null), thinkingTrigger = useRef<HTMLButtonElement>(null);
    const current = useRef(false);
    useLayoutEffect(() => {
        current.current = true;
        return () => { current.current = false; };
    }, []);
    const addFilesLatest = useRef<(files: File[]) => Promise<void>>(async () => { });
    // A model on an API takes a reasoning effort when its provider says it can think (OpenRouter's model list); otherwise the provider decides.
    const apiOnlyDefault = !!remoteModel && apiModel?.thinks !== true;
    const pictures = pictureStatus(native, remoteModel, providers);
    const isHy41Active = (!remoteModel && !!nativeModel && (nativeModel.arch === 'hy4-flash' || /^hy4\.1-flash/i.test(nativeModel.model) || /^hy4\.1-flash/i.test(nativeModel.apiModelId ?? ''))) || (!!apiModel && /^hy4\.1-flash/i.test(apiModel.id));
    const hy41LiveEfforts = !remoteModel && Array.isArray(nativeModel?.metrics?.engine?.reasoning_efforts) ? nativeModel.metrics.engine.reasoning_efforts as string[] : null;
    const isHy41TwoLevel = isHy41Active && (hy41LiveEfforts && hy41LiveEfforts.length > 0
        ? (!hy41LiveEfforts.includes('low') && !hy41LiveEfforts.includes('max'))
        : /gsq[-_]?rco|(?:^|[-_])(?:iq2_m|iq3_xxs|iq3_s|iq4_xs)$/i.test(String(!remoteModel && nativeModel ? (nativeModel.model || nativeModel.apiModelId || '') : (apiModel?.id ?? ''))));
    const isHy4Active = !isHy41Active && ((!remoteModel && !!nativeModel && (nativeModel.arch === 'hy4flash' || /^hy4-flash/i.test(nativeModel.model) || /^hy4-flash/i.test(nativeModel.apiModelId ?? ''))) || (!!apiModel && /^hy4-flash/i.test(apiModel.id)));
    const isInklingActive = (!remoteModel && !!nativeModel && (nativeModel.arch === 'inkling2_loop' || /^inkling-2-mini/i.test(nativeModel.model) || /^inkling-2-mini/i.test(nativeModel.apiModelId ?? ''))) || (!!apiModel && /^inkling-2-mini/i.test(apiModel.id));   // Inkling's default level is Low (0.2.21)
    const isLingActive = (!remoteModel && !!nativeModel && (nativeModel.arch === 'ling32' || /^ling-3\.2-air/i.test(nativeModel.model) || /^ling-3\.2-air/i.test(nativeModel.apiModelId ?? ''))) || (!!apiModel && /^ling-3\.2-air/i.test(apiModel.id));
    const isQwen4Active = (!remoteModel && !!nativeModel && (isQwen4Model(nativeModel.arch, nativeModel.model) || isQwen4Model(null, nativeModel.apiModelId))) || (!!apiModel && /^qwen4-35b-a3b/i.test(apiModel.id));
    const isNemoActive = (!remoteModel && !!nativeModel && (nativeModel.arch === 'nemochonk' || /^nemochonk/i.test(nativeModel.model) || /^nemochonk/i.test(nativeModel.apiModelId ?? ''))) || (!!apiModel && /^nemochonk/i.test(apiModel.id));
    const isGlimmerActive = (!remoteModel && !!nativeModel && (nativeModel.arch === 'muse-glimmer' || /^(?:muse-glimmer|glimmer-)/i.test(nativeModel.model) || /^(?:muse-glimmer|glimmer-)/i.test(nativeModel.apiModelId ?? ''))) || (!!apiModel && /^(?:muse-glimmer|glimmer-)/i.test(apiModel.id));
    const isDsv41Active = !remoteModel && !!nativeModel && (nativeModel.arch === 'deepseek41' || /^deepseek(?:-v4\.1-flash|41)/i.test(nativeModel.model));
    const activeEfforts = isDsv41Active ? DSV41_EFFORT_MENU : isGlimmerActive ? GLIMMER_EFFORT_MENU : isNemoActive ? nemoEfforts : isHy41TwoLevel ? hy41OfficialEfforts : isHy41Active ? hy41Efforts : isHy4Active ? hy4Efforts : isLingActive ? lingEfforts : isQwen4Active ? qwen4Efforts : efforts;
    const mode = modes.find(m => m.value === (session?.preferences?.mode ?? defaultMode)) ?? modes.find(m => m.value === 'manual') ?? modes[0];
    const online = useStore(s => s.connection === 'live');
    const researchUnavailable = !online ? 'Connect to Strata to use web research.'
      : mode.value === 'chat' || session?.preferences?.agent === false ? 'Choose Ask first mode to use web research.'
      : draftFiles(session?.id).files.length ? 'Remove attachments before starting web research.' : '';
    const selectedThinking = (isQwen4Active || isGlimmerActive) && !session ? defaultThinking : session?.preferences?.thinking;
    const mappedThinking = (isQwen4Active || isGlimmerActive) && selectedThinking === 'Max' ? 'X-High' : selectedThinking;
    const effort = mappedThinking && activeEfforts.includes(mappedThinking) ? mappedThinking : (isDsv41Active ? DSV41_DEFAULT_EFFORT_MENU : isGlimmerActive ? GLIMMER_DEFAULT_EFFORT_MENU : isQwen4Active ? QWEN4_DEFAULT_EFFORT_MENU : isHy4Active ? 'High' : isNemoActive ? 'High' : isHy41Active ? 'High' : isInklingActive ? 'Low' : isLingActive ? 'Off' : 'Medium');
    const budget = session?.preferences?.thinkingBudget ?? 0;
    const foldEffort = preparing && !budget && effort === 'Medium';
    const foldMode = preparing && mode.value === 'manual';
    const shortcut = MOD === '⌘' ? '⌘⇧A' : 'Ctrl+Shift+A';
    async function openFile(selected: File | undefined, id?: string) {
        if (!selected) return;
        try {
            const item = await localPreview(selected, id);
            if (current.current) onPreview(item);
            else if (item.url?.startsWith('blob:')) URL.revokeObjectURL(item.url);
        } catch (error) {
            if (current.current) onError(error instanceof Error ? error.message : 'Could not read the file.');
        }
    }
    async function addFiles(selected: File[], directory = false) {
        if (!selected.length || !current.current) return;
        onError('');
        trigger.current?.closest('.st-composer')?.querySelector('textarea')?.focus({ preventScroll: true });
        const owner = ensureChat();
        const issues = await addDraftFiles(owner, selected, pictures, directory, folderOf(owner)?.path);
        // A mixed selection needs a review first. Only auto-preview a single picture.
        if (selected.length !== 1 || directory) return;
        // Never pop it open in another chat after a slow file read.
        const first = issues.find(issue => issue.preview?.type.startsWith('image/'));
        if (first && current.current && draftFiles(owner).issues.includes(first)) void openFile(first.preview, first.id);
    }
    addFilesLatest.current = files => addFiles(files);
    useEffect(() => {
        folder.current?.setAttribute('webkitdirectory', '');
        const key = (e: KeyboardEvent) => {
            if (!e.defaultPrevented && (e.metaKey || e.ctrlKey) && e.shiftKey && !e.altKey && e.key.toLowerCase() === 'a' && !document.querySelector('.dialog-layer') && !streaming && !reading) {
                e.preventDefault();
                files.current?.click();
            }
        };
        const website = () => { setUrlOpen(true); setError(''); };
        const preview = () => previewFile.current?.click();
        const dropped = (e: Event) => {
            const incoming = (e as CustomEvent<File[]>).detail ?? [];
            if (!streaming && !reading) { void addFilesLatest.current(incoming); return; }
            // #5960: not taken while an answer is written or a file is read; it used to vanish without a word.
            const kind = busyDropKind(incoming);
            if (kind === 'picture') pushToast('warn', tr('Picture not added'), tr('Strata is still busy with this chat. Add the picture again when it is done.'));
            else if (kind === 'file') pushToast('warn', tr('The file was not added'), tr('Try dropping it again.'));
        };
        window.addEventListener('strata:drop-files', dropped);
        window.addEventListener('keydown', key);
        window.addEventListener('strata:open-website', website);
        window.addEventListener('strata:open-preview', preview);
        return () => { window.removeEventListener('strata:drop-files', dropped); window.removeEventListener('keydown', key); window.removeEventListener('strata:open-website', website); window.removeEventListener('strata:open-preview', preview); };
    }, [streaming, reading]);
    return <>
    <Dialog open={toolsOpen} compact title={tr("Enable connected tools?")} onClose={() => setToolsOpen(false)} actions={<><Btn onClick={() => setToolsOpen(false)}>{tr("Keep tools off")}</Btn><Btn variant="primary" onClick={() => { setChatPreferences(ensureChat(), mode.value === 'chat' || mode.value === 'plan' ? { useTools: true, mode: 'manual' } : { useTools: true }); setToolsOpen(false); }}>{tr("Enable tools")}</Btn></>}><p>{tr("Connected servers can act on the resources you configured. Calls run automatically when the model chooses them, and their results appear in chat.")}</p><p className="small muted">{tr(mode.value === 'chat' || mode.value === 'plan' ? "This switches this conversation to Ask first mode. Servers:" : "Uses your current conversation mode. Servers:")}{' '}{tr((nativeModel?.metrics?.mcp?.servers ?? []).map((s: any) => s.name).join(', '))}.</p></Dialog>
    <input ref={files} type="file" multiple hidden accept={FILE_ACCEPT} onChange={e => { void addFiles(Array.from(e.target.files ?? [])); e.target.value = ''; }}/>
    <input ref={folder} type="file" multiple hidden onChange={e => { void addFiles(Array.from(e.target.files ?? []), true); e.target.value = ''; }}/>
    <input ref={previewFile} type="file" hidden onChange={e => { void openFile(e.target.files?.[0]); e.target.value = ''; }}/>
    <button ref={trigger} className="composer-add" aria-busy={reading || undefined} aria-label={tr(reading ? "Reading files…" : "Add or open")} title={tr(reading ? "Reading files…" : "Add or open")} disabled={reading || streaming} aria-haspopup="menu" aria-expanded={menu} onClick={() => { setPreferences(null); setMenu(v => !v); }}><Icon name={reading ? 'clock' : 'plus'} size={20}/></button>
    {!foldEffort && <button ref={thinkingTrigger} className="composer-choice composer-effort" disabled={apiOnlyDefault} title={tr(apiOnlyDefault ? "Reasoning uses the API provider’s defaults." : undefined)} aria-label={tr("Reasoning effort: {0}", [apiOnlyDefault ? tr('Provider default') : effort])} aria-haspopup="menu" aria-expanded={preferences === 'thinking'} onClick={() => { setMenu(false); setPreferences(v => v === 'thinking' ? null : 'thinking'); }}><Icon name="thinking" size={15}/><span>{tr(apiOnlyDefault ? 'Default' : effort)}</span><Icon name="chevron" size={12}/></button>}
    {!foldMode && <button ref={modeTrigger} className="composer-choice composer-mode" aria-label={tr("Mode: {0}", [tr(mode.label)])} aria-haspopup="menu" aria-expanded={preferences === 'mode'} onClick={() => { setMenu(false); setPreferences(v => v === 'mode' ? null : 'mode'); }}><ModeDuotoneIcon mode={mode.value} size={15}/><span>{tr(mode.label)}</span><Icon name="chevron" size={12}/></button>}
    <span className="spacer"/>
    {tr(!remoteModel && nativeModel?.metrics?.mcp?.servers?.length ? <button className="composer-choice" aria-label={tr("Use connected MCP tools")} aria-pressed={session?.preferences?.useTools === true} onClick={() => session?.preferences?.useTools ? setChatPreferences(session.id, { useTools: false }) : setToolsOpen(true)}><Icon name="skills" size={16}/>{tr("Tools")}{tr(session?.preferences?.useTools ? ' on' : '')}</button> : null)}
    <DictationControl draft={draft} onDraft={onDraft} sessionId={session?.id} disabled={streaming}/>
    {tr(menu ? <FloatingMenu anchor={trigger.current} title={tr("Add or open")} width={292} onClose={() => setMenu(false)}>
      <button role="menuitem" className="menu__item" onClick={() => { setMenu(false); files.current?.click(); }}><Icon name="attach"/><span>{tr("Add files or photos")}<small className="attachment-formats">{tr("PDF, text, CSV, code, PNG, JPEG, WebP")}</small></span><kbd className="menu-shortcut">{tr(shortcut)}</kbd></button>
      <button role="menuitem" className="menu__item" onClick={() => { setMenu(false); folder.current?.click(); }}><Icon name="folder-plus"/>{tr("Add folder")}</button>
      {preparing && mode.value !== 'chat' && <button role="menuitem" className="menu__item" onClick={() => {
          setMenu(false);
          void chooseFolder().catch(e => onError(e instanceof Error ? e.message : String(e)));
      }}><Icon name="folder"/>{tr('Select a folder')}</button>}
      {foldEffort && <button role="menuitem" className="menu__item" onClick={() => { setMenu(false); setPreferences('thinking'); }}>
          <Icon name="thinking"/>{tr('Reasoning effort: {0}', [tr(effort)])}</button>}
      {foldMode && <button role="menuitem" className="menu__item" onClick={() => { setMenu(false); setPreferences('mode'); }}>
          <Icon name="shield"/>{tr('Mode: {0}', [tr(mode.label)])}</button>}
      <button role="menuitem" className="menu__item" onClick={() => { setMenu(false); previewFile.current?.click(); }}><Icon name="file"/><span>{tr("Preview only")}<small className="attachment-formats">{tr("Open a local file without attaching it")}</small></span></button>
      <button role="menuitem" className="menu__item" aria-disabled={!!researchUnavailable} onClick={() => {
          if (researchUnavailable) return;
          setMenu(false);
          if (!/^\/research(?:\s|$)/i.test(draft)) onDraft('/research ' + draft);
          requestAnimationFrame(() => trigger.current?.closest('.st-composer')?.querySelector('textarea')?.focus());
      }}><Icon name="search"/><span>{tr('Research on the web')}<small className="attachment-formats">{tr(researchUnavailable || 'Add /research to your draft. Review before sending.')}</small></span></button>
      <button role="menuitem" className="menu__item" onClick={() => { setMenu(false); onSlash(); }}><span className="slash-command-icon" aria-hidden="true">/</span>{tr("Slash commands")}</button>
    </FloatingMenu> : null)}
    {tr(preferences ? <FloatingMenu anchor={(preferences === 'mode' ? modeTrigger.current : thinkingTrigger.current) ?? trigger.current} title={tr(preferences === 'mode' ? 'Permissions for this chat' : 'Reasoning effort')} width={preferences === 'mode' ? 364 : 280} onClose={() => setPreferences(null)}>
      {tr(preferences === 'mode' ? <>
        <p className="composer-menu-heading">{tr('Permissions for this chat')}</p>
        {tr(modes.map((option, index) => <button key={option.value} role="menuitemradio" aria-checked={mode.value === option.value} className="menu__item composer-mode-option" onClick={() => { setChatPreferences(ensureChat(), { mode: option.value }); setPreferences(null); }}><span className="composer-mode-icon" aria-hidden="true"><ModeDuotoneIcon mode={option.value} size={21}/></span><span className="composer-mode-copy"><strong>{tr(option.label)}</strong><small>{tr(option.hint)}</small></span>{tr(mode.value === option.value ? <Icon name="check" size={16} className="composer-mode-check"/> : null)}<kbd className="menu-shortcut">{tr(index + 1)}</kbd></button>))}
        <p className="composer-menu-note">{tr('Choose the default for new chats in Settings.')}</p>
      </> : <><div className="reasoning-menu-model"><Icon name={apiModel ? 'link' : modelFamilyIcon(loaded?.family ?? nativeModel?.label)} size={18}/><strong>{tr(apiModel?.name ?? (nativeModel ? instanceReady(nativeModel) ? nativeModel.label : tr('Status unavailable') : null) ?? loaded?.family ?? 'No model loaded')}</strong></div><p className="composer-menu-heading">{tr("Reasoning effort")}</p>{tr(activeEfforts.map(option => <button key={option} role="menuitemradio" aria-checked={effort === option} className="menu__item" onClick={() => { setChatPreferences(ensureChat(), { thinking: option }); setPreferences(null); }}>{tr(option)}<span className="spacer"/>{tr(effort === option ? <Icon name="check" size={16}/> : null)}</button>))}{tr(apiModel ? null : <details className="disclosure" open={budget !== 0}><summary className="composer-menu-heading">{tr("Token limit")}</summary>{tr(THINKING_BUDGETS.map(([value, label]) => <button key={value} role="menuitemradio" aria-checked={budget === value} disabled={effort === 'Off'} className="menu__item" onClick={() => { setChatPreferences(ensureChat(), { thinkingBudget: value }); setPreferences(null); }}>{tr(label)}<span className="spacer"/>{tr(budget === value ? <Icon name="check" size={16}/> : null)}</button>))}</details>)}</>)}
    </FloatingMenu> : null)}

    <Dialog open={urlOpen} title={tr("Open a website")} onClose={() => setUrlOpen(false)} actions={<><Btn onClick={() => setUrlOpen(false)}>{tr("Cancel")}</Btn><Btn variant="primary" disabled={!url.trim()} onClick={() => {
                const a = artifactFromUrl(url.trim());
                if (!a || !/^https?:\/\//i.test(url.trim())) {
                    setError('Enter a full http:// or https:// address.');
                    return;
                }
                onPreview(a);
                setUrlOpen(false);
                setUrl('');
            }}>{tr("Open preview")}</Btn></>}><div className="form-stack"><label className="input-field"><span>{tr("Website address")}</span><input className="st-input" type="url" aria-invalid={!!error} value={url} onChange={e => { setUrl(e.target.value); setError(''); }} placeholder={tr("https://example.com")}/></label>{tr(error ? <ErrorNotice message={error}/> : null)}</div></Dialog>
  </>;
}

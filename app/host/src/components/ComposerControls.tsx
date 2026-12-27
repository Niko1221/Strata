import { tr } from '../lib/i18n';
import { modelFamilyIcon } from '../lib/model-icons';
import { useEffect, useRef, useState } from 'react';
import { FloatingMenu } from './FloatingMenu';
import { DictationControl } from './DictationControl';
import { ModeDuotoneIcon } from './ModeDuotoneIcon';
import { Btn, Dialog, Icon, ErrorNotice, type IconName } from './ui';
import { MOD } from '../lib/commands';
import { pushToast, setChatDefaults, setChatPreferences, useStore } from '../lib/store';
import { artifactFromUrl, type PreviewArtifact } from '../lib/artifacts';
import type { ChatMode, Session } from '../lib/types';
import { attachChatPhoto } from '../lib/chat-photos';
import { beginChatUpload, useChatUploading } from '../lib/chat-attachments';
import { uploadChatFile, FILE_ACCEPT } from '../lib/chat-attach-file';
import { useNative } from '../lib/native';
import { QWEN4_EFFORT_MENU, QWEN4_DEFAULT_EFFORT_MENU, isQwen4Model } from '../lib/qwen4';
import { GLIMMER_EFFORT_MENU, GLIMMER_DEFAULT_EFFORT_MENU } from '../lib/glimmer-catalog';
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
const textTypes = /\.(txt|md|markdown|csv|tsx?|jsx?|py|json|css|rs|go|sh|html?|ya?ml|toml|xml|log)$/i;
const photoTypes = /\.(png|jpe?g|webp|gif|svg|bmp)$/i;
const isPhoto = (file: File) => file.type.startsWith('image/') || photoTypes.test(file.name);
const photoErrors = new Set([
    'Attach a PNG, JPEG or WebP picture. Other images can be opened in preview.',
    'Attach up to three pictures per message.',
    'Choose a picture smaller than 2 MB.',
    'Could not store this picture. Check browser storage.',
    'This picture could not be saved.',
]);
export function ComposerControls({ session, onPreview, onAttach, onAttachFile, onError, onSlash, streaming, draft, onDraft }: {
    draft: string;
    onDraft: (text: string) => void;
    session: Session | null;
    onPreview: (a: PreviewArtifact) => void;
    streaming: boolean;
    onAttach: (name: string, text: string, targetChatId?: string | null) => void;
    onAttachFile?: (file: { name: string; kind: 'pdf' }, targetChatId?: string | null) => void;
    onError: (error: string) => void;
    onSlash: () => void;
}) {
    const remoteModel = useStore(s => s.remoteModel);
    const defaultMode = useStore(s => s.chatDefaults.mode);
    const defaultThinking = useStore(s => s.chatDefaults.thinking);
    const native = useNative();
    const nativeModel = native?.instances.find(i => i.id === native.defaultId);
    const [toolsOpen, setToolsOpen] = useState(false);
    const library = useStore(s => s.library);
    const loaded = library?.variants.find(v => v.id === library.loaded);
    const remote = useStore(s => s.remoteModel), providers = useStore(s => s.providers);
    const apiModel = providers?.connections.find(c => c.id === remote?.connectionId)?.models.find(m => m.id === remote?.modelId);
    const [menu, setMenu] = useState(false), [preferences, setPreferences] = useState<'mode' | 'thinking' | null>(null);
    const reading = useChatUploading(session?.id);

    // The mode menu prints 1–3 beside its rows. They were decoration: make those
    // keys pick the mode while the menu is open, and leave modified keys to the app.
    useEffect(() => {
        if (preferences !== 'mode')
            return;
        const onKey = (event: KeyboardEvent) => {
            if (event.metaKey || event.ctrlKey || event.altKey)
                return;
            const option = modes[Number(event.key) - 1];
            if (!option)
                return;
            event.preventDefault();
            setChatPreferences(session?.id, { mode: option.value });
            setChatDefaults({ mode: option.value });
            setPreferences(null);
        };
        window.addEventListener('keydown', onKey);
        return () => window.removeEventListener('keydown', onKey);
    }, [preferences, session?.id]);
    const [urlOpen, setUrlOpen] = useState(false), [url, setUrl] = useState(''), [error, setError] = useState('');
    const files = useRef<HTMLInputElement>(null), folder = useRef<HTMLInputElement>(null), previewFile = useRef<HTMLInputElement>(null);
    const trigger = useRef<HTMLButtonElement>(null), modeTrigger = useRef<HTMLButtonElement>(null), thinkingTrigger = useRef<HTMLButtonElement>(null);
    const attachLatest = useRef(onAttach);
    attachLatest.current = onAttach;
    const attachFileLatest = useRef(onAttachFile);
    attachFileLatest.current = onAttachFile;
    const errorLatest = useRef(onError);
    errorLatest.current = onError;
    const currentChatIdRef = useRef<string | null>(session?.id ?? null);
    currentChatIdRef.current = session?.id ?? null;
    const addFilesLatest = useRef<(files: File[]) => Promise<void>>(async () => { });
    // A model on an API takes a reasoning effort when its provider says it can think (OpenRouter's model list); otherwise the provider decides.
    const apiOnlyDefault = !!apiModel && apiModel.thinks !== true;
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
    const activeEfforts = isGlimmerActive ? GLIMMER_EFFORT_MENU : isNemoActive ? nemoEfforts : isHy41TwoLevel ? hy41OfficialEfforts : isHy41Active ? hy41Efforts : isHy4Active ? hy4Efforts : isLingActive ? lingEfforts : isQwen4Active ? qwen4Efforts : efforts;
    const mode = modes.find(m => m.value === (session?.preferences?.mode ?? defaultMode)) ?? modes.find(m => m.value === 'manual') ?? modes[0];
    const selectedThinking = (isQwen4Active || isGlimmerActive) && !session ? defaultThinking : session?.preferences?.thinking;
    const mappedThinking = (isQwen4Active || isGlimmerActive) && selectedThinking === 'Max' ? 'X-High' : selectedThinking;
    const effort = mappedThinking && activeEfforts.includes(mappedThinking) ? mappedThinking : (isGlimmerActive ? GLIMMER_DEFAULT_EFFORT_MENU : isQwen4Active ? QWEN4_DEFAULT_EFFORT_MENU : isHy4Active ? 'High' : isNemoActive ? 'High' : isHy41Active ? 'High' : isInklingActive ? 'Low' : isLingActive ? 'Off' : 'Medium');
    const budget = session?.preferences?.thinkingBudget ?? 0;
    const shortcut = MOD === '⌘' ? '⌘⇧A' : 'Ctrl+Shift+A';
    async function openFile(selected: File | undefined) {
        if (!selected)
            return;
        if (selected.size > 20 * 1024 * 1024) {
            onError('Choose a file smaller than 20 MB.');
            return;
        }
        const isPdf = /\.pdf$/i.test(selected.name), isImage = isPhoto(selected), isTable = /\.csv$/i.test(selected.name), isCode = /\.(tsx?|jsx?|py|json|css|rs|go|sh)$/i.test(selected.name), isHtml = /\.html?$/i.test(selected.name);
        try {
            onPreview({ id: crypto.randomUUID(), kind: isPdf ? 'pdf' : isImage ? 'image' : isTable ? 'table' : isCode ? 'code' : isHtml ? 'website' : 'markdown', title: selected.name, ...(isPdf || isImage ? { url: URL.createObjectURL(selected) } : { content: await selected.text() }) });
        }
        catch {
            onError('Could not read the file.');
        }
    }
    async function addFiles(selected: File[], directory = false) {
        if (!selected.length)
            return;
        // #11352: pin the originating chatId at upload start so switching chats before async read/upload completes
        // always attaches to the originating chat and never drops files into another chat.
        const targetChatId = session?.id ?? null;
        const finishUpload = beginChatUpload(targetChatId);
        const reportError = (msg: string) => {
            if (currentChatIdRef.current === targetChatId) errorLatest.current(msg);
            else if (msg) pushToast('warn', tr('The file was not added'), msg);
        };
        reportError('');
        const texts: string[] = [];
        const notices = new Set<string>();
        let bytes = 0;
        let skipped = 0;
        try {
            for (const file of selected.slice(0, 64)) {
                const path = file.webkitRelativePath || file.name;
                if (directory && /(^|\/)(node_modules|\.git|\.strata)(\/|$)/.test(path)) {
                    skipped++;
                    continue;
                }
                if (!directory && isPhoto(file) && pictures.ok) {
                    try {
                        await attachChatPhoto(file, targetChatId);
                    } catch (error) {
                        const message = error instanceof Error && photoErrors.has(error.message) ? error.message : 'Some files could not be read. Try adding them separately.';
                        notices.add(tr(message));
                    }
                    continue;
                }
                if (!directory && targetChatId && /\.pdf$/i.test(file.name) && file.size <= 12 * 1024 * 1024) {
                    // A PDF goes to the chat's folder and is named in the next message; "Open a file" still previews it.
                    const saved = await uploadChatFile(file, targetChatId);
                    if (attachFileLatest.current)
                        attachFileLatest.current({ name: saved.name, kind: 'pdf' }, targetChatId);
                    else
                        pushToast('success', 'PDF added', `${saved.name} is in this chat. Ask about it in your next message.`);
                    continue;
                }
                if (!directory && (isPhoto(file) || /\.pdf$/i.test(file.name))) {
                    await openFile(file);
                    if (isPhoto(file))
                        reportError(`${pictures.ok ? '' : tr(pictures.message)} ${tr('It is open in preview.')}`);
                    continue;
                }
                if (!textTypes.test(file.name) || bytes + file.size > 256 * 1024) {
                    skipped++;
                    continue;
                }
                const text = await file.text();
                if (text.includes('\u0000')) {
                    skipped++;
                    continue;
                }
                bytes += file.size;
                texts.push(`File: ${path}\n\n${text}`);
            }
            if (texts.length)
                attachLatest.current(directory ? (selected[0].webkitRelativePath.split('/')[0] || 'Folder') : selected.filter(f => textTypes.test(f.name)).map(f => f.name).join(', '), texts.join('\n\n'), targetChatId);
            skipped += Math.max(0, selected.length - 64);
            if (skipped)
                notices.add(`${skipped} file${skipped === 1 ? ' was' : 's were'} skipped. Add up to 64 text files, with 256 KB of text in total. Photos and PDFs can be opened separately.`);
            if (notices.size)
                reportError([...notices].join(' '));
        }
        catch {
            reportError('Some files could not be read. Try adding them separately.');
        }
        finally {
            finishUpload();
        }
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
    <Dialog open={toolsOpen} compact title={tr("Enable connected tools?")} onClose={() => setToolsOpen(false)} actions={<><Btn onClick={() => setToolsOpen(false)}>{tr("Keep tools off")}</Btn><Btn variant="primary" onClick={() => { setChatPreferences(session?.id, mode.value === 'chat' || mode.value === 'plan' ? { useTools: true, mode: 'manual' } : { useTools: true }); setToolsOpen(false); }}>{tr("Enable tools")}</Btn></>}><p>{tr("Connected servers can act on the resources you configured. Calls run automatically when the model chooses them, and their results appear in chat.")}</p><p className="small muted">{tr(mode.value === 'chat' || mode.value === 'plan' ? "This switches this conversation to Ask first mode. Servers:" : "Uses your current conversation mode. Servers:")}{' '}{tr((nativeModel?.metrics?.mcp?.servers ?? []).map((s: any) => s.name).join(', '))}.</p></Dialog>
    <input ref={files} type="file" multiple hidden accept={FILE_ACCEPT} onChange={e => { void addFiles(Array.from(e.target.files ?? [])); e.target.value = ''; }}/>
    <input ref={folder} type="file" multiple hidden onChange={e => { void addFiles(Array.from(e.target.files ?? []), true); e.target.value = ''; }}/>
    <input ref={previewFile} type="file" hidden onChange={e => { void openFile(e.target.files?.[0]); e.target.value = ''; }}/>
    <button ref={trigger} className="composer-add" aria-label={tr("Add or open")} title={tr("Add or open")} disabled={reading || streaming} aria-haspopup="menu" aria-expanded={menu} onClick={() => { setPreferences(null); setMenu(v => !v); }}><Icon name="plus" size={20}/></button>
    {<button ref={thinkingTrigger} className="composer-choice composer-effort" disabled={apiOnlyDefault} title={tr(apiOnlyDefault ? "Reasoning uses the API provider’s defaults." : undefined)} aria-label={tr("Reasoning effort: {0}", [apiOnlyDefault ? tr('Provider default') : effort])} aria-haspopup="menu" aria-expanded={preferences === 'thinking'} onClick={() => { setMenu(false); setPreferences(v => v === 'thinking' ? null : 'thinking'); }}><Icon name="thinking" size={15}/><span>{tr(apiOnlyDefault ? 'Default' : effort)}</span><Icon name="chevron" size={12}/></button>}
    <button ref={modeTrigger} className="composer-choice composer-mode" aria-label={tr("Mode: {0}", [tr(mode.label)])} aria-haspopup="menu" aria-expanded={preferences === 'mode'} onClick={() => { setMenu(false); setPreferences(v => v === 'mode' ? null : 'mode'); }}><ModeDuotoneIcon mode={mode.value} size={15}/><span>{tr(mode.label)}</span><Icon name="chevron" size={12}/></button>
    <span className="spacer"/>
    {tr(!remoteModel && nativeModel?.metrics?.mcp?.servers?.length ? <button className="composer-choice" aria-label={tr("Use connected MCP tools")} aria-pressed={session?.preferences?.useTools === true} onClick={() => session?.preferences?.useTools ? setChatPreferences(session.id, { useTools: false }) : setToolsOpen(true)}><Icon name="skills" size={16}/>{tr("Tools")}{tr(session?.preferences?.useTools ? ' on' : '')}</button> : null)}
    <DictationControl draft={draft} onDraft={onDraft} sessionId={session?.id} disabled={streaming}/>
    {tr(menu ? <FloatingMenu anchor={trigger.current} title={tr("Add or open")} width={292} onClose={() => setMenu(false)}>
      <button role="menuitem" className="menu__item" onClick={() => { setMenu(false); files.current?.click(); }}><Icon name="attach"/><span>{tr("Add files or photos")}</span><kbd className="menu-shortcut">{tr(shortcut)}</kbd></button>
      <button role="menuitem" className="menu__item" onClick={() => { setMenu(false); folder.current?.click(); }}><Icon name="folder-plus"/>{tr("Add folder")}</button>
      <button role="menuitem" className="menu__item" onClick={() => { setMenu(false); onSlash(); }}><span className="slash-command-icon" aria-hidden="true">/</span>{tr("Slash commands")}</button>
    </FloatingMenu> : null)}
    {tr(preferences ? <FloatingMenu anchor={preferences === 'mode' ? modeTrigger.current : thinkingTrigger.current} title={tr(preferences === 'mode' ? 'Mode' : 'Reasoning effort')} width={preferences === 'mode' ? 364 : 280} onClose={() => setPreferences(null)}>
      {tr(preferences === 'mode' ? <>{tr(modes.map((option, index) => <button key={option.value} role="menuitemradio" aria-checked={mode.value === option.value} className="menu__item composer-mode-option" onClick={() => { setChatPreferences(session?.id, { mode: option.value }); setChatDefaults({ mode: option.value }); setPreferences(null); }}><span className="composer-mode-icon" aria-hidden="true"><ModeDuotoneIcon mode={option.value} size={21}/></span><span className="composer-mode-copy"><strong>{tr(option.label)}</strong><small>{tr(option.hint)}</small></span>{tr(mode.value === option.value ? <Icon name="check" size={16} className="composer-mode-check"/> : null)}<kbd className="menu-shortcut">{tr(index + 1)}</kbd></button>))}</> : <><div className="reasoning-menu-model"><Icon name={apiModel ? 'link' : modelFamilyIcon(loaded?.family ?? nativeModel?.label)} size={18}/><strong>{tr(apiModel?.name ?? (nativeModel && nativeModel.status === 'ready' ? nativeModel.label : null) ?? loaded?.family ?? 'No model loaded')}</strong></div><p className="composer-menu-heading">{tr("Reasoning effort")}</p>{tr(activeEfforts.map(option => <button key={option} role="menuitemradio" aria-checked={effort === option} className="menu__item" onClick={() => { setChatPreferences(session?.id, { thinking: option }); setPreferences(null); }}>{tr(option)}<span className="spacer"/>{tr(effort === option ? <Icon name="check" size={16}/> : null)}</button>))}{tr(apiModel ? null : <details className="disclosure" open={budget !== 0}><summary className="composer-menu-heading">{tr("Token limit")}</summary>{tr(THINKING_BUDGETS.map(([value, label]) => <button key={value} role="menuitemradio" aria-checked={budget === value} disabled={effort === 'Off'} className="menu__item" onClick={() => { setChatPreferences(session?.id, { thinkingBudget: value }); setPreferences(null); }}>{tr(label)}<span className="spacer"/>{tr(budget === value ? <Icon name="check" size={16}/> : null)}</button>))}</details>)}</>)}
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

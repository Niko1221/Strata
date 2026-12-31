import { tr } from '../lib/i18n';
/** Settings panels share the existing preference controls. */
import { DEFAULT_UI_SCALE } from '../lib/default-sizes';
import { SettingsDraftBoundary, SettingsDraftPane, useSettingsClose } from '../lib/settings-drafts';
import { editorDestinations, searchSettings, revealSetting, type Destination } from '../lib/settings-search';
import { closeSettings } from '../lib/router';
import { useCallback, useLayoutEffect, useRef, useState, type ReactNode } from 'react';
import { useMedia } from '../lib/responsive';
import { useImeKeys } from '../lib/ime-keys';
import '../styles/settings-interactions.css';
import { Btn, Dialog, Empty, Field, Icon, IconBtn, Seg, Select, type IconName } from '../components/ui';
import { Brand } from '../components/Brand';
import { SettingsModels } from '../components/SettingsModels';
import { SettingsTools } from '../components/SettingsTools';
import { SettingsStorage } from '../components/SettingsStorage';
import { PrivacyNotes } from '../components/PrivacyNotes';
import { AboutVersions, SettingsUpdates } from '../components/SettingsUpdates';
import { NativeOperations } from '../components/NativeOperations';
import { FontChoice } from '../components/FontChoice';
import { ElectricityPrice } from '../components/ElectricityPrice';
import { ApprovalNotifySetting, AutoChatTitleSetting, AutoLoadModelSetting, AutoStartSetting, AutoUpdateCheckSetting, DoneSoundSetting, GoalEngineSetting, GoalNightSetting, HideFailedToolsSetting, InlineQuotesSetting, NumberQuotesSetting, PortSetting, MinimizeSetting, StartMinimizedSetting, TraySetting, WindowDrawingSetting, useGoalEngine, useGoalNight, useShellState } from '../components/ShellSettings';
import { ModelPortSetting } from '../components/ModelPortSetting';
import { DownloadSourceSetting } from '../components/DownloadSourceSetting';
import { PromptCacheSpreadSetting } from '../components/PromptCacheSpreadSetting';
import { CompactionSetting } from '../components/CompactionSetting';
import { ContextOptimizerSetting } from '../components/ContextOptimizerSetting';
import { RamReserveSetting } from '../components/RamReserveSetting';
import { HelperLimitSetting } from '../components/HelperLimitSetting';
import { TaskLimitSetting } from '../components/TaskLimitSetting';
import { ChatDefaultsSetting } from '../components/ChatDefaultsSetting';
import { LANGUAGES } from '../lib/i18n';
import { setLanguage, setWhileBusy, setHotSwitchModels } from '../lib/store';
import { savePerChatMcpEnabled, usePerChatMcpEnabled } from '../lib/mcp-chat-toggles';
import { UserRulesSetting } from '../components/UserRules';
import { CONTENT_FONT_RANGE, setContentFontSize, setDensity, setReplyWidth, setFocus, setMotion, setShortcuts, setTheme, setTransparency, setUiScale, UI_SCALES, useStore, setSettingsSection } from '../lib/store';

const PANELS = [
    { name: 'General', icon: 'settings', sections: ['General', 'Notifications', 'Local models'] },
    { name: 'Chat', icon: 'chat', sections: ['Chat', 'All chats'] },
    { name: 'Appearance', icon: 'sun', sections: ['Appearance', 'Reading & focus'] },
    { name: 'Models', icon: 'models', sections: [] },
    { name: 'Context and memory', icon: 'memory', sections: ['Chat context', 'System RAM'] },
    { name: 'Tools', icon: 'tool', sections: [] },
    { name: 'Storage', icon: 'disk', sections: ['Storage'] },
    { name: 'Updates', icon: 'download', sections: ['Update'] },
    { name: 'About', icon: 'info', sections: ['About', 'Privacy'] },
] as const satisfies readonly {name: string; icon: IconName; sections: readonly string[]}[];
type Panel = typeof PANELS[number]['name'];
const panelId = (name: Panel) => name.replaceAll(' ', '-');

function PerChatMcpTogglesSetting() {
    const on = usePerChatMcpEnabled();
    const [busy, setBusy] = useState(false);
    return <button type="button" className="st-toggle" role="switch" aria-checked={on}
      aria-label={tr('Per-chat MCP tool toggles')} disabled={busy}
      onClick={() => { setBusy(true); void savePerChatMcpEnabled(!on).finally(() => setBusy(false)); }} />;
}

function HotSwitchModelsSetting() {
    const serving = useStore(s => s.serving);
    const [busy, setBusy] = useState(false);
    const on = serving?.hotSwitchModels === true;
    return <button type="button" className="st-toggle" role="switch" aria-checked={on}
      aria-label={tr('Switch local models on API request')} disabled={busy || !serving}
      onClick={() => { setBusy(true); void setHotSwitchModels(!on).finally(() => setBusy(false)); }} />;
}

export function SettingsScreen() {
    return <SettingsDraftBoundary guardHistory><SettingsView /></SettingsDraftBoundary>;
}

function SettingsView() {
    const leave = useSettingsClose();
    const [closing, setClosing] = useState(false);
    // A streaming reply behind the modal should not rebuild every control.
    const prefs = {
        settingsSection: useStore(s => s.settingsSection), language: useStore(s => s.language),
        whileBusy: useStore(s => s.whileBusy), theme: useStore(s => s.theme),
        contentFontSize: useStore(s => s.contentFontSize), uiScale: useStore(s => s.uiScale),
        replyWidth: useStore(s => s.replyWidth), density: useStore(s => s.density),
        motion: useStore(s => s.motion), transparency: useStore(s => s.transparency),
        focus: useStore(s => s.focus),
    };
    const [shell, saveShell, shellError] = useShellState();
    const [night, setNight] = useGoalNight(), [goalEngine, setGoalEngine] = useGoalEngine();
    const active = prefs.settingsSection === 'Engine' ? 'About' : prefs.settingsSection;
    const scrollRef = useRef<HTMLDivElement>(null);
    const searchRef = useRef<HTMLInputElement>(null);
    // At compact widths search moves from the title bar to the section
    // chooser. Preserve the caret as well as the text when resizing mid-edit.
    const caret = useRef<[number, number] | null>(null);
    const bindSearch = useCallback((input: HTMLInputElement | null) => {
        const previous = searchRef.current;
        if (!input && previous && previous === document.activeElement) {
            caret.current = [previous.selectionStart ?? 0, previous.selectionEnd ?? 0];
        }
        searchRef.current = input;
        if (input && caret.current) {
            input.focus({ preventScroll: true });
            input.setSelectionRange(...caret.current);
            caret.current = null;
        }
    }, []);
    const ime = useImeKeys();
    const compact = useMedia(`(max-width: ${Math.max(720, 760 * prefs.uiScale)}px)`);
    const [search, setSearch] = useState('');
    const query = search.trim().toLowerCase();
    const [target, setTarget] = useState('');
    const [unavailable, setUnavailable] = useState(false);
    const positions = useRef(new Map<Panel, number>());
    const clear = () => { setSearch(''); setTarget(''); searchRef.current?.focus(); };
    useLayoutEffect(() => {
        const root = scrollRef.current;
        if (!root) return;
        setUnavailable(false);
        root.scrollTop = query ? 0 : positions.current.get(active) ?? 0;
        if (target && !query) return revealSetting(root, target, () => setUnavailable(true));
    }, [active, query, target]);
    // Keep the initiating control in view when the entire interface resizes.
    useLayoutEffect(() => {
        if (document.activeElement && scrollRef.current?.contains(document.activeElement))
            document.activeElement.scrollIntoView({ block: 'nearest' });
    }, [compact, prefs.uiScale]);
    const fields: {
        section: string;
        label: string;
        hint: string;
        aliases?: string;
        advanced?: boolean;
        control: ReactNode;
    }[] = [
        { section: 'General', label: 'Interface language', hint: '', aliases: 'language locale', control: <Select translateLabels={false} ariaLabel={tr("Language")} value={prefs.language} options={[...LANGUAGES]} onChange={value => setLanguage(value as typeof prefs.language)}/> },
        { section: 'General', label: 'Keyboard shortcuts', hint: '', aliases: 'command keys hotkeys', control: <Btn size="sm" icon="pencil" onClick={() => setShortcuts(true)}>{tr("Edit shortcuts")}</Btn> },
        { section: 'Chat', label: 'New chats', hint: 'Existing conversations keep their own settings.', aliases: 'default mode permission bypass plan manual thinking reasoning effort budget tokens limit', control: <ChatDefaultsSetting /> },
        { section: 'All chats', label: 'While an answer is being written', hint: 'What Enter does when you send a message while the assistant is still answering.', aliases: 'interrupt wait queue interject busy send after stop enter', control: <Select value={prefs.whileBusy} ariaLabel={tr("While an answer is being written")} options={[{ value: 'wait', label: 'Wait for the answer' }, { value: 'queue', label: 'Send after the answer' }, { value: 'interject', label: 'Send a live message' }]} onChange={value => setWhileBusy(value as typeof prefs.whileBusy)}/> },
        { section: 'Notifications', label: 'Sound when work finishes', hint: 'For longer responses and background tasks.', aliases: 'audio chime done complete notification', control: <DoneSoundSetting /> },
        { section: 'Notifications', label: 'Notify me when Strata needs an answer', hint: 'When Ask first is waiting for a decision in another chat.', aliases: 'approval permission alert notification manual', control: <ApprovalNotifySetting desktop={shell?.desktop}/> },
        ...(shell?.tray ? [
            { section: 'General', label: shell.menuBar ? 'Minimize to menu bar' : 'Minimize to tray', hint: 'Turn off to minimize normally. Hidden models can still use GPU memory.', aliases: 'dock taskbar tray minimize', control: <MinimizeSetting shell={shell} save={saveShell} /> },
            { section: 'General', label: 'Keep running when closed', hint: 'Closing the window hides it. Choose Quit Strata to stop the app.', aliases: 'tray background close notification area', control: <TraySetting shell={shell} save={saveShell} /> },
        ] : []),
        { section: 'General', label: 'Auto-run Strata at startup', hint: '', aliases: 'startup login boot launch automatically', control: shellError ?? <AutoStartSetting shell={shell} save={saveShell} /> },
        ...(shell?.desktop ? [{ section: 'General', label: 'Start minimized', hint: 'Launch Strata minimized to the taskbar or tray instead of opening the window.', aliases: 'startup tray taskbar minimized hidden launch boot', control: <StartMinimizedSetting shell={shell} save={saveShell} /> }] : []),
        ...(goalEngine ? [{ section: 'General', label: 'Continuous goals', hint: 'With /goal, Strata works through a list of goals, checks each one and keeps versions you can go back to. Applies the next time Strata starts.', aliases: 'goal engine list loop autonomous versions improve', control: <GoalEngineSetting engine={goalEngine} set={setGoalEngine} /> }] : []),
        ...(night.goOn !== undefined ? [{ section: 'General', label: 'Go on with goals after a restart', hint: 'Goals that were at work go on one minute after Strata starts. Off: they wait for you.', aliases: 'goal resume continue night start', control: <GoalNightSetting label="Go on with goals after a restart" name="goOn" night={night} set={setNight} /> }] : []),
        ...(night.awake !== undefined ? [{ section: 'General', label: 'Keep the computer awake for goals', hint: 'While a goal works, or waits for up to 12 hours. The screen may go dark. Not on battery, and not with the lid closed.', aliases: 'goal sleep standby power night', control: <GoalNightSetting label="Keep the computer awake for goals" name="awake" night={night} set={setNight} /> }] : []),
        { section: 'Local models', label: 'Auto-load last used model', hint: 'Only when the model is ready on disk.', aliases: 'setup startup model load automatic last used', control: <AutoLoadModelSetting /> },
        { section: 'Local models', label: 'Switch local models on API request', hint: 'When an OpenAI or Anthropic API request names another installed local model, wait for active replies, unload the current model, and load the requested one automatically. Off by default.', aliases: 'hot switch swap api endpoint multi model load on demand v1 models', control: <HotSwitchModelsSetting /> },
        { section: 'All chats', label: 'Auto-generate short chat titles', hint: 'Uses the active model to name a new conversation with a short title after the first reply.', aliases: 'title chat name summary automatic generate', control: <AutoChatTitleSetting /> },
        { section: 'Update', label: 'Check for updates automatically', hint: 'Quietly checks once per day on startup whether a newer Strata release is available, without downloading anything.', aliases: 'auto update check release background version', control: <AutoUpdateCheckSetting /> },
        ...(shell?.desktop ? [{ section: 'General', label: 'App port', hint: 'The port Strata’s window and local address use. Leave it empty to let Strata choose (47831 when it is free). Applies the next time Strata starts.', aliases: 'network address 47831 localhost api', advanced: true, control: <PortSetting shell={shell} save={saveShell} /> }] : []),
        ...(shell?.desktop && shell.platform !== 'darwin' ? [{ section: 'General', label: 'Window drawing', hint: 'How the app window is drawn. Automatic chooses the safest option for this computer. Applies the next time Strata starts.', aliases: 'renderer gpu cpu webkit dmabuf software hardware graphics card processor drawing slow flicker', control: <WindowDrawingSetting shell={shell} save={saveShell} /> }] : []),
        { section: 'Local models', label: 'Download source', hint: 'Automatic checks available sources for model downloads and Strata updates.', aliases: 'modelscope hugging face huggingface mirror hf-mirror update feed download china russia eu speed slow source', control: <DownloadSourceSetting /> },
        { section: 'Local models', label: 'Model server port', hint: 'The starting port local model servers use (default 18500). Leave empty for automatic; Strata avoids probing port 8080 so it does not conflict with other local apps such as Spring Boot. Applies the next time a model loads.', aliases: '8080 18500 spring boot port conflict engine model server localhost api', advanced: true, control: <ModelPortSetting /> },
        { section: 'All chats', label: 'Number quotes', hint: 'When one message quotes several passages, each gets a number and says who wrote it, so the assistant can tell them apart. Start a line with [1] or [2] to answer one of them.', aliases: 'quote quoting numbered reference passages', advanced: true, control: <NumberQuotesSetting /> },
        { section: 'All chats', label: 'Inline quotes', hint: 'Each press of Quote writes one passage into the message box itself, on a line of its own, and you answer right after the arrow. Every passage sits above its own answer. The message goes out exactly as you typed it. Off keeps the quote card above the box.', aliases: 'quote quoting inline passage arrow answer reply box lines continuous', advanced: true, control: <InlineQuotesSetting /> },
        { section: 'All chats', label: 'Hide failed steps', hint: 'A step the assistant tried that did not work, such as a page that would not open, is left out of the conversation. The assistant still sees the error and can try again. A step that was refused, or that needs your answer, is always shown.', aliases: 'tool call failed error row cross red hide steps noise', advanced: true, control: <HideFailedToolsSetting /> },
        { section: 'All chats', label: 'Your rules', hint: 'Rules the assistant follows in every chat, for example "Answer in German" or "Keep answers short". New answers use them right away.', aliases: 'instructions system prompt agents.md custom global always reply language', control: <UserRulesSetting /> },
        { section: 'All chats', label: 'Per-chat MCP tool toggles', hint: 'Show connected MCP servers, their context token cost, and per-chat ON/OFF switches at the bottom of the Performance sidebar. Off by default.', aliases: 'mcp tool servers per chat toggle token cost context budget performance sidebar', control: <PerChatMcpTogglesSetting /> },
        { section: 'General', label: 'Electricity price', hint: 'Price of one kilowatt-hour. The Monitor then shows what your graphics card has cost since Strata started. Leave it empty to hide the cost.', aliases: 'cost power energy kwh currency money', advanced: true, control: <ElectricityPrice /> },
        { section: 'Chat context', label: 'Summarize older messages', hint: 'How full a chat has to get before the assistant condenses its beginning to make room. Later keeps more of the conversation and leaves less room for one answer; the assistant picks the new number up on its next message.', aliases: 'compact compaction context window threshold summarize tokens history memory', control: <CompactionSetting /> },
        { section: 'Chat context', label: 'Spread prompt cache checkpoints', hint: 'Passes --prompt-cache-spread to local models so saved checkpoints thin out back through long conversations instead of clustering at the end. Uses the same RAM and cuts compaction re-read time on hybrid models. Applies the next time a model loads.', aliases: 'prompt cache spread compaction hybrid gyro prefill checkpoints memory', advanced: true, control: <PromptCacheSpreadSetting /> },
        { section: 'Chat context', label: 'Context Optimizer (experimental)', hint: 'Let a small local model select excerpts from older assistant messages and tool results when the coding assistant makes room. Off by default. Standard summarization takes over if the selection fails.', aliases: 'compaction context window history memory local model', advanced: true, control: <ContextOptimizerSetting /> },
        { section: 'System RAM', label: 'RAM to keep free (GiB) (experimental)', hint: 'Keep system RAM available when loading local models. Applies to all profiles the next time they load.', aliases: 'ram headroom free memory model weights cache keep reserve', control: <RamReserveSetting /> },
        { section: 'General', label: 'Scheduled task time limit', hint: 'Default limit for one scheduled task run. Individual tasks can override this in their schedule.', aliases: 'task scheduled run limit timeout duration minutes hours no limit', control: <TaskLimitSetting /> },
        { section: 'General', label: 'Helper time limit', hint: 'Stops a helper that keeps working longer than this. Off lets helpers run as long as they need.', aliases: 'helper subagent agent time limit timeout stop long running minutes hours', advanced: true, control: <HelperLimitSetting /> },
        { section: 'Appearance', label: 'Theme', hint: 'System follows your computer by default.', aliases: 'theme light dark system automatic', control: <div className="settings-theme">
            <Seg value={prefs.theme} ariaLabel={tr("Theme")} options={[
                { value: 'system', label: 'System', icon: 'computer' },
                { value: 'light', label: 'Light', icon: 'sun' },
                { value: 'dark', label: 'Dark', icon: 'moon' },
            ]} onChange={setTheme}/>
        </div> },
        { section: 'Reading & focus', label: 'Reading size', hint: 'Conversation text size. Interface controls stay separate.', aliases: 'font text zoom', control: <label className="row"><input aria-label={tr("Reading text size")} type="range" className="st-slider" min={CONTENT_FONT_RANGE.min} max={CONTENT_FONT_RANGE.max} value={prefs.contentFontSize} onChange={e => setContentFontSize(Number(e.target.value))}/><output>{tr(prefs.contentFontSize)}{tr(" px")}</output></label> },
        { section: 'Appearance', label: 'Interface size', hint: 'Makes all text, buttons and menus in Strata larger or smaller.', aliases: 'zoom scale font text size bigger smaller 4k 90% 100% 110% 125% 150% 175% 200%', control: <span className="row interface-scale"><Select value={String(prefs.uiScale)} ariaLabel={tr("Interface size")} options={UI_SCALES.map(v => ({ value: String(v), label: `${Math.round(v * 100)}%` }))} onChange={v => setUiScale(Number(v))}/>{prefs.uiScale !== DEFAULT_UI_SCALE && <Btn size="sm" onClick={() => { scrollRef.current?.querySelector<HTMLButtonElement>('.interface-scale .select')?.focus(); setUiScale(DEFAULT_UI_SCALE); }}>{tr("Reset")} · {Math.round(DEFAULT_UI_SCALE * 100)}%</Btn>}</span> },
        { section: 'Reading & focus', label: 'Reply width', hint: 'How wide the text of an answer can be. Tables and code always use the whole width.', aliases: 'measure line length column wide narrow answer text', control: <Select value={prefs.replyWidth} ariaLabel={tr("Reply width")} options={[{ value: 'comfortable', label: 'Comfortable' }, { value: 'wide', label: 'Wide' }, { value: 'full', label: 'Full width' }]} onChange={setReplyWidth}/> },
        { section: 'Appearance', label: 'Spacing', hint: '', aliases: 'density comfortable compact', control: <Select value={prefs.density} ariaLabel={tr("Interface spacing")} options={[{ value: 'comfortable', label: 'Comfortable' }, { value: 'compact', label: 'Compact' }]} onChange={setDensity}/> },
        { section: 'Appearance', label: 'Motion', hint: 'Reduced motion also disables smooth scrolling.', aliases: 'animation system full reduced', control: <Select value={prefs.motion} ariaLabel={tr("Motion")} options={[{ value: 'system', label: 'Follow system' }, { value: 'full', label: 'Full' }, { value: 'reduced', label: 'Reduced' }]} onChange={setMotion}/> },
        { section: 'Appearance', label: 'Transparency', hint: 'Translucent controls or solid surfaces. Text stays opaque.', aliases: 'blur glass liquid opaque translucent', control: <Select value={prefs.transparency} ariaLabel={tr("Transparency")} options={[{ value: 'translucent', label: 'Translucent' }, { value: 'opaque', label: 'Opaque' }]} onChange={setTransparency}/> },
        { section: 'Appearance', label: 'Font', hint: 'Choose an installed font for the interface and conversations.', control: <FontChoice /> },
        { section: 'Reading & focus', label: 'Focus reading', hint: 'Hides navigation in chat. Settings stays open above the conversation.', aliases: 'distraction quiet', control: <button className="st-toggle" role="switch" aria-checked={prefs.focus} aria-label={tr("Focus reading")} onClick={() => setFocus(!prefs.focus)}/> },
    ];

    const results = query ? searchSettings(query, [
        ...fields.map(f => ({
            ...f, target: f.label, section: f.advanced ? 'Advanced' : f.section,
            panel: PANELS.find(p => p.sections.some(name => name === f.section))!.name,
        })),
        ...editorDestinations,
    ]) : [];
    function activate(name: Panel, key = '') {
        setTarget(key);
        setSearch('');
        setSettingsSection(name);
        if (!key && !compact) document.getElementById('settings-tab-' + panelId(name))?.focus();
    }
    const jump = (result: Destination) => activate(result.panel as Panel, result.target);
    const resultButtons = () => scrollRef.current?.querySelectorAll<HTMLButtonElement>('.settings-hit');
    const searchBox = <div className="settings-search" role="search">
        <Icon name="search" size={18}/>
        <input ref={bindSearch} className="st-input settingsindex__search" type="search" autoComplete="off"
          aria-label={tr("Search settings")} placeholder={tr("Search settings…")}
          data-initial-focus={!compact || undefined} value={search}
          onChange={e => { setTarget(''); setSearch(e.target.value); }} {...ime.events}
          onKeyDown={e => {
            if (ime.owns(e)) return;
            if ((e.ctrlKey || e.metaKey) && !e.shiftKey && e.key.toLowerCase() === 'f') {
                e.preventDefault(); e.stopPropagation(); e.currentTarget.select(); return;
            }
            if (e.key === 'Escape' && search) { e.preventDefault(); e.stopPropagation(); clear(); }
            if (!results.length || e.altKey || e.ctrlKey || e.metaKey || e.shiftKey) return;
            if (e.key === 'ArrowDown') { e.preventDefault(); resultButtons()?.[0]?.focus(); }
            if (e.key === 'Enter') { e.preventDefault(); jump(results[0]); }
          }}/>
        <span className="settings-count small muted" role="status" aria-atomic="true">
            {query && <><span className="sr-only">{tr('Matching settings')} </span>{results.length}</>}
        </span>
        {search && <IconBtn name="x" title={tr("Clear search")} size={16} onClick={clear}/>}
    </div>;

    const field = (f: typeof fields[number]) =>
        <Field key={f.label} label={tr(f.label)} hint={tr(f.hint)} settingsTarget={f.label}>{f.control}</Field>;
    function pane(panel: typeof PANELS[number]) {
        if (panel.name === 'Models') return <SettingsModels />;
        if (panel.name === 'Tools') return <SettingsTools />;
        if (panel.name === 'Storage') return <div className="stack stack--lg settings-body">
          <h2 className="h3">{tr('Storage')}</h2><SettingsStorage />
        </div>;
        const advanced = fields.filter(f => f.advanced && panel.sections.some(section => section === f.section));
        return <div className="stack stack--lg settings-body">
          <h2 className="h3">{tr(panel.name)}</h2>
          {panel.sections.map(section => {
            const heading = section === 'General' ? 'Preferences' : section === 'Appearance' ? 'Interface' : section;
            return <section className="settings-section" key={section}>
              {heading !== panel.name && section !== 'Update' && <h3 className="h4">{tr(heading)}</h3>}
              {section === 'Privacy' ? <div data-settings-target="privacy"><PrivacyNotes /></div> : <div className="st-card st-card--flush">
                {section === 'About' && <div className="settings-about-brand"><Brand variant="lockup" height={28}/><AboutVersions/></div>}
                {section === 'Update' && <SettingsUpdates />}
                {fields.filter(f => f.section === section && !f.advanced).map(field)}
              </div>}
              {section === 'Update' && <details className="disclosure settings-engine-disclosure" data-settings-target="diagnostics">
                <summary><Icon name="chevron" size={15}/>{tr("Installed engines")} · {tr("Diagnostics")}</summary>
                <div className="settings-engine-disclosure__body"><NativeOperations /></div>
              </details>}
            </section>;
          })}
          {!!advanced.length && <details className="disclosure">
            <summary><Icon name="chevron" size={16}/>{tr("Advanced")}</summary>
            <div className="st-card st-card--flush">{advanced.map(field)}</div>
          </details>}
        </div>;
    }

    return <Dialog open title={tr('Settings')} className="settings-dialog" closing={closing}
      onClose={() => leave(() => setClosing(true))} onClosed={closeSettings} headerActions={!compact ? searchBox : null}>
      <div className="settings-layout" data-compact={compact || undefined} onKeyDown={e => {
        if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'f' && !e.shiftKey && !e.nativeEvent.isComposing &&
            (e.target as HTMLElement).closest('.settings-dialog')) {
            e.preventDefault(); searchRef.current?.select();
        }
      }}>
        {compact ? <div className="settings-compact-bar">
          {searchBox}
          <Select ariaLabel={tr('Settings sections')} value={active} optionIcon={id => PANELS.find(p => p.name === id)?.icon ?? 'settings'}
            options={PANELS.map(panel => ({ value: panel.name, label: panel.name }))} onChange={value => activate(value as Panel)}/>
        </div> : <nav className="settingsindex" role="tablist" aria-label={tr("Settings sections")} aria-orientation="vertical"
          onKeyDown={e => {
            if (ime.owns(e) || e.altKey || e.ctrlKey || e.metaKey || e.shiftKey) return;
            if (!['ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(e.key)) return;
            e.preventDefault();
            const index = PANELS.findIndex(p => p.name === active);
            const forward = e.key === 'ArrowDown' || e.key === (e.currentTarget.matches(':dir(rtl)') ? 'ArrowLeft' : 'ArrowRight');
            const next = e.key === 'Home' ? 0 : e.key === 'End' ? PANELS.length - 1 : (index + (forward ? 1 : -1) + PANELS.length) % PANELS.length;
            activate(PANELS[next].name);
          }}>
          {PANELS.map(panel => <button key={panel.name} role="tab" id={'settings-tab-' + panelId(panel.name)}
            aria-controls={'settings-panel-' + panelId(panel.name)} aria-selected={!query && active === panel.name}
            tabIndex={active === panel.name ? 0 : -1} className="settingsindex__item" onClick={() => activate(panel.name)}>
            <Icon name={panel.icon} size={20}/>{tr(panel.name)}
          </button>)}
        </nav>}
        <div className="settings-scroll" ref={scrollRef}
          onScroll={e => { if (!query) positions.current.set(active, e.currentTarget.scrollTop); }}>
          {query && <section className="settings-body stack stack--lg" onKeyDown={e => {
            if (ime.owns(e) || e.altKey || e.ctrlKey || e.metaKey || e.shiftKey) return;
            if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); clear(); return; }
            if (!['Home','End','ArrowDown','ArrowUp'].includes(e.key) || !results.length) return;
            const nodes = resultButtons()!;
            const i = Array.from(nodes).indexOf(document.activeElement as HTMLButtonElement);
            e.preventDefault();
            if (i === 0 && e.key === 'ArrowUp') searchRef.current?.focus();
            else nodes[e.key === 'Home' ? 0 : e.key === 'End' ? nodes.length-1 : i + (e.key === 'ArrowDown' ? 1 : -1)]?.focus();
          }}>
            {!!results.length ? <><h2 className="h3">{tr('Matching settings')}</h2>
              <div className="st-card st-card--flush">{results.map(result => {
                const panel = PANELS.find(p => p.name === result.panel)!;
                return <button type="button" className="settings-hit" key={result.target} onClick={() => jump(result)}>
                  <Icon name={panel.icon} size={20}/>
                  <span><strong>{tr(result.label)}</strong><small>{tr(result.panel)}{result.section !== result.panel && ' › ' + tr(result.section)}</small></span>
                  <Icon name="chevron" size={16}/>
                </button>;
              })}</div></> :
              <div className="st-card settings-search-empty">
                <Empty icon="search" title={tr('No settings match your search.')} action={<Btn size="sm" onClick={clear}>{tr('Clear search')}</Btn>}/>
              </div>}
          </section>}
          {unavailable && <p className="small muted" role="status">{tr('This setting is unavailable on this device.')}</p>}
          {PANELS.map(panel => <div key={panel.name} role={compact ? 'region' : 'tabpanel'} tabIndex={0} id={'settings-panel-' + panelId(panel.name)}
            aria-label={compact ? tr(panel.name) : undefined} aria-labelledby={compact ? undefined : 'settings-tab-' + panelId(panel.name)}
            hidden={!!query || active !== panel.name}>
            <SettingsDraftPane active={active === panel.name}>{() => pane(panel)}</SettingsDraftPane>
          </div>)}
        </div>
      </div>
    </Dialog>;
}

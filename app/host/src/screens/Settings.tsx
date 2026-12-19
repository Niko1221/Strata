import { tr } from '../lib/i18n';
/** Settings panels share the existing preference controls. */
import { useRef, useState, type ReactNode } from 'react';
import { Btn, Field, Icon, Select, type IconName } from '../components/ui';
import { Brand } from '../components/Brand';
import { SettingsModels } from '../components/SettingsModels';
import { SettingsTools } from '../components/SettingsTools';
import { SettingsStorage } from '../components/SettingsStorage';
import { PrivacyNotes } from '../components/PrivacyNotes';
import { AboutVersions, SettingsUpdates } from '../components/SettingsUpdates';
import { NativeOperations } from '../components/NativeOperations';
import { FontChoice } from '../components/FontChoice';
import { ElectricityPrice } from '../components/ElectricityPrice';
import { ApprovalNotifySetting, AutoChatTitleSetting, AutoLoadModelSetting, AutoStartSetting, AutoUpdateCheckSetting, DoneSoundSetting, FinishNotifySetting, HideFailedToolsSetting, NumberQuotesSetting, PortSetting, TraySetting, useShellState } from '../components/ShellSettings';
import { ModelPortSetting } from '../components/ModelPortSetting';
import { DownloadSourceSetting } from '../components/DownloadSourceSetting';
import { PromptCacheSpreadSetting } from '../components/PromptCacheSpreadSetting';
import { CompactionSetting } from '../components/CompactionSetting';
import { ContextOptimizerSetting } from '../components/ContextOptimizerSetting';
import { RamReserveSetting } from '../components/RamReserveSetting';
import { HelperLimitSetting } from '../components/HelperLimitSetting';
import { MaxHelpersSetting } from '../components/MaxHelpersSetting';
import { HelperModelSetting } from '../components/HelperModelSetting';
import { ChatDefaultsSetting } from '../components/ChatDefaultsSetting';
import { LANGUAGES } from '../lib/i18n';
import { setLanguage, setWhileBusy } from '../lib/store';
import { UserRulesSetting } from '../components/UserRules';
import { CONTENT_FONT_RANGE, setContentFontSize, setCrewView, setDensity, setHelperHealth, setHelperProgress, setHelperSpeed, setReplyWidth, setReplyWidthToggle, setReadableWorkLog, setFocus, setMotion, setShortcuts, setTheme, setTransparency, setUiScale, UI_SCALES, useStore, setSettingsSection } from '../lib/store';
const PANELS = [{ name: 'Appearance', icon: 'sun', sections: ['General', 'Reading & focus', 'Helpers & subagents'] }, { name: 'Models', icon: 'models', sections: [] }, { name: 'Context and memory', icon: 'memory', sections: ['Chat context', 'System RAM'] }, { name: 'Tools', icon: 'tool', sections: [] }, { name: 'Storage', icon: 'disk', sections: ['Storage'] }, { name: 'About', icon: 'info', sections: ['About', 'Update', 'Privacy'] }] as const;
const panelId = (name: typeof PANELS[number]['name']) => name.replaceAll(' ', '-');
export function SettingsScreen() {
    const prefs = useStore(s => s);
    const [shell, saveShell] = useShellState();
    const active = prefs.settingsSection === 'Engine' ? 'About' : prefs.settingsSection;
    const scrollRef = useRef<HTMLDivElement>(null);
    const [search, setSearch] = useState('');
    const fields: {
        section: string;
        label: string;
        hint: string;
        aliases?: string;
        advanced?: boolean;
        control: ReactNode;
    }[] = [
        { section: 'General', label: 'Language', hint: 'Choose the language used throughout Strata.', control: <Select translateLabels={false} ariaLabel={tr("Language")} value={prefs.language} options={[...LANGUAGES]} onChange={value => setLanguage(value as typeof prefs.language)}/> },
        { section: 'General', label: 'While an answer is being written', hint: 'What Enter does when you send a message while the assistant is still answering.', aliases: 'interrupt wait queue interject busy send after stop enter', control: <Select value={prefs.whileBusy} ariaLabel={tr("While an answer is being written")} options={[{ value: 'wait', label: 'Wait for the answer' }, { value: 'queue', label: 'Send after the answer' }, { value: 'interject', label: 'Send a live message' }]} onChange={value => setWhileBusy(value as typeof prefs.whileBusy)}/> },
        { section: 'General', label: 'Sound when work finishes', hint: 'Plays a short sound when an answer or task that took a while is finished, or when Strata is in the background.', aliases: 'audio chime done complete notification', control: <DoneSoundSetting /> },
        { section: 'General', label: 'Notify me when work finishes', hint: 'Shows a desktop notification when an answer or task is finished and Strata is in the background, so you can step away.', aliases: 'popup toast done complete finished notification background', control: <FinishNotifySetting /> },
        { section: 'General', label: 'Notify me when Strata needs an answer', hint: 'In Manual mode, shows a desktop notification when the assistant waits for your approval and Strata is in the background.', aliases: 'approval permission alert notification manual', control: <ApprovalNotifySetting /> },
        ...(shell?.tray ? [{ section: 'General', label: 'Minimise to tray', hint: 'Closing the window keeps Strata running in the tray, next to the clock. Choose Quit in the tray menu to stop it. Applies the next time Strata starts.', aliases: 'tray background close notification area', control: <TraySetting shell={shell} save={saveShell} /> }] : []),
        { section: 'General', label: 'Auto-run Strata at startup', hint: 'Starts Strata automatically when you sign in to your computer.', aliases: 'startup login boot launch automatically', control: <AutoStartSetting shell={shell} save={saveShell} /> },
        { section: 'General', label: 'Auto-load last used model', hint: 'Loads the model you used last automatically when Strata starts, if it is ready on disk.', aliases: 'startup model load automatic last used', control: <AutoLoadModelSetting /> },
        { section: 'General', label: 'Auto-generate short chat titles', hint: 'Uses the active model to name a new conversation with a short title after the first reply.', aliases: 'title chat name summary automatic generate', control: <AutoChatTitleSetting /> },
        { section: 'Update', label: 'Check for updates automatically', hint: 'Quietly checks once per day on startup whether a newer Strata release is available, without downloading anything.', aliases: 'auto update check release background version', control: <AutoUpdateCheckSetting /> },
        ...(shell?.desktop ? [{ section: 'General', label: 'App port', hint: 'The port Strata’s window and local address use. Leave it empty to let Strata choose (47831 when it is free). Applies the next time Strata starts.', aliases: 'network address 47831 localhost api', control: <PortSetting shell={shell} save={saveShell} /> }] : []),
        { section: 'General', label: 'Download source', hint: 'Where model files come from when Hugging Face and ModelScope hold the same file. Automatic measures both for a few seconds and takes the faster one. Every file is checked against the same SHA-256 whichever site it comes from. Applies to the next download.', aliases: 'modelscope hugging face huggingface mirror download china eu speed slow source', control: <DownloadSourceSetting /> },
        { section: 'General', label: 'Model server port', hint: 'The starting port local model servers use (default 18500). Leave empty for automatic; Strata avoids probing port 8080 so it does not conflict with other local apps such as Spring Boot. Applies the next time a model loads.', aliases: '8080 18500 spring boot port conflict engine model server localhost api', advanced: true, control: <ModelPortSetting /> },
        { section: 'General', label: 'Number quotes', hint: 'When one message quotes several passages, each gets a number and says who wrote it, so the assistant can tell them apart. Start a line with [1] or [2] to answer one of them.', aliases: 'quote quoting numbered reference passages', advanced: true, control: <NumberQuotesSetting /> },
        { section: 'General', label: 'Hide failed steps', hint: 'A step the assistant tried that did not work, such as a page that would not open, is left out of the conversation. The assistant still sees the error and can try again. A step that was refused, or that needs your answer, is always shown.', aliases: 'tool call failed error row cross red hide steps noise', advanced: true, control: <HideFailedToolsSetting /> },
        { section: 'General', label: 'Your rules', hint: 'Rules the assistant follows in every chat, for example "Answer in German" or "Keep answers short". New answers use them right away.', aliases: 'instructions system prompt agents.md custom global always', control: <UserRulesSetting /> },
        { section: 'General', label: 'Electricity price', hint: 'Price of one kilowatt-hour. The Monitor then shows what your graphics card has cost since Strata started. Leave it empty to hide the cost.', aliases: 'cost power energy kwh currency money', advanced: true, control: <ElectricityPrice /> },
        { section: 'Chat context', label: 'Summarize older messages', hint: 'How full a chat has to get before the assistant condenses its beginning to make room. Later keeps more of the conversation and leaves less room for one answer; the assistant picks the new number up on its next message.', aliases: 'compact compaction context window threshold summarize tokens history memory', control: <CompactionSetting /> },
        { section: 'Chat context', label: 'Spread prompt cache checkpoints', hint: 'Passes --prompt-cache-spread to local models so saved checkpoints thin out back through long conversations instead of clustering at the end. Uses the same RAM and cuts compaction re-read time on hybrid models. Applies the next time a model loads.', aliases: 'prompt cache spread compaction hybrid gyro prefill checkpoints memory', advanced: true, control: <PromptCacheSpreadSetting /> },
        { section: 'Chat context', label: 'Context Optimizer (experimental)', hint: 'Let a small local model select excerpts from older assistant messages and tool results when the coding assistant makes room. Off by default. Standard summarization takes over if the selection fails.', aliases: 'compaction context window history memory local model', advanced: true, control: <ContextOptimizerSetting /> },
        { section: 'System RAM', label: 'RAM to keep free (GiB) (experimental)', hint: 'Keep system RAM available when loading local models. Applies to all profiles the next time they load.', aliases: 'ram headroom free memory model weights cache keep reserve', control: <RamReserveSetting /> },
        { section: 'General', label: 'Helper time limit', hint: 'Stops a helper that keeps working longer than this. Off lets helpers run as long as they need.', aliases: 'helper subagent agent time limit timeout stop long running minutes hours', advanced: true, control: <HelperLimitSetting /> },
        { section: 'Helpers & subagents', label: 'Helpers at once', hint: 'How many helpers may work at the same time in one chat. Automatic lets the engine’s request slots decide; a lower number makes the extra helpers wait for their turn.', aliases: 'subagent helper concurrency limit parallel max count at once running several', advanced: true, control: <MaxHelpersSetting /> },
        { section: 'Helpers & subagents', label: 'Default helper model', hint: 'The model a helper starts on when no model is named. Automatic keeps the model of the current chat.', aliases: 'subagent helper default model choose which start on', advanced: true, control: <HelperModelSetting /> },
        { section: 'Helpers & subagents', label: 'Show helper progress', hint: 'Each helper shows its own to-do list, a progress bar and the percentage of work done.', aliases: 'subagent helper progress todo checklist percentage', control: <button className="st-toggle" role="switch" aria-checked={prefs.helperProgress} aria-label={tr("Show helper progress")} onClick={() => setHelperProgress(!prefs.helperProgress)}/> },
        { section: 'Helpers & subagents', label: 'Show helper speed', hint: 'Shows how many tokens per second a helper produces while it works.', aliases: 'subagent helper speed tokens per second tps ticker', control: <button className="st-toggle" role="switch" aria-checked={prefs.helperSpeed} aria-label={tr("Show helper speed")} onClick={() => setHelperSpeed(!prefs.helperSpeed)}/> },
        { section: 'Helpers & subagents', label: 'Helper health warnings', hint: 'Notes a helper that has shown no activity for five minutes, and one that has used a very large number of tokens.', aliases: 'subagent helper stuck stalled watchdog tokens warning', control: <button className="st-toggle" role="switch" aria-checked={prefs.helperHealth} aria-label={tr("Helper health warnings")} onClick={() => setHelperHealth(!prefs.helperHealth)}/> },
        { section: 'Helpers & subagents', label: 'Crew view', hint: 'Shows a compact list of helpers with their current work and status in the subagents popover and Monitor card.', aliases: 'subagent helper crew team overview compact list status', control: <button className="st-toggle" role="switch" aria-checked={prefs.crewView} aria-label={tr("Crew view")} onClick={() => setCrewView(!prefs.crewView)}/> },
        { section: 'General', label: 'New chats', hint: 'What every new conversation starts with: how much it may do on its own, how deeply it thinks, and how long one answer may be. A conversation you are already in keeps its own choice.', aliases: 'default mode permission bypass plan manual thinking reasoning effort budget tokens limit', control: <ChatDefaultsSetting /> },
        { section: 'Reading & focus', label: 'Font', hint: 'Choose an installed font for the interface and conversations.', control: <FontChoice /> },
        { section: 'General', label: 'Keyboard shortcuts', hint: 'Set the key combinations that feel natural to you.', aliases: 'command keys hotkeys', control: <Btn size="sm" onClick={() => setShortcuts(true)}>{tr("Edit shortcuts")}</Btn> },
        { section: 'Reading & focus', label: 'Appearance', hint: 'System follows your computer by default.', aliases: 'theme light dark system automatic', control: <Select value={prefs.theme} ariaLabel={tr("Appearance")} options={[{ value: 'light', label: 'Light' }, { value: 'dark', label: 'Dark' }, { value: 'system', label: 'System' }]} onChange={setTheme}/> },
        { section: 'Reading & focus', label: 'Reading size', hint: 'Conversation text size. Interface controls stay separate.', aliases: 'font text zoom', control: <label className="row"><input aria-label={tr("Reading text size")} type="range" className="st-slider" min={CONTENT_FONT_RANGE.min} max={CONTENT_FONT_RANGE.max} value={prefs.contentFontSize} onChange={e => setContentFontSize(Number(e.target.value))}/><output>{tr(prefs.contentFontSize)}{tr(" px")}</output></label> },
        { section: 'Reading & focus', label: 'Interface size', hint: 'Makes all text, buttons and menus in Strata larger or smaller.', aliases: 'zoom scale font text size bigger smaller 4k 90% 100% 110% 125% 150% 175% 200%', control: <Select value={String(prefs.uiScale)} ariaLabel={tr("Interface size")} options={UI_SCALES.map(v => ({ value: String(v), label: `${Math.round(v * 100)}%` }))} onChange={v => setUiScale(Number(v))}/> },
        { section: 'Reading & focus', label: 'Reply width', hint: 'How wide the text of an answer can be. Tables and code always use the whole width.', aliases: 'measure line length column wide narrow answer text', control: <Select value={prefs.replyWidth} ariaLabel={tr("Reply width")} options={[{ value: 'comfortable', label: 'Comfortable' }, { value: 'wide', label: 'Wide' }, { value: 'full', label: 'Full width' }]} onChange={setReplyWidth}/> },
        { section: 'Reading & focus', label: 'Show reply width in chats', hint: 'Shows a button in the chat toolbar that changes how wide an answer is, for that chat only. Leave it off to follow the Reply width setting.', aliases: 'measure line length column wide narrow answer text toolbar button per chat', control: <button className="st-toggle" role="switch" aria-checked={prefs.replyWidthToggle} aria-label={tr("Show reply width in chats")} onClick={() => setReplyWidthToggle(!prefs.replyWidthToggle)}/> },
        { section: 'Reading & focus', label: 'Readable work log', hint: 'Shows when each step began, groups repeated steps into one line and marks the slow ones.', aliases: 'work log time steps group slow duration activity trace readability', control: <button className="st-toggle" role="switch" aria-checked={prefs.readableWorkLog} aria-label={tr("Readable work log")} onClick={() => setReadableWorkLog(!prefs.readableWorkLog)}/> },
        { section: 'Reading & focus', label: 'Spacing', hint: 'Comfortable spacing by default.', aliases: 'density comfortable compact', control: <Select value={prefs.density} ariaLabel={tr("Interface spacing")} options={[{ value: 'comfortable', label: 'Comfortable' }, { value: 'compact', label: 'Compact' }]} onChange={setDensity}/> },
        { section: 'Reading & focus', label: 'Motion', hint: 'Reduced motion also disables smooth scrolling.', aliases: 'animation system full reduced', control: <Select value={prefs.motion} ariaLabel={tr("Motion")} options={[{ value: 'system', label: 'Follow system' }, { value: 'full', label: 'Full' }, { value: 'reduced', label: 'Reduced' }]} onChange={setMotion}/> },
        { section: 'Reading & focus', label: 'Transparency', hint: 'Translucent controls or solid surfaces. Text stays opaque.', aliases: 'blur glass liquid opaque translucent', control: <Select value={prefs.transparency} ariaLabel={tr("Transparency")} options={[{ value: 'translucent', label: 'Translucent' }, { value: 'opaque', label: 'Opaque' }]} onChange={setTransparency}/> },
        { section: 'Reading & focus', label: 'Focus reading', hint: 'Hides navigation in chat. Settings stays open above the conversation.', aliases: 'distraction quiet', control: <button className="st-toggle" role="switch" aria-checked={prefs.focus} aria-label={tr("Focus reading")} onClick={() => setFocus(!prefs.focus)}/> },
    ];
    function activate(name: typeof PANELS[number]['name']) {
        setSettingsSection(name);
        scrollRef.current?.scrollTo({ top: 0 });
    }
    const needle = search.trim().toLowerCase();
    const matchedFields = needle ? fields.filter(f => `${f.label} ${tr(f.label)} ${f.hint} ${tr(f.hint)} ${f.aliases ?? ''} ${f.section} ${tr(f.section)}`.toLowerCase().includes(needle)) : [];
    const matchedPanels = needle ? PANELS.filter(p => `${p.name} ${tr(p.name)}`.toLowerCase().includes(needle)) : [];
    return <div className="settings-layout">
    <nav className="settingsindex" role="tablist" aria-label={tr("Settings sections")} onKeyDown={e => {
            if (!['ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(e.key))
                return;
            e.preventDefault();
            const index = PANELS.findIndex(p => p.name === active);
            const next = e.key === 'Home' ? 0 : e.key === 'End' ? PANELS.length - 1 : (index + (['ArrowDown', 'ArrowRight'].includes(e.key) ? 1 : -1) + PANELS.length) % PANELS.length;
            activate(PANELS[next].name);
            document.getElementById(`settings-tab-${panelId(PANELS[next].name)}`)?.focus();
        }}>
      {tr(PANELS.map(panel => <button key={panel.name} role="tab" id={`settings-tab-${panelId(panel.name)}`} aria-controls={`settings-panel-${panelId(panel.name)}`} aria-selected={!needle && active === panel.name} tabIndex={active === panel.name ? 0 : -1} className="settingsindex__item" onClick={() => { setSearch(''); activate(panel.name); }}><Icon name={panel.icon as IconName} size={17}/>{tr(panel.name)}</button>))}
    </nav>
    <div className="settings-pane">
      <div className="settings-search-wrap">
        <div className="settings-search">
          <Icon name="search" size={16}/>
          <input className="st-input" type="search" aria-label={tr("Search settings")} placeholder={tr("Search settings…")} value={search} onChange={e => setSearch(e.target.value)}/>
          {tr(search ? <Btn size="sm" variant="ghost" onClick={() => setSearch('')}>{tr("Clear")}</Btn> : null)}
        </div>
      </div>
      <div className="settings-scroll" ref={scrollRef}>
      {tr(needle ? <div className="stack stack--lg settings-body">
        {tr(matchedPanels.length ? <section className="settings-section"><h2 className="h4" style={{ marginBottom: 10 }}>{tr("Sections")}</h2><div className="st-card settings-search-sections">{tr(matchedPanels.map(p => <Btn key={p.name} size="sm" variant="secondary" icon={p.icon as IconName} onClick={() => { setSearch(''); activate(p.name); }}>{tr(p.name)}</Btn>))}</div></section> : null)}
        {tr(matchedFields.length ? <section className="settings-section"><h2 className="h4" style={{ marginBottom: 10 }}>{tr("Matching settings")}</h2><div className="st-card st-card--flush">{tr(matchedFields.map(f => <Field key={`${f.section}:${f.label}`} label={tr(f.label)} hint={tr(f.hint)}>{tr(f.control)}</Field>))}</div></section> : null)}
        {tr(!matchedFields.length && !matchedPanels.length ? <p className="small muted settings-search-empty">{tr("No settings match your search.")}</p> : null)}
      </div> : PANELS.map(panel => <div key={panel.name} role="tabpanel" tabIndex={0} id={`settings-panel-${panelId(panel.name)}`} aria-labelledby={`settings-tab-${panelId(panel.name)}`} hidden={active !== panel.name}>
        {tr(panel.name === 'Models' ? <SettingsModels /> : panel.name === 'Tools' ? (active === panel.name ? <SettingsTools /> : null) : active === panel.name ? <div className="stack stack--lg settings-body">
          {tr(panel.sections.map(section => <section className="settings-section" key={section}>
            <h2 className="h3" style={{ marginBottom: 14 }}>{tr(section)}</h2>
            {tr(section === 'Privacy' ? <PrivacyNotes /> : <div className="st-card st-card--flush">
              {tr(section === 'About' ? <div className="settings-about-brand"><Brand variant="lockup" height={28}/><AboutVersions/></div> : null)}
              {tr(section === 'Storage' ? <SettingsStorage /> : null)}
              {tr(section === 'Update' ? <SettingsUpdates /> : null)}
              {tr(fields.filter(f => f.section === section && !f.advanced).map(f => <Field key={f.label} label={tr(f.label)} hint={tr(f.hint)}>{tr(f.control)}</Field>))}
            </div>)}
            {tr(section === 'Update' ? <details className="disclosure settings-engine-disclosure" style={{ marginTop: 12 }}><summary>{tr("Installed engines")} · {tr("Diagnostics")}</summary><div className="settings-engine-disclosure__body"><NativeOperations /></div></details> : null)}
            {tr(fields.some(f => f.section === section && f.advanced) ? <details className="disclosure" style={{ marginTop: 12 }}><summary>{tr("Advanced")}</summary><div className="st-card st-card--flush">{tr(fields.filter(f => f.section === section && f.advanced).map(f => <Field key={f.label} label={tr(f.label)} hint={tr(f.hint)}>{tr(f.control)}</Field>))}</div></details> : null)}
          </section>))}
        </div> : null)}
      </div>))}
      </div>
    </div>
  </div>;
}

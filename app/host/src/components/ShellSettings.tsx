import { useSettingsDraft } from '../lib/settings-drafts';
import { useSettingLoad } from './SettingLoad';
import { useEffect, useRef, useState } from 'react';
import { api } from '../lib/client';
import { useImeKeys } from '../lib/ime-keys';
import { tr } from '../lib/i18n';
import { askNotificationPermission, playDoneSound } from '../lib/attention';
import { setApprovalNotify, setAutoChatTitle, setAutoUpdateCheck, setDoneSound, setHideFailedTools, setInlineQuotes, setNumberQuotes, useStore } from '../lib/store';
import { Btn, Select } from './ui';

export type WindowDrawing = 'auto' | 'gpu' | 'cpu';

/** What the host says about the desktop shell (GET /api/shell): null in a browser or while it loads. */
export interface ShellState {
    desktop: boolean;
    tray: boolean;
    port: number;
    defaultPort: number;
    pinnedPort: number | null;
    minimizeToTray: boolean;
    minimize: boolean;
    menuBar: boolean;
    autoStart?: boolean;
    startMinimized?: boolean;
    windowDrawing?: WindowDrawing;
    windowDrawingFallback?: boolean;
    platform?: string;
    portNotice: { wanted: number; used: number; terminal?: boolean; reserved?: boolean } | null;
}

export type ShellPrefsPatch = { port?: number | null; tray?: boolean; minimize?: boolean; autoStart?: boolean; startMinimized?: boolean; windowDrawing?: WindowDrawing };

export function useShellState(): [ShellState | null, (patch: ShellPrefsPatch) => Promise<string | null>, React.ReactNode] {
    const { attempt, setFailed, error } = useSettingLoad();
    const [shell, setShell] = useState<ShellState | null>(null);
    useEffect(() => {
        let alive = true;
        api.get<ShellState>('/api/shell').then(s => { if (alive) setShell(s); }).catch(() => { if (alive) setFailed(true); });
        return () => { alive = false; };
    }, [attempt, setFailed]);
    // Responses contain the full shell. Serialize writes so a slow response cannot undo another control.
    const writes = useRef<Promise<string | null>>(Promise.resolve(null));
    const save = (patch: ShellPrefsPatch) => writes.current = writes.current.then(async () => {
        try { setShell(await api.post<ShellState>('/api/shell/prefs', patch)); return null; }
        catch (error) { return error instanceof Error ? error.message : 'The choice was not saved.'; }
    });
    return [shell, save, error];
}

/** The sound for finished work (#3586): off until switched on, with a button to hear it. */
export function DoneSoundSetting() {
    const on = useStore(s => s.doneSound);
    return <span className="row">
        <Btn size="sm" onClick={() => playDoneSound()}>{tr("Play sound")}</Btn>
        <button className="st-toggle" role="switch" aria-checked={on} aria-label={tr("Sound when work finishes")} onClick={() => setDoneSound(!on)}/>
    </span>;
}

/** A desktop notification when Manual mode waits for an approval (#3477). */
export function ApprovalNotifySetting({ desktop }: { desktop?: boolean }) {
    const on = useStore(s => s.approvalNotify);
    return <SaveSwitch label="Notify me when Strata needs an answer" on={on} save={async enabled => {
        if (enabled && !desktop) {
            await askNotificationPermission();
            if (typeof Notification === 'undefined' || Notification.permission !== 'granted')
                return 'Allow notifications in your browser first.';
        }
        setApprovalNotify(enabled);
        return null;
    }}/>;
}

function SaveSwitch({ label, on, save }: { label: string; on?: boolean; save: (next: boolean) => Promise<string | null> }) {
    const [status, setStatus] = useState<'idle' | 'saving' | 'saved'>('idle'), [error, setError] = useState('');
    const busy = status === 'saving';
    useSettingsDraft(false, busy, !!error);
    useEffect(() => {
        if (status !== 'saved') return;
        const timer = setTimeout(() => setStatus('idle'), 1800);
        return () => clearTimeout(timer);
    }, [status]);
    const toggle = async () => {
        if (busy || on === undefined) return;
        setStatus('saving'); setError('');
        try {
            const problem = await save(!on);
            setError(problem ?? ''); setStatus(problem ? 'idle' : 'saved');
        } catch (e) {
            setError(e instanceof Error ? e.message : 'The choice was not saved.');
            setStatus('idle');
        }
    };
    return <span className="settings-switch">
        <span className="xs muted" role="status">{status === 'idle' ? '' : tr(busy ? 'Saving…' : 'Saved')}</span>
        <button className="st-toggle" role="switch" aria-checked={!!on} disabled={on === undefined} aria-disabled={busy} aria-label={tr(label)} onClick={() => void toggle()}/>
        {error && <span className="small inline-error" role="alert">{tr(error)}</span>}
    </span>;
}

/** Settings > General > Number quotes (#5993): off by default; on, a message that quotes several passages numbers them. */
export function NumberQuotesSetting() {
    const on = useStore(s => s.numberQuotes);
    return <button className="st-toggle" role="switch" aria-checked={on} aria-label={tr("Number quotes")} onClick={() => setNumberQuotes(!on)}/>;
}

/** Settings > General > Inline quotes (#6334): off by default; on, Quote writes the passage and an arrow into the message box itself and the answer follows it. */
export function InlineQuotesSetting() {
    const on = useStore(s => s.inlineQuotes);
    return <button className="st-toggle" role="switch" aria-checked={on} aria-label={tr("Inline quotes")} onClick={() => setInlineQuotes(!on)}/>;
}

/** Settings > General > Hide failed steps (#7184): a failed tool call is not drawn in the conversation. Starts at features.ts HIDE_FAILED_TOOLS_BY_DEFAULT. */
export function HideFailedToolsSetting() {
    const on = useStore(s => s.hideFailedTools);
    return <button className="st-toggle" role="switch" aria-checked={on} aria-label={tr("Hide failed steps")} onClick={() => setHideFailedTools(!on)}/>;
}

/** Keep the app running in the tray when its window is closed (#3477). Desktop app on Windows and macOS only. */
export function TraySetting({ shell, save }: { shell: ShellState; save: (patch: { tray: boolean }) => Promise<string | null> }) {
    return <SaveSwitch label="Keep running when closed" on={shell.minimizeToTray} save={tray => save({ tray })}/>;
}

export function MinimizeSetting({ shell, save }: { shell: ShellState; save: (patch: { minimize: boolean }) => Promise<string | null> }) {
    return <SaveSwitch label={shell.menuBar ? 'Minimize to menu bar' : 'Minimize to tray'} on={shell.minimize} save={minimize => save({ minimize })}/>;
}

/** Start Strata automatically when logging in (opt-in, off by default). */
export function AutoStartSetting({ shell, save }: { shell: ShellState | null; save: (patch: { autoStart: boolean }) => Promise<string | null> }) {
    return <SaveSwitch label="Auto-run Strata at startup" on={shell ? !!shell.autoStart : undefined} save={autoStart => save({ autoStart })}/>;
}

/** Start Strata minimized to taskbar or tray on launch (#12318). */
export function StartMinimizedSetting({ shell, save }: { shell: ShellState | null; save: (patch: { startMinimized: boolean }) => Promise<string | null> }) {
    return <SaveSwitch label="Start minimized" on={shell ? !!shell.startMinimized : undefined} save={startMinimized => save({ startMinimized })}/>;
}

/** Check for updates once per day on startup without downloading anything (opt-in, off by default). */
export function AutoUpdateCheckSetting() {
    const on = useStore(s => s.autoUpdateCheck);
    return <button className="st-toggle" role="switch" aria-checked={on} aria-label={tr("Check for updates automatically")} onClick={() => setAutoUpdateCheck(!on)}/>;
}

/** Load the last ready model automatically when Strata starts (opt-in, off by default). */
export function AutoLoadModelSetting() {
    const [enabled, setEnabled] = useState<boolean>();
    const { attempt, setFailed, error } = useSettingLoad();
    useEffect(() => {
        let alive = true;
        api.get<{ enabled: boolean }>('/api/native/auto-load').then(r => { if (alive) setEnabled(r.enabled === true); })
            .catch(() => { if (alive) setFailed(true); });
        return () => { alive = false; };
    }, [attempt, setFailed]);
    if (error) return error;
    return <SaveSwitch label="Auto-load last used model" on={enabled} save={async next => {
        const result = await api.post<{ enabled: boolean }>('/api/native/auto-load', { enabled: next });
        setEnabled(result.enabled);
        return null;
    }}/>;
}

/** The goal engine, off by default. The host reads it when it starts. Null: an older host, or STRATA_GOAL_ENGINE decides, then Settings has no row for it. */
export interface GoalEngine { on: boolean; running: boolean; fixed: boolean }
export function useGoalEngine(): [GoalEngine | null, (engine: GoalEngine) => void] {
    const [engine, setEngine] = useState<GoalEngine | null>(null);
    useEffect(() => { let alive = true; api.get<GoalEngine>('/api/agent/goal-engine').then(e => { if (alive) setEngine(e && !e.fixed ? e : null); }).catch(() => { /* an older host */ }); return () => { alive = false; }; }, []);
    return [engine, setEngine];
}
export function GoalEngineSetting({ engine, set }: { engine: GoalEngine; set: (engine: GoalEngine) => void }) {
    return <span className="stack stack--sm">
        <SaveSwitch label="Continuous goals" on={engine.on} save={async on => { set(await api.post<GoalEngine>('/api/agent/goal-engine', { on })); return null; }}/>
        <span className="xs muted" role="status">{engine.on !== engine.running && tr('Saved for next launch')}</span>
    </span>;
}

/** Goals while nobody is there. Empty without the goal engine: then Settings has no row for them. `awake` only where the app can ask the system for it. */
export interface GoalNight { goOn?: boolean; awake?: boolean }
export function useGoalNight(): [GoalNight, (night: GoalNight) => void] {
    const [night, setNight] = useState<GoalNight>({});
    useEffect(() => { let alive = true; api.get<GoalNight>('/api/agent/goals-night').then(n => { if (alive) setNight(n); }).catch(() => { /* an older host */ }); return () => { alive = false; }; }, []);
    return [night, setNight];
}
export function GoalNightSetting({ label, name, night, set }: { label: string; name: keyof GoalNight; night: GoalNight; set: (night: GoalNight) => void }) {
    return <SaveSwitch label={label} on={night[name]} save={async next => { set(await api.post<GoalNight>('/api/agent/goals-night', { [name]: next })); return null; }}/>;
}

/** Replace the provisional first-message chat title with a short LLM-generated title (opt-in, off by default). */
export function AutoChatTitleSetting() {
    const on = useStore(s => s.autoChatTitle);
    return <button className="st-toggle" role="switch" aria-checked={on} aria-label={tr("Auto-generate short chat titles")} onClick={() => setAutoChatTitle(!on)}/>;
}

/** How the desktop window is drawn (#11733, #7254): Automatic, Graphics card, or Processor. Applies the next time Strata starts. */
export function WindowDrawingSetting({ shell, save }: { shell: ShellState; save: (patch: { windowDrawing: WindowDrawing }) => Promise<string | null> }) {
    return <span className="stack">
        <Select
            ariaLabel={tr("Window drawing")}
            value={shell.windowDrawing ?? 'auto'}
            options={[
                { value: 'auto', label: 'Automatic' },
                { value: 'gpu', label: 'Graphics card' },
                { value: 'cpu', label: 'Processor' },
            ]}
            onChange={value => void save({ windowDrawing: value as WindowDrawing })}
        />
        {shell.windowDrawingFallback ? <span className="xs muted" role="status">{tr("Switched to processor drawing automatically after a display error. Choose a mode above to try again.")}</span> : null}
    </span>;
}

/** The port the app's window and local address use (#3402). Empty lets Strata choose; the choice applies the next time Strata starts. */
export function PortSetting({ shell, save }: { shell: ShellState; save: (patch: { port: number | null }) => Promise<string | null> }) {
    const saved = shell.pinnedPort ? String(shell.pinnedPort) : '';
    const [text, setText] = useState(saved), [problem, setProblem] = useState(''), ime = useImeKeys();
    const [busy, setBusy] = useState(false), [notice, setNotice] = useState(false);
    useSettingsDraft(saved !== text, busy, !!problem);
    useEffect(() => setText(saved), [saved]);
    const commit = async () => {
        if (busy || text === saved) return;
        const port = text === '' ? null : Number(text);
        if (port !== null && (!Number.isInteger(port) || port < 1024 || port > 65535)) {
            setProblem(tr("Choose a port between 1024 and 65535, or leave it empty.")); return;
        }
        setBusy(true);
        const error = await save({ port });
        setBusy(false); setProblem(error ?? ''); setNotice(!error);
    };
    return <span className="stack stack--sm">
        <span className="row">
            <input className="st-input" inputMode="numeric" size={9} aria-label={tr("Port (empty = automatic)")} placeholder={tr('Automatic')} value={text}
                readOnly={busy} onChange={e => { setText(e.target.value.replace(/[^0-9]/g, '').slice(0, 5)); setNotice(false); setProblem(''); }}
                {...ime.events} onKeyDown={e => { if (ime.owns(e)) return; if (e.key === 'Enter') void commit(); }}/>
            <Btn size="sm" disabled={text === saved || busy} onClick={() => void commit()}>{tr(busy ? 'Saving…' : 'Save')}</Btn>
        </span>
        <span className="xs muted" role="status">{tr("Using port {0} now.", [shell.port])} {notice && tr('Saved for next launch')}</span>
        {problem ? <span className="xs inline-error" role="alert">{tr(problem)}</span> : null}
    </span>;
}

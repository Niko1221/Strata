import { useEffect, useState } from 'react';
import { api } from '../lib/client';
import { useImeKeys } from '../lib/ime-keys';
import { tr } from '../lib/i18n';
import { askNotificationPermission, playDoneSound } from '../lib/attention';
import { setApprovalNotify, setAutoChatTitle, setAutoUpdateCheck, setDoneSound, setHideFailedTools, setNumberQuotes, useStore } from '../lib/store';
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
    autoStart?: boolean;
    windowDrawing?: WindowDrawing;
    windowDrawingFallback?: boolean;
    platform?: string;
    portNotice: { wanted: number; used: number; terminal?: boolean; reserved?: boolean } | null;
}

export type ShellPrefsPatch = { port?: number | null; tray?: boolean; autoStart?: boolean; windowDrawing?: WindowDrawing };

export function useShellState(): [ShellState | null, (patch: ShellPrefsPatch) => Promise<string | null>] {
    const [shell, setShell] = useState<ShellState | null>(null);
    useEffect(() => {
        let alive = true;
        api.get<ShellState>('/api/shell').then(s => { if (alive) setShell(s); }).catch(() => undefined);
        return () => { alive = false; };
    }, []);
    const save = async (patch: ShellPrefsPatch) => {
        try { setShell(await api.post<ShellState>('/api/shell/prefs', patch)); return null; }
        catch (error) { return error instanceof Error ? error.message : 'The choice was not saved.'; }
    };
    return [shell, save];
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
export function ApprovalNotifySetting() {
    const on = useStore(s => s.approvalNotify);
    return <button className="st-toggle" role="switch" aria-checked={on} aria-label={tr("Notify me when Strata needs an answer")}
        onClick={() => { if (!on) void askNotificationPermission(); setApprovalNotify(!on); }}/>;
}

/** Settings > General > Number quotes (#5993): off by default; on, a message that quotes several passages numbers them. */
export function NumberQuotesSetting() {
    const on = useStore(s => s.numberQuotes);
    return <button className="st-toggle" role="switch" aria-checked={on} aria-label={tr("Number quotes")} onClick={() => setNumberQuotes(!on)}/>;
}

/** Settings > General > Hide failed steps (#7184): a failed tool call is not drawn in the conversation. Starts at features.ts HIDE_FAILED_TOOLS_BY_DEFAULT. */
export function HideFailedToolsSetting() {
    const on = useStore(s => s.hideFailedTools);
    return <button className="st-toggle" role="switch" aria-checked={on} aria-label={tr("Hide failed steps")} onClick={() => setHideFailedTools(!on)}/>;
}

/** Keep the app running in the tray when its window is closed (#3477). Desktop app on Windows and macOS only. */
export function TraySetting({ shell, save }: { shell: ShellState; save: (patch: { tray: boolean }) => Promise<string | null> }) {
    return <button className="st-toggle" role="switch" aria-checked={shell.minimizeToTray} aria-label={tr("Minimise to tray")} onClick={() => void save({ tray: !shell.minimizeToTray })}/>;
}

/** Start Strata automatically when logging in (opt-in, off by default). */
export function AutoStartSetting({ shell, save }: { shell: ShellState | null; save: (patch: { autoStart: boolean }) => Promise<string | null> }) {
    const on = shell?.autoStart === true;
    return <button className="st-toggle" role="switch" aria-checked={on} disabled={!shell} aria-label={tr("Auto-run Strata at startup")} onClick={() => void save({ autoStart: !on })}/>;
}

/** Check for updates once per day on startup without downloading anything (opt-in, off by default). */
export function AutoUpdateCheckSetting() {
    const on = useStore(s => s.autoUpdateCheck);
    return <button className="st-toggle" role="switch" aria-checked={on} aria-label={tr("Check for updates automatically")} onClick={() => setAutoUpdateCheck(!on)}/>;
}

/** Load the last ready model automatically when Strata starts (opt-in, off by default). */
export function AutoLoadModelSetting() {
    const [enabled, setEnabled] = useState<boolean | null>(null);
    useEffect(() => {
        let alive = true;
        api.get<{ enabled: boolean }>('/api/native/auto-load').then(r => { if (alive) setEnabled(r.enabled === true); }).catch(() => { if (alive) setEnabled(false); });
        return () => { alive = false; };
    }, []);
    const on = enabled === true;
    return <button className="st-toggle" role="switch" aria-checked={on} disabled={enabled === null} aria-label={tr("Auto-load last used model")} onClick={() => {
        const next = !on;
        setEnabled(next);
        void api.post<{ enabled: boolean }>('/api/native/auto-load', { enabled: next }).then(r => setEnabled(r.enabled === true)).catch(() => setEnabled(on));
    }}/>;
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
    const [text, setText] = useState(shell.pinnedPort ? String(shell.pinnedPort) : ''), [problem, setProblem] = useState(''), ime = useImeKeys();
    useEffect(() => { setText(shell.pinnedPort ? String(shell.pinnedPort) : ''); }, [shell.pinnedPort]);
    const commit = async () => {
        const trimmed = text.trim();
        if (trimmed === (shell.pinnedPort ? String(shell.pinnedPort) : '')) { setProblem(''); return; }
        if (trimmed === '') { setProblem((await save({ port: null })) ?? ''); return; }
        const value = Number(trimmed);
        if (!Number.isInteger(value) || value < 1024 || value > 65535) { setProblem(tr("Choose a port between 1024 and 65535, or leave it empty.")); return; }
        setProblem((await save({ port: value })) ?? '');
    };
    return <span className="stack">
        <span className="row">
            <input className="st-input" inputMode="numeric" size={7} aria-label={tr("Port (empty = automatic)")} placeholder={String(shell.defaultPort)} value={text}
                onChange={e => setText(e.target.value.replace(/[^0-9]/g, '').slice(0, 5))} onBlur={() => void commit()} {...ime.events} onKeyDown={e => { if (ime.owns(e)) return; if (e.key === 'Enter') void commit(); }}/>
        </span>
        <span className="xs muted">{tr("Using port {0} now.", [shell.port])}</span>
        {problem ? <span className="xs" role="alert">{problem}</span> : null}
    </span>;
}

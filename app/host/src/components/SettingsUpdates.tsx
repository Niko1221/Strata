import { localeTag, tr } from '../lib/i18n';
import { useEffect, useRef, useState } from 'react';
import { Btn, Icon } from './ui';
import { api } from '../lib/client';
import { useStore } from '../lib/store';
import type { SoftwareUpdate, UpdateCheckResult } from '../lib/types';
import { refreshNative, useNative } from '../lib/native';
import { NativeProgress } from './NativeProgress';
import { navigate } from '../lib/router';
import { currentUpdateFailure, jobErrorText, pendingEngineNotice, updateFinishedAfter } from '../lib/native-job-diagnostics';
import { appVersionLabel, releaseVersionBadge } from '../lib/app-version';
import { fetchUpdateCheck, publishUpdateCheck, useInstalledVersions, useLastUpdateCheck } from '../lib/update-check';
import { openUpdateReview } from '../lib/start-update';
import { shownEngineVersion } from '../lib/engine-version';
/** A check from an earlier day shows its date too, because the result is kept between visits. */
function checkedLabel(at: string) {
    const when = new Date(at), sameDay = when.toDateString() === new Date().toDateString();
    return sameDay ? when.toLocaleTimeString(localeTag(), { hour: '2-digit', minute: '2-digit' }) : when.toLocaleString(localeTag(), { dateStyle: 'medium', timeStyle: 'short' });
}
/** Installed versions are real host values. Installation needs a host updater. */
export function SettingsUpdates() {
    const native = useNative();
    const appVersion = releaseVersionBadge(appVersionLabel(useStore(s => s.setup?.app.version), native?.version));
    const engineVersion = useStore(s => s.engine?.engine.version);
    const [checking, setChecking] = useState(false);
    // Opening Settings shows the last check kept on this computer. The network is touched only when "Check for updates" is pressed.
    const versions = useInstalledVersions();
    const last = useLastUpdateCheck(versions);
    const [fresh, setFresh] = useState<UpdateCheckResult | null>(null);
    const [error, setError] = useState('');
    const request = useRef<AbortController | null>(null);
    useEffect(() => () => request.current?.abort(), []);
    const active = native?.jobs.find(j => j.state === 'running');
    const result = checking || error ? null : (fresh ?? last);
    // An update that finished after the check shown makes it out of date: check again, once per update (lane 3 finding 6, 11-09).
    const finished = updateFinishedAfter(native?.jobs ?? [], result?.checkedAt), rechecked = useRef('');
    useEffect(() => {
        if (finished && !checking && rechecked.current !== finished) { rechecked.current = finished; void check(); }
    }, [finished, checking]);
    async function check() {
        request.current?.abort();
        const controller = new AbortController();
        request.current = controller;
        setChecking(true);
        setError('');
        setFresh(null);
        try {
            const data = await fetchUpdateCheck(controller.signal);
            if (!controller.signal.aborted) {
                setFresh(data);
                publishUpdateCheck(data, versions);
            }
        }
        catch (e) {
            if (!controller.signal.aborted)
                setError(e instanceof Error ? e.message : 'Could not check for updates.');
        }
        finally {
            if (!controller.signal.aborted)
                setChecking(false);
        }
    }
    function versionRow(name: string, version: string | undefined, update?: SoftwareUpdate) {
        const labels: Record<SoftwareUpdate['status'], string> = { available: 'Update available', current: 'Up to date', unavailable: 'Check unavailable', error: 'Check failed', 'no-releases': 'No release yet' };
        const available = !checking && update?.status === 'available';
        const needsModel = name === 'Engine' && !native?.installed?.models.length && !native?.capabilities.componentUpdates;
        const reason = name === 'Strata' ? '' : active ? tr('Wait for the current model operation to finish.')
            : needsModel ? tr('Install a model before updating this engine.') : '';
        const status = checking ? 'Checking…' : update ? labels[update.status]
            : !version ? 'Version unavailable' : version === 'Not installed' ? 'Not installed' : 'Installed';
        const action = tr(name === 'Strata' ? 'Review update' : 'Manage engines');
        return <div className="settings-version" data-update={update?.status}>
          <Icon name={name === 'Strata' ? 'layers' : 'engine'} size={20}/>
          <span>
            <strong>{tr(name)} {version && version !== 'Not installed' && version}</strong>
            {!checking && update && <small className="settings-version__message">{tr(update.message)}</small>}
            {available && native?.available && reason && <small>{reason}</small>}
            {!checking && name === 'Strata' && update?.installPathWarning && <small className="settings-version__message" role="status">{update.installPathWarning}</small>}
            {!checking && update?.details && <details className="native-settings-diagnostic"><summary className="small">{tr('Details')}</summary><p className="small muted">{update.details}</p></details>}
          </span>
          {available && native?.available && (name !== 'Strata' || update?.review) ?
            <Btn size="sm" variant="primary" disabled={!!reason}
              onClick={() => name === 'Strata' ? openUpdateReview() : navigate('models', undefined, {view:'engines'})}>{action}</Btn>
            : available && update?.releaseUrl ?
              <a className="st-btn st-btn--secondary st-btn--sm" href={update.releaseUrl} target="_blank" rel="noreferrer" title={tr('Open the release page to update this installation')}>
                {tr('Open release page')}<Icon name="link" size={15}/>
              </a>
            : <span className="settings-version__label">{update?.status === 'current' && <Icon name="check" size={15}/>}{tr(status)}</span>}
        </div>;
    }
    const modelEngines = native?.engine?.shapes?.map(s => s.version ? `${s.shape} ${s.version}` : s.shape).join(' · ');
    const failure = currentUpdateFailure(native?.jobs ?? [], result);
    const pendingEngineAfterControl = pendingEngineNotice(native?.jobs ?? [], result);
    const rawFailureText = failure ? jobErrorText(failure, native?.jobs ?? []) : '';
    const failureText = /^A model is running, so nothing was changed\. Unload the model in Models, then press Update (?:Strata|engine) in Settings\.$/.test(rawFailureText)
        ? 'A model is running. Unload it in Models first, then try again.'
        : rawFailureText;
    return <>
    <div className="settings-versions" aria-busy={checking} data-settings-target="updates">
      {versionRow('Strata', appVersion, result?.strata)}
      {versionRow('Engine', native?.available ? (native.installed?.engine?.version ?? (modelEngines || 'Not installed')) : shownEngineVersion(native, engineVersion), result?.engine)}
      <div className="settings-update-actions">
        <Btn size="sm" icon="refresh" aria-disabled={checking} onClick={() => { if (!checking) void check(); }}>
          {tr(checking ? 'Checking…' : error || result?.strata.status === 'error' || result?.engine.status === 'error' ? 'Try again' : result ? 'Check again' : 'Check for updates')}
        </Btn>
        <div className="settings-update-inline" role="status" aria-atomic="true">
          {checking ? tr('Checking for new versions…') : error ? <span className="inline-error">{tr(error)}</span> : result ?
            <><span className="sr-only">{tr(result.strata.message)} {tr(result.engine.message)} </span>{tr('Checked at ')}{checkedLabel(result.checkedAt)}</> : null}
        </div>
      </div>
      {tr(pendingEngineAfterControl && !active ? <div role="status" className="settings-update-notice"><Icon name="info" size={14}/><span>{tr('Control updated. Engine update is still pending — install it in Models → Engines to finish.')}</span><Btn size="sm" variant="ghost" onClick={() => navigate('models', undefined, { view: 'engines' })}>{tr('Manage engines')}</Btn><Btn size="sm" variant="ghost" onClick={() => void api.post(`/api/native/operations/${pendingEngineAfterControl.id}/dismiss`, {}).then(() => refreshNative(true)).catch(() => undefined)}>{tr('Dismiss')}</Btn></div> : null)}
      {tr(failure ? <div role="alert" key={failure.id} className="settings-update-notice"><Icon name="info" size={14}/><span>{tr(failureText)}</span><Btn size="sm" variant="ghost" onClick={() => void api.post(`/api/native/operations/${failure.id}/dismiss`, {}).then(() => refreshNative(true)).catch(() => undefined)}>{tr('Dismiss')}</Btn></div> : null)}
    </div>
    {tr(active ? <NativeProgress job={active}/> : null)}
  </>;
}

/** "Strata 0.2.43 · Engine 0.1.74 · Harness 0.2.1": the app's own version first, the engine and harness beside it (About). */
export function AboutVersions() {
    const native = useNative();
    const app = releaseVersionBadge(appVersionLabel(useStore(s => s.setup?.app.version), native?.version));
    const engineVersion = useStore(s => s.engine?.engine.version);
    const engine = shownEngineVersion(native, engineVersion);
    type AgentInfo = {
        harness?: { version?: string | null, release?: string },
        sessionHealth?: { ok: boolean },
        pendingSessionMaintenance?: number | null,
    };
    const [agent, setAgent] = useState<AgentInfo>();
    useEffect(() => {
        let alive = true;
        let timer: ReturnType<typeof setTimeout> | undefined;
        const refresh = () => api.get<AgentInfo>('/api/agent/status').then(result => {
            if (!alive) return;
            setAgent(result);
            if (result.pendingSessionMaintenance && result.sessionHealth?.ok) timer = setTimeout(refresh, 15000);
        }).catch(() => undefined);
        void refresh();
        return () => { alive = false; clearTimeout(timer); };
    }, []);
    const harnessVersion = agent?.harness?.release ?? agent?.harness?.version;
    const unavailable = agent?.sessionHealth?.ok === false || agent?.pendingSessionMaintenance === null;
    return <>
        <p className="settings-about-version"><strong>{tr("Strata")} {app ?? ''}</strong>{engine ? <span className="muted"> · {tr("Engine")} {engine}</span> : null}{harnessVersion ? <span className="muted"> · {agent?.harness?.release ? 'Strata Harness' : tr("Harness")} {harnessVersion}</span> : null}</p>
        {unavailable ? <p className="inline-error" role="status">{tr('Strata could not verify saved agent data. Keep your profile intact and restart Strata. You can still chat without tools.')}</p>
            : agent?.pendingSessionMaintenance ? <p className="small muted" role="status">{tr('Some agent sessions are waiting to sync or finish cleanup. Strata will retry automatically.')}</p> : null}
    </>;
}

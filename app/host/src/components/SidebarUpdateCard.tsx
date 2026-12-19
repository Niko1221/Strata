import { useEffect, useRef, useState, type CSSProperties } from 'react';
import { tr } from '../lib/i18n';
import { api } from '../lib/client';
import { useNative } from '../lib/native';
import { startSeamlessUpdate } from '../lib/start-update';
import { resumeAfterUpdate } from '../lib/agent-pause';
import { fetchUpdateCheck, publishUpdateCheck, useInstalledVersions, useLastUpdateCheck, useStrataUpdateWaiting } from '../lib/update-check';
import { pushToast } from '../lib/store';
import { plainFailureText } from '../lib/plain-errors';
import { Btn, Dialog, Icon } from './ui';

/**
 * Minimal update button in the left sidebar footer with explicit confirmation.
 *
 * Shows a clean icon + text button when an update is waiting (`Update available`). Confirming
 * starts downloading in the background while the loaded model and open chat continue normally; once
 * ready, the host snapshots the loaded model configuration, pauses agents, unloads the model,
 * installs the update, restarts Strata, and restores the exact model configuration and open
 * chat/window.
 */
export function SidebarUpdateCard({ collapsed }: { collapsed: boolean }) {
  const [paused, setPaused] = useState(false);
  const [pausing, setPausing] = useState(false);
  const [starting, setStarting] = useState(false);
  const [confirmOpen, setConfirmOpen] = useState(false);
  const startingRef = useRef(false);
  const watchedJobId = useRef<string | null>(null);
  const updateWaiting = useStrataUpdateWaiting();
  const installedVersions = useInstalledVersions();
  const lastCheck = useLastUpdateCheck(installedVersions);
  const hasRelevantJobs = useNative(n => !!n?.jobs?.some(j => j.kind === 'update-strata' || j.id === watchedJobId.current));
  const appUpdateOffer = useNative(n => n?.engine?.updateAvailable?.app ?? '');
  const native = useNative(n => (hasRelevantJobs ? n : null));

  useEffect(() => {
    let alive = true;
    api.get<{ paused?: boolean }>('/api/agent/status').then(s => { if (alive) setPaused(s.paused === true); }, () => { /* keep default */ });
    const changed = (e: Event) => setPaused((e as CustomEvent<boolean>).detail === true);
    window.addEventListener('strata:agents-paused', changed);
    return () => { alive = false; window.removeEventListener('strata:agents-paused', changed); };
  }, []);

  const runningJob = native?.jobs?.find(j => j.kind === 'update-strata' && j.state === 'running') ?? null;

  const runningJobId = runningJob?.id;
  useEffect(() => {
    if (runningJobId || !updateWaiting) setConfirmOpen(false);
  }, [runningJobId, updateWaiting]);

  // An update started from Settings is followed here too: its end (reload, toast with the reason) is handled by the effect below.
  useEffect(() => {
    if (runningJob && !watchedJobId.current) watchedJobId.current = runningJob.id;
  }, [runningJob?.id]);

  useEffect(() => {
    const id = watchedJobId.current;
    if (!id || !native?.jobs) return;
    const job = native.jobs.find(j => j.id === id);
    if (!job || job.state === 'running') return;
    watchedJobId.current = null;
    if (job.state === 'done') {
      void fetchUpdateCheck().then(res => publishUpdateCheck(res, installedVersions)).catch(() => undefined);
      // The host stores what the job returned ({ summary, result }) as job.result, so the flag sits one level down; it was only read at the top, and the page never reloaded onto the new Control.
      if (job.result?.reloadWindow === true || job.result?.result?.reloadWindow === true) {
        window.location.reload();
        return;
      }
      if (job.summary) pushToast('success', job.summary);
    } else if (job.state === 'error' && job.error) {
      pushToast('error', plainFailureText(job.error).message);
    }
  }, [native?.jobs, installedVersions]);

  if (!paused && !updateWaiting && !runningJob && !starting) return null;

  const busy = starting || !!runningJob;
  const pct = typeof runningJob?.result?.install?.download?.percent === 'number'
    ? Math.max(0, Math.min(100, Math.round(runningJob.result.install.download.percent)))
    : null;
  const applying = runningJob?.step === 'applying' || /pausing|applying|reloading|restart/i.test(runningJob?.summary ?? '');

  const startUpdate = async () => {
    if (busy || startingRef.current) return;
    startingRef.current = true;
    setConfirmOpen(false);
    setStarting(true);
    try {
      const job = await startSeamlessUpdate();
      if (job?.id) watchedJobId.current = job.id;
    } catch (err) {
      pushToast('error', plainFailureText(err instanceof Error ? err.message : String(err)).message);
    } finally {
      startingRef.current = false;
      setStarting(false);
    }
  };

  const closeConfirm = () => setConfirmOpen(false);

  const handleResume = async () => {
    setPausing(true);
    try {
      if (paused) { if (await resumeAfterUpdate()) setPaused(false); }
    } finally {
      setPausing(false);
    }
  };

  const isResumeOnly = paused && !busy && !updateWaiting;
  const rawNextVersion = !isResumeOnly
    ? (lastCheck?.strata?.status === 'available' ? lastCheck.strata.latestVersion : null) ?? (appUpdateOffer || null)
    : null;
  const versionBadge = rawNextVersion ? `v${String(rawNextVersion).replace(/^v/i, '')}` : null;
  const label = busy
    ? (applying ? tr('Applying update…') : tr('Downloading…'))
    : tr(isResumeOnly ? 'Resume agents' : 'Update available');
  const title = isResumeOnly
    ? tr('Let the paused agents work again')
    : (busy && pct !== null ? `${label} ${pct}%` : versionBadge ? `${label} (${versionBadge})` : label);
  const progressStyle = busy && pct !== null ? ({ '--update-scale': (pct / 100).toFixed(3) } as CSSProperties) : undefined;

  return (
    <>
      <button
        type="button"
        className={collapsed ? 'navitem nav-update-btn nav-update-btn--rail' : 'navitem nav-update-btn'}
        data-loading={busy || undefined}
        data-paused={isResumeOnly || undefined}
        style={progressStyle}
        disabled={busy || pausing}
        aria-busy={busy || pausing || undefined}
        title={title}
        aria-label={collapsed ? title : undefined}
        aria-haspopup={isResumeOnly ? undefined : 'dialog'}
        onClick={isResumeOnly ? () => void handleResume() : () => setConfirmOpen(true)}
      >
        <span className="nav-update-btn__icon" aria-hidden="true">
          <Icon name={busy || isResumeOnly ? 'refresh' : 'download'} size={collapsed ? 17 : 14} className={busy ? 'nav-update-btn__spin' : 'nav-update-btn__glyph'}/>
          {collapsed && !busy ? <span className="nav-update-btn__dot"/> : null}
        </span>
        {collapsed ? null : <span className="nav-update-btn__label">{label}</span>}
        {!collapsed && busy && pct !== null && !applying ? (
          <span className="nav-update-btn__pct">{pct}%</span>
        ) : !collapsed && !busy ? (
          <span className="nav-update-btn__meta" aria-hidden="true">
            {versionBadge ? <span className="nav-update-btn__ver">{versionBadge}</span> : null}
            <Icon name="chevron" size={12} className="nav-update-btn__arrow"/>
          </span>
        ) : null}
      </button>
      <Dialog
        open={confirmOpen && updateWaiting && !busy}
        compact
        title={tr('Update Strata?')}
        onClose={closeConfirm}
        actions={(
          <>
            <Btn onClick={closeConfirm}>{tr('Cancel')}</Btn>
            <Btn variant="primary" disabled={busy} onClick={() => void startUpdate()}>{tr('Update')}</Btn>
          </>
        )}
      >
        <p>{tr('Strata downloads the update, stops the loaded model if there is one, installs the update and restarts. Your models, chats and settings are kept, and the model is loaded again afterwards.')}</p>
      </Dialog>
    </>
  );
}

import { useEffect, useRef, useState } from 'react';
import { api } from '../lib/client';
import { bytesLabel, isActive, useDownloads } from '../lib/files';
import { tr } from '../lib/i18n';
import { useNative } from '../lib/native';
import { liveChatIds, pushToast, useStore } from '../lib/store';
import { startSeamlessUpdate } from '../lib/start-update';
import { fetchUpdateCheck, publishUpdateCheck, useInstalledVersions, useLastUpdateCheck } from '../lib/update-check';
import type { UpdateCheckResult } from '../lib/types';
import { Btn, Dialog, Icon } from './ui';
import '../styles/update-review.css';

type Stage = {
  id?: string; state: 'none' | 'downloading' | 'waiting' | 'ready' | 'applying' | 'error';
  error?: string; percent?: number; idle?: boolean;
};
const message = (e: unknown) => e instanceof Error ? e.message : String(e);

/** Mounted above Settings so leaving the dialog keeps an idle update scheduled. */
export function AppUpdateReview() {
  const versions = useInstalledVersions();
  const cached = useLastUpdateCheck(versions);
  const [check, setCheck] = useState<UpdateCheckResult>();
  const [stage, setStage] = useState<Stage>({ state: 'none' });
  const [open, setOpen] = useState(false);
  const [checking, setChecking] = useState(false);
  const [error, setError] = useState('');
  const [sending, setSending] = useState(false);
  const attempt = useRef(0);
  const running = useNative(s => s?.jobs.some(j => j.state === 'running'));
  const models = useNative(s => s?.instances.map(i => i.label || i.model).join(', '));
  const live = useStore(s => s.liveChats > 0);
  const requests = useStore(s => s.serving?.requests?.some(r => r.state === 'queued' || r.state === 'generating'));
  const downloads = useDownloads().items.some(isActive);
  const [blocker, setBlocker] = useState('');
  const busy = live || downloads || requests || running || !!blocker;
  const scheduled = !!stage.id && stage.state !== 'error';

  useEffect(() => {
    if (!open || scheduled) return;
    let alive = true;
    let timer: ReturnType<typeof setTimeout>;
    const poll = async () => {
      try {
        const { reason } = await api.get<{ reason: string }>('/api/updates/blocker');
        if (alive) setBlocker(reason);
      } catch { if (alive) setBlocker('Could not confirm idle status.'); }
      if (alive) timer = setTimeout(poll, 5000);
    };
    void poll();
    return () => { alive = false; clearTimeout(timer); };
  }, [open, scheduled]);

  async function refresh() {
    const current = ++attempt.current;
    setError(''); setChecking(true);
    try {
      const value = await fetchUpdateCheck();
      if (current !== attempt.current) return;
      publishUpdateCheck(value, versions);
      setCheck(value);
    } catch (e) { if (current === attempt.current) setError(message(e)); }
    finally { if (current === attempt.current) setChecking(false); }
  }
  useEffect(() => {
    const show = () => {
      setOpen(true);
      if (!scheduled && !checking) {
        setCheck(cached ?? undefined);
        void refresh();
      }
    };
    window.addEventListener('strata:review-update', show);
    return () => window.removeEventListener('strata:review-update', show);
  });
  useEffect(() => {
    let alive = true;
    void api.get<Stage>('/api/updates/status').then(s => { if (alive && s.id) setStage(s); }).catch(() => undefined);
    return () => { alive = false; };
  }, []);
  const stageId = stage.id;
  useEffect(() => {
    if (!stageId) return;
    let alive = true;
    let timer: ReturnType<typeof setTimeout>;
    async function poll() {
      try {
        const s = await api.get<Stage>('/api/updates/status');
        if (!alive) return;
        setStage(s);
        if (!s.id || s.id !== stageId) return;
        if (s.state === 'error') throw new Error(s.error);
        if (s.state === 'ready' && !liveChatIds().length) {
          setStage({ ...s, state: 'applying' });
          await startSeamlessUpdate(s.id);
          if (alive) setStage({ state: 'none' });
          return;
        }
        timer = setTimeout(poll, s.state === 'downloading' ? 800 : 3000);
      } catch (e) {
        if (!alive) return;
        setError(message(e)); pushToast('error', message(e)); setStage({ state: 'none' });
        void api.post('/api/updates/cancel', { id: stageId }).catch(() => undefined);
      }
    }
    void poll();
    return () => { alive = false; clearTimeout(timer); };
  }, [stageId]);

  const result = check ?? cached;
  const offer = result?.strata;
  const review = offer?.review;
  const canStage = !!review?.id && !checking && !scheduled && !sending && !error;
  const release = review?.target && /^v?\d+(?:\.\d+){2,3}(?:[-+][\w.-]+)?$/.test(review.target)
    ? 'https://github.com/Niko1221/Strata/releases/tag/v' + review.target.replace(/^v/, '') : '';
  async function schedule(idle: boolean) {
    if (!canStage) return;
    setSending(true);
    try {
      setStage(await api.post<Stage>('/api/updates/stage', { id: review?.id, idle }));
      pushToast('info', tr(idle ? 'Strata will update when idle. Open Updates to cancel.' : 'Preparing the update…'));
      setOpen(false);
    } catch (e) { setError(message(e)); }
    finally { setSending(false); }
  }
  async function cancel() {
    setSending(true);
    try { setStage(await api.post<Stage>('/api/updates/cancel', { id: stageId })); }
    catch (e) { setError(message(e)); }
    finally { setSending(false); }
  }
  const action = scheduled ? tr(stage.state === 'downloading' ? 'Downloading…' : stage.state === 'applying' ? 'Applying update…' : 'Waiting until idle') : '';
  useEffect(() => {
    window.dispatchEvent(new CustomEvent('strata:update-stage', { detail: action }));
  }, [action]);
  const summaryNote = !review?.changes.length && review?.notes
    ? review.notes.split(/\r?\n/).map(line => line.replace(/^[-*#\s]+/, '').trim()).find(Boolean) ?? ''
    : '';
  return <Dialog open={open} className="settings-editor app-update-review" title={tr(scheduled ? 'Scheduled update' : 'Update available')}
      onClose={() => setOpen(false)} actions={<>
        {scheduled ? <>
          <Btn data-initial-focus onClick={() => setOpen(false)}>{tr('Go back')}</Btn>
          <Btn onClick={() => void cancel()} disabled={sending || stage.state === 'applying'}>{tr('Cancel update')}</Btn>
        </> : <>
          <Btn variant="ghost" onClick={() => setOpen(false)}>{tr('Go back')}</Btn>
          <Btn data-initial-focus onClick={() => setOpen(false)}>{tr('Later')}</Btn>
          {error ? <Btn onClick={() => void refresh()}>{tr('Try again')}</Btn>
            : review?.id && <>
              {busy && <Btn disabled={!canStage} onClick={() => void schedule(true)}>{tr('Update when idle')}</Btn>}
              <Btn variant="primary" disabled={!canStage || busy} onClick={() => void schedule(false)}>{tr('Confirm update')}</Btn>
            </>}
        </>}
      </>}>
    <div className="stack app-review-body">
      {checking && <p role="status">{tr('Checking for new versions…')}</p>}
      {scheduled && <p role="status">{action} {stage.percent != null && stage.state === 'downloading' ? stage.percent + '%' : ''} {stage.error && tr(stage.error)}</p>}
      {!checking && !review && offer && <p role="status">{tr(offer.message)}</p>}
      {review && <>
        <section className="app-review-whatsnew">
          <div className="app-review-whatsnew__head">
            <Icon name="download" size={16}/>
            <h3>{tr('What’s new')}</h3>
            {review.bytes ? <span className="small muted">{bytesLabel(review.bytes)}</span> : null}
          </div>
          {!!review.changes.length ? <ul>{review.changes.map((line, i) => <li key={i}>{line}</li>)}</ul>
            : summaryNote ? <p>{summaryNote}</p>
            : <p className="muted">{tr('Includes stability improvements and the latest Strata updates. Your chats, settings and model files stay safe.')}</p>}
        </section>
        {!!review.issues.length && <div><strong>{tr('Known issues')}</strong><ul>{review.issues.map((line, i) => <li key={i}>{line}</li>)}</ul></div>}
        {review.blocked && <p role="alert">{tr('Required component changes need a separate compatibility review. No pins will change.')} {review.required.join(' · ')}</p>}
        {!checking && !review.blocked && !review.id && !scheduled && <p role="alert">{tr('Strata could not verify this package. Check for updates again or use the signed installer from the release page.')}</p>}
        <p className="small muted">{tr(review.component === 'app' ? 'Strata restarts after verification. Chats, settings and model files stay on this computer.' : 'Only Control updates. Strata reloads the window and keeps chats, settings and model files.')}</p>
        {!!models && <p className="small muted">{tr('Strata stops the following models and loads them again after restarting. {0}', [models])}</p>}
        {busy && !scheduled && <p role="status">{blocker && tr(blocker)} {tr('Finish active work or choose Update when idle.')}</p>}
        {offer?.installPathWarning && <p role="status">{offer.installPathWarning}</p>}
        <details>
          <summary>{tr('Version details')}</summary>
          <div className="app-review-parts">
            <div><Icon name="layers" size={17}/><strong>{tr('Strata')}</strong><span>{review.app.current} {review.app.offered && '→ ' + review.app.offered}</span></div>
            <div><Icon name="settings" size={17}/><strong>Control</strong><span>{review.control.current || versions.controlVersion || '—'} {review.control.offered && (review.component === 'control' ? '→ ' : ' · ' + tr('Separate update') + ' ') + review.control.offered}</span></div>
            <div><Icon name="engine" size={17}/><strong>{tr('Engines')}</strong><span>{tr('Keep installed versions and pins')}</span></div>
            <div><Icon name="download" size={17}/><strong>{tr('Download')}</strong><span>{review.bytes ? bytesLabel(review.bytes) : tr('Size unavailable')}</span></div>
          </div>
          {review.notes && <p dir="auto">{review.notes}</p>}
          {release && <a href={release} target="_blank" rel="noreferrer">{tr('Open release page')} <Icon name="link" size={14}/></a>}
        </details>
      </>}
      {error && <p className="inline-error" role="alert">{tr(error)}</p>}
    </div>
  </Dialog>;
}

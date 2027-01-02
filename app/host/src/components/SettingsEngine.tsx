import '../styles/engine-tab.css';
import { useEffect, useRef, useState } from 'react';
import { localeTag, tr } from '../lib/i18n';
import { useNative, nativeAction, refreshNative, type NativeJob } from '../lib/native';
import { currentEngineTabError, dedupeEngineTabError } from '../lib/native-job-diagnostics';
import { useInstalledVersions, useLastUpdateCheck } from '../lib/update-check';
import {
  type EngineGroup,
  type EngineOffer,
  engineGroupTitle,
  engineSize,
  engineVendorKey,
  formatEngineMeta,
  modelsNeedingNewer,
  versionLess,
  useEngineList,
  type InstalledEngine,
} from '../lib/engines';
import { api, ApiError } from '../lib/client';
import { ModelLogo } from './ModelLogo';
import { Btn, Dialog, ErrorNotice, Icon, Select } from './ui';

/** Why this computer cannot run an engine: Control gives a code and its values, the page words it (so every language has it). */
function unfitWords(engine: InstalledEngine): string {
  const a = engine.why_args ?? [];
  switch (engine.why_code) {
    case 'os': return tr("This engine was made for a different operating system.");
    case 'gpu_make': return tr("This engine was made for a different kind of graphics card than this computer has.");
    case 'strata': return tr("This engine needs Strata {0} or newer.", [a[0] ?? '']);
    case 'gpu_arch': return tr("This engine doesn't support this computer's graphics card.");
    case 'driver': return tr("This engine needs NVIDIA driver {0} or newer. This computer has {1}.", [a[0] ?? '', a[1] ?? '']);
    case 'files': return tr("Some of this engine's files are missing or changed, so it can't be started.");
    default: return tr("This engine's description is missing or damaged, so it can't be started.");
  }
}

type Review =
  | { action: 'use' | 'remove' | 'compare'; engine: InstalledEngine; group: EngineGroup; policy?: 'keep' | 'follow' }
  | { action: 'stage'; offer: EngineOffer; group: EngineGroup };

type UpdateQueueItem = { group: EngineGroup; offer: EngineOffer };

function updateAllTargets(groups: EngineGroup[], offers: EngineOffer[]): UpdateQueueItem[] {
  const items: UpdateQueueItem[] = [];
  for (const group of groups) {
    const familyOffers = offers.filter(o =>
      o.family === group.family &&
      o.installable !== false &&
      (o.repair || !group.engines.some(e => e.identity === o.identity || e.version === o.version))
    );
    if (!familyOffers.length) continue;
    const latest = [...familyOffers].sort((a, b) => (versionLess(a.version, b.version) ? 1 : versionLess(b.version, a.version) ? -1 : 0))[0];
    items.push({ group, offer: latest });
  }
  return items;
}

function EngineVersion({ version, badge }: { version: string; badge?: 'stable' | 'new' | 'active' }) {
  return <span className="engine-version">
    {version}
    {badge && <span className="engine-badge" data-kind={badge}>
      {badge === 'new' ? tr('New') : badge === 'active' ? tr('Active') : tr('Stable')}
    </span>}
  </span>;
}

function comparisonVersions(engines: { version: string }[]) {
  const upgrade = engines.length === 2 && versionLess(engines[0].version, engines[1].version);
  return engines.map(({ version }, i) => <EngineVersion key={i} version={version} badge={upgrade ? (i ? 'new' : 'stable') : undefined}/>);
}

function Comparison({ report }: { report: { model: string; runs: { version: string; startup_ms: number; samples: Record<string, number[]> }[] } }) {
  const metrics = [['prompt', 'Prompt · tok/s'], ['decode', 'Decode · tok/s'], ['first_ms', 'First token · ms'], ['memory_mib', 'GPU in use · MiB']];
  return <section className="st-card engine-comparison">
    <h3 className="h4">{report.model}</h3>
    <p className="small muted">{tr('Cold start is measured once. Other rows show the median and range of three runs after warm-up. A dash means no reading.')}</p>
    <table><thead><tr><th>{tr('Measurement')}</th>{comparisonVersions(report.runs).map((version, i) => <th key={i}>{version}</th>)}</tr></thead>
      <tbody><tr><th>{tr('Cold start · ms')}</th>{report.runs.map((run, i) => <td key={i}>{Math.round(run.startup_ms)}</td>)}</tr>
      {metrics.map(([key, title]) => <tr key={key}><th>{tr(title)}</th>{report.runs.map((run, i) => {
        const values = [...(run.samples[key] ?? [])].sort((a, b) => a - b).map(n => n.toLocaleString(localeTag(), { maximumFractionDigits: 1 }));
        return <td key={i}>{values.length === 3 ? <>{values[1]} <small>({values[0]}–{values[2]})</small></> : '—'}</td>;
      })}</tr>)}</tbody>
    </table>
    <p className="small muted">{tr('Higher tokens per second and lower times are faster. GPU memory includes other apps.')}</p>
  </section>;
}

const POST_DOWNLOAD_PHASES = new Set(['verify', 'extract', 'unpack', 'install', 'place', 'move', 'test', 'test-start', 'probe', 'switch', 'waiting']);

function jobProgressText(job: NativeJob | undefined, fallbackBytes?: number): string {
  if (!job || job.state !== 'running') return '';
  const phase = typeof job.progress?.phase === 'string' ? job.progress.phase : '';
  if (phase && POST_DOWNLOAD_PHASES.has(phase)) {
    return tr(job.summary || 'Installing engine files…');
  }
  const done = job.progress?.done;
  const total = job.progress?.total || fallbackBytes;
  const pct = typeof job.progress?.percent === 'number' && Number.isFinite(job.progress.percent)
    ? Math.round(job.progress.percent)
    : (done && total ? Math.min(100, Math.round((done / total) * 100)) : null);
  const mb = typeof done === 'number' && done > 0 ? `${Math.max(1, Math.round(done / 1e6))} MB` : '';
  if (mb && pct != null) return `${mb} · ${pct}%`;
  if (pct != null) return `${pct}%`;
  if (mb) return mb;
  return tr(job.summary || 'Downloading…');
}

/** Models → Engines. Streamlined inline engine manager: brand logos, formatted metadata with release dates,
 *  installed + last 3 available versions per engine, and two inline icon buttons (Use/Download & Delete). */
export function SettingsEngine() {
  const native = useNative();
  const { list, failed, failDetail, reload } = useEngineList();
  const [review, setReview] = useState<Review | null>(null);
  const [model, setModel] = useState('');
  const [pendingKey, setPendingKey] = useState('');
  const [checking, setChecking] = useState(false);
  const [refreshing, setRefreshing] = useState(false);
  const [error, setError] = useState<{ message: string; detail?: string } | null>(null);
  const [said, setSaid] = useState('');
  const [activateAfter, setActivateAfter] = useState<{ family: string; version: string; identity: string; jobId?: string } | null>(null);
  const [updateAllQueue, setUpdateAllQueue] = useState<{ items: UpdateQueueItem[]; index: number; failed: string[] } | null>(null);
  const autoChecked = useRef(false);

  const versions = useInstalledVersions();
  const lastCheck = useLastUpdateCheck(versions);
  const trackedJob = activateAfter?.jobId ? native?.jobs.find(j => j.id === activateAfter.jobId) : undefined;
  const job = trackedJob
    ?? native?.jobs.slice().reverse().find(j => ['engine-choice', 'update-engine', 'compare-engines'].includes(j.kind));
  const bannerErrorJob = (trackedJob?.state === 'error' && !trackedJob.dismissed && !trackedJob.resolvedAt ? trackedJob : undefined)
    ?? currentEngineTabError(native?.jobs ?? [], lastCheck);
  const jobsActive = !!native?.jobs.some(j => j.state === 'running');
  const running = !!native?.instances.some(i => i.status !== 'error');
  const busy = jobsActive || running || !!list?.busy;
  const enabled = list?.policy_version === 1;
  // An older Control switches and deletes engines too, but cannot wait for a model to end, compare or test them.
  const basic = !!list?.available && !enabled;
  const pending = !!pendingKey || checking || refreshing;
  const disabled = pending || jobsActive || !!list?.queued || failed;
  const groups = list?.families ?? [];
  const count = groups.reduce((sum, g) => sum + g.engines.length, 0);
  const extraOffers = (list?.offers ?? []).filter(offer => !groups.some(g => g.family === offer.family));
  const defaultBackend = native?.hardware?.engine_vendor || native?.hardware?.gpus?.find(g => g.usable !== false)?.vendor || '';

  useEffect(() => { if (list && !jobsActive) void reload(); }, [jobsActive, running, job?.state]);

  // Automatically check available engine versions inline when opening the Engines tab (no modal popup!).
  useEffect(() => {
    if (!list?.available || autoChecked.current || checking || jobsActive) return;
    autoChecked.current = true;
    setChecking(true);
    void api.post<{ offers?: EngineOffer[] }>('/api/engines/check', {})
      .then(() => reload())
      .catch(e => {
        if (!list?.offers?.length) {
          const body = e instanceof ApiError ? e.body as { details?: string } | undefined : undefined;
          setError({ message: e instanceof Error ? e.message : String(e), detail: body?.details });
        }
      })
      .finally(() => setChecking(false));
  }, [list?.available, checking, jobsActive, reload]);

  // After an inline engine download completes, refresh & surface failure or activate as family default.
  useEffect(() => {
    if (!activateAfter || jobsActive) return;
    const tracked = activateAfter.jobId ? native?.jobs.find(j => j.id === activateAfter.jobId) : job;
    if (tracked?.state === 'running') return;
    if (tracked?.state === 'error') {
      const shownByBanner = currentEngineTabError(native?.jobs ?? [], lastCheck)?.id === tracked.id;
      if (!shownByBanner) {
        setError({ message: tracked.error || tracked.summary || tr('Engine download failed.'), detail: tracked.details });
      }
      setActivateAfter(null);
      if (updateAllQueue) {
        const failedItem = updateAllQueue.items[updateAllQueue.index];
        const nextFailed = failedItem ? [...updateAllQueue.failed, title(failedItem.group)] : updateAllQueue.failed;
        const nextIndex = updateAllQueue.index + 1;
        if (nextIndex < updateAllQueue.items.length) {
          const next = updateAllQueue.items[nextIndex];
          setUpdateAllQueue({ items: updateAllQueue.items, index: nextIndex, failed: nextFailed });
          setSaid(tr('Updating engines ({0}/{1}): {2} {3}…', [String(nextIndex + 1), String(updateAllQueue.items.length), title(next.group), next.offer.version]));
          void downloadInline(next.group, next.offer);
        } else {
          setUpdateAllQueue(null);
          setSaid(tr('Finished with {0} failure(s): {1}', [String(nextFailed.length), nextFailed.join(', ')]));
        }
      }
      return;
    }
    if (!list?.available) return;
    const targetGroup = list.families.find(g => g.family === activateAfter.family);
    const installed = targetGroup?.engines.find(e =>
      (activateAfter.identity && e.identity === activateAfter.identity) || e.version === activateAfter.version
    );
    if (!installed) {
      if (tracked?.state === 'done') {
        void reload();
        setActivateAfter(null);
      }
      return;
    }
    setActivateAfter(null);
    if (!installed.active && installed.fits && canUseEngine(installed)) {
      void activateInline(targetGroup!, installed, 'follow');
    }
    if (updateAllQueue) {
      const nextIndex = updateAllQueue.index + 1;
      if (nextIndex < updateAllQueue.items.length) {
        const next = updateAllQueue.items[nextIndex];
        setUpdateAllQueue({ items: updateAllQueue.items, index: nextIndex, failed: updateAllQueue.failed });
        setSaid(tr('Updating engines ({0}/{1}): {2} {3}…', [String(nextIndex + 1), String(updateAllQueue.items.length), title(next.group), next.offer.version]));
        void downloadInline(next.group, next.offer);
      } else {
        const failed = updateAllQueue.failed;
        setUpdateAllQueue(null);
        setSaid(failed.length
          ? tr('Finished with {0} failure(s): {1}', [String(failed.length), failed.join(', ')])
          : tr('All engines updated.'));
      }
    }
  }, [activateAfter, jobsActive, list, job?.state, job?.id, updateAllQueue]);

  const picked = review && review.action !== 'stage' ? review.engine : null;
  const needNewer = picked && review?.action === 'use' ? modelsNeedingNewer(native, picked) : [];
  const switching = review?.action === 'use' && !review.engine.active;
  const version = review?.action === 'stage' ? review.offer.version : picked?.version;
  const actionLabel = review?.action === 'remove' ? tr('Delete engine') :
    review?.action === 'stage' ? (running && !jobsActive ? tr('Unload & update') : review.group.engines.some(e => e.active) ? tr('Install beside current') : tr('Get engine')) :
    review?.action === 'compare' ? tr('Compare performance') :
    switching && busy ? tr('Switch when idle') : review?.policy === 'follow' ? tr('Follow updates') :
    switching ? tr('Use and keep') : tr('Keep this version');

  const title = (group: EngineGroup) => group.title ? tr(group.title) : engineGroupTitle(group, native?.catalog?.families);
  const models = (group: EngineGroup) => group.models?.map(m => m.name).join(', ');
  const canUseEngine = (engine: InstalledEngine) => engine.can_use && (basic || (enabled && !engine.other_card && !!engine.identity));
  const canDeleteEngine = (engine: InstalledEngine) => !engine.active && engine.can_delete && (basic || (enabled && !engine.protected && !!engine.identity));

  function open(nextReview: Review) {
    setError(null);
    setSaid('');
    setModel(nextReview.group.models?.find(m => m.ready)?.id ?? '');
    setReview(nextReview);
  }

  async function refreshInline() {
    if (pending) return;
    setRefreshing(true);
    setError(null);
    try {
      const fresh = await reload();
      if (fresh?.available && !jobsActive) {
        await api.post('/api/engines/check', {}).catch(() => undefined);
        await reload();
      }
    } finally {
      setRefreshing(false);
    }
  }

  async function checkInline() {
    if (pending) return;
    setChecking(true);
    setError(null);
    setSaid('');
    try {
      const result = await api.post<{ offers?: EngineOffer[] }>('/api/engines/check', {});
      setSaid(result.offers?.length ? tr('Review the available versions below.') : tr('Your engines are up to date.'));
      await reload();
    } catch (e) {
      const body = e instanceof ApiError ? e.body as { details?: string } | undefined : undefined;
      setError({ message: e instanceof Error ? e.message : String(e), detail: body?.details });
    } finally {
      setChecking(false);
    }
  }

  async function activateInline(group: EngineGroup, engine: InstalledEngine, policy: 'keep' | 'follow' = 'keep') {
    if (pending || jobsActive) return;
    const newerNeeded = modelsNeedingNewer(native, engine);
    if (newerNeeded.length > 0 || (busy && !engine.active)) {
      open({ action: 'use', policy, engine, group });
      return;
    }
    const key = `use:${group.family}:${engine.folder}`;
    setPendingKey(key);
    setError(null);
    setSaid('');
    try {
      await api.post('/api/engines/use', {
        family: group.family,
        revision: group.revision,
        folder: engine.folder,
        identity: engine.identity,
        policy,
        whenIdle: false,
      });
      await reload();
      void refreshNative(true);
    } catch (e) {
      const body = e instanceof ApiError ? e.body as { details?: string } | undefined : undefined;
      setError({ message: e instanceof Error ? e.message : String(e), detail: body?.details });
    } finally {
      setPendingKey('');
    }
  }

  async function deleteInline(group: EngineGroup, engine: InstalledEngine) {
    if (pending || jobsActive) return;
    const key = `remove:${group.family}:${engine.folder}`;
    setPendingKey(key);
    setError(null);
    setSaid('');
    try {
      await api.post('/api/engines/remove', {
        family: group.family,
        revision: group.revision,
        folder: engine.folder,
        identity: engine.identity,
      });
      await reload();
      void refreshNative(true);
    } catch (e) {
      const body = e instanceof ApiError ? e.body as { details?: string } | undefined : undefined;
      setError({ message: e instanceof Error ? e.message : String(e), detail: body?.details });
    } finally {
      setPendingKey('');
    }
  }

  async function downloadInline(group: EngineGroup, offer: EngineOffer) {
    if (pending || jobsActive) return;
    if (running && !jobsActive) {
      open({ action: 'stage', offer, group });
      return;
    }
    if (busy) {
      setError({ message: tr('Unload models and wait for active work to finish first.') });
      return;
    }
    const key = `stage:${group.family}:${offer.identity || offer.version}`;
    setPendingKey(key);
    setError(null);
    setSaid('');
    try {
      let started: NativeJob | undefined;
      if ((offer.identity || offer.version) && list?.available) {
        const res = await api.post<{ job?: NativeJob }>('/api/engines/stage', {
          family: group.family,
          revision: group.revision,
          identity: offer.identity || undefined,
          version: offer.version,
        });
        started = res?.job;
      } else {
        started = await api.post<NativeJob>('/api/native/operations', {
          kind: 'update-engine',
          args: { firstRun: true, wantEngine: true, family: group.family },
        });
      }
      setActivateAfter({ family: group.family, version: offer.version, identity: offer.identity, jobId: started?.id });
      void refreshNative(true);
      await reload();
    } catch (e) {
      const body = e instanceof ApiError ? e.body as { details?: string } | undefined : undefined;
      setError({ message: e instanceof Error ? e.message : String(e), detail: body?.details });
    } finally {
      setPendingKey('');
    }
  }

  async function run(action: Review['action'] | 'cancel') {
    if (pending) return;
    setPendingKey(`dialog:${action}`);
    setError(null);
    setSaid('');
    const currentReview = review;
    try {
      const res = await api.post<{ offers?: EngineOffer[]; queued?: unknown; job?: { id: string } }>('/api/engines/' + action, {
        family: currentReview?.group.family,
        revision: currentReview?.group.revision,
        folder: picked?.folder,
        identity: currentReview?.action === 'stage' ? (currentReview.offer.identity || undefined) : picked?.identity,
        ...(currentReview?.action === 'stage' ? { version: currentReview.offer.version, stopModel: running && !jobsActive } : {}),
        policy: currentReview?.action === 'use' ? currentReview.policy : undefined,
        whenIdle: switching && busy,
        id: list?.queued?.id,
        model,
      });
      if (currentReview?.action === 'stage' && res?.job?.id) {
        setActivateAfter({
          family: currentReview.group.family,
          version: currentReview.offer.version,
          identity: currentReview.offer.identity,
          jobId: res.job.id,
        });
      }
    } catch (e) {
      const body = e instanceof ApiError ? e.body as { details?: string } | undefined : undefined;
      setError({ message: e instanceof Error ? e.message : String(e), detail: body?.details });
    } finally {
      setReview(null);
      setPendingKey('');
      void reload();
      void refreshNative(true);
    }
  }

  function renderInstalledRow(group: EngineGroup, engine: InstalledEngine) {
    const meta = formatEngineMeta(engine, localeTag());
    const other = group.engines.find(e => e.active);
    const upgrade = other && (list?.offers?.some(o => o.family === group.family && versionLess(other.version, o.version)) ||
      group.engines.some(e => e.fits && versionLess(other.version, e.version)));
    const badge = engine.active ? 'active' : upgrade && engine.active ? 'stable' : other && engine.newest && versionLess(other.version, engine.version) ? 'new' : undefined;
    const canSwitch = canUseEngine(engine);
    const canDelete = canDeleteEngine(engine);
    const useBusy = pendingKey === `use:${group.family}:${engine.folder}`;
    const deleteBusy = pendingKey === `remove:${group.family}:${engine.folder}`;
    const useTitle = engine.active ? tr('Active engine')
      : engine.previous ? tr('Use previous and keep') : tr('Use this engine');
    return <li className="engine-version-row" key={`inst:${engine.folder}`} data-active={engine.active || undefined} data-unfit={!engine.fits || undefined}>
      <div className="engine-version-row__info">
        <div className="engine-version-row__top">
          <strong><EngineVersion version={engine.version} badge={badge}/></strong>
          {engine.running && <span className="engine-badge" data-kind="stable">{tr('Running')}</span>}
          {engine.pinned && <span className="engine-badge">{tr('Kept')}</span>}
        </div>
        {meta && <small className="engine-version-row__meta">{meta}</small>}
        {!engine.fits && <small className="engine-row__why">{unfitWords(engine)}</small>}
      </div>
      <div className="engine-version-row__actions">
        <button
          type="button"
          className="st-btn st-btn--icon engine-icon-btn"
          data-state={engine.active ? 'active' : 'use'}
          aria-pressed={engine.active}
          aria-busy={useBusy || undefined}
          aria-label={`${useTitle} · ${engine.version}`}
          title={useTitle}
          disabled={engine.active || disabled || !canSwitch || (basic && busy)}
          onClick={() => void activateInline(group, engine, 'keep')}>
          <Icon name={useBusy ? 'refresh' : engine.active ? 'check' : 'play'} size={16} className={useBusy ? 'engine-spin' : undefined}/>
        </button>
        <button
          type="button"
          className="st-btn st-btn--icon engine-icon-btn engine-icon-btn--delete"
          aria-busy={deleteBusy || undefined}
          aria-label={`${tr('Delete engine')} · ${engine.version}`}
          title={tr('Delete engine')}
          disabled={disabled || !canDelete}
          onClick={() => void deleteInline(group, engine)}>
          <Icon name={deleteBusy ? 'refresh' : 'trash'} size={16} className={deleteBusy ? 'engine-spin' : undefined}/>
        </button>
      </div>
    </li>;
  }

  function renderAvailableRow(group: EngineGroup, offer: EngineOffer) {
    const key = `stage:${group.family}:${offer.identity || offer.version}`;
    const tracked = activateAfter?.family === group.family && activateAfter.version === offer.version;
    const isDownloading = pendingKey === key || (tracked && (!job || job.state === 'running' || jobsActive));
    const meta = formatEngineMeta({
      backend: offer.backend || group.engines[0]?.backend || defaultBackend,
      variant: offer.variant || group.engines[0]?.variant,
      bytes: offer.bytes,
      released_at: offer.released_at,
    }, localeTag());
    const progress = isDownloading ? (jobProgressText(job, offer.bytes) || tr('Downloading…')) : '';
    const installable = offer.installable !== false && (!!offer.identity || !enabled || !!offer.version);
    return <li className="engine-version-row engine-version-row--available" key={`avail:${offer.version}:${offer.identity || 'rel'}`}>
      <div className="engine-version-row__info">
        <div className="engine-version-row__top">
          <strong><EngineVersion version={offer.version} badge="new"/></strong>
          {progress && <span className="engine-download-progress" role="status">{progress}</span>}
        </div>
        {meta && <small className="engine-version-row__meta">{meta}</small>}
        {offer.retry && <small className="engine-row__why">{tr('A previous startup check failed.')}</small>}
      </div>
      <div className="engine-version-row__actions">
        <button
          type="button"
          className="st-btn st-btn--icon engine-icon-btn"
          data-state={isDownloading ? 'working' : 'download'}
          aria-busy={isDownloading || undefined}
          aria-label={`${tr('Download engine')} · ${offer.version}`}
          title={installable ? tr('Download and use engine') : tr('Available in release archive')}
          disabled={!installable || (disabled && !isDownloading) || isDownloading}
          onClick={() => void downloadInline(group, offer)}>
          <Icon name={isDownloading ? 'refresh' : 'download'} size={16} className={isDownloading ? 'engine-spin' : undefined}/>
        </button>
        <button
          type="button"
          className="st-btn st-btn--icon engine-icon-btn engine-icon-btn--delete"
          aria-label={`${tr('Delete engine')} · ${offer.version}`}
          title={tr('Not installed')}
          disabled>
          <Icon name="trash" size={16}/>
        </button>
      </div>
    </li>;
  }

  async function startUpdateAll() {
    if (pending || jobsActive || updateAllQueue) return;
    const items = updateAllTargets(groups, list?.offers ?? []);
    if (!items.length) return;
    if (busy || running) {
      setError({ message: tr('Unload models and wait for active work to finish first.') });
      return;
    }
    setUpdateAllQueue({ items, index: 0, failed: [] });
    setSaid(tr('Updating engines (1/{0}): {1} {2}…', [String(items.length), title(items[0].group), items[0].offer.version]));
    await downloadInline(items[0].group, items[0].offer);
  }

  return <div className="models-content engine-list">
    <div className="section-toolbar">
      <h2 className="h3">{tr('Engines')}</h2>
      <div className="library-row__buttons">
        <Btn size="sm" icon="refresh" className={refreshing ? 'engine-btn--spinning' : undefined} aria-busy={refreshing || undefined} disabled={pending} onClick={() => void refreshInline()}>
          {tr('Refresh')}
        </Btn>
        {list?.available && (() => {
          const queueCount = updateAllTargets(groups, list?.offers ?? []).length;
          return queueCount > 0 && <Btn size="sm" icon="download" disabled={disabled || !!updateAllQueue} aria-busy={!!updateAllQueue || undefined} onClick={() => void startUpdateAll()}>
            {updateAllQueue ? tr('Updating ({0}/{1})…', [String(updateAllQueue.index + 1), String(updateAllQueue.items.length)]) : tr('Update all ({0})', [String(queueCount)])}
          </Btn>;
        })()}
        {list?.available && <Btn size="sm" icon="refresh" className={checking ? 'engine-btn--spinning' : undefined} aria-busy={checking || undefined} disabled={disabled} onClick={() => void checkInline()}>
          {checking ? tr('Checking…') : tr('Check for updates')}
        </Btn>}
      </div>
    </div>
    {!list && !failed && <p className="small muted engine-loading-inline" role="status"><Icon name="refresh" size={15} className="engine-spin"/>{tr('Loading…')}</p>}
    {list && !list.available && <p className="small muted">{tr('Engines can be switched and deleted in the installed Strata app.')}</p>}
    {failed && <ErrorNotice message={tr("The installed engines couldn't be read. Try again in a moment.")} detail={failDetail || undefined}/>}
    {list?.queued && <div className="section-toolbar st-card" role="status">
      <p className="small">{tr('Waiting to switch to {0}. Unload all models when ready.', [list.queued.version])}</p>
      <Btn size="sm" disabled={pending} onClick={() => void run('cancel')}>{tr('Cancel switch')}</Btn>
    </div>}
    {(() => {
      const visibleLocalError = dedupeEngineTabError(bannerErrorJob, error);
      return <>
        {bannerErrorJob && <ErrorNotice message={bannerErrorJob.error || bannerErrorJob.summary} detail={bannerErrorJob.details} onDismiss={() => void nativeAction(`operations/${bannerErrorJob.id}/dismiss`).catch(() => undefined)}/>}
        {visibleLocalError && <ErrorNotice message={visibleLocalError.message} detail={visibleLocalError.detail} onDismiss={() => setError(null)}/>}
      </>;
    })()}
    <div role="status" className="small muted engine-message">{said || list?.notice || (job?.state === 'done' && tr(job.summary))}</div>
    {job?.result?.comparison && <Comparison report={job.result.comparison}/>}
    {list?.available && !count && !extraOffers.length && !checking && <p className="small muted">{tr('No engines are installed yet.')}</p>}

    {groups.map(group => {
      const active = group.engines.find(e => e.active);
      const current = active ?? group.engines[0];
      const familyOffers = (list?.offers ?? []).filter(o => o.family === group.family && (o.repair || !group.engines.some(e => e.identity === o.identity || e.version === o.version)));
      const availableList: EngineOffer[] = [];
      const seenAvail = new Set<string>(group.engines.map(e => e.version));
      for (const o of familyOffers) {
        if (o.repair || !seenAvail.has(o.version)) {
          seenAvail.add(o.version);
          availableList.push(o);
        }
      }
      for (const o of (group.recent_versions ?? [])) {
        if (availableList.length >= 3) break;
        if (seenAvail.has(o.version)) continue;
        seenAvail.add(o.version);
        availableList.push(o);
      }
      if (!group.engines.length && !availableList.length) return null;
      const vendorKey = engineVendorKey(current?.backend || availableList[0]?.backend || defaultBackend);
      const headerMeta = current ? formatEngineMeta(current, localeTag()) : '';
      const sortedInstalled = [...group.engines].sort((a, b) => Number(b.active) - Number(a.active) || (versionLess(a.version, b.version) ? 1 : -1));
      return <section key={group.family} className="st-card engine-group">
        <div className="engine-row engine-group__head">
          {vendorKey ? <ModelLogo family={vendorKey} title={vendorKey} size={36}/> : <Icon name="engine" size={22}/>}
          <div className="engine-row__text">
            <h3 className="h4">
              {title(group)}
              {current && <EngineVersion version={current.version} badge={availableList.length && current.active ? 'stable' : undefined}/>}
            </h3>
            {models(group) && <small>{tr('Used by {0}', [models(group)!])}</small>}
            {headerMeta && <small className="engine-meta-line">{headerMeta}</small>}
          </div>
          {enabled && active?.identity && <div className="engine-policy">
            <Btn size="sm" variant="ghost" disabled={disabled} onClick={() => open({ action: 'use', policy: active.pinned ? 'follow' : 'keep', engine: active, group })}>
              {active.pinned ? tr('Follow updates') : tr('Keep this version')}
            </Btn>
          </div>}
        </div>
        <div className="engine-versions-block">
          <div className="engine-versions-block__label">{tr('Versions')}</div>
          <ul className="engine-version-list">
            {availableList.map(offer => renderAvailableRow(group, offer))}
            {sortedInstalled.map(engine => renderInstalledRow(group, engine))}
          </ul>
        </div>
      </section>;
    })}

    {extraOffers.length > 0 && <section className="st-card engine-group">
      <div className="engine-row engine-group__head">
        {engineVendorKey(extraOffers[0].backend || defaultBackend)
          ? <ModelLogo family={engineVendorKey(extraOffers[0].backend || defaultBackend)} size={36}/>
          : <Icon name="download" size={20}/>}
        <div className="engine-row__text">
          <h3 className="h4">{tr('Available to download')}</h3>
          <small>{tr('Download additional engines for other models on this computer.')}</small>
        </div>
      </div>
      <ul className="engine-version-list">
        {extraOffers.map(offer => {
          const syntheticGroup: EngineGroup = { family: offer.family, shape: offer.family.startsWith('shape:') ? offer.family.slice(6) : undefined, title: null, engines: [] };
          const key = `stage:${syntheticGroup.family}:${offer.identity || offer.version}`;
          const tracked = activateAfter?.family === syntheticGroup.family && activateAfter.version === offer.version;
          const isDownloading = pendingKey === key || (tracked && (!job || job.state === 'running' || jobsActive));
          const meta = formatEngineMeta({ backend: offer.backend || defaultBackend, variant: offer.variant, bytes: offer.bytes, released_at: offer.released_at }, localeTag());
          const progress = isDownloading ? (jobProgressText(job, offer.bytes) || tr('Downloading…')) : '';
          return <li className="engine-version-row engine-version-row--available" key={offer.identity || offer.version}>
            <div className="engine-version-row__info">
              <div className="engine-version-row__top">
                <strong>{title(syntheticGroup)} <EngineVersion version={offer.version} badge="new"/></strong>
                {progress && <span className="engine-download-progress" role="status">{progress}</span>}
              </div>
              {meta && <small className="engine-version-row__meta">{meta}</small>}
              {offer.retry && <small className="engine-row__why">{tr('A previous startup check failed.')}</small>}
            </div>
            <div className="engine-version-row__actions">
              <button
                type="button"
                className="st-btn st-btn--icon engine-icon-btn"
                data-state={isDownloading ? 'working' : 'download'}
                aria-busy={isDownloading || undefined}
                aria-label={`${tr('Download engine')} · ${title(syntheticGroup)} · ${offer.version}`}
                title={tr('Download and use engine')}
                disabled={(disabled && !isDownloading) || isDownloading}
                onClick={() => void downloadInline(syntheticGroup, offer)}>
                <Icon name={isDownloading ? 'refresh' : 'download'} size={16} className={isDownloading ? 'engine-spin' : undefined}/>
              </button>
              <button
                type="button"
                className="st-btn st-btn--icon engine-icon-btn engine-icon-btn--delete"
                aria-label={`${tr('Delete engine')} · ${offer.version}`}
                title={tr('Not installed')}
                disabled>
                <Icon name="trash" size={16}/>
              </button>
            </div>
          </li>;
        })}
      </ul>
    </section>}

    {count > 0 && <p className="small muted">{tr('Engines take {0} on this computer.', [engineSize(list!.total_bytes, localeTag())])} {tr('Shared files count once.')}</p>}

    <Dialog open={!!review} compact title={review?.action === 'compare' ? tr('Compare performance') : tr('Engine {0}', [version ?? ''])} onClose={() => { if (!pending) setReview(null); }}
      actions={<><Btn disabled={pending} onClick={() => setReview(null)}>{tr('Cancel')}</Btn>
        <Btn variant={review?.action === 'remove' ? 'danger' : 'primary'} disabled={pending || (review?.action === 'compare' && busy) || (review?.action === 'stage' && (jobsActive || (busy && !running)))} onClick={() => review && void run(review.action)}>
          {pending ? tr('Working…') : actionLabel}</Btn></>}>
      {review && <div className="stack">
        <p>{title(review.group)}</p>
        {review.action !== 'compare' && models(review.group) && <p className="small muted">{tr('Used by {0}', [models(review.group)!])}</p>}
        {review.action === 'stage' && <p>{tr('Download {0}, verify the package and check startup. Your selected engine stays in place.', [engineSize(review.offer.bytes, localeTag())])}</p>}
        {review.action === 'stage' && running && !jobsActive && <p className="small muted">{tr('Unload the loaded model first, then install this engine update.')}</p>}
        {review.action === 'remove' && <p>{tr('Remove this package ({0})? Your models stay in place. This version may be unavailable to download again.', [engineSize(review.engine.bytes, localeTag())])}</p>}
        {review.action === 'use' && <p>{review.policy === 'follow' ? tr('Allow update recommendations. The selected engine stays in place until you switch.') :
          tr('Keep this exact version for future loads. Updates will leave it in place.')}</p>}
        {review.action === 'compare' && <>
          <div className="engine-pair">{comparisonVersions([...review.group.engines.filter(e => e.active), review.engine])}</div>
          <p>{tr('Test both engines locally with a fixed prompt. The selected engine and your chats stay unchanged.')}</p>
          <Select ariaLabel={tr('Benchmark model')} value={model} options={(review.group.models ?? []).filter(m => m.ready).map(m => ({ value: m.id, label: m.name }))} onChange={setModel}/>
        </>}
        {needNewer.length > 0 && <p className="small">{tr('These models need a newer engine and may not start on it: {0}.', [needNewer.join(', ')])}</p>}
        {busy && switching && <p className="small muted">{tr('Your reply can finish. Strata will wait until all models are unloaded and requests have finished. The switch expires in an hour or when Strata quits.')}</p>}
        {busy && review.action === 'compare' && <p className="small muted">{tr('Unload models and wait for active work to finish first.')}</p>}
        {busy && review.action === 'stage' && (jobsActive || !running) && <p className="small muted">{tr('Unload models and wait for active work to finish first.')}</p>}
      </div>}
    </Dialog>
  </div>;
}

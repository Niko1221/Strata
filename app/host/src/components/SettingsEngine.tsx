import '../styles/engine-tab.css';
import { useEffect, useState } from 'react';
import { localeTag, tr } from '../lib/i18n';
import { useNative } from '../lib/native';
import { openEngineReview } from '../lib/store';
import { type EngineGroup, type EngineOffer, engineGroupTitle, engineMake, engineSize, modelsNeedingNewer, versionLess, useEngineList, type InstalledEngine } from '../lib/engines';
import { api, ApiError } from '../lib/client';
import { NativeProgress } from './NativeProgress';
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

type Review = { action: 'use' | 'remove' | 'compare'; engine: InstalledEngine; group: EngineGroup; policy?: 'keep' | 'follow' }
  | { action: 'stage'; offer: EngineOffer; group: EngineGroup };

function EngineVersion({version, badge}: {version: string; badge?: 'stable' | 'new'}) {
  return <span className="engine-version">{version}{badge && <span className="engine-badge" data-kind={badge}>{badge === 'new' ? tr('New') : tr('Stable')}</span>}</span>;
}

function comparisonVersions(engines: {version: string}[]) {
  const upgrade = engines.length === 2 && versionLess(engines[0].version, engines[1].version);
  return engines.map(({version}, i) => <EngineVersion key={i} version={version} badge={upgrade ? (i ? 'new' : 'stable') : undefined}/>);
}

function Comparison({ report }: { report: { model: string; runs: {version: string; startup_ms: number; samples: Record<string, number[]>}[] } }) {
  const metrics = [['prompt', 'Prompt · tok/s'], ['decode', 'Decode · tok/s'], ['first_ms', 'First token · ms'], ['memory_mib', 'GPU in use · MiB']];
  return <section className="st-card engine-comparison">
    <h3 className="h4">{report.model}</h3>
    <p className="small muted">{tr('Cold start is measured once. Other rows show the median and range of three runs after warm-up. A dash means no reading.')}</p>
    <table><thead><tr><th>{tr('Measurement')}</th>{comparisonVersions(report.runs).map((version, i) => <th key={i}>{version}</th>)}</tr></thead>
      <tbody><tr><th>{tr('Cold start · ms')}</th>{report.runs.map((run, i) => <td key={i}>{Math.round(run.startup_ms)}</td>)}</tr>
      {metrics.map(([key, title]) => <tr key={key}><th>{tr(title)}</th>{report.runs.map((run, i) => {
        const values = [...(run.samples[key] ?? [])].sort((a,b) => a-b).map(n => n.toLocaleString(localeTag(), {maximumFractionDigits: 1}));
        return <td key={i}>{values.length === 3 ? <>{values[1]} <small>({values[0]}–{values[2]})</small></> : '—'}</td>;
      })}</tr>)}</tbody>
    </table>
    <p className="small muted">{tr('Higher tokens per second and lower times are faster. GPU memory includes other apps.')}</p>
  </section>;
}

/** Models → Engines. Only Control can authorize a switch or a removal. */
export function SettingsEngine() {
  const native = useNative();
  const { list, failed, reload } = useEngineList();
  const [review, setReview] = useState<Review | null>(null);
  const [model, setModel] = useState('');
  const [selectedByFamily, setSelectedByFamily] = useState<Record<string, string>>({});
  const [pending, setPending] = useState(false);
  const [error, setError] = useState<{ message: string; detail?: string } | null>(null);
  const [said, setSaid] = useState('');
  const job = native?.jobs.slice().reverse().find(j => ['engine-choice', 'update-engine', 'compare-engines'].includes(j.kind));
  const jobsActive = !!native?.jobs.some(j => j.state === 'running');
  const running = !!native?.instances.some(i => i.status !== 'error');
  const busy = jobsActive || running || !!list?.busy;
  const enabled = list?.policy_version === 1;
  // An older Control switches and deletes engines too, but cannot wait for a model to end, compare or test them.
  const basic = !!list?.available && !enabled;
  const disabled = pending || jobsActive || !!list?.queued || failed;
  const groups = list?.families ?? [];
  const count = groups.reduce((sum, g) => sum + g.engines.length, 0);
  const extraOffers = (list?.offers ?? []).filter(offer => !groups.some(g => g.family === offer.family));
  useEffect(() => { if (list && !jobsActive) void reload(); }, [jobsActive, running, job?.state]);
  const picked = review && review.action !== 'stage' ? review.engine : null;
  const needNewer = picked && review?.action === 'use' ? modelsNeedingNewer(native, picked) : [];
  const switching = review?.action === 'use' && !review.engine.active;
  const version = review?.action === 'stage' ? review.offer.version : picked?.version;
  const actionLabel = review?.action === 'remove' ? tr('Delete engine') :
    review?.action === 'stage' ? (review.group.engines.some(e => e.active) ? tr('Install beside current') : tr('Get engine')) :
    review?.action === 'compare' ? tr('Compare performance') :
    switching && busy ? tr('Switch when idle') : review?.policy === 'follow' ? tr('Follow updates') :
    switching ? tr('Use and keep') : tr('Keep this version');
  const title = (group: EngineGroup) => group.title ? tr(group.title) : engineGroupTitle(group, native?.catalog?.families);
  const models = (group: EngineGroup) => group.models?.map(m => m.name).join(', ');
  const canUseEngine = (engine: InstalledEngine) => engine.can_use && (basic || (enabled && !engine.other_card && !!engine.identity));
  const canDeleteEngine = (engine: InstalledEngine) => !engine.active && engine.can_delete && (basic || (enabled && !engine.protected && !!engine.identity));
  function open(review: Review) {
    setError(null);
    setSaid('');
    setModel(review.group.models?.find(m => m.ready)?.id ?? '');
    setReview(review);
  }
  async function run(action: Review['action'] | 'cancel' | 'check') {
    if (pending) return;
    setPending(true);
    setError(null);
    setSaid('');
    try {
      const result = await api.post<{ offers?: EngineOffer[]; queued?: unknown; job?: {id: string} }>('/api/engines/' + action, {
        family: review?.group.family, revision: review?.group.revision, folder: picked?.folder,
        identity: review?.action === 'stage' ? review.offer.identity : picked?.identity,
        policy: review?.action === 'use' ? review.policy : undefined, whenIdle: switching && busy, id: list?.queued?.id, model,
      });
      if (action === 'check') setSaid(result.offers?.length ? tr('Review the available versions below.') : tr('No new engine downloads are available.'));
    } catch (e) {
      const body = e instanceof ApiError ? e.body as { details?: string } | undefined : undefined;
      setError({ message: e instanceof Error ? e.message : String(e), detail: body?.details });
    } finally {
      setReview(null);
      setPending(false);
      void reload();
    }
  }

  function row(group: EngineGroup, engine: InstalledEngine) {
    const facts = [engineMake(engine.backend), engine.variant, engine.platform, engineSize(engine.bytes, localeTag()),
      engine.running && tr('Running'), engine.active && tr('Next load'), engine.previous && tr('Previous'),
      engine.pinned && tr('Kept'), engine.fallback && tr('Fallback'), engine.fits && tr('Compatible')].filter(Boolean).join(' · ');
    const other = group.engines.find(e => e.active);
    const upgrade = other && (list?.offers?.some(o => o.family === group.family && versionLess(other.version, o.version)) ||
      group.engines.some(e => e.fits && versionLess(other.version, e.version)));
    const badge = upgrade && engine.active ? 'stable' : other && engine.newest && versionLess(other.version, engine.version) ? 'new' : undefined;
    const canSwitch = canUseEngine(engine);
    const canDelete = canDeleteEngine(engine);
    return <li className="engine-row" key={engine.folder}>
      <div className="engine-row__text">
        <strong><EngineVersion version={engine.version} badge={badge}/></strong>
        <small>{facts}</small>
        {!engine.fits && <small className="engine-row__why">{unfitWords(engine)}</small>}
        {engine.test && <small>{engine.test.mode === 'full' && engine.test.model ? tr('Tested with {0}', [engine.test.model]) : tr('Startup checked')} · {new Date(engine.test.at).toLocaleDateString(localeTag())}</small>}
        <details><summary>{tr('Package details')}</summary><small>{[engine.build_id, engine.folder, engine.identity, engine.path].filter(Boolean).join(' · ')}</small></details>
      </div>
      <div className="library-row__buttons">
        {enabled && canSwitch && group.family === 'qwen' && other?.identity && list?.comparison && group.models?.some(m => m.ready) && <Btn size="sm" disabled={disabled || busy} onClick={() => open({ action: 'compare', engine, group })}>{tr('Compare')}</Btn>}
        {canSwitch && <Btn size="sm" disabled={disabled || (basic && busy)} onClick={() => open({ action: 'use', policy: 'keep', engine, group })}>{engine.previous ? tr('Use previous and keep') : tr('Use and keep')}</Btn>}
        {canDelete && <Btn size="sm" variant="ghost" disabled={disabled} onClick={() => open({ action: 'remove', engine, group })}>{tr('Delete')}</Btn>}
      </div>
    </li>;
  }

  return <div className="models-content engine-list">
    <div className="section-toolbar">
      <h2 className="h3">{tr('Installed engines')}</h2>
      <div className="library-row__buttons">
        <Btn size="sm" icon="refresh" disabled={pending} onClick={() => void reload()}>{tr('Refresh')}</Btn>
        {enabled && <Btn size="sm" disabled={disabled} onClick={() => void run('check')}>{pending ? tr('Working…') : tr('Check for updates')}</Btn>}
        {list?.available && <Btn size="sm" variant="primary" icon="download" disabled={disabled} onClick={() => openEngineReview(true)}>{tr('Download engine')}</Btn>}
      </div>
    </div>
    {!list && !failed && <p className="small muted" role="status">{tr('Loading…')}</p>}
    {list && !list.available && <p className="small muted">{tr('Engines can be switched and deleted in the installed Strata app.')}</p>}
    {failed && <p className="small inline-error" role="alert">{tr("The installed engines couldn't be read. Try again in a moment.")}</p>}
    {list?.queued && <div className="section-toolbar st-card" role="status">
      <p className="small">{tr('Waiting to switch to {0}. Unload all models when ready.', [list.queued.version])}</p>
      <Btn size="sm" disabled={pending} onClick={() => void run('cancel')}>{tr('Cancel switch')}</Btn>
    </div>}
    {job?.state === 'running' && <NativeProgress job={job}/>}
    {job?.state === 'error' && <ErrorNotice message={job.error || job.summary} detail={job.details}/>}
    {error && <ErrorNotice message={error.message} detail={error.detail}/>}
    <div role="status" className="small muted engine-message">{said || list?.notice || (job?.state === 'done' && tr(job.summary))}</div>
    {job?.result?.comparison && <Comparison report={job.result.comparison}/>}
    {list?.available && !count && <p className="small muted">{tr('No engines are installed yet.')}</p>}
    {groups.map(group => {
      const active = group.engines.find(e => e.active);
      const current = active ?? group.engines[0];
      const live = group.engines.filter(e => e.running).map(e => e.version).join(', ');
      const tests = group.engines.filter(e => e.test).sort((a,b) => Date.parse(b.test!.at)-Date.parse(a.test!.at));
      const startup = tests.find(e => e.test?.mode !== 'full' || !e.test.model);
      const tested = tests.find(e => e.test?.mode === 'full' && e.test.model);
      const familyOffers = (list?.offers ?? []).filter(o => o.family === group.family && !group.engines.some(e => e.identity === o.identity));
      const offer = familyOffers[0];
      if (!group.engines.length && !offer) return null;
      const otherEngines = group.engines.filter(e => e !== current);
      const pickerOptions = [
        ...otherEngines.map(e => ({
          value: `installed:${e.folder}`,
          label: [e.version, engineMake(e.backend), e.variant, engineSize(e.bytes, localeTag()), e.previous ? tr('Previous') : ''].filter(Boolean).join(' · '),
        })),
        ...familyOffers.map(o => ({
          value: `offer:${o.identity}`,
          label: [o.version, tr('New'), engineSize(o.bytes, localeTag())].filter(Boolean).join(' · '),
        })),
      ];
      const pickedKey = pickerOptions.some(o => o.value === selectedByFamily[group.family])
        ? selectedByFamily[group.family]
        : pickerOptions[0]?.value ?? '';
      const pickedInstalled = pickedKey.startsWith('installed:')
        ? otherEngines.find(e => `installed:${e.folder}` === pickedKey) ?? null : null;
      const pickedOffer = pickedKey.startsWith('offer:')
        ? familyOffers.find(o => `offer:${o.identity}` === pickedKey) ?? null : null;
      const currentFacts = current ? [
        engineMake(current.backend),
        current.variant,
        engineSize(current.bytes, localeTag()),
        live ? tr('Running {0}', [live]) : active ? tr('Next load {0}', [active.version]) : '',
        active?.pinned ? tr('Kept') : '',
        current.fits ? tr('Compatible') : '',
      ].filter(Boolean).join(' · ') : '';
      return <section key={group.family} className="st-card engine-group">
        <div className="engine-row">
          <Icon name="engine" size={20}/>
          <div className="engine-row__text">
            <h3 className="h4">{title(group)} {current && <EngineVersion version={current.version} badge={offer && current.active ? 'stable' : undefined}/>}</h3>
            {models(group) && <small>{tr('Used by {0}', [models(group)!])}</small>}
            {currentFacts && <small>{currentFacts}</small>}
            {(startup || tested) && <small>{[startup && tr('Startup checked {0}', [startup.version]),
              tested && tr('Tested {0} with {1}', [tested.version, tested.test!.model!])].filter(Boolean).join(' · ')}</small>}
            {current && !current.fits && <small className="engine-row__why">{unfitWords(current)}</small>}
          </div>
          <div className="library-row__buttons">
            {enabled && active?.identity && <div className="engine-policy">
              <Btn size="sm" disabled={disabled} onClick={() => open({ action: 'use', policy: active.pinned ? 'follow' : 'keep', engine: active, group })}>
                {active.pinned ? tr('Follow updates') : tr('Keep this version')}</Btn>
              {active.pinned && <small className="small muted">{tr('{0} stays selected', [active.version])}</small>}
            </div>}
            {current && !current.active && canUseEngine(current) && <Btn size="sm" disabled={disabled || (basic && busy)} onClick={() => open({ action: 'use', policy: 'keep', engine: current, group })}>{tr('Use and keep')}</Btn>}
            {current && canDeleteEngine(current) && <Btn size="sm" variant="ghost" disabled={disabled} onClick={() => open({ action: 'remove', engine: current, group })}>{tr('Delete')}</Btn>}
          </div>
        </div>
        {pickerOptions.length > 0 && <div className="engine-row engine-picker-row">
          <div className="engine-picker-row__select">
            <span className="small muted">{tr('Past & available engines')}</span>
            <Select ariaLabel={tr('Past & available engines')} translateLabels={false} value={pickedKey} options={pickerOptions}
              onChange={value => setSelectedByFamily(prev => ({ ...prev, [group.family]: value }))}/>
          </div>
          <div className="library-row__buttons">
            {pickedOffer && <Btn size="sm" variant="primary" icon="download" disabled={disabled} onClick={() => open({ action: 'stage', offer: pickedOffer, group })}>{tr('Download')}</Btn>}
            {pickedInstalled && enabled && canUseEngine(pickedInstalled) && group.family === 'qwen' && active?.identity && list?.comparison && group.models?.some(m => m.ready) &&
              <Btn size="sm" disabled={disabled || busy} onClick={() => open({ action: 'compare', engine: pickedInstalled, group })}>{tr('Compare')}</Btn>}
            {pickedInstalled && canUseEngine(pickedInstalled) && <Btn size="sm" disabled={disabled || (basic && busy)} onClick={() => open({ action: 'use', policy: 'keep', engine: pickedInstalled, group })}>{pickedInstalled.previous ? tr('Use previous and keep') : tr('Use and keep')}</Btn>}
            {pickedInstalled && canDeleteEngine(pickedInstalled) && <Btn size="sm" variant="ghost" icon="trash" disabled={disabled} onClick={() => open({ action: 'remove', engine: pickedInstalled, group })}>{tr('Delete')}</Btn>}
          </div>
        </div>}
        {!!group.engines.length && <details className="engine-versions">
          <summary>{tr('Versions')} <span className="muted">{group.engines.length}</span></summary>
          <ul>{group.engines.map(e => row(group, e))}</ul>
        </details>}
      </section>;
    })}
    {extraOffers.length > 0 && <section className="st-card engine-group">
      <div className="engine-row">
        <Icon name="download" size={20}/>
        <div className="engine-row__text">
          <h3 className="h4">{tr('Available to download')}</h3>
          <small>{tr('Download additional engines for other models on this computer.')}</small>
        </div>
      </div>
      {extraOffers.map(offer => {
        const syntheticGroup: EngineGroup = { family: offer.family, shape: offer.family.startsWith('shape:') ? offer.family.slice(6) : undefined, title: null, engines: [] };
        return <div className="engine-row" key={offer.identity}>
          <div className="engine-row__text">
            <strong>{title(syntheticGroup)} <EngineVersion version={offer.version} badge="new"/></strong>
            <small>{offer.retry ? tr('A previous startup check failed.') : engineSize(offer.bytes, localeTag())}</small>
          </div>
          <Btn size="sm" variant="primary" icon="download" disabled={disabled} onClick={() => open({ action: 'stage', offer, group: syntheticGroup })}>{tr('Download')}</Btn>
        </div>;
      })}
    </section>}
    {count > 0 && <p className="small muted">{tr('Engines take {0} on this computer.', [engineSize(list!.total_bytes, localeTag())])} {tr('Shared files count once.')}</p>}

    <Dialog open={!!review} compact title={review?.action === 'compare' ? tr('Compare performance') : tr('Engine {0}', [version ?? ''])} onClose={() => { if (!pending) setReview(null); }}
      actions={<><Btn disabled={pending} onClick={() => setReview(null)}>{tr('Cancel')}</Btn>
        <Btn variant={review?.action === 'remove' ? 'danger' : 'primary'} disabled={pending || ((review?.action === 'stage' || review?.action === 'compare') && busy)} onClick={() => review && void run(review.action)}>
          {pending ? tr('Working…') : actionLabel}</Btn></>}>
      {review && <div className="stack">
        <p>{title(review.group)}</p>
        {review.action !== 'compare' && models(review.group) && <p className="small muted">{tr('Used by {0}', [models(review.group)!])}</p>}
        {review.action === 'stage' && <p>{tr('Download {0}, verify the package and check startup. Your selected engine stays in place.', [engineSize(review.offer.bytes, localeTag())])}</p>}
        {review.action === 'remove' && <p>{tr('Remove this package ({0})? Your models stay in place. This version may be unavailable to download again.', [engineSize(review.engine.bytes, localeTag())])}</p>}
        {review.action === 'use' && <p>{review.policy === 'follow' ? tr('Allow update recommendations. The selected engine stays in place until you switch.') :
          tr('Keep this exact version for future loads. Updates will leave it in place.')}</p>}
        {review.action === 'compare' && <>
          <div className="engine-pair">{comparisonVersions([...review.group.engines.filter(e => e.active), review.engine])}</div>
          <p>{tr('Test both engines locally with a fixed prompt. The selected engine and your chats stay unchanged.')}</p>
          <Select ariaLabel={tr('Benchmark model')} value={model} options={(review.group.models ?? []).filter(m => m.ready).map(m => ({value: m.id, label: m.name}))} onChange={setModel}/>
        </>}
        {needNewer.length > 0 && <p className="small">{tr('These models need a newer engine and may not start on it: {0}.', [needNewer.join(', ')])}</p>}
        {busy && switching && <p className="small muted">{tr('Your reply can finish. Strata will wait until all models are unloaded and requests have finished. The switch expires in an hour or when Strata quits.')}</p>}
        {busy && (review.action === 'stage' || review.action === 'compare') && <p className="small muted">{tr('Unload models and wait for active work to finish first.')}</p>}
      </div>}
    </Dialog>
  </div>;
}

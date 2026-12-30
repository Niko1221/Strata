import { useEffect, useState } from 'react';
import { tr } from '../lib/i18n';
import { installProgress, installStage, stageText, useDownloadEta } from '../lib/download-eta';
import { nativeAction, type NativeJob } from '../lib/native';
import { DownloadParts } from './DownloadParts';
import { ErrorNotice } from './ui';

function installStepLabel(step?: string): string {
    const n = Number(step?.match(/^(\d+)\//)?.[1]);
    if (!n)
        return step ? 'Getting things ready…' : 'Downloading and preparing model files…';
    return n <= 2 ? 'Checking your computer…' : n <= 4 ? 'Getting things ready…' : n === 5 ? 'Downloading your model…' : n === 6 ? 'Preparing your model for Strata…' : 'Finishing up…';
}

/**
 * What a running job is doing, and nothing else: one line with the step, one small line with the numbers when there are any, a thin bar, and Stop as a
 * plain word. A soft ring breathes beside the step (transform and opacity only; still under reduced motion). The bar fills with the real percent, or
 * glides while no percent is known.
 */
export function NativeProgress({ job, label }: {
    job: NativeJob;
    label?: string;
}) {
    const [elapsed, setElapsed] = useState(0);
    useEffect(() => {
        const start = Date.parse(job.startedAt);
        setElapsed(0);
        if (!Number.isFinite(start) || job.state !== 'running') return;
        const timer = setInterval(() => setElapsed(Math.max(0, Math.floor((Date.now() - start) / 1000))), 1000);
        return () => clearInterval(timer);
    }, [job.id, job.startedAt, job.state]);
    const download = installProgress(job.result?.install), detailsText = [job.details, job.result?.install?.engine?.details].filter(Boolean).join('\n');
    const eta = useDownloadEta(job.kind === 'install' ? download : undefined, job.id);
    const [stopping, setStopping] = useState(false), [error, setError] = useState('');
    async function stop() { setStopping(true); setError(''); try {
        await nativeAction(`operations/${job.id}/cancel`);
    }
    catch (e) {
        setError(e instanceof Error ? e.message : String(e));
    }
    finally {
        setStopping(false);
    } }
    const running = job.state === 'running', stoppable = ['install', 'load', 'pictures', 'autotune', 'recheck'].includes(job.kind);
    const kindTitle = job.kind === 'install' ? (label ? tr('Preparing {0}', [label]) : 'Preparing your model') : job.kind === 'load' ? 'Loading model' : job.kind === 'pictures' ? 'Downloading the picture files' : job.kind === 'autotune' || job.kind === 'recheck' ? 'Tuning your model' : 'Engine operation';
    const step = job.kind === 'install' ? (job.result?.install?.label ?? (download && /^5\//.test(job.result?.install?.step ?? '') ? stageText(installStage(job.result?.install)) : installStepLabel(job.result?.install?.step))) : job.summary;
    /* #7742: files that are already on this PC (a local GGUF start) never move the figure: a bar at 0% and '0.0 / 12.1 GB' looked like a re-download that hangs. Until bytes or a step are reported the bar is the moving one and no figure is shown. */
    const noFigure = !download || !(Number(download.done_gb) > 0 || Number(download.percent) > 0);
    const percent = !noFigure && Number.isFinite(download.percent) ? Math.max(0, Math.min(100, Number(download.percent))) : null;
    const numbers = noFigure ? (elapsed ? tr('{0} s elapsed', [elapsed]) : '') : [percent !== null ? `${Math.round(percent)}%` : '', download && Number.isFinite(download.done_gb) && Number.isFinite(download.total_gb) ? `${download.done_gb!.toFixed(1)} / ${download.total_gb!.toFixed(1)} GB` : '', eta].filter(Boolean).join(' · ');
    const words = tr(step || kindTitle);
    return <section className="st-card native-progress" data-state={job.state}>
        <div className="native-progress__row">
            <span className="native-progress__ring" aria-hidden="true"/>
            <div className="native-progress__text"><p className="native-progress__step" aria-live="polite">{words}</p>{numbers ? <p className="native-progress__numbers">{numbers}</p> : null}</div>
            {stoppable && running ? <button type="button" className="native-progress__stop" disabled={stopping} onClick={() => void stop()}>{tr(stopping ? 'Stopping…' : 'Stop')}</button> : null}
        </div>
        {running ? <div className="native-progress__bar" role="progressbar" aria-label={words} aria-valuemin={0} aria-valuemax={100} aria-valuenow={percent ?? undefined} data-indeterminate={percent === null || undefined}><i style={percent !== null ? { transform: `scaleX(${percent / 100})` } : undefined}/></div> : null}
        <DownloadParts parts={job.result?.install?.parts}/>
        {detailsText ? <details><summary className="small">{tr("Details")}</summary><pre className="small muted error-detail-text">{detailsText}</pre></details> : null}
        {error ? <ErrorNotice message={error}/> : null}
    </section>;
}

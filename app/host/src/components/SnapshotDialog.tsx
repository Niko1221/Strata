import '../styles/monitor-share.css';
import { useEffect, useMemo, useRef, useState } from 'react';
import { tr } from '../lib/i18n';
import { writeClipboardText } from '../lib/clipboard';
import { api } from '../lib/client';
import type { MonitorSnapshot } from '../lib/snapshot';
import { diagnosticsText, snapshotCard, type SnapshotOptions } from '../lib/snapshot-card';
import { asDataURL, saveSnapshot } from '../lib/snapshot-output';
import { shareImageToSocial } from '../lib/social-share';
import { Btn, Dialog, Icon, Seg } from './ui';

type Card = ReturnType<typeof snapshotCard>;
type Action = 'summary' | 'save' | 'x' | 'reddit';

function usePreview(card: Card, enabled: boolean) {
    const [image, setImage] = useState<{ card: Card; url?: string; blob?: Blob }>();
    useEffect(() => {
        if (!enabled) return;
        const controller = new AbortController();
        const signal = controller.signal;
        let url: string | undefined;
        void import('../lib/snapshot-image').then(({ renderSnapshot }) => renderSnapshot(card, signal))
            .then(blob => {
                if (signal.aborted) return;
                url = URL.createObjectURL(blob);
                setImage({ card, url, blob });
            }).catch(() => { if (!signal.aborted) setImage({ card }); });
        return () => {
            controller.abort();
            if (url) URL.revokeObjectURL(url);
        };
    }, [card, enabled]);
    // Never leave an older image available while a privacy change is rendering.
    return image?.card === card ? image : undefined;
}

export function SnapshotDialog({ snapshot, onClose }: { snapshot: MonitorSnapshot | null; onClose: () => void }) {
    return snapshot && <SnapshotSheet snapshot={snapshot} onClose={onClose}/>;
}

function SnapshotSheet({ snapshot: s, onClose }: { snapshot: MonitorSnapshot; onClose: () => void }) {
    const [options, setOptions] = useState<SnapshotOptions>({
        model: !!s.family, gpu: false, last: !s.current, system: false, requests: false,
    });
    const [busy, setBusy] = useState<Action>();
    const [copied, setCopied] = useState<Action>();
    const [notice, setNotice] = useState('');
    const [confirmed, setConfirmed] = useState(false);
    const [manualCopy, setManualCopy] = useState(false);
    const [browserSave, setBrowserSave] = useState(false);
    const [closing, setClosing] = useState(false);
    const [zoom, setZoom] = useState(false);
    const active = useRef(true);
    useEffect(() => {
        active.current = true;
        return () => { active.current = false; };
    }, []);
    useEffect(() => {
        if (!copied) return;
        const timer = setTimeout(() => setCopied(undefined), 1800);
        return () => clearTimeout(timer);
    }, [copied]);

    const card = useMemo(() => snapshotCard(s, options), [s, options]);
    const image = usePreview(card, !s.diagnostics && !closing);
    const text = s.diagnostics ? diagnosticsText(s, options, card.summary) : card.summary;
    const update = (key: keyof SnapshotOptions, value: boolean) => {
        setOptions({ ...options, [key]: value });
        setNotice('');
        setConfirmed(false);
        setCopied(undefined);
        setManualCopy(false);
        setZoom(false);
    };
    const close = () => { active.current = false; setClosing(true); };
    const toggle = (key: keyof SnapshotOptions, label: string) => (
        <label><input type="checkbox" checked={options[key]} disabled={!!busy}
            onChange={event => update(key, event.target.checked)}/>{label}</label>
    );

    const saveImageFile = async (blob: Blob) => {
        const desktop = !s.diagnostics && !browserSave && '__TAURI_INTERNALS__' in window;
        const date = new Date(s.capturedAt).toISOString().slice(0, 10);
        const filename = 'Strata-Monitor-' + date + (s.diagnostics ? '.txt' : '.png');
        return saveSnapshot(blob, filename, () => active.current, desktop ? async file => {
            const data = await asDataURL(file);
            if (!active.current) return { cancelled: true };
            return api.post('/api/monitor/snapshot', { data, filename });
        } : undefined);
    };

    async function perform(action: Action) {
        if (busy) return;
        setBusy(action);
        setNotice('');
        setConfirmed(false);
        setCopied(undefined);
        setManualCopy(false);
        const desktop = !s.diagnostics && !browserSave && '__TAURI_INTERNALS__' in window;
        try {
            if (action === 'save') {
                const blob = s.diagnostics ? new Blob([text], { type: 'text/plain;charset=utf-8' }) : image?.blob;
                if (!blob) return;
                const result = await saveImageFile(blob);
                if (result && active.current) {
                    setNotice('saved' in result ? tr('Saved {0}', [result.name]) : tr('Download started'));
                    setConfirmed(true);
                }
                return;
            }
            if (action === 'summary') {
                if (!await writeClipboardText(text)) throw new Error('Clipboard unavailable');
                if (active.current) {
                    setNotice(tr('Text copied'));
                    setCopied('summary');
                    setConfirmed(true);
                }
                return;
            }
            if (!image?.blob) return;
            const shareText = [
                'Strata · ' + card.title,
                card.subtitle,
                card.value !== '—' ? (card.value + ' ' + card.unit).trim() : '',
                'stratamoe.com',
            ].filter(Boolean).join(' · ');
            const shared = await shareImageToSocial({
                target: action,
                blob: image.blob,
                text: shareText,
                title: 'Strata · ' + card.title + (card.value !== '—' ? ' (' + (card.value + ' ' + card.unit).trim() + ')' : ''),
                saveFallback: async () => {
                    const result = await saveImageFile(image.blob!);
                    return !!result;
                },
            });
            if (active.current) {
                setNotice(shared.notice);
                setConfirmed(shared.copied || shared.saved);
                if (shared.copied) setCopied(action);
            }
        } catch {
            if (!active.current) return;
            if (action === 'summary') {
                setManualCopy(true);
                setNotice(tr('Select the text and copy it manually.'));
            } else {
                if (desktop) setBrowserSave(true);
                setNotice(desktop ? tr('Could not save the image. Try downloading it instead.') : tr('Download failed. Try again.'));
            }
        } finally {
            if (active.current) setBusy(undefined);
        }
    }

    return <Dialog open onClose={close} closing={closing} onClosed={onClose}
        title={s.diagnostics ? tr('Export diagnostics') : tr('Share snapshot')} className="monitor-share"
        headerActions={s.last && s.current && <Seg value={options.last ? 'last' : 'now'} ariaLabel={tr('Snapshot source')}
            onChange={value => update('last', value === 'last')}
            options={[{ value: 'now', label: tr('At capture'), disabled: !!busy }, { value: 'last', label: tr('Last reply'), disabled: !!busy }]}/>}
        actions={s.diagnostics ? <>
            <Btn icon={copied === 'summary' ? 'check' : 'copy'} disabled={!!busy} onClick={() => perform('summary')}>
                {tr('Copy text')}
            </Btn>
            <Btn icon="download" variant="primary" disabled={!!busy} onClick={() => perform('save')}>
                {busy === 'save' ? tr('Saving…') : tr('Save text')}
            </Btn>
        </> : <>
            <Btn icon="download" variant="primary" disabled={!image?.blob || !!busy} onClick={() => perform('save')}>
                {busy === 'save' ? tr('Saving…') : tr('Save Image')}
            </Btn>
            <Btn icon={copied === 'x' ? 'check' : 'social-x'} disabled={!image?.blob || !!busy} onClick={() => perform('x')}>
                {tr('Share to X')}
            </Btn>
            <Btn icon={copied === 'reddit' ? 'check' : 'reddit'} disabled={!image?.blob || !!busy} onClick={() => perform('reddit')}>
                {tr('Share to Reddit')}
            </Btn>
        </>}>
        {!s.diagnostics && <div className="snapshot-preview" aria-busy={!image}>
            {image?.url ? <button className="monitor-share-image" aria-label={zoom ? tr('Fit image') : tr('View full size')}
                onClick={() => setZoom(!zoom)} aria-pressed={zoom} aria-description={text}>
                <img alt={text} src={image.url}/>
                <span><Icon name="expand" size={18}/></span>
            </button> : image ? <div role="alert">
                <p>{tr('The preview could not be prepared.')}</p>
                <Btn icon="refresh" onClick={() => update('model', options.model)}>{tr('Try again')}</Btn>
            </div> : <p role="status">{tr('Preparing image…')}</p>}
        </div>}
        <div className="monitor-share-options">
            {s.family && toggle('model', tr('Model name'))}
            {s.gpuName && toggle('gpu', tr('GPU name'))}
            {s.diagnostics && toggle('system', tr('System readings'))}
            {s.diagnostics && s.requests.length > 0 && toggle('requests', tr('Recent requests ({0})', [s.requests.length]))}
            {!s.diagnostics && <span className="small muted" dir="ltr">PNG · 1600 × 900</span>}
        </div>
        {(s.diagnostics || manualCopy) && <pre tabIndex={0} className="monitor-share-text">{text}</pre>}
        <div className="monitor-share-feedback small">
            <span className={confirmed ? 'monitor-share-notice monitor-share-notice--confirmed' : 'muted'} role="status">
                {confirmed && <Icon name="check" size={15}/>}
                {notice || (s.diagnostics
                    ? tr('Only the text shown above will be exported.')
                    : tr('Only the details above are included. Nothing is posted.'))}
            </span>
        </div>
    </Dialog>;
}

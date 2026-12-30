import { useEffect, useRef, useState, type ComponentProps } from 'react';
import { plainFailure } from '../lib/plain-errors';
import { tr } from '../lib/i18n';
import { Btn, ErrorNotice, Icon } from './ui';
import '../styles/model-feedback.css';

/** A placeholder for unknown inventory. Never imply a count or transfer progress. */
export function ModelsLoading({ label = tr('Checking installed models…'), retry }: {
    label?: string;
    retry?: () => Promise<void>;
}) {
    const [slow, setSlow] = useState(false);
    useEffect(() => {
        if (!retry || slow) return;
        const timer = setTimeout(() => setSlow(true), 8000);
        return () => clearTimeout(timer);
    }, [!!retry, slow]);
    return <section className="models-loading">
        <div className="models-loading__label">
            <Icon name="layers" size={18}/><span role="status">{label}</span>
            {slow && retry && <><span className="small muted">{tr('This is taking longer than usual.')}</span><RetryButton retry={retry}/></>}
        </div>
        <div className="st-card models-loading__list" aria-busy="true" aria-hidden="true">
            {[0, 1, 2].map(n => <div key={n}><i/><span><i/><i/></span><i/></div>)}
        </div>
    </section>;
}

export function RetryButton({ retry, disabled }: { disabled?: boolean; retry: () => Promise<void> }) {
    const [pending, setPending] = useState(false);
    return <Btn icon="refresh" size="sm" disabled={disabled || pending} aria-busy={pending} onClick={() => {
        setPending(true);
        void retry().finally(() => setPending(false));
    }}>{tr(pending ? 'Checking…' : 'Retry')}</Btn>;
}

/** A read failure isn't a download failure. Keep the host text for diagnosis. */
export function ModelsReadError({ message, detail, retry, stale }: {
    message: string;
    detail: string;
    stale?: boolean;
    retry: () => Promise<void>;
}) {
    return <div className="models-read-error" data-stale={!!stale}>
        <ErrorNotice message={message} detail={detail} next={stale ? tr('Showing the last known list.') : undefined}/>
        <RetryButton retry={retry}/>
    </div>;
}

/** Surface an offscreen failure once, without stealing the active control's focus. */
export function ModelActionError(props: ComponentProps<typeof ErrorNotice>) {
    const ref = useRef<HTMLDivElement>(null);
    useEffect(() => {
        const node = ref.current;
        if (!node) return;
        const area = node.closest('.dialog-body, .main__body')?.getBoundingClientRect();
        const rect = node.getBoundingClientRect();
        if (rect.top < (area?.top ?? 0) || rect.bottom > (area?.bottom ?? innerHeight))
            node.scrollIntoView({ block: 'nearest', behavior: 'instant' });
    }, [props.message]);
    const long = props.message.length > 220 || props.message.includes('\n');
    const technical = long && plainFailure(props.message).kind === 'plain';
    return <div ref={ref} className="model-action-error"><ErrorNotice {...props}
        message={technical ? tr('Something went wrong.') : props.message}
        detail={technical ? [props.message, props.detail].filter(Boolean).join('\n') : props.detail}/></div>;
}

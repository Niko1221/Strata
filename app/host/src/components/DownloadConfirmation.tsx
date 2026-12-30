import type { ReactNode } from 'react';
import { tr } from '../lib/i18n';
import { Btn } from './ui';

/** A held key or the second click of a double click cannot approve a revision. */
export function DownloadGuard({ children }: { children: ReactNode }) {
    return <span className="download-confirmation" onKeyDownCapture={e => {
        if (e.repeat && (e.key === 'Enter' || e.key === ' ')) e.preventDefault();
    }} onClickCapture={e => { if (e.detail > 1) e.stopPropagation(); }}>{children}</span>;
}

/** Keep focus during a check. A changed offer needs a fresh activation before
 * the updated download can be confirmed, even on a very fast connection. */
export function DownloadConfirmation({ busy, revised, label, acknowledge, submit }: {
    busy: boolean; revised: boolean; label: string; acknowledge: () => void; submit: () => void;
}) {
    return <DownloadGuard>
        <Btn variant="primary" aria-disabled={busy} aria-busy={busy} onClick={() => {
            if (!busy) (revised ? acknowledge : submit)();
        }}>{busy ? tr('Checking…') : revised ? tr('Continue') : label}</Btn>
    </DownloadGuard>;
}

export function LoadAfterChoice({ value, onChange, disabled }: {
    value: boolean; onChange: (value: boolean) => void; disabled?: boolean;
}) {
    return <label className="check-row small load-after-choice">
        <input type="checkbox" checked={value} disabled={disabled} onChange={event => onChange(event.target.checked)}/>
        <span>{tr('Load when finished')}</span>
    </label>;
}

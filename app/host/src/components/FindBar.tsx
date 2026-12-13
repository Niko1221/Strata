import { tr } from '../lib/i18n';
import type { RefObject } from 'react';
import { Icon } from './ui';

export function FindBar({ open, query, total, current, inputRef, onQuery, onNext, onPrev, onClose }: {
    open: boolean;
    query: string;
    total: number;
    current: number;
    inputRef: RefObject<HTMLInputElement | null>;
    onQuery: (query: string) => void;
    onNext: () => void;
    onPrev: () => void;
    onClose: () => void;
}) {
    if (!open)
        return null;
    return (<div className="findbar" role="search" aria-label={tr('Find in chat')}>
      <Icon name="search" size={15}/>
      <input ref={inputRef} className="st-input st-input--bare findbar__input" type="search" placeholder={`${tr('Find in chat')}…`} aria-label={tr('Find in chat')} value={query} onChange={e => onQuery(e.target.value)} onKeyDown={e => {
            if (e.key === 'Escape') {
                e.preventDefault();
                e.stopPropagation();
                onClose();
                return;
            }
            if (e.key === 'Enter') {
                e.preventDefault();
                if (e.shiftKey)
                    onPrev();
                else
                    onNext();
            }
        }}/>
      <span className="findbar__count" role="status" aria-live="polite">{query ? total ? tr('{0} of {1}', [current + 1, total]) : tr('No matches') : ''}</span>
      <button type="button" className="st-btn st-btn--icon" title={tr('Previous match')} aria-label={tr('Previous match')} disabled={!total} onClick={onPrev}>
        <Icon name="arrow-up" size={15}/>
      </button>
      <button type="button" className="st-btn st-btn--icon" title={tr('Next match')} aria-label={tr('Next match')} disabled={!total} onClick={onNext}>
        <Icon name="chevron" size={15}/>
      </button>
      <button type="button" className="st-btn st-btn--icon" title={tr('Close')} aria-label={tr('Close')} onClick={onClose}>
        <Icon name="x" size={15}/>
      </button>
    </div>);
}

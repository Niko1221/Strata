import type { RefObject } from 'react';
import { tr } from '../lib/i18n';
import { useImeKeys } from '../lib/ime-keys';
import { Icon } from './ui';

export function FindBar({
  open,
  query,
  total,
  current,
  inputRef,
  onQuery,
  onNext,
  onPrev,
  onClose,
}: {
  open: boolean;
  query: string;
  total: number;
  current: number;
  inputRef: RefObject<HTMLInputElement | null>;
  onQuery: (value: string) => void;
  onNext: () => void;
  onPrev: () => void;
  onClose: () => void;
}) {
  const ime = useImeKeys();
  if (!open) return null;
  const hasQuery = !!query.trim();
  const countText = !hasQuery
    ? ''
    : total > 0
      ? tr('{0} of {1}', [current + 1, total])
      : tr('No matches');

  return (
    <div className="findbar" role="search" aria-label={tr('Find in chat')}>
      <Icon name="search" size={15} className="findbar__icon"/>
      <input
        ref={inputRef}
        type="search"
        className="st-input findbar__input"
        value={query}
        placeholder={tr('Find in chat')}
        aria-label={tr('Find in chat')}
        autoComplete="off"
        spellCheck={false}
        onChange={e => onQuery(e.target.value)}
        {...ime.events}
        onKeyDown={e => {
          if (ime.owns(e)) return;
          if ((e.ctrlKey || e.metaKey) && !e.shiftKey && !e.altKey && e.key.toLowerCase() === 'f') {
            e.preventDefault();
            e.stopPropagation();
            e.currentTarget.select();
            return;
          }
          if (e.key === 'Escape') {
            e.preventDefault();
            e.stopPropagation();
            onClose();
            return;
          }
          if (e.key === 'Enter') {
            e.preventDefault();
            if (!total) return;
            if (e.shiftKey) onPrev();
            else onNext();
          }
        }}
      />
      <span className="findbar__count" role="status" aria-live="polite" data-empty={hasQuery && total === 0 || undefined}>
        {countText}
      </span>
      <button
        type="button"
        className="st-btn st-btn--icon findbar__btn"
        title={tr('Previous match')}
        aria-label={tr('Previous match')}
        disabled={!total}
        onClick={onPrev}
      >
        <Icon name="arrow-up" size={15}/>
      </button>
      <button
        type="button"
        className="st-btn st-btn--icon findbar__btn findbar__btn--next"
        title={tr('Next match')}
        aria-label={tr('Next match')}
        disabled={!total}
        onClick={onNext}
      >
        <Icon name="chevron" size={15}/>
      </button>
      <button
        type="button"
        className="st-btn st-btn--icon findbar__btn"
        title={tr('Close')}
        aria-label={tr('Close')}
        onClick={onClose}
      >
        <Icon name="x" size={15}/>
      </button>
    </div>
  );
}

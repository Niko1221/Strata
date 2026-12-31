import { useLayoutEffect, useRef, useState, type RefObject } from 'react';
import { tr } from '../lib/i18n';
import { useImeKeys } from '../lib/ime-keys';
import { Btn, Icon, IconBtn } from './ui';

export function SearchField({ value, onChange, label, placeholder, className = '', inputRef, initial }: {
    value: string;
    onChange: (value: string) => void;
    label: string;
    placeholder: string;
    className?: string;
    inputRef?: RefObject<HTMLInputElement | null>;
    initial?: boolean;
}) {
    const local = useRef<HTMLInputElement>(null);
    const input = inputRef ?? local;
    const ime = useImeKeys();
    function clear() { onChange(''); input.current?.focus(); }
    return <div className={'list-search ' + className}>
        <Icon name="search" size={16}/>
        <input ref={input} className="st-input" data-initial-focus={initial || undefined} type="search"
            aria-label={label} placeholder={placeholder} value={value}
            onChange={e => onChange(e.target.value)} {...ime.events}
            onKeyDown={e => {
                if (ime.owns(e) || e.key !== 'Escape' || !value) return;
                e.preventDefault();
                clear();
            }}/>
        {value && <IconBtn name="x" size={15} title={tr('Clear search')} onClick={clear}/>}
    </div>;
}

export function ListLoading({ label }: { label: string }) {
    return <div className="list-loading" role="status">
        <span className="small muted">{label}</span>
        <div aria-hidden="true"><i/><i/><i/></div>
    </div>;
}

// Filter first, then render a batch. Give focus to the first newly shown
// control so expanding the last batch never drops the keyboard back to body.
const batch = 24;
export function useListWindow(key: string) {
    const [expanded, setExpanded] = useState<{ key: string; end: number } | null>(null);
    const firstNew = useRef<number | null>(null);
    const root = useRef<HTMLDivElement>(null);
    if (expanded && key !== expanded.key) setExpanded(null);
    const end = expanded?.end ?? batch;
    useLayoutEffect(() => {
        if (firstNew.current === null) return;
        const row = root.current?.querySelectorAll<HTMLElement>('[data-list-item]')[firstNew.current];
        firstNew.current = null;
        const target = row?.matches('button') ? row : row?.querySelector<HTMLElement>('button:enabled, a[href]');
        target?.focus({ preventScroll: true });
        target?.scrollIntoView({ block: 'nearest' });
    }, [end]);
    const more = (total: number) => total > end && <div className="list-more">
        <Btn size="sm" iconRight="chevron" onClick={() => {
            firstNew.current = end;
            setExpanded({ key, end: end + batch });
        }}>{tr('Show {0} more', [Math.min(total - end, batch)])}</Btn>
    </div>;
    function reveal(index: number) {
        if (index >= end) setExpanded({ key, end: Math.ceil((index + 1) / batch) * batch });
    }
    return { root, end, more, reveal };
}

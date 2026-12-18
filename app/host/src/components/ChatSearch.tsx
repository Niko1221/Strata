import '../styles/chat-search.css';
import { useEffect, useMemo, useRef, useState } from 'react';
import { tr } from '../lib/i18n';
import { Icon } from './ui';
import { Popover } from './Popover';
import { searchMessages } from '../lib/chat-search';
import { useImeKeys } from '../lib/ime-keys';
import type { Session } from '../lib/types';

/** A small round button that jumps to the previous or next message holding the search. */
function NavBtn({ down, title, onClick, disabled }: { down: boolean; title: string; onClick: () => void; disabled?: boolean }) {
    return <button type="button" className="st-btn st-btn--icon chat-search__nav" title={tr(title)} aria-label={tr(title)} onClick={onClick} disabled={disabled}>
        <span className="chat-search__arrow" data-down={down || undefined}><Icon name="arrow-up" size={15}/></span>
    </button>;
}

/**
 * Settings-free chat search: find text inside the current conversation and jump between the messages that hold it. The button lives in the
 * chat toolbar; the search itself is a popover so the toolbar stays uncluttered. Matching messages are marked while the search is open, and
 * the highlight is cleared when it closes or the chat changes.
 */
export function ChatSearch({ session }: { session: Session | null }) {
    const [open, setOpen] = useState(false);
    const [query, setQuery] = useState('');
    const [index, setIndex] = useState(0);
    const btnRef = useRef<HTMLButtonElement>(null);
    const inputRef = useRef<HTMLInputElement>(null);
    const ime = useImeKeys();
    const sessionId = session?.id ?? null;
    const matches = useMemo(() => (session ? searchMessages(session.messages, query) : []), [session?.messages, query]);

    // A new query starts at the first match.
    useEffect(() => { setIndex(0); }, [query]);
    // Focus the box as soon as the search opens, so typing finds right away.
    useEffect(() => { if (open) inputRef.current?.focus(); }, [open]);
    // Mark the messages that hold the text while the search is open; clear the marks when it closes or the chat changes.
    useEffect(() => {
        if (!open) return;
        const hits = new Set(matches);
        for (const el of document.querySelectorAll('[data-message-id]')) {
            if (hits.has(el.getAttribute('data-message-id') ?? '')) el.setAttribute('data-search-hit', 'true');
            else el.removeAttribute('data-search-hit');
        }
        return () => { for (const el of document.querySelectorAll('[data-message-id][data-search-hit]')) el.removeAttribute('data-search-hit'); };
    }, [open, matches, sessionId]);

    const jump = (next: number) => {
        if (!matches.length) return;
        const i = ((next % matches.length) + matches.length) % matches.length;
        setIndex(i);
        document.querySelector(`[data-message-id="${CSS.escape(matches[i])}"]`)?.scrollIntoView({ block: 'center', behavior: 'smooth' });
    };

    if (!session) return null;
    const hasQuery = query.trim() !== '';
    return <>
        <button ref={btnRef} type="button" className="st-btn st-btn--icon" title={tr("Search in this chat")} aria-label={tr("Search in this chat")} aria-expanded={open} onClick={() => setOpen(v => !v)}><Icon name="search" size={17}/></button>
        {open && <Popover anchor={btnRef.current} title={tr("Search in this chat")} width={360} onClose={() => setOpen(false)}>
            <div className="chat-search">
                <input ref={inputRef} type="search" className="st-input" placeholder={tr("Search this conversation")} aria-label={tr("Search this conversation")} value={query}
                    onChange={e => setQuery(e.target.value)} {...ime.events}
                    onKeyDown={e => { if (ime.owns(e)) return; if (e.key === 'Enter') { e.preventDefault(); jump(index + (e.shiftKey ? -1 : 1)); } }}/>
                <div className="chat-search__bar">
                    {matches.length > 0
                        ? <span className="xs muted num">{tr('{0} of {1}', [index + 1, matches.length])}</span>
                        : hasQuery ? <span className="xs muted">{tr("No matches")}</span> : null}
                    <span className="spacer"/>
                    <NavBtn down={false} title={tr("Previous match")} onClick={() => jump(index - 1)} disabled={matches.length === 0}/>
                    <NavBtn down title={tr("Next match")} onClick={() => jump(index + 1)} disabled={matches.length === 0}/>
                </div>
            </div>
        </Popover>}
    </>;
}
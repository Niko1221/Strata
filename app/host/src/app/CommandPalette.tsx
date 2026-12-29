import {openChatHistory} from '../lib/chat-history';
import {sessionTitle} from '../lib/session-title';
import { tr } from '../lib/i18n';
import { bindingKeys, useBindings } from '../lib/shortcut-bindings';
/** ⌘K palette — jump to a screen or run an engine action. */
import { useEffect, useMemo, useRef, useState } from 'react';
import { useSurfaceFocus } from '../lib/focus';
import { cx } from '../lib/format';
import { go, selectSession, setActiveWorkspace, setPalette, useStore } from '../lib/store';
import { highlight, parseScope, rank } from '../lib/fuzzy';
import { useImeKeys } from '../lib/ime-keys';
import { Btn, Icon, IconBtn, type IconName } from '../components/ui';
import { getCommands, runCommand, MOD } from '../lib/commands';
interface Command {
    id: string;
    label: string;
    hint?: string;
    icon: IconName;
    /** Marks an action that changes or removes something, so it is not mistaken
     *  for navigation. */
    danger?: boolean;
    /** The keyboard binding, shown so the palette teaches the shortcut. */
    keys?: string[];
    /** Which scope this belongs to; `>` narrows to commands. */
    scope: 'command' | 'session' | 'workspace';
    /** Extra words that should find this entry. The label stays human; aliases
     *  cover what people actually type. */
    keywords?: string;
    group: 'Go to' | 'Session' | 'Engine' | 'Model' | 'Navigation' | 'Chat';
    run: () => void;
}
import type { Session, Workspace } from '../lib/types';
const EMPTY_SESSIONS: Session[] = [];
const EMPTY_WORKSPACES: Workspace[] = [];
export function CommandPalette({ open }: {
    open: boolean;
}) {
    const bindings = useBindings();
    const language = useStore(s => s.language);
    const [query, setQuery] = useState('');
    const [cursor, setCursor] = useState(0);
    const [limit, setLimit] = useState(40);
    const ime = useImeKeys();
    const inputRef = useRef<HTMLInputElement>(null);
    const library = useStore((s) => (open ? s.library : null));
    const loaded = library?.loaded ?? null;
    // Focus and query reset follow the open state now that the palette stays
    // mounted (so closing can animate rather than unmount mid-flight).
    // Focus, trapping and restoring are shared with every other overlay; see
    // src/lib/focus.ts for why a plain focus() call here did not work.
    const modalRef = useRef<HTMLDivElement>(null);
    useSurfaceFocus(open, modalRef, inputRef);
    useEffect(() => {
        if (!open) {
            setQuery('');
            setCursor(0);
            setLimit(40);
        }
    }, [open]);
    const activeId = useStore(s => (open ? s.activeSession : null));
    const sessions = useStore((s) => (open ? s.sessions : EMPTY_SESSIONS));
    const workspaces = useStore((s) => (open ? s.workspaces : EMPTY_WORKSPACES));
    const commands = useMemo<Command[]>(() => !open ? [] : getCommands()
        .filter(c => c.palette !== false && (!c.available || c.available()))
        .map(c => ({ ...c, label: tr(c.label), hint: tr(c.hint), scope: 'command', keys: c.binding ? bindingKeys(c.binding, MOD) : undefined, run: () => runCommand(c) })), [open, library, loaded, activeId, sessions, bindings, language]);
    // Conversations and workspaces are reachable from here so the palette is a
    // real launcher rather than a screen switcher.
    const extras = useMemo<Command[]>(() => {
        if (!open)
            return [];
        const rows: Command[] = sessions.filter(s => !s.trashedAt).map((sess) => ({
            id: `session:${sess.id}`,
            label: sessionTitle(sess),
            icon: 'chat',
            group: 'Go to',
            scope: 'session',
            run: () => {
                selectSession(sess.id);
                go('chat', sess.id);
            },
        }));
        for (const w of workspaces) {
            rows.push({
                id: `workspace:${w.id}`,
                label: w.name,
                hint: w.path,
                icon: 'folder',
                group: 'Go to',
                scope: 'workspace',
                run: () => {
                    setActiveWorkspace(w.id);
                    go('chat');
                },
            });
        }
        return rows;
    }, [open, sessions, workspaces, language]);
    const all = useMemo(() => (!open ? [] : [...commands, ...extras]), [open, commands, extras]);
    /** Ranked, scoped and explained: the match indices drive the highlighting. */
    const filtered = useMemo(() => {
        if (!open)
            return [];
        const { scope, term } = parseScope(query);
        const pool = !query.trim() ? [...commands.filter(c => ['new', 'go:models', 'go:monitor', 'go:tasks', 'go:skills', 'go:serving', 'go:settings'].includes(c.id)), ...extras.filter(c => c.scope === 'session' && c.id !== `session:${activeId}`).slice(0, 4)] : scope === 'all' ? all : all.filter((c) => c.scope === scope);
        const ranked = rank(term, pool, (c) => [c.label, c.keywords ?? '', c.hint ?? '']).map(({ item, indices }) => ({
            ...item,
            indices,
        }));
        if (scope === 'session' && term.trim()) {
            ranked.push({
                id: 'history:query', label: tr('Search all messages for “{0}”', [term.slice(0, 80)]),
                scope: 'session', icon: 'search', group: 'Go to', indices: [], run: () => openChatHistory(term),
            });
        }
        return ranked;
    }, [open, all, query, commands, extras, activeId]);
    const listRef = useRef<HTMLDivElement>(null);
    function search(value: string) {
        setQuery(value);
        setCursor(0);
        setLimit(40);
        if (listRef.current) listRef.current.scrollTop = 0;
    }
    function clear() { search(''); inputRef.current?.focus(); }
    const shown = Math.max(limit, cursor + 1);
    const groups = useMemo(() => {
        const map = new Map<string, (Command & {
            indices: number[];
        })[]>();
        for (const c of filtered) {
            const arr = map.get(c.group) ?? [];
            arr.push(c);
            map.set(c.group, arr);
        }
        return [...map.entries()];
    }, [filtered]);
    const flat = useMemo(() => groups.flatMap(([, items]) => items), [groups]);
    // Group before paging, so loading the next batch never moves existing rows.
    const grouped = useMemo(() => {
        let left = shown;
        return groups.map(([name, rows]) => {
            const visible = rows.slice(0, Math.max(left, 0));
            left -= visible.length;
            return [name, visible] as const;
        }).filter(([, rows]) => rows.length);
    }, [groups, shown]);
    const activeIndex = Math.min(cursor, flat.length - 1);
    // Grouping changes the order. Scroll the same element that Enter will run.
    const selectedCmdId = flat[activeIndex]?.id;
    useEffect(() => {
        if (open && selectedCmdId) document.getElementById('command-' + selectedCmdId)?.scrollIntoView({ block: 'nearest' });
    }, [open, selectedCmdId]);
    function extend() { setLimit(n => Math.min(n + 40, filtered.length)); }
    const onKeyDown = (e: React.KeyboardEvent) => {
        // A key that belongs to the IME (the Enter that commits a conversion, an arrow in its candidate list) is not the palette's (#5071).
        if (ime.owns(e))
            return;
        if (e.key === 'ArrowDown') {
            e.preventDefault();
            if (!flat.length) return;
            if (activeIndex + 1 >= shown && shown < flat.length) extend();
            setCursor(Math.min(filtered.length - 1, activeIndex + 1));
        }
        else if (e.key === 'ArrowUp') {
            e.preventDefault();
            setCursor(Math.max(0, activeIndex - 1));
        }
        else if (e.key === 'Enter') {
            e.preventDefault();
            if (!flat[activeIndex]) return;
            setPalette(false);
            flat[activeIndex].run();
        }
        else if (e.key === 'Escape' && query) {
            e.preventDefault();
            clear();
        }
    };
    let index = -1;
    return (<>
      <div className="scrim" data-open={open} onClick={() => setPalette(false)} aria-hidden="true"/>
      <div ref={modalRef} className="modal" data-open={open} role="dialog" aria-modal="true" aria-label={tr("Command palette")} inert={!open}>
        <div className="modal__head">
          <Icon name="search" size={18}/>
          <input ref={inputRef} className="st-input st-input--bare" style={{ flex: 1 }} placeholder={tr("Search chats, screens or actions…")} aria-label={tr("Search commands")} aria-activedescendant={flat[activeIndex] ? `command-${flat[activeIndex].id}` : undefined} value={query} role="combobox" aria-controls="command-list" aria-expanded={open} aria-autocomplete="list" onChange={(e) => search(e.target.value)} {...ime.events} onKeyDown={onKeyDown}/>
          {query && <IconBtn name="x" title={tr('Clear search')} onClick={clear}/>}
        </div>
        {open && !flat.length && <div className="palette__empty small muted">
          <Icon name="search" size={28}/>
          <p role="status">{tr("Nothing matches “{0}”. Try > for commands, # for conversations, or @ for workspaces.", [query.slice(0, 80) + (query.length > 80 ? '…' : '')])}</p>
          <Btn size="sm" onClick={clear}>{tr('Clear search')}</Btn>
        </div>}
        <div className="palette__list" id="command-list" role="listbox" aria-label={tr("Search commands")} ref={listRef} onScroll={e => {
            const list = e.currentTarget;
            if (shown < flat.length && list.scrollTop + list.clientHeight >= list.scrollHeight - 80) extend();
        }}>
          {tr(grouped.map(([group, items]) => (<div key={group} style={{ marginBottom: 6 }}>
                <div className="navgroup__label" style={{ padding: '8px 12px 4px' }}>
                  {tr(group)}
                </div>
                {tr(items.map((c) => {
                index += 1;
                const active = index === activeIndex;
                const i = index;
                return (<button key={c.id} id={`command-${c.id}`} type="button" role="option" tabIndex={-1} className={cx('navitem', 'palette__row')} data-danger={c.danger || undefined} aria-selected={active} onMouseMove={() => { if (!active) setCursor(i); }} onClick={() => {
                        setPalette(false);
                        c.run();
                    }}>
                      <Icon name={c.icon}/>
                      <span className="navitem__text">
                        {/* The matched characters are emphasised so a fuzzy hit
                explains itself instead of looking like a mistake. */}
                        {tr(highlight(c.label, c.indices).map((part, k) => part.hit ? (<mark key={k}>{part.text}</mark>) : (<span key={k}>{part.text}</span>)))}
                      </span>
                      {tr(c.hint ? <span className="navitem__meta">{c.hint}</span> : null)}
                      {tr(c.keys?.length ? (<span className="palette__keys">
                          {tr(c.keys.map((k) => (<kbd key={k}>{tr(k)}</kbd>)))}
                        </span>) : null)}
                    </button>);
            }))}
              </div>)))}
        </div>
        <div className="palette__foot">
          {flat.length > 0 && <span className="palette__hint"><kbd className="kbd">Enter</kbd>{tr("Open")}</span>}
          <span className="spacer"/>
          <span className="palette__hint"><kbd className="kbd">esc</kbd>{tr(query ? 'Clear search' : 'Close')}</span>
        </div>
      </div>
    </>);
}

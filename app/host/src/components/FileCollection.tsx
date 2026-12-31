import { useLayoutEffect, useRef, useState } from 'react';
import { type PreviewArtifact, artifactLabel } from '../lib/artifacts';
import { useFileReader } from '../lib/chat-files';
import { type ChatFile, type FileOrigin } from '../lib/file-index';
import { fileSize } from '../lib/deliverables';
import { relTime } from '../lib/format';
import { tr } from '../lib/i18n';
import { useImeKeys } from '../lib/ime-keys';
import { ErrorNotice, Icon, IconBtn, Select } from './ui';
import { SearchField, useListWindow } from './ListTools';

const groups: [FileOrigin, string][] = [
    ['draft', 'In your draft'], ['added', 'You added'], ['created', 'Created by Strata'], ['preview', 'Preview only'],
];

type Kind = ChatFile['kind'];
const label = (kind: Kind) => tr(kind === 'other' ? 'Other' : artifactLabel(kind));
const glyph = (kind: Kind) => kind === 'image' ? 'image' : kind === 'video' || kind === 'audio' ? 'play' : kind === 'website' ? 'computer' : 'file';

function details(file: ChatFile) {
    const ext = /\.([a-z0-9]{1,8})$/i.exec(file.name)?.[1];
    const type = ext ? ext.toUpperCase() : label(file.kind);
    const state = file.origin === 'draft' ? tr('Ready to send') : file.origin === 'preview' ? tr('Not sent')
        : file.disk ? tr('Current file') : file.at ? tr(relTime(file.at)) : null;
    return [type, file.size != null ? fileSize(file.size) : null, state].filter(Boolean).join(' · ');
}

export interface FileView {
    search: string;
    origin: string;
    kind: string;
    scroll: number;
    lastId?: string;
}
export function emptyView(): FileView {
    return { search: '', origin: '', kind: '', scroll: 0 };
}

export function FileCollection({ files, sessionId, onPreview, onJump, onRemovePreview, view }: {
    files: ChatFile[];
    sessionId?: string;
    onPreview: (item: PreviewArtifact) => void;
    onJump: (messageId: string) => void;
    onRemovePreview?: (id: string) => void;
    view: FileView;
}) {
    const [search, setSearch] = useState(view.search);
    const [origin, setOrigin] = useState(view.origin);
    const [kind, setKind] = useState(view.kind);
    const { busy, failure, open } = useFileReader(sessionId, onPreview);
    const searchRef = useRef<HTMLInputElement>(null);
    const ime = useImeKeys();
    const words = search.toLowerCase().trim().split(/\s+/);
    const filtered = files.filter(f => {
        if (origin && f.origin !== origin || kind && f.kind !== kind) return false;
        const text = [f.name, f.path, label(f.kind)].join(' ').toLowerCase();
        return words.every(w => text.includes(w));
    });
    const results = groups.map(([id, title]) => ({ id, title, rows: filtered.filter(f => f.origin === id) })).filter(g => g.rows.length);
    const list = useListWindow(JSON.stringify([search, origin, kind]));
    const allRows = results.flatMap(g => g.rows);
    const originId = filtered[0]?.messageId;
    const commonMessage = originId && filtered.every(f => f.messageId === originId) ? originId : null;
    const kinds = new Set(files.map(f => f.kind));
    const filters = files.length > 8 || !!kind || !!origin;
    const restored = useRef(false);
    useLayoutEffect(() => {
        if (list.root.current) list.root.current.scrollTop = 0;
    }, [search, origin, kind]);
    useLayoutEffect(() => {
        if (restored.current) return;
        // Restore the exact row after looking at a preview, even past the first batch.
        const index = view.lastId ? allRows.findIndex(f => f.id === view.lastId) : -1;
        if (index >= list.end) { list.reveal(index); return; }
        if (list.root.current) list.root.current.scrollTop = view.scroll;
        if (index >= 0) list.root.current?.querySelectorAll<HTMLButtonElement>('.file-row__open')[index]?.focus({ preventScroll: true });
        else searchRef.current?.focus({ preventScroll: true });
        restored.current = true;
    }, [list.end]);
    function read(item: ChatFile) {
        Object.assign(view, { search, origin, kind, scroll: list.root.current?.scrollTop ?? 0, lastId: item.id });
        void open(item);
    }
    function clear() {
        setSearch('');
        setOrigin('');
        setKind('');
        searchRef.current?.focus();
    }
    let remaining = list.end;
    return <aside className="artifact-panel file-index" aria-label={tr('Files in this chat')}>
        <div id="artifact-content" role="tabpanel" aria-labelledby="current-preview-tab" className="file-index__panel">
            <div className="file-index__tools" {...ime.events} onKeyDown={event => {
                if (event.target !== searchRef.current || ime.owns(event) || !allRows.length) return;
                if (event.key === 'Enter') { event.preventDefault(); read(allRows[0]); }
                if (event.key === 'ArrowDown') { event.preventDefault(); list.root.current?.querySelector<HTMLButtonElement>('.file-row__open')?.focus(); }
            }}>
                <SearchField value={search} label={tr('Find a file')} inputRef={searchRef} initial
                    placeholder={tr('Find a file…')} onChange={setSearch}/>
                {filters && <div className="file-index__filters">
                    <Select ariaLabel={tr('File origin')} value={origin} onChange={setOrigin} options={[
                        { value: '', label: 'All sources' },
                        ...groups.filter(([id]) => origin === id || files.some(f => f.origin === id))
                            .map(([value, label]) => ({ value, label })),
                    ]}/>
                    <Select ariaLabel={tr('File type')} value={kind} onChange={setKind} translateLabels={false} options={[
                        { value: '', label: tr('All types') },
                        ...Array.from(kinds, value => ({ value, label: label(value) })),
                    ]}/>
                </div>}
                <span className="sr-only" role="status">{tr('{0} files', [filtered.length])}</span>
            </div>
            <div className="file-index__list" ref={list.root} onKeyDown={e => {
                if (e.key !== 'ArrowUp' && e.key !== 'ArrowDown') return;
                const buttons = Array.from(e.currentTarget.querySelectorAll<HTMLButtonElement>('.file-row__open'));
                const index = buttons.indexOf(e.target as HTMLButtonElement);
                if (index === -1) return;
                e.preventDefault();
                const next = index + (e.key === 'ArrowUp' ? -1 : 1);
                if (next < 0) searchRef.current?.focus();
                else if (next === buttons.length) e.currentTarget.querySelector<HTMLButtonElement>('.list-more button')?.focus();
                else buttons[next].focus();
            }}>
                {results.map(({ id, title, rows }) => {
                    if (remaining <= 0) return null;
                    const shown = rows.slice(0, remaining);
                    remaining -= shown.length;
                    return <section key={id} aria-label={tr(title)}>
                        <h3>{tr(title)}<span>{rows.length}</span></h3>
                        <div className="file-index__group">{shown.map(file =>
                            <div key={file.id} data-list-item className="file-row">
                                <button type="button" className="file-row__open" data-kind={file.kind}
                                    title={file.path || file.name} aria-busy={busy === file.id} onClick={() => read(file)}>
                                    <span className="file-row__badge"><Icon name={busy === file.id ? 'refresh' : glyph(file.kind)} size={18}/></span>
                                    <span className="file-row__name"><strong dir="auto">{file.name}</strong>
                                        <small>{details(file)}</small></span>
                                    <Icon name="chevron" size={14}/>
                                </button>
                                {file.messageId && !commonMessage && <IconBtn name="link" size={16}
                                    title={tr('Go to message for {0}', [file.name])} onClick={() => onJump(file.messageId!)}/>}
                                {file.origin === 'preview' && onRemovePreview && <IconBtn name="x" size={16}
                                    title={tr('Remove {0} from previews', [file.name])} onClick={() => {
                                        const index = allRows.indexOf(file);
                                        onRemovePreview(file.id);
                                        requestAnimationFrame(() => {
                                            const rows = list.root.current?.querySelectorAll<HTMLButtonElement>('.file-row__open');
                                            (rows?.[index] ?? rows?.[index - 1] ?? searchRef.current)?.focus();
                                        });
                                    }}/>}
                                {failure?.id === file.id && <ErrorNotice message={tr('Could not open {0}.', [file.name])}
                                    detail={failure.detail} action="Retry" onRetry={() => read(file)}/>}
                            </div>
                        )}</div>
                    </section>;
                })}
                {list.more(filtered.length)}
                {commonMessage && <button className="file-index__jump" type="button" onClick={() => onJump(commonMessage)}>
                    <Icon name="link" size={16}/>{tr('Go to message')}
                </button>}
                {!filtered.length && <div className="preview-state">
                    <Icon name={files.length ? 'search' : 'folder'} size={22}/>
                    <strong>{tr(files.length ? 'No matching files' : 'No files in this chat yet')}</strong>
                    {files.length ? <button className="st-btn" onClick={clear}>{tr('Clear filters')}</button>
                        : <span>{tr('Files you attach, create or preview will appear here.')}</span>}
                </div>}
            </div>
        </div>
    </aside>;
}

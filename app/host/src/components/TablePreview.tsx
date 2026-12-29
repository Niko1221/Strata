import { tr } from '../lib/i18n';
import { memo, useMemo, useRef, useState } from 'react';
import { useStore } from '../lib/store';
import { SearchField } from './ListTools';
import { Icon, IconBtn } from './ui';

import { parseCsv, visibleCsv } from '../lib/table-preview';
import { CopyBtn } from './CopyBtn';

export { parseCsv };

// Keep search and sort global. Only the current page needs DOM nodes, even in a long conversation.
export const TablePreview = memo(function TablePreview({ text, draft }: { text: string; draft?: boolean }) {
    const language = useStore(s => s.language);
    const [query, setQuery] = useState('');
    const [sort, setSort] = useState<{ column: number; desc: boolean } | null>(null);
    const [page, setPage] = useState(0);
    const wrap = useRef<HTMLDivElement>(null);
    const { headers, rows } = useMemo(() => {
        const [headers = [], ...rows] = parseCsv(text);
        // A short first row must not hide data in the following rows.
        for (const row of rows) while (headers.length < row.length) headers.push('');
        return { headers, rows };
    }, [text]);
    const sorted = useMemo(() => {
        if (!sort) return rows;
        const collator = new Intl.Collator(language, { numeric: true });
        return rows.slice().sort((a, b) => collator.compare(a[sort.column] ?? '', b[sort.column] ?? '') * (sort.desc ? -1 : 1));
    }, [rows, sort, language]);
    const term = query.trim().toLowerCase();
    const filtered = useMemo(() => {
        if (!term) return sorted;
        const words = term.split(/\s+/);
        return sorted.filter(row => {
            const line = row.join(' ').toLowerCase();
            return words.every(word => line.includes(word));
        });
    }, [sorted, term]);
    // Bound a page by both rows and cells for wide spreadsheets.
    const pageSize = Math.max(1, Math.min(100, Math.floor(2000 / headers.length)));
    const pages = Math.ceil(filtered.length / pageSize);
    const currentPage = Math.max(0, Math.min(page, pages - 1));
    const start = currentPage * pageSize;
    const visible = filtered.slice(start, start + pageSize);
    function go(next: number) {
        setPage(next);
        if (wrap.current) wrap.current.scrollTop = 0;
    }
    return <div className="table-preview">
        <div className="section-toolbar">
            <SearchField className="file-search" label={tr("Filter table")} placeholder={tr("Filter rows…")} value={query} onChange={value => { setQuery(value); go(0); }}/>
            <span className="small muted" role="status" aria-atomic="true">
                {filtered.length.toLocaleString(language)}{term && <> / {rows.length.toLocaleString(language)}</>}{tr(" rows · ")}{headers.length}{tr(" columns")}
            </span>
        </div>
        <div className="table-copy">
            <CopyBtn text={() => visibleCsv(headers, visible)} label="CSV" title="Copy visible rows"
                size={15} showLabel buttonLabel="Copy visible rows" disabled={!visible.length}/>
            <span className="small muted">{tr(visible.length === 1 ? '1 row and header' : '{0} rows and header', [visible.length])}</span>
            {draft && (term || pages > 1) && <span className="small muted" role="status">{tr('Sending includes all rows.')}</span>}
        </div>
        <div className="st-tablewrap" ref={wrap} tabIndex={0} role="region" aria-label={tr('Table rows')}>
            <table className="st-table" aria-label={tr('Table')}>
                <thead><tr>{headers.map((h, i) => <th key={i} scope="col" aria-sort={sort?.column === i ? sort.desc ? 'descending' : 'ascending' : 'none'}>
                    <button type="button" className="table-sort" onClick={() => {
                        setSort({ column: i, desc: sort?.column === i ? !sort.desc : false }); go(0);
                    }}>{h || i + 1}<Icon name="arrow-up" size={13}/></button>
                </th>)}</tr></thead>
                <tbody>{visible.map((r, i) => <tr key={i}>
                    {headers.map((_, j) => <td key={j} dir="auto">{r[j] ?? ''}</td>)}
                </tr>)}</tbody>
            </table>
        </div>
        {!filtered.length && <div className="preview-state" role="status">
            <Icon name={term ? 'search' : 'file'} size={24}/>
            <strong>{tr(term ? 'No matching rows' : 'This file is empty.')}</strong>
        </div>}
        {pages > 1 && <div className="table-pages">
            <IconBtn name="chevron" title={tr('Previous page')} disabled={!currentPage} onClick={() => go(currentPage - 1)}/>
            <span role="status" aria-atomic="true">{currentPage + 1} / {pages}</span>
            <IconBtn name="chevron" title={tr('Next page')} disabled={currentPage + 1 === pages} onClick={() => go(currentPage + 1)}/>
        </div>}
    </div>;
});

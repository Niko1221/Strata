/** Handles quoted fields and embedded newlines without evaluating cell content. */
export function parseCsv(text: string): string[][] {
    const rows: string[][] = [];
    let row: string[] = [], cell = '', quoted = false;
    for (let i = 0; i < text.length; i++) {
        const c = text[i];
        if (c === '"') {
            if (quoted && text[i + 1] === '"') {
                cell += '"';
                i++;
            }
            else
                quoted = !quoted;
        }
        else if (!quoted && (c === ',' || c === '\r' || c === '\n')) {
            row.push(cell);
            cell = '';
            if (c !== ',') {
                if (c === '\r' && text[i + 1] === '\n') i++;
                rows.push(row);
                row = [];
            }
        }
        else
            cell += c;
    }
    if (cell || row.length || (text.length && !/[\r\n]$/.test(text))) {
        row.push(cell);
        rows.push(row);
    }
    return rows;
}

/** Only copy the displayed page. Keep header order, quote delimiters and
 * embedded line breaks, and pad short rows just like the cells on screen. */
export function visibleCsv(headers: string[], rows: string[][]): string {
    if (!rows.length) return '';
    const escape = (cell: string) => /[",\r\n]/.test(cell) ? '"' + cell.replaceAll('"', '""') + '"' : cell;
    return [headers, ...rows].map(row => headers.map((_, i) => escape(row[i] ?? '')).join(',')).join('\n');
}

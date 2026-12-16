export const FIND_EVENT = 'strata:find-in-chat';

export interface FindPart {
    text: string;
    hit: boolean;
}

function escapeRegExp(value: string): string {
    return value.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

export function findParts(text: string, query: string): FindPart[] {
    if (!text)
        return [];
    if (!query)
        return [{ text, hit: false }];
    const pattern = new RegExp(escapeRegExp(query), 'gi');
    const parts: FindPart[] = [];
    let at = 0;
    for (let match = pattern.exec(text); match; match = pattern.exec(text)) {
        const start = match.index;
        if (start > at)
            parts.push({ text: text.slice(at, start), hit: false });
        parts.push({ text: match[0], hit: true });
        at = start + match[0].length;
    }
    if (!parts.length)
        return [{ text, hit: false }];
    if (at < text.length)
        parts.push({ text: text.slice(at), hit: false });
    return parts;
}

export function stepFind(current: number, total: number, delta: number): number {
    if (total <= 0)
        return 0;
    const next = (current + delta) % total;
    return next < 0 ? next + total : next;
}

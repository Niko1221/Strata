// Any indent, not CommonMark's 0-3 spaces: models put a fence inside a list item with 4 or more spaces, and the earlier rule (/^\s*```/) showed that as code.
const FENCE_LINE = /^[ \t]*(\x60{3,}|~{3,})(.*)$/;

export interface MarkdownFence {
    marker: string;
    length: number;
    info: string;
}

export function openFence(line: string): MarkdownFence | null {
    const match = FENCE_LINE.exec(line);
    if (!match || (match[1][0] === '`' && match[2].includes('`')))
        return null;
    return { marker: match[1][0], length: match[1].length, info: match[2].trim() };
}

export function closesFence(line: string, fence: MarkdownFence): boolean {
    const match = FENCE_LINE.exec(line);
    return !!match && match[1][0] === fence.marker && match[1].length >= fence.length && /^[ \t]*$/.test(match[2]);
}

import { tr } from '../lib/i18n';
import { useStore } from '../lib/store';
import { CopyBtn } from './CopyBtn';
/** Safe, dependency-free rendering of the Markdown structures used in answers. */
import { Fragment, Suspense, lazy, memo, useMemo, useState, type ReactNode } from 'react';
import { CodePreviewBtn } from './CodePreviewBtn';
import { codePreview } from '../lib/code-preview';
import { codeLanguageLabel } from '../lib/code-language';
import { isMermaidLanguage } from '../lib/mermaid-diagram';
import type { PreviewArtifact } from '../lib/artifacts';
import { SyntaxCode } from './SyntaxCode';
import { Dialog, Icon, IconBtn } from './ui';
import { MathView } from './MathView';
import { displayBlock, hasMath, splitMath } from '../lib/math';
import { imagePlan } from '../lib/markdown-images';
import { inlineParts, splitLinks } from '../lib/autolink';
import { closesFence, openFence, type MarkdownFence } from '../lib/markdown-fence';

const LazyMermaidDiagram = lazy(() => import('./MermaidDiagram'));
const FILE_BADGES: Record<string, string> = {
    ts: 'TS', tsx: 'TS', mts: 'TS', cts: 'TS',
    js: 'JS', jsx: 'JS', mjs: 'JS', cjs: 'JS',
    css: '{}', scss: '{}', less: '{}',
    json: '{}', jsonc: '{}', jsonl: '{}',
    html: '<>', htm: '<>', vue: '<>', svelte: '<>',
    md: 'MD', mdx: 'MD', txt: 'TXT', rst: 'MD',
    py: 'PY', pyi: 'PY', ipynb: 'PY',
    rs: 'RS', go: 'GO',
    c: 'C', cc: 'C++', cpp: 'C++', cxx: 'C++', cu: 'CU', cuh: 'CU', h: 'H', hpp: 'C++',
    sh: 'SH', bash: 'SH', zsh: 'SH', ps1: 'PS', bat: 'BAT', cmd: 'CMD',
    yaml: 'YML', yml: 'YML', toml: 'CFG', ini: 'CFG', xml: 'XML', sql: 'SQL',
    pdf: 'PDF', png: 'IMG', jpg: 'IMG', jpeg: 'IMG', webp: 'IMG', gif: 'IMG', svg: 'SVG',
    strata: 'MDL', gguf: 'MDL', safetensors: 'MDL',
};
const NON_FILE_WORDS = /^(node|next|nuxt|vue|react|solid|three|chart|d3|p5|nw|express|bun|deno)\.js$/i;
export interface InlineFileRef {
    badge: string;
    dir: string;
    name: string;
    loc: string;
}
export function parseInlineFileRef(raw: string): InlineFileRef | null {
    if (!raw || raw.length > 260 || /\s/.test(raw) || /^[a-z]{2,}[a-z0-9+.-]*:\/\//i.test(raw))
        return null;
    const locMatch = raw.match(/^(.*?)(:\d+(?::\d+)?(?:-L?\d+)?|#L\d+(?:-L?\d+)?)$/i);
    const pathPart = locMatch ? locMatch[1] : raw;
    const loc = locMatch ? locMatch[2] : '';
    const slash = Math.max(pathPart.lastIndexOf('/'), pathPart.lastIndexOf('\\'));
    const dir = slash >= 0 ? pathPart.slice(0, slash + 1) : '';
    const name = slash >= 0 ? pathPart.slice(slash + 1) : pathPart;
    if (!name || (!dir && NON_FILE_WORDS.test(name)))
        return null;
    if (/^(Dockerfile|Makefile|CMakeLists\.txt)$/i.test(name))
        return { badge: 'CFG', dir, name, loc };
    if (name.startsWith('.') && !dir)
        return null;
    const extMatch = name.match(/^[A-Za-z0-9_.-]+\.([A-Za-z0-9]+)$/);
    if (!extMatch)
        return null;
    const badge = FILE_BADGES[extMatch[1].toLowerCase()];
    if (!badge)
        return null;
    return { badge, dir, name, loc };
}
interface FileClickHandlers {
    onOpenFile?: (filePath: string, fileName: string) => void;
    onOpenFolder?: (filePath: string, dirPath: string) => void;
}
function stripFileLoc(raw: string): string {
    return raw.replace(/(:\d+(?::\d+)?(?:-L?\d+)?|#L\d+(?:-L?\d+)?)$/i, '');
}
export function compactDirLabel(dir: string, maxLen = 28): string {
    if (!dir || dir.length <= maxLen) return dir;
    const sep = dir.includes('\\') && !dir.includes('/') ? '\\' : '/';
    const parts = dir.replace(/[\\/]+$/, '').split(/[\\/]+/).filter(Boolean);
    if (parts.length <= 2) return dir;
    const lastTwo = `${parts.at(-2)}${sep}${parts.at(-1)}${sep}`;
    if (lastTwo.length + 2 <= maxLen) return `…${sep}${lastTwo}`;
    return `…${sep}${parts.at(-1)}${sep}`;
}
function iconForFileBadge(badge: string): 'image' | 'model-file' | 'file' {
    if (badge === 'IMG' || badge === 'SVG') return 'image';
    if (badge === 'MDL') return 'model-file';
    return 'file';
}
function renderFileSpan(info: InlineFileRef, key: number | string, rawPath: string, title?: string, handlers?: FileClickHandlers): ReactNode {
    const cleanPath = stripFileLoc(rawPath || `${info.dir}${info.name}`);
    const shownDir = compactDirLabel(info.dir);
    const canOpenFolder = !!(info.dir && handlers?.onOpenFolder);
    const canOpenFile = !!handlers?.onOpenFile;
    return (<code key={key} className="md-code md-code--file" title={title || (shownDir !== info.dir ? cleanPath : undefined)}>
      <Icon name={iconForFileBadge(info.badge)} size={13} className="md-file__icon"/>
      {info.dir ? (canOpenFolder
        ? <button type="button" className="md-file__dir md-file__dir--btn" title={`${tr("Show in folder")} (${info.dir})`} onClick={() => handlers!.onOpenFolder!(cleanPath, info.dir)}>{shownDir}</button>
        : <span className="md-file__dir" title={info.dir}>{shownDir}</span>) : null}
      {canOpenFile
        ? <button type="button" className="md-file__name md-file__name--btn" title={tr("Open {0} in sidebar", [info.name])} onClick={() => handlers!.onOpenFile!(cleanPath, info.name)}>{info.name}</button>
        : <span className="md-file__name">{info.name}</span>}
      {info.loc ? <span className="md-file__loc">{info.loc}</span> : null}
    </code>);
}
function renderInlineCode(code: string, key: number | string, handlers?: FileClickHandlers): ReactNode {
    const fileRef = parseInlineFileRef(code);
    if (fileRef)
        return renderFileSpan(fileRef, key, code, fileRef.dir ? code : undefined, handlers);
    return <code key={key} className="md-code">{code}</code>;
}
function inlineMarks(text: string, onOpenLink?: (url: string) => void, imageSession?: string | null, handlers?: FileClickHandlers): ReactNode {
    return inlineParts(text).map((part, i) => {
        const image = part.match(/^!\[([^\]]*)\]\(([^\s)]+)\)$/);
        if (image) {
            const plan = imagePlan(image[2], imageSession);
            if (plan.kind === 'img')
                return <img key={i} src={plan.src} alt={image[1]} className="md-image" loading="lazy" referrerPolicy="no-referrer"/>;
            if (plan.kind === 'link')
                return <a key={i} href={plan.href} target="_blank" rel="noreferrer" onClick={e => { if (onOpenLink) {
                    e.preventDefault();
                    onOpenLink(plan.href);
                } }}>{image[1] || plan.href}</a>;
            return <Fragment key={i}>{image[1] || part}</Fragment>;
        }
        if (part.startsWith('`') && part.endsWith('`'))
            return renderInlineCode(part.slice(1, -1), i, handlers);
        if (part.startsWith('**') && part.endsWith('**'))
            return <strong key={i}>{part.slice(2, -2)}</strong>;
        if (part.startsWith('~~') && part.endsWith('~~') && part.length > 4)
            return <del key={i}>{part.slice(2, -2)}</del>;
        if (part.startsWith('*') && part.endsWith('*'))
            return <em key={i}>{part.slice(1, -1)}</em>;
        const link = part.match(/^\[([^\]]+)\]\(([^)]+)\)$/);
        if (link && /^file:\/\/\/?/i.test(link[2])) {
            let decoded = link[2].replace(/^file:\/\/\/?/i, '');
            try { decoded = decodeURIComponent(decoded); } catch { /* keep raw */ }
            const labelRef = parseInlineFileRef(link[1]) ?? parseInlineFileRef(decoded);
            if (labelRef) {
                const shown = parseInlineFileRef(link[1]) ?? { ...labelRef, dir: '', name: link[1] };
                return renderFileSpan(shown, i, decoded, decoded, handlers);
            }
            return <code key={i} className="md-code md-code--file" title={decoded}><Icon name="file" size={13} className="md-file__icon"/><span className="md-file__name">{link[1]}</span></code>;
        }
        if (link && /^(https?:\/\/|mailto:|#)/i.test(link[2]))
            return <a key={i} href={link[2]} target="_blank" rel="noreferrer" onClick={e => { if (onOpenLink && /^https?:/i.test(link[2])) {
                e.preventDefault();
                onOpenLink(link[2]);
            } }}>{link[1]}</a>;
        // #6000: a web address written as plain text is a link too (lib/autolink.ts), opened the same way
        return <Fragment key={i}>{splitLinks(part).map((piece, j) => piece.href
            ? <a key={j} href={piece.href} target="_blank" rel="noreferrer" onClick={e => { if (onOpenLink) {
                e.preventDefault();
                onOpenLink(piece.href!);
            } }}>{piece.text}</a>
            : <Fragment key={j}>{piece.text}</Fragment>)}</Fragment>;
    });
}
/** Text with its inline marks and, outside code spans, its math (#3268). Math is cut out first: a * or _ inside a formula is not emphasis. */
function inline(text: string, onOpenLink?: (url: string) => void, imageSession?: string | null, handlers?: FileClickHandlers): ReactNode {
    // A triple-backtick run at the start of a line can also be the opener of an inline code span.
    const leading = /^[ \t]*(\x60{3,})/.exec(text);
    if (leading) {
        const openingEnd = leading[0].length;
        const rest = text.slice(openingEnd);
        for (const run of rest.matchAll(/\x60+/g)) {
            if (run[0].length !== leading[1].length) continue;
            const code = rest.slice(0, run.index);
            return <>
                {leading[0].slice(0, -leading[1].length)}
                {renderInlineCode(code, 'leading-code', handlers)}
                {inlineText(rest.slice(run.index + run[0].length), onOpenLink, imageSession, handlers)}
            </>;
        }
    }
    return inlineText(text, onOpenLink, imageSession, handlers);
}
function inlineText(text: string, onOpenLink?: (url: string) => void, imageSession?: string | null, handlers?: FileClickHandlers): ReactNode {
    if (!hasMath(text))
        return inlineMarks(text, onOpenLink, imageSession, handlers);
    return text.split(/(`[^`]+`)/g).map((chunk, c) => {
        if (chunk.length > 1 && chunk.startsWith('`') && chunk.endsWith('`'))
            return <Fragment key={c}>{inlineMarks(chunk, onOpenLink, imageSession, handlers)}</Fragment>;
        return <Fragment key={c}>{splitMath(chunk).map((part, p) => part.kind === 'math'
            ? <MathView key={p} tex={part.tex} display={part.display}/>
            : <Fragment key={p}>{inlineMarks(part.text, onOpenLink, imageSession, handlers)}</Fragment>)}</Fragment>;
    });
}
/**
 * A tool call the model wrote as plain text that nothing ran (the server could not read it, or named a tool that is not there): a block that starts a
 * line with <tool_call> and holds a <function= or <parameter= tag. It reaches the answer as raw markup, which is never what a person wants to read, so it
 * is shown as one collapsed line that opens to the raw text. Only a block that starts its line counts: the same tag inside a code block (a fence takes
 * its lines first) or in the middle of a sentence stays as written, so a reply that talks about the format still shows it. A block that is not closed
 * yet (the reply is still streaming) runs to the end of the text. `rest` is what follows the closing tag on its line.
 */
export function failedCall(lines: string[], at: number): { raw: string; end: number; rest: string } | null {
    const start = lines[at].match(/^\s*<tool_call>/);
    if (!start)
        return null;
    const out: string[] = [];
    let end = lines.length - 1, rest = '';
    for (let j = at; j < lines.length; j++) {
        const from = j === at ? start[0].length : 0;
        const close = lines[j].indexOf('</tool_call>', from);
        if (close >= 0) {
            out.push(lines[j].slice(0, close + '</tool_call>'.length));
            rest = lines[j].slice(close + '</tool_call>'.length).trim();
            end = j;
            break;
        }
        out.push(lines[j]);
    }
    const raw = out.join('\n');
    return /<function=|<parameter=/.test(raw) ? { raw: raw.trim(), end, rest } : null;
}
const THEMATIC_BREAK = /^\s*(?:(?:-\s*){3,}|(?:\*\s*){3,}|(?:_\s*){3,})$/;
/** Does this line continue the paragraph above it, or does it start a block of its own? */
export function continuesParagraph(lines: string[], at: number): boolean {
    const line = lines[at];
    if (!line.trim() || openFence(line) || failedCall(lines, at) || THEMATIC_BREAK.test(line) || /^(#{1,6})\s+(.+)$/.test(line) || /^\s*[-*+]\s+\S/.test(line) || /^\s*\d+[.)]\s+\S/.test(line) || /^>\s?/.test(line))
        return false;
    if (line.includes('|') && at + 1 < lines.length && /^\s*\|?\s*:?-{3,}/.test(lines[at + 1]))
        return false;
    return !displayBlock(lines, at);
}
const CodeFenceBlock = memo(function CodeFenceBlock({ language, code, lineCount, incomplete, preview, onPreview, onClosePreview }: {
    language: string;
    code: string;
    lineCount: number;
    incomplete?: boolean;
    preview: PreviewArtifact | null;
    onPreview?: (a: PreviewArtifact) => void;
    onClosePreview?: (id: string) => void;
}) {
    useStore(s => s.language);
    const [wrap, setWrap] = useState(() => typeof matchMedia !== 'undefined' && matchMedia('(max-width: 680px)').matches);
    const [expanded, setExpanded] = useState(false);
    const displayLang = codeLanguageLabel(language) || tr('code');
    const multiLine = lineCount >= 6;
    const wrapButton = code.trim() ? <button type="button" className="st-btn st-code__wrap" aria-pressed={wrap}
        aria-label={tr(wrap ? 'Unwrap lines' : 'Wrap lines')} title={tr(wrap ? 'Unwrap lines' : 'Wrap lines')}
        onClick={() => setWrap(v => !v)}>{tr('Wrap')}</button> : null;
    const copy = <CopyBtn text={code} label="Code" title="Copy code" size={15} showLabel/>;
    const source = <SyntaxCode text={code} language={language} lineNumbers={multiLine} wrap={wrap} highlight={!incomplete}/>;
    return (<div className="st-code" data-wrapped={wrap || undefined}>
      <div className="st-code__head">
        <span className="st-code__lang">
          <span className="st-code__name" title={displayLang}>{displayLang}</span>
          {incomplete ? <small className="st-code__partial">{tr('Incomplete')}</small> : lineCount >= 4 ? <small className="st-code__lines">{tr('{0} lines', [lineCount])}</small> : null}
        </span>
        <span className="st-code__actions">
          {wrapButton}
          <IconBtn name="expand" size={15} title={tr('Expand code')} onClick={() => setExpanded(true)}/>
          {tr(preview && onPreview ? <CodePreviewBtn artifact={preview} onPreview={onPreview} onClose={onClosePreview}/> : null)}
          {copy}
        </span>
      </div>
      {source}
      {expanded && <Dialog open wide title={displayLang} className="code-reader"
        headerActions={<>{wrapButton}{copy}</>} onClose={() => setExpanded(false)}>{source}</Dialog>}
    </div>);
}, (a, b) => a.language === b.language && a.code === b.code && a.lineCount === b.lineCount && a.incomplete === b.incomplete && a.preview?.id === b.preview?.id && a.preview?.content === b.preview?.content && a.onPreview === b.onPreview && a.onClosePreview === b.onClosePreview);
function listIndent(line: string): number {
    let n = 0;
    for (let k = 0; k < line.length; k++) {
        if (line[k] === ' ') n += 1;
        else if (line[k] === '\t') n += 2;
        else break;
    }
    return n;
}
function parseList(lines: string[], startAt: number, onOpenLink?: (url: string) => void, imageSession?: string | null, handlers?: FileClickHandlers, previousOne = 0): { node: ReactNode; next: number; continuedOne: number } | null {
    const first = lines[startAt];
    const baseIndent = listIndent(first);
    const orderedMatch = first.match(/^\s*(\d+)([.)])\s+\S/);
    const ordered = !!orderedMatch;
    const isOneDot = orderedMatch?.[1] === '1' && orderedMatch[2] === '.';
    const startNum = orderedMatch ? (isOneDot ? previousOne + 1 : Number(orderedMatch[1])) : 1;
    const re = ordered ? /^\s*\d+[.)]\s+(.+)$/ : /^\s*[-*+]\s+(.+)$/;
    const items: ReactNode[] = [];
    const key = startAt;
    let i = startAt;
    while (i < lines.length) {
        const cur = lines[i];
        if (!cur.trim())
            break;
        const ind = listIndent(cur);
        if (ind < baseIndent || ind > baseIndent + 1 || !re.test(cur))
            break;
        const itemKey = i;
        const rawBody = cur.replace(re, '$1');
        const taskMatch = !ordered ? rawBody.match(/^\[([ xX])\]\s+(.+)$/) : null;
        const parts: ReactNode[] = [];
        if (taskMatch) {
            const checked = taskMatch[1].toLowerCase() === 'x';
            parts.push(<span key="task" className="md-task-box" data-checked={checked ? 'true' : undefined} aria-hidden="true">{checked ? '✓' : ''}</span>);
            parts.push(<Fragment key="body">{tr(inline(taskMatch[2], onOpenLink, imageSession, handlers))}</Fragment>);
        }
        else {
            parts.push(<Fragment key="body">{tr(inline(rawBody, onOpenLink, imageSession, handlers))}</Fragment>);
        }
        i++;
        while (i < lines.length && lines[i].trim()) {
            const subIndent = listIndent(lines[i]);
            if (subIndent < baseIndent + 2)
                break;
            if (/^\s*([-*+]|\d+[.)])\s+\S/.test(lines[i])) {
                const sub = parseList(lines, i, onOpenLink, imageSession, handlers);
                if (!sub || sub.next <= i)
                    break;
                parts.push(sub.node);
                i = sub.next;
                continue;
            }
            if (!continuesParagraph(lines, i))
                break;
            parts.push(' ');
            parts.push(<Fragment key={`c${i}`}>{tr(inline(lines[i].trim(), onOpenLink, imageSession, handlers))}</Fragment>);
            i++;
        }
        items.push(<li key={itemKey}>{tr(parts)}</li>);
    }
    if (i === key)
        return null;
    const continuedOne = isOneDot && items.length === 1 ? startNum : 0;
    return {
        node: ordered
            ? <ol key={key} start={startNum !== 1 ? startNum : undefined}>{tr(items)}</ol>
            : <ul key={key}>{tr(items)}</ul>,
        next: i,
        continuedOne,
    };
}
/** Split long Markdown into immutable completed top-level segments + active streaming tail so streaming renders in O(L) instead of O(L^2). */
export function splitMarkdownSegments(text: string): string[] {
    const lines = text.split(/\r\n|\r|\n/);
    if (lines.length < 16)
        return [lines.join('\n')];
    let mathHoldFrom = lines.length;
    let fenceCheck: MarkdownFence | null = null;
    let openMathDelim = '';
    let openMathLine = -1;
    for (let k = 0; k < lines.length; k++) {
        const raw = lines[k];
        if (fenceCheck) {
            if (closesFence(raw, fenceCheck)) fenceCheck = null;
            continue;
        }
        fenceCheck = openFence(raw);
        if (fenceCheck)
            continue;
        const trimmed = raw.trim();
        if (!openMathDelim) {
            const d = trimmed.startsWith('$$') ? '$$' : trimmed.startsWith('\\[') ? '\\[' : '';
            if (d) {
                const closeDelim = d === '$$' ? '$$' : '\\]';
                const rest = trimmed.slice(2);
                if (rest.indexOf(closeDelim) < 0) {
                    openMathDelim = closeDelim;
                    openMathLine = k;
                }
            }
        }
        else if (k - openMathLine >= 60) {
            openMathDelim = '';
            openMathLine = -1;
        }
        else if (trimmed.indexOf(openMathDelim) >= 0) {
            openMathDelim = '';
            openMathLine = -1;
        }
    }
    if (openMathDelim && openMathLine >= 0)
        mathHoldFrom = openMathLine;

    const segments: string[] = [];
    let segStart = 0;
    let segChars = 0;
    let inFence: MarkdownFence | null = null;
    let inToolCall = false;
    for (let i = 0; i < lines.length; i++) {
        const line = lines[i];
        if (inFence) {
            if (closesFence(line, inFence)) inFence = null;
            segChars += line.length + 1;
            continue;
        }
        inFence = openFence(line);
        if (inFence) {
            segChars += line.length + 1;
            continue;
        }
        if (!inToolCall && /^\s*<tool_call>/.test(line)) {
            if (!line.includes('</tool_call>', line.indexOf('<tool_call>') + 11))
                inToolCall = true;
        }
        else if (inToolCall && line.includes('</tool_call>')) {
            inToolCall = false;
        }
        if (i > segStart && i < mathHoldFrom && !inToolCall && line.trim() !== '' && lines[i - 1].trim() === '' && segChars >= 600 && !/^\s*1\.\s+\S/.test(line)) {
            segments.push(lines.slice(segStart, i).join('\n'));
            segStart = i;
            segChars = 0;
        }
        segChars += line.length + 1;
    }
    segments.push(lines.slice(segStart).join('\n'));
    return segments;
}

interface MarkdownProps {
    text: string;
    onOpenLink?: (url: string) => void;
    /** Where an HTML or Markdown code block can be shown in the sidebar: the message it belongs to, and the handlers that open and close a preview. */
    previewId?: string;
    incomplete?: boolean;
    onPreview?: (a: PreviewArtifact) => void;
    onClosePreview?: (id: string) => void;
    /** The chat whose folder a picture path in the answer is read from (the host serves only files inside it). */
    imageSession?: string | null;
    onOpenFile?: (filePath: string, fileName: string) => void;
    onOpenFolder?: (filePath: string, dirPath: string) => void;
}

const MarkdownSegment = memo(function MarkdownSegment({ text, onOpenLink, previewId, onPreview, onClosePreview, imageSession, onOpenFile, onOpenFolder }: MarkdownProps) {
    useStore(s => s.language);
    const fileHandlers: FileClickHandlers | undefined = useMemo(
        () => (onOpenFile || onOpenFolder ? { onOpenFile, onOpenFolder } : undefined),
        [onOpenFile, onOpenFolder],
    );
    const nodes: ReactNode[] = [];
    // A file written on Windows has \r\n: the \r stays at the end of every line, where `.` does not match it, so a list line was never taken and the
    // list loop below never moved on (an endless loop that filled the page's memory, found in the sidebar preview). Line ends are read as one.
    const lines = text.split(/\r\n|\r|\n/);
    let ones = 0;
    for (let i = 0; i < lines.length;) {
        const line = lines[i];
        if (!line.trim()) {
            i++;
            continue;
        }
        const previousOnes = ones;
        ones = 0;
        const fence = openFence(line);
        if (fence) {
            const language = fence.info;
            const body: string[] = [];
            const key = i++;
            while (i < lines.length && !closesFence(lines[i], fence))
                body.push(lines[i++]);
            i++;
            const code = body.join('\n');
            const partial = i > lines.length;
            if (isMermaidLanguage(language)) {
                nodes.push(<Suspense key={key} fallback={<CodeFenceBlock incomplete={partial} language={language} code={code} lineCount={body.length} preview={null}/>}>
                    <LazyMermaidDiagram incomplete={partial} language={language} code={code} lineCount={body.length}/>
                </Suspense>);
                continue;
            }
            const preview = !partial && previewId && onPreview ? codePreview(previewId, language, code) : null;
            nodes.push(<CodeFenceBlock key={key} incomplete={partial} language={language} code={code} lineCount={body.length} preview={preview} onPreview={onPreview} onClosePreview={onClosePreview}/>);
            continue;
        }
        const call = failedCall(lines, i);
        if (call) {
            nodes.push(<details className="md-failedcall" key={i}><summary>{tr('A tool call that could not run')}</summary><pre className="md-failedcall__raw">{call.raw}</pre></details>);
            if (call.rest) {
                lines[call.end] = call.rest;
                i = call.end;
            }
            else
                i = call.end + 1;
            continue;
        }
        const block = displayBlock(lines, i);
        if (block) {
            nodes.push(<div className="md-math-block" key={i}><MathView tex={block.tex.trim()} display/></div>);
            i += block.used;
            continue;
        }
        const heading = line.match(/^(#{1,6})\s+(.+)$/);
        if (heading) {
            const Tag = heading[1].length === 1 ? 'h1' : heading[1].length === 2 ? 'h2' : heading[1].length === 3 ? 'h3' : 'h4';
            nodes.push(<Tag key={i}>{tr(inline(heading[2], onOpenLink, imageSession, fileHandlers))}</Tag>);
            i++;
            continue;
        }
        if (THEMATIC_BREAK.test(line)) {
            nodes.push(<hr className="md-hr" key={i}/>);
            i++;
            continue;
        }
        if (/^\s*[-*+]\s+\S/.test(line) || /^\s*\d+[.)]\s+\S/.test(line)) {
            const parsed = parseList(lines, i, onOpenLink, imageSession, fileHandlers, previousOnes);
            if (!parsed) {
                nodes.push(<p key={i}>{line}</p>);
                i++;
                continue;
            }
            ones = parsed.continuedOne;
            nodes.push(parsed.node);
            i = parsed.next;
            continue;
        }
        if (line.includes('|') && i + 1 < lines.length && /^\s*\|?\s*:?-{3,}/.test(lines[i + 1])) {
            const cells = (row: string) => row.trim().replace(/^\||\|$/g, '').split('|').map(s => s.trim());
            const header = cells(line);
            const aligns = cells(lines[i + 1]).map(s => /^:-+:$/.test(s) ? 'center' as const : /^-+:$/.test(s) ? 'right' as const : undefined);
            const rows: string[][] = [];
            const key = i;
            i += 2;
            while (i < lines.length && lines[i].includes('|'))
                rows.push(cells(lines[i++]));
            nodes.push(<div className="chat-table" key={key}>
              <CopyBtn text={() => [header,...rows].map(row => row.join('\t')).join('\n')} label="Table" title="Copy table" size={14} showLabel buttonLabel="Copy table"/>
              <div className="md-table-wrap" tabIndex={0} role="region" aria-label={tr('Table')}><table className="md-table"><thead><tr>{tr(header.map((c, j) => <th key={j} style={aligns[j] ? { textAlign: aligns[j] } : undefined}>{tr(inline(c, onOpenLink, imageSession, fileHandlers))}</th>))}</tr></thead><tbody>{tr(rows.map((r, j) => <tr key={j}>{tr(r.map((c, k) => <td key={k} style={aligns[k] ? { textAlign: aligns[k] } : undefined}>{tr(inline(c, onOpenLink, imageSession, fileHandlers))}</td>))}</tr>))}</tbody></table></div></div>);
            continue;
        }
        if (/^>\s?/.test(line)) {
            const quoteKey = i;
            const quoteLines: ReactNode[] = [];
            while (i < lines.length && /^>\s?/.test(lines[i])) {
                const qText = lines[i++].replace(/^>\s?/, '');
                if (quoteLines.length) quoteLines.push(<br key={`qb-${i}`}/>);
                quoteLines.push(<Fragment key={`qt-${i}`}>{tr(inline(qText, onOpenLink, imageSession, fileHandlers))}</Fragment>);
            }
            nodes.push(<blockquote key={quoteKey}>{quoteLines}</blockquote>);
            continue;
        }
        // One paragraph: a single newline inside it is a soft break (a space); two spaces or a backslash at the end of a line is a hard break (#3818).
        const key = i, parts: ReactNode[] = [];
        let current = line;
        i++;
        while (true) {
            const hard = /( {2,}|\\)$/.test(current);
            parts.push(<Fragment key={parts.length}>{tr(inline(current.replace(/( {2,}|\\)$/, ''), onOpenLink, imageSession, fileHandlers))}</Fragment>);
            if (i >= lines.length || !continuesParagraph(lines, i))
                break;
            parts.push(hard ? <br key={`b${parts.length}`}/> : ' ');
            current = lines[i++].trimStart();
        }
        const isStepLead = parts.length === 1 && /^Step\s+\d+\s*[:—–-]\s+\S/i.test(line.trim());
        nodes.push(isStepLead ? <p key={key} className="md-step-lead">{tr(parts)}</p> : <p key={key}>{tr(parts)}</p>);
    }
    return <>{tr(nodes)}</>;
});

export function Markdown(props: MarkdownProps) {
    const segments = useMemo(() => splitMarkdownSegments(props.text), [props.text]);
    if (segments.length === 1)
        return <MarkdownSegment {...props} text={segments[0]}/>;
    return <>{segments.map((seg, idx) => <MarkdownSegment key={idx} {...props} text={seg}/>)}</>;
}

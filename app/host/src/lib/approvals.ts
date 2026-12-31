import type { ToolCall } from './types';

/** The actions of one chat that wait for an answer, oldest first (the approval dock above the message box shows them, #4725). */
export function pendingApprovals(session: { messages: { id: string; tools?: ToolCall[] }[] } | null | undefined): { messageId: string; tool: ToolCall }[] {
    const out: { messageId: string; tool: ToolCall }[] = [];
    for (const m of session?.messages ?? [])
        for (const tool of m.tools ?? [])
            if (tool.state === 'proposed')
                out.push({ messageId: m.id, tool });
    return out;
}

/**
 * What the approval card's Details shows: every byte the agent asks to run (#5856). The card's preview is a short summary (cut at 600
 * characters, whitespace as given); for a command the full command comes from the call's own arguments, so ten long steps can all be
 * read before Approve. A connected tool can act on anything, so all its arguments are shown. Anything else keeps the preview.
 */
export function approvalDetail(t: Pick<ToolCall, 'scope' | 'args' | 'preview'> & { name?: string }): string {
    if ((t.name === 'mcp__strata-memory__memory_remember' || t.name === 'mcp__strata-memory__memory_forget') && typeof t.args?.content === 'string') {
        return [t.args.title, t.args.content].filter(Boolean).join('\n');
    }
    const command = t.scope === 'shell' ? t.args?.command : undefined;
    if (t.scope === 'connected') {
        const entries = Object.entries(t.args ?? {});
        if (entries.length) return entries.map(([k, v]) => k + ': ' + (typeof v === 'string' ? v : JSON.stringify(v, null, 2))).join('\n');
    }
    return typeof command === 'string' && command.length > 0 ? (typeof t.args?.workdir === 'string' ? t.args.workdir + '\n' : '') + command : t.preview;
}

/** Standard edit calls carry an exact replacement. Never invent a diff from
 * a path or treat a replacement file's new text as its full comparison. */
export function approvalChange(tool: ToolCall) {
    if (tool.scope !== 'write') return null;
    const args = tool.args ?? {};
    const before = args.old_string ?? args.oldString;
    const after = args.new_string ?? args.newString;
    const single = tool.name === 'edit' && !!tool.target && !Array.isArray(args.edits) && !Array.isArray(args.files);
    const lines = (prefix: string, value: string) => value.split(/\r?\n/).map(line => prefix + ' ' + line);
    const diff = single && typeof before === 'string' && typeof after === 'string'
      ? [...lines('−',before), ...lines('+',after)] : null;
    const full = diff?.join('\n') ?? (typeof args.content === 'string' ? args.content : approvalDetail(tool));
    const partial = !!diff && (diff.length > 4 || diff.some(line => line.length > 92) || !!args.replace_all || !!args.replaceAll);
    const excerpt = diff?.slice(0,4).map(line => line.length > 92 ? line.slice(0,91) + '…' : line);
    return { single, full, partial, excerpt };
}

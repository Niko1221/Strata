/**
 * One Harness process can serve multiple chats. Stamp only Strata's own MCP calls
 * after argument validation and approval, using the executing agent's durable
 * event. The model cannot select or override the destination chat or workspace.
 */
export const name = 'strata-tool-origin';
export const inject = ['tools'];

/** The durable event of the call that is running now, or null when it is not in the log of its session. */
export function originOf(exec) {
  const session = exec?.agent?.session;
  const event = session?.log?.findLast?.(e => e.type === 'tool/call' && e.data?.callId === exec.callId && e.data?.name === exec.name);
  return session?.id && event ? { sessionId: session.id, callId: exec.callId, seq: event.seq } : null;
}

export function apply(ctx) {
  ctx.on('tools/execute', async (exec, next) => {
    if (!/^mcp__strata-(?:visual-browser|memory)__/.test(exec.name)) return next();
    const origin = originOf(exec);
    if (!origin) throw new Error('The active chat could not be verified for this tool.');
    const args = exec.arguments;
    exec.arguments = { ...args, __strataOrigin: origin };
    try { return await next(); }
    finally { exec.arguments = args; }
  });
}

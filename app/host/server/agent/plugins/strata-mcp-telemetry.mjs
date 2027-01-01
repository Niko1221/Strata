/**
 * Harness plugin forwarding MCP 2.0 live progress telemetry & task status updates
 * into session plugin records (`plugin:strata/mcp-progress`, `plugin:strata/mcp-task`)
 * so TurnProjector streams live progress bars, logs, and cancellable task state to ToolCard (#12470 / G-39).
 */
export const name = 'strata-mcp-telemetry';
export const inject = ['sessions'];

export function apply(ctx) {
  const append = (session, type, data) => {
    try {
      if (session && typeof session.append === 'function') session.append(type, data);
    } catch { /* non-fatal */ }
  };

  // Forward MCP client progress & task events if emitted by the Harness runtime.
  ctx.on?.('mcp/progress', (event) => {
    if (!event?.callId) return;
    const session = event.session ?? (event.sessionId ? ctx.sessions?.get?.(event.sessionId) : null);
    append(session, 'plugin:strata/mcp-progress', {
      callId: event.callId,
      progress: event.progress ?? event.current ?? null,
      total: event.total ?? null,
      message: typeof event.message === 'string' ? event.message : null,
    });
  });

  ctx.on?.('mcp/task', (event) => {
    if (!event?.callId || !event?.taskId) return;
    const session = event.session ?? (event.sessionId ? ctx.sessions?.get?.(event.sessionId) : null);
    append(session, 'plugin:strata/mcp-task', {
      callId: event.callId,
      taskId: event.taskId,
      status: event.status ?? 'working',
      statusMessage: typeof event.statusMessage === 'string' ? event.statusMessage : null,
      cancellable: event.cancellable !== false,
    });
  });
}

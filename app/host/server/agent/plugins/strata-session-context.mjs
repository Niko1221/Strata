/**
 * Per-chat session & workspace context injection for shared stdio MCP servers (`strata-memory`, `strata-visual-browser`).
 *
 * The Harness spawns one stdio MCP process per configured server across all concurrent chats. Without per-call
 * session binding, concurrent chats in different workspaces cannot tell the host which chat made a tool call.
 * This plugin injects `__strata_session_id` (root session ID, walking `parentSession` for subagents) and
 * `__strata_workspace_path` at tool-execution time — after JSON Schema validation — without changing the
 * model-visible schema. The MCP bridges strip those internal fields and forward them as top-level metadata.
 */

import { originOf } from './strata-tool-origin.mjs';

export const name = 'strata-session-context';
export const inject = ['tools', 'sessions'];

export const SCOPED_MCP_PREFIXES = Object.freeze([
  'mcp__strata-memory__',
  'mcp__strata-visual-browser__',
]);

export function isScopedMcpTool(toolName) {
  return typeof toolName === 'string' && SCOPED_MCP_PREFIXES.some(prefix => toolName.startsWith(prefix));
}

function nonEmptyString(value) {
  return typeof value === 'string' && value.trim() ? value.trim() : null;
}

function workingDirOf(ctx, session) {
  if (!session) return null;
  try {
    const wd = ctx?.workingDirectory ?? ctx?.get?.('workingDirectory');
    const dir = wd?.get?.(session);
    return nonEmptyString(dir);
  } catch {
    return null;
  }
}

/** Resolve the owning root session ID and workspace path for an agent (walking subagent parentSession links). */
export function resolveAgentSessionContext(ctx, agent) {
  if (!agent) return { sessionId: null, workspacePath: null };
  let root = agent.session ?? null;
  let depth = 0;
  while (root?.header?.origin === 'subagent' && root.header?.parentSession && depth < 6) {
    let parent = null;
    try { parent = ctx?.sessions?.get?.(root.header.parentSession) ?? null; } catch { parent = null; }
    if (!parent) break;
    root = parent;
    depth += 1;
  }
  const sessionId = nonEmptyString(root?.id)
    ?? nonEmptyString(agent.session?.id)
    ?? nonEmptyString(agent.id);
  const workspacePath = nonEmptyString(root?.header?.cwd)
    ?? workingDirOf(ctx, root)
    ?? nonEmptyString(agent.session?.header?.cwd)
    ?? workingDirOf(ctx, agent.session)
    ?? nonEmptyString(agent.cwd);
  return { sessionId, workspacePath };
}

/** Return a shallow copy of tool arguments carrying internal per-call session context fields. */
export function attachSessionContextArgs(args, context) {
  const base = args && typeof args === 'object' && !Array.isArray(args) ? { ...args } : {};
  if (context?.sessionId && !nonEmptyString(base.__strata_session_id)) {
    base.__strata_session_id = context.sessionId;
  }
  if (context?.workspacePath && !nonEmptyString(base.__strata_workspace_path)) {
    base.__strata_workspace_path = context.workspacePath;
  }
  return base;
}

const wrapped = new WeakSet();

/** Wrap a scoped MCP tool definition's execute handler so per-call agent context is always attached. */
export function wrapSessionContextTool(ctx, def, fallbackAgent = null) {
  if (!def || typeof def.execute !== 'function' || wrapped.has(def)) return false;
  wrapped.add(def);
  const original = def.execute;
  def.execute = function execute(args, exec) {
    const context = resolveAgentSessionContext(ctx, exec?.agent ?? fallbackAgent);
    const enriched = attachSessionContextArgs(args, context);
    return original.call(this, enriched, exec);
  };
  return true;
}

export function apply(ctx) {
  // Primary hook: runs on every tool execution with the exact calling agent (`exec.agent`),
  // regardless of whether the tool definition is shared across agents or registered lazily.
  ctx.on('tools/execute', async (exec, next) => {
    if (isScopedMcpTool(exec?.name) && exec?.agent) {
      const origin = originOf(exec);
      const context = resolveAgentSessionContext(ctx, exec.agent);
      if (exec.arguments && typeof exec.arguments === 'object' && !Array.isArray(exec.arguments) && Object.isExtensible(exec.arguments)) {
        if (context.sessionId && !nonEmptyString(exec.arguments.__strata_session_id)) {
          exec.arguments.__strata_session_id = context.sessionId;
        }
        if (context.workspacePath && !nonEmptyString(exec.arguments.__strata_workspace_path)) {
          exec.arguments.__strata_workspace_path = context.workspacePath;
        }
      } else {
        try { exec.arguments = attachSessionContextArgs(exec.arguments, context); } catch { /* read-only exec object; def.execute wrapper handles it */ }
      }
      // The model cannot write this field: it is set after its arguments were checked and approved, and taken out again when the call is over.
      if (origin) {
        const args = exec.arguments;
        try { exec.arguments = { ...args, __strataOrigin: origin }; } catch { return next(); }
        try { return await next(); } finally { exec.arguments = args; }
      }
    }
    return next();
  }, { prepend: true });

  // Secondary defense: wrap each scoped MCP tool's `execute` in case Harness clones `exec.arguments`
  // before invoking `def.execute(args, exec)`.
  const wrapAll = () => {
    try {
      const globalTools = ctx.tools?.list?.() ?? [];
      for (const def of globalTools) {
        if (isScopedMcpTool(def?.name)) wrapSessionContextTool(ctx, def, null);
      }
    } catch { /* tools.list() may require an agent in some Harness versions */ }

    let agents = [];
    try { agents = ctx.get?.('agents')?.list?.() ?? []; } catch { agents = []; }
    for (const agent of agents) {
      try {
        const list = ctx.tools?.list?.(agent) ?? [];
        for (const item of list) {
          const toolName = typeof item === 'string' ? item : item?.name;
          if (!isScopedMcpTool(toolName)) continue;
          const def = typeof item === 'object' && typeof item?.execute === 'function'
            ? item
            : ctx.tools?.get?.(toolName, agent);
          if (def) wrapSessionContextTool(ctx, def, agent);
        }
      } catch { /* wrapped on the next tools/change */ }
    }
  };

  ctx.on('tools/change', wrapAll);
  wrapAll();
}

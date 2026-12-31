/**
 * Per-chat turn context resolution for internal MCP endpoints (`/api/visual-browser/call`,
 * `/api/internal/memory/call`). Eliminates global `latestVisualChatId` cross-chat bleeding when
 * two or more chats run concurrently in different workspaces.
 */

function nonEmpty(value) {
  return typeof value === 'string' && value.trim() ? value.trim() : null;
}

function normPath(value) {
  const s = nonEmpty(value);
  if (!s) return '';
  const normalized = s.replaceAll('\\', '/').replace(/\/+$/, '');
  return process.platform === 'win32' ? normalized.toLowerCase() : normalized;
}

/**
 * Resolve the isolated turn context for an incoming MCP tool call.
 *
 * Resolution order:
 *  1. Explicit `sessionId` matching an active chat turn directly (`activeTurns.get(sessionId)`).
 *  2. Explicit `sessionId` mapped from a Harness session ID -> Strata `chatId` via `chatIdOfSession`.
 *  3. Explicit `sessionId` not currently in `activeTurns` (keeps that exact ID & workspace, never another chat's).
 *  4. Missing `sessionId`: unique workspace match among active turns -> sole active turn -> fail closed (`ambiguous: true`)
 *     when 2+ chats are active simultaneously (unless `allowWorkspaceOnly` and `explicitWorkspace` was provided).
 */
export function resolveTurnContext({
  activeTurns,
  sessionId = null,
  workspacePath = null,
  explicitWorkspace = null,
  chatIdOfSession = null,
  workingFolderOf = null,
  fallbackWorkspace = null,
  allowWorkspaceOnly = false,
} = {}) {
  const turns = activeTurns instanceof Map ? activeTurns : new Map();
  const sid = nonEmpty(sessionId);
  const explicitWs = nonEmpty(explicitWorkspace);
  const wsHint = explicitWs ?? nonEmpty(workspacePath);

  if (sid) {
    const direct = turns.get(sid);
    if (direct) {
      return {
        ok: true,
        ambiguous: false,
        ...direct,
        sessionId: direct.sessionId ?? sid,
        workspacePath: direct.workspacePath || wsHint || fallbackWorkspace,
      };
    }
    const mappedChatId = typeof chatIdOfSession === 'function' ? nonEmpty(chatIdOfSession(sid)) : null;
    if (mappedChatId) {
      const active = turns.get(mappedChatId);
      if (active) {
        return {
          ok: true,
          ambiguous: false,
          ...active,
          sessionId: active.sessionId ?? mappedChatId,
          workspacePath: active.workspacePath || wsHint || fallbackWorkspace,
        };
      }
      return {
        ok: true,
        ambiguous: false,
        sessionId: mappedChatId,
        workspacePath: wsHint || nonEmpty(workingFolderOf?.(mappedChatId)) || fallbackWorkspace,
        mode: 'manual',
        history: [],
        vision: false,
      };
    }
    return {
      ok: true,
      ambiguous: false,
      sessionId: sid,
      workspacePath: wsHint || nonEmpty(workingFolderOf?.(sid)) || fallbackWorkspace,
      mode: 'manual',
      history: [],
      vision: false,
    };
  }

  // No sessionId supplied: try unique workspace match first.
  if (wsHint && turns.size > 0) {
    const target = normPath(wsHint);
    const matching = [...turns.values()].filter(t => normPath(t?.workspacePath) === target);
    if (matching.length === 1) {
      return {
        ok: true,
        ambiguous: false,
        ...matching[0],
        workspacePath: matching[0].workspacePath || wsHint,
      };
    }
  }

  // Sole active turn: unambiguous even without sessionId.
  if (turns.size === 1) {
    const [only] = turns.values();
    return {
      ok: true,
      ambiguous: false,
      ...only,
      workspacePath: only.workspacePath || wsHint || fallbackWorkspace,
    };
  }

  // Concurrent turns without sessionId: refuse to guess and bleed state across chats.
  if (turns.size > 1) {
    if (allowWorkspaceOnly && explicitWs) {
      return {
        ok: true,
        ambiguous: false,
        sessionId: null,
        workspacePath: explicitWs,
        mode: 'manual',
        history: [],
        vision: false,
      };
    }
    return {
      ok: false,
      ambiguous: true,
      activeCount: turns.size,
      error: allowWorkspaceOnly
        ? 'Multiple chats are active; sessionId or workspace_path is required to isolate memory state.'
        : 'Multiple chats are active; sessionId is required to isolate visual browser state.',
    };
  }

  return {
    ok: true,
    ambiguous: false,
    sessionId: null,
    workspacePath: wsHint || fallbackWorkspace,
    mode: 'manual',
    history: [],
    vision: false,
  };
}

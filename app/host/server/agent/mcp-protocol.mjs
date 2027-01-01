/**
 * Dual-era Model Context Protocol (MCP) 2.0 (`2026-07-28`) & 1.x (`2025-11-25` / `2024-11-05`)
 * negotiation and server handshake helpers (#12470 / G-39).
 *
 * - Client negotiation (`negotiateMcpConnection`): attempts MCP 2.0 `server/discover` first with
 *   `io.modelcontextprotocol/protocolVersion` and `io.modelcontextprotocol/tasks` extensions,
 *   and seamlessly falls back to classic MCP 1.x `initialize` + `notifications/initialized` when
 *   a legacy server returns `-32601` (Method not found) or `-32602`.
 * - Server handshake (`handleMcpHandshake`): lets Strata's in-process MCP servers answer BOTH
 *   MCP 2.0 `server/discover` and legacy MCP 1.x `initialize` cleanly without breaking any client.
 */

export const MCP_V2_PROTOCOL = '2026-07-28';
export const MCP_V1_PROTOCOLS = Object.freeze(['2025-11-25', '2025-06-18', '2024-11-05']);
export const MCP_ALL_PROTOCOLS = Object.freeze([MCP_V2_PROTOCOL, ...MCP_V1_PROTOCOLS]);

export const MCP_EXT_PROTOCOL_VERSION = 'io.modelcontextprotocol/protocolVersion';
export const MCP_EXT_TASKS = 'io.modelcontextprotocol/tasks';
export const MCP_EXT_PROGRESS = 'io.modelcontextprotocol/progress';

const METHOD_NOT_FOUND = -32601;
const INVALID_PARAMS = -32602;

function isFallbackError(err) {
  const code = Number(err?.code ?? err?.error?.code);
  if (code === METHOD_NOT_FOUND || code === INVALID_PARAMS) return true;
  const msg = String(err?.message ?? err?.error?.message ?? '');
  return /method not found|unknown method|server\/discover/i.test(msg);
}

/**
 * Negotiate an MCP connection with automatic MCP 2.0 (`2026-07-28`) -> MCP 1.x fallback.
 *
 * @param {{ request: (method: string, params?: object) => Promise<any>, notify?: (method: string, params?: object) => Promise<void>|void }} rpc
 * @param {{ name: string, version: string }} clientInfo
 * @param {{ capabilities?: object, enableTasks?: boolean, supportedVersions?: string[] }} [opts]
 */
export async function negotiateMcpConnection(rpc, clientInfo = { name: 'strata', version: '1.0.0' }, opts = {}) {
  const supportedVersions = Array.isArray(opts.supportedVersions) && opts.supportedVersions.length
    ? opts.supportedVersions
    : [...MCP_ALL_PROTOCOLS];
  const enableTasks = opts.enableTasks !== false;
  const clientCaps = {
    ...(opts.capabilities ?? {}),
    ...(enableTasks ? { tasks: { cancel: {}, list: {}, requests: { tools: { call: {} } } } } : {}),
  };
  const clientExtensions = {
    [MCP_EXT_PROTOCOL_VERSION]: { supported: supportedVersions },
    ...(enableTasks ? { [MCP_EXT_TASKS]: { cancel: true, list: true, requests: { tools: { call: true } } } } : {}),
    [MCP_EXT_PROGRESS]: { supported: true },
  };

  // Attempt MCP 2.0 `server/discover` first.
  if (supportedVersions.includes(MCP_V2_PROTOCOL)) {
    try {
      const discovered = await rpc.request('server/discover', {
        protocolVersions: supportedVersions,
        clientInfo,
        capabilities: clientCaps,
        extensions: clientExtensions,
      });
      const negotiatedVersion =
        discovered?.extensions?.[MCP_EXT_PROTOCOL_VERSION]?.selected
        ?? discovered?.protocolVersion
        ?? MCP_V2_PROTOCOL;
      const serverExtensions = discovered?.extensions && typeof discovered.extensions === 'object' ? discovered.extensions : {};
      const serverCaps = discovered?.capabilities && typeof discovered.capabilities === 'object' ? discovered.capabilities : {};
      const supportsTasks = Boolean(serverExtensions[MCP_EXT_TASKS] || serverCaps.tasks);
      return {
        era: negotiatedVersion === MCP_V2_PROTOCOL ? 'v2' : 'v1',
        protocolVersion: String(negotiatedVersion),
        serverInfo: discovered?.serverInfo ?? { name: 'mcp-server', version: 'unknown' },
        capabilities: serverCaps,
        extensions: serverExtensions,
        supportsTasks,
        supportsProgress: serverExtensions[MCP_EXT_PROGRESS]?.supported !== false,
      };
    } catch (err) {
      if (!isFallbackError(err)) throw err;
    }
  }

  // Fallback to MCP 1.x `initialize` + `notifications/initialized`.
  const legacyVersion = supportedVersions.find(v => v !== MCP_V2_PROTOCOL) ?? MCP_V1_PROTOCOLS[0];
  const initResult = await rpc.request('initialize', {
    protocolVersion: legacyVersion,
    clientInfo,
    capabilities: opts.capabilities ?? {},
  });
  if (typeof rpc.notify === 'function') {
    await rpc.notify('notifications/initialized', {});
  }
  const serverCaps = initResult?.capabilities && typeof initResult.capabilities === 'object' ? initResult.capabilities : {};
  const serverExtensions = initResult?.extensions && typeof initResult.extensions === 'object' ? initResult.extensions : {};
  return {
    era: 'v1',
    protocolVersion: String(initResult?.protocolVersion ?? legacyVersion),
    serverInfo: initResult?.serverInfo ?? { name: 'mcp-server', version: 'unknown' },
    capabilities: serverCaps,
    extensions: serverExtensions,
    supportsTasks: Boolean(serverCaps.tasks || serverExtensions[MCP_EXT_TASKS]),
    supportsProgress: true,
  };
}

/**
 * Dual-era server handshake handler for Strata's in-process MCP servers.
 * Returns `{ result }` for `server/discover` or `initialize`, or `null` for other methods.
 */
export function handleMcpHandshake(msg, serverMeta = {}) {
  const method = msg?.method;
  const params = msg?.params ?? {};
  const serverInfo = serverMeta.serverInfo ?? { name: 'strata-mcp', version: '1.0.0' };
  const baseCaps = serverMeta.capabilities ?? { tools: { listChanged: false } };
  const supportsTasks = serverMeta.supportsTasks === true;

  if (method === 'server/discover') {
    const offered = Array.isArray(params.protocolVersions) ? params.protocolVersions.map(String) : [];
    const selected = offered.includes(MCP_V2_PROTOCOL)
      ? MCP_V2_PROTOCOL
      : offered.find(v => MCP_V1_PROTOCOLS.includes(v)) ?? MCP_V2_PROTOCOL;
    return {
      result: {
        protocolVersion: selected,
        serverInfo,
        capabilities: {
          ...baseCaps,
          ...(supportsTasks ? { tasks: { cancel: {}, list: {}, requests: { tools: { call: {} } } } } : {}),
        },
        extensions: {
          [MCP_EXT_PROTOCOL_VERSION]: { supported: [...MCP_ALL_PROTOCOLS], selected },
          [MCP_EXT_PROGRESS]: { supported: true },
          ...(supportsTasks ? { [MCP_EXT_TASKS]: { cancel: true, list: true, requests: { tools: { call: true } } } } : {}),
        },
      },
    };
  }

  if (method === 'initialize') {
    const asked = typeof params.protocolVersion === 'string' && params.protocolVersion.trim()
      ? params.protocolVersion.trim()
      : '2024-11-05';
    const negotiated = MCP_ALL_PROTOCOLS.includes(asked) ? asked : '2024-11-05';
    return {
      result: {
        protocolVersion: negotiated,
        serverInfo,
        capabilities: {
          ...baseCaps,
          ...(supportsTasks ? { tasks: { cancel: {}, list: {}, requests: { tools: { call: {} } } } } : {}),
        },
      },
    };
  }

  return null;
}

/** Build a spec-compliant MCP `notifications/progress` JSON-RPC notification. */
export function formatProgressNotification(progressToken, progress, total = undefined, message = undefined) {
  if (progressToken === undefined || progressToken === null || progressToken === '') return null;
  const params = {
    progressToken,
    progress: Number.isFinite(Number(progress)) ? Number(progress) : 0,
    ...(Number.isFinite(Number(total)) && Number(total) > 0 ? { total: Number(total) } : {}),
    ...(typeof message === 'string' && message.trim() ? { message: message.trim().slice(0, 300) } : {}),
  };
  return { jsonrpc: '2.0', method: 'notifications/progress', params };
}

/**
 * Client-side state & API helpers for G-19 (#7935, #8924, #11206, PR #11207):
 * Opt-in Per-Chat MCP Tool Toggles + Token Cost Display (enabled in Settings modal,
 * shown at the bottom of the Performance sidebar view when enabled).
 */
import { useEffect, useSyncExternalStore } from 'react';
import { api } from './client';

export interface ChatMcpServerRow {
  name: string;
  displayName: string;
  state: string;
  transport?: string;
  toolCount: number;
  tokens: number;
  enabled: boolean;
  tools: string[];
}

export interface ChatMcpToolsView {
  enabled: boolean;
  servers: ChatMcpServerRow[];
  totalTools: number;
  activeTools: number;
  totalTokens: number;
  activeTokens: number;
  savedTokens: number;
  contextWindow: number | null;
  overQuarterContext: boolean;
  activeServers: string[];
}

let featureEnabled = false;
let loadedOnce = false;
let inflight: Promise<boolean> | null = null;
const listeners = new Set<() => void>();

function notify() {
  for (const fn of listeners) fn();
}

function subscribe(fn: () => void) {
  listeners.add(fn);
  return () => { listeners.delete(fn); };
}

export function setPerChatMcpEnabledLocal(on: boolean) {
  const next = on === true;
  loadedOnce = true;
  if (featureEnabled !== next) {
    featureEnabled = next;
    notify();
  }
}

export function loadPerChatMcpEnabled(): Promise<boolean> {
  if (loadedOnce) return Promise.resolve(featureEnabled);
  inflight ??= api.get<{ perChatMcpToggles?: boolean }>('/api/agent/tools')
    .then(res => {
      setPerChatMcpEnabledLocal(res?.perChatMcpToggles === true);
      return featureEnabled;
    })
    .catch(() => featureEnabled)
    .finally(() => { inflight = null; });
  return inflight;
}

export async function savePerChatMcpEnabled(on: boolean): Promise<boolean> {
  const res = await api.put<{ perChatMcpToggles?: boolean }>('/api/agent/tools', { perChatMcpToggles: on });
  setPerChatMcpEnabledLocal(res?.perChatMcpToggles === true);
  return featureEnabled;
}

export function usePerChatMcpEnabled(): boolean {
  const enabled = useSyncExternalStore(subscribe, () => featureEnabled);
  useEffect(() => { void loadPerChatMcpEnabled(); }, []);
  return enabled;
}

export function fetchChatMcpTools(chatId: string, contextWindow?: number | null, signal?: AbortSignal): Promise<ChatMcpToolsView> {
  const q = contextWindow && contextWindow > 0 ? `?context=${Math.round(contextWindow)}` : '';
  return api.get<ChatMcpToolsView>(`/api/chat/${encodeURIComponent(chatId)}/mcp-tools${q}`, signal);
}

export function toggleChatMcpServer(chatId: string, server: string, enabled: boolean, contextWindow?: number | null): Promise<ChatMcpToolsView> {
  return api.put<ChatMcpToolsView>(`/api/chat/${encodeURIComponent(chatId)}/mcp-tools`, {
    server,
    enabled,
    ...(contextWindow && contextWindow > 0 ? { context: Math.round(contextWindow) } : {}),
  });
}

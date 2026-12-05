import { HostError, headers, send } from './client';

export type ChatFrame = Record<string, unknown>;

export interface ChatRequest {
  sessionId: string;
  message: string;
  history: Array<{ role: 'user' | 'assistant'; content: string }>;
  nativeModelId?: string;
  thinking?: string;
  thinkingBudget?: number;
}

/** POST `/api/chat/stream` and consume its NDJSON frames. */
export async function streamChat(request: ChatRequest, onFrame: (frame: ChatFrame) => void, signal?: AbortSignal): Promise<void> {
  const response = await fetch('/api/chat/stream', {
    method: 'POST',
    headers: headers(true),
    body: JSON.stringify({
      ...request,
      useTools: false,
      thinking: request.thinking ?? 'Medium',
      thinkingBudget: request.thinkingBudget ?? 0,
    }),
    signal,
  });
  if (!response.ok || !response.body) {
    const text = await response.text().catch(() => '');
    let message = text || `The host refused the turn (${response.status}).`;
    try { message = (JSON.parse(text) as { error?: string }).error ?? message; } catch { /* plain text */ }
    throw new HostError(message, response.status);
  }
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let index: number;
    while ((index = buffer.indexOf('\n')) >= 0) {
      const line = buffer.slice(0, index).trim();
      buffer = buffer.slice(index + 1);
      if (!line) continue;
      try { onFrame(JSON.parse(line) as ChatFrame); } catch { /* a partial frame is not a turn */ }
    }
  }
  if (buffer.trim()) {
    try { onFrame(JSON.parse(buffer.trim()) as ChatFrame); } catch { /* ignore */ }
  }
}

export async function stopChat(sessionId: string): Promise<void> {
  try { await send('POST', '/api/chat/stop', { sessionId }, 5000); } catch { /* the turn may already be over */ }
}

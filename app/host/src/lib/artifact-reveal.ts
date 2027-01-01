/**
 * File-viewer "Reveal in folder" helpers (#12186): resolves whether the previewed
 * artifact corresponds to a real local file (chat workspace deliverable, attached
 * PDF, or public example) and dispatches OS file-manager reveal (`explorer /select,`,
 * `open -R`, or `xdg-open` parent folder).
 */
import type { PreviewArtifact } from './artifacts';
import type { ChatFile } from './file-index';

export type RevealTarget =
  | { kind: 'chat-file'; sessionId: string; path: string }
  | { kind: 'example'; path: string };

export function revealLabel(platform?: string): 'Show in Finder' | 'Reveal in folder' {
  const p = platform ?? (typeof navigator !== 'undefined' ? navigator.platform : '');
  return /Mac|iPhone|iPad/i.test(p) ? 'Show in Finder' : 'Reveal in folder';
}

export function revealTargetOf(
  item: PreviewArtifact | undefined,
  source: ChatFile | undefined,
  sessionId: string | undefined,
): RevealTarget | null {
  if (!item) return null;
  if (sessionId) {
    if (item.id.startsWith('file:')) {
      const diskPath = item.id.slice('file:'.length).trim();
      if (diskPath) return { kind: 'chat-file', sessionId, path: diskPath };
    }
    if (source?.path && source.disk !== false) {
      return { kind: 'chat-file', sessionId, path: source.path };
    }
    if (item.url && item.url.startsWith('/api/files/raw?')) {
      try {
        const parsed = new URL(item.url, 'http://127.0.0.1');
        const rawPath = parsed.searchParams.get('path')?.trim();
        const rawSession = parsed.searchParams.get('sessionId')?.trim() || sessionId;
        if (rawPath && rawSession) return { kind: 'chat-file', sessionId: rawSession, path: rawPath };
      } catch { /* ignore malformed URL */ }
    }
  }
  if (item.url && item.url.startsWith('/examples/')) {
    return { kind: 'example', path: item.url };
  }
  return null;
}

export async function revealArtifactTarget(
  target: RevealTarget,
  ops: {
    openChatFolder: (sessionId: string, path: string) => Promise<unknown>;
    revealExample: (path: string) => Promise<unknown>;
  },
): Promise<void> {
  if (target.kind === 'chat-file') {
    await ops.openChatFolder(target.sessionId, target.path);
    return;
  }
  await ops.revealExample(target.path);
}

export function clampMenuPoint(
  x: number,
  y: number,
  viewport: { width: number; height: number },
  size: { width: number; height: number } = { width: 220, height: 140 },
  margin = 8,
): { left: number; top: number } {
  const maxLeft = Math.max(margin, viewport.width - size.width - margin);
  const maxTop = Math.max(margin, viewport.height - size.height - margin);
  return {
    left: Math.min(Math.max(margin, x), maxLeft),
    top: Math.min(Math.max(margin, y), maxTop),
  };
}

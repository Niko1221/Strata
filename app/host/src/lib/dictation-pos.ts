/**
 * Persistent viewport-clamped position helpers for the floating dictation overlay (#12061).
 */
export const DICTATION_POS_KEY = 'strata.dictation.pos';

export interface DictationPos {
  x: number;
  y: number;
}

export function clampDictationPos(
  pos: DictationPos,
  viewport: { width: number; height: number },
  box: { width: number; height: number },
  margin = 12,
): DictationPos {
  const maxX = Math.max(margin, viewport.width - box.width - margin);
  const maxY = Math.max(margin, viewport.height - box.height - margin);
  return {
    x: Math.round(Math.min(Math.max(margin, pos.x), maxX)),
    y: Math.round(Math.min(Math.max(margin, pos.y), maxY)),
  };
}

export function loadDictationPos(storage?: Pick<Storage, 'getItem'> | null): DictationPos | null {
  try {
    const store = storage ?? (typeof localStorage !== 'undefined' ? localStorage : null);
    const raw = store?.getItem(DICTATION_POS_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as Partial<DictationPos> | null;
    if (!parsed || typeof parsed.x !== 'number' || typeof parsed.y !== 'number') return null;
    if (!Number.isFinite(parsed.x) || !Number.isFinite(parsed.y)) return null;
    return { x: parsed.x, y: parsed.y };
  } catch {
    return null;
  }
}

export function saveDictationPos(
  pos: DictationPos | null,
  storage?: Pick<Storage, 'setItem' | 'removeItem'> | null,
): void {
  try {
    const store = storage ?? (typeof localStorage !== 'undefined' ? localStorage : null);
    if (!store) return;
    if (!pos) {
      store.removeItem(DICTATION_POS_KEY);
      return;
    }
    store.setItem(DICTATION_POS_KEY, JSON.stringify({ x: Math.round(pos.x), y: Math.round(pos.y) }));
  } catch {
    // Ignore storage quota / privacy mode errors.
  }
}

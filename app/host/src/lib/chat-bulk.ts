/**
 * Bulk selection helpers for AllChats (#8222, #9684): archive, restore,
 * move to Trash, or permanently delete multiple conversations with one action
 * while protecting active/working chats from destructive mutations.
 */
import type { Session } from './types';

export function selectableChatIds(chats: readonly Session[], working: ReadonlySet<string>): string[] {
  return chats.filter(c => !working.has(c.id)).map(c => c.id);
}

export function pruneCheckedIds(checked: ReadonlySet<string>, visible: readonly Session[], working: ReadonlySet<string>): Set<string> {
  const allowed = new Set(selectableChatIds(visible, working));
  const next = new Set<string>();
  for (const id of checked) {
    if (allowed.has(id)) next.add(id);
  }
  return next;
}

export function toggleCheckedId(checked: ReadonlySet<string>, id: string): Set<string> {
  const next = new Set(checked);
  if (next.has(id)) next.delete(id);
  else next.add(id);
  return next;
}

export function toggleAllChecked(checked: ReadonlySet<string>, visible: readonly Session[], working: ReadonlySet<string>): Set<string> {
  const eligible = selectableChatIds(visible, working);
  const allSelected = eligible.length > 0 && eligible.every(id => checked.has(id));
  return allSelected ? new Set() : new Set(eligible);
}

export function bulkTargets(checked: ReadonlySet<string>, visible: readonly Session[], working: ReadonlySet<string>): {
  selected: Session[];
  canArchive: Session[];
  canUnarchive: Session[];
  canTrash: Session[];
  canRestoreTrash: Session[];
  canPurge: Session[];
} {
  const selected = visible.filter(c => checked.has(c.id) && !working.has(c.id));
  return {
    selected,
    canArchive: selected.filter(c => !c.trashedAt && !c.archived),
    canUnarchive: selected.filter(c => !c.trashedAt && !!c.archived),
    canTrash: selected.filter(c => !c.trashedAt),
    canRestoreTrash: selected.filter(c => !!c.trashedAt),
    canPurge: selected.filter(c => !!c.trashedAt),
  };
}

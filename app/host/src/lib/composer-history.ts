type HistoryKey = Pick<KeyboardEvent, 'key' | 'ctrlKey' | 'shiftKey' | 'altKey' | 'metaKey' | 'defaultPrevented' | 'preventDefault'>;

/** WebKitGTK can deliver the key without undoing the edit. Use the textarea's own edit history (#7390). */
export function handleLinuxComposerHistory(key: HistoryKey, linuxDesktop: boolean, editor: Pick<Document, 'execCommand'>): boolean {
  if (!linuxDesktop || key.defaultPrevented || !key.ctrlKey || key.altKey || key.metaKey)
    return false;

  const letter = key.key.toLowerCase();
  if (letter !== 'z' && (letter !== 'y' || key.shiftKey))
    return false;
  const command = letter === 'z' && !key.shiftKey ? 'undo' : 'redo';

  try {
    if (!editor.execCommand(command))
      return false;
  } catch {
    return false;
  }

  key.preventDefault(); // a WebKitGTK build with working keyboard bindings must only edit once
  return true;
}

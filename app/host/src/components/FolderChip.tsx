import { useState } from 'react';
import { tr } from '../lib/i18n';
import { setChatFolder, useChatFolder, useEffectiveFolder, folderLabel } from '../lib/chat-folder';
import { pushToast, useStore } from '../lib/store';
import { plainFailureText } from '../lib/plain-errors';
import { Icon } from './ui';

/**
 * Working-folder picker placed inside the composer footer bar on a new conversation,
 * or surfaced above the composer if a configured folder goes missing on disk.
 * Once the chat is underway (`hasMessages`), it tucks away unless the configured folder is missing;
 * changing folders afterward lives in the top-bar folder pill.
 */
export function FolderChip({
  chatId,
  onPick,
  disabled,
  hasMessages,
  onlySelected,
  onlyMissing,
  placement = 'context',
}: {
  chatId: string | null | undefined;
  onPick: () => Promise<unknown>;
  disabled?: boolean;
  hasMessages?: boolean;
  onlySelected?: boolean;
  onlyMissing?: boolean;
  placement?: 'context' | 'bar';
}) {
  // ChatToolbar owns the read, both controls observe the same destination.
  const folder = useChatFolder(chatId, false);
  const workspaces = useStore(s => s.workspaces);
  const current = useStore(s => s.activeWorkspace);
  const effective = useEffectiveFolder(chatId ?? undefined);
  const path = folder?.path ?? effective ?? (!chatId ? workspaces.find(w => w.id === current)?.path : undefined);
  const [busy, setBusy] = useState(false);
  const missing = !!(folder && !folder.exists);
  if (!missing && hasMessages) return null;
  if (onlyMissing && !missing) return null;
  if (!missing && onlySelected && !path) return null;
  const run = async (fn: () => Promise<unknown>) => {
    setBusy(true);
    try { await fn(); } catch (e) { pushToast('error', tr("The folder was not changed"), plainFailureText(e instanceof Error ? e.message : String(e)).message); }
    finally { setBusy(false); }
  };
  const label = path ? folderLabel(path, workspaces) : tr("Select a folder");
  const isBar = placement === 'bar';
  return <div className={isBar ? 'folderchip folderchip--bar' : 'folderchip'} data-set={folder ? 'true' : undefined} data-missing={missing ? 'true' : undefined}>
    <button type="button" className="folderchip__pick" disabled={busy || disabled} title={path ? path : tr("Choose the folder this chat works in")} aria-label={path ? tr("Project folder: {0}. Change it.", [path]) : tr("Select a folder")} onClick={() => void run(onPick)}>
      <Icon name="folder" size={isBar ? 14 : 15}/><span>{label}</span>
    </button>
    {folder && chatId ? <button type="button" className="folderchip__x" disabled={busy || disabled} title={tr("Use the default folder")} aria-label={tr("Use the default folder")} onClick={() => void run(() => setChatFolder(chatId, null))}><Icon name="x" size={12}/></button> : null}
  </div>;
}

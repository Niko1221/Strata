import { useState } from 'react';
import { tr } from '../lib/i18n';
import { chooseChatFolder, setChatFolder, useChatFolder } from '../lib/chat-folder';
import { newSession, pushToast } from '../lib/store';
import { plainFailureText } from '../lib/plain-errors';
import { Icon } from './ui';

/**
 * Working-folder picker shown above the composer when starting a new conversation.
 * Once the chat is underway (`hasMessages`), it tucks away unless the configured folder is missing;
 * changing folders afterward lives in the top-right Chat options (`...`) menu.
 */
export function FolderChip({ chatId, disabled, hasMessages }: { chatId: string | null | undefined; disabled?: boolean; hasMessages?: boolean }) {
  const folder = useChatFolder(chatId);
  const [busy, setBusy] = useState(false);
  const missing = !!(folder && !folder.exists);
  if (!missing && hasMessages) return null;
  const run = async (fn: () => Promise<unknown>) => {
    setBusy(true);
    try { await fn(); } catch (e) { pushToast('error', tr("The folder was not changed"), plainFailureText(e instanceof Error ? e.message : String(e)).message); }
    finally { setBusy(false); }
  };
  const label = folder ? folder.name : tr("Select a folder");
  return <div className="folderchip" data-set={folder ? 'true' : undefined} data-missing={missing ? 'true' : undefined}>
    <button type="button" className="folderchip__pick" disabled={busy || disabled} title={folder ? folder.path : tr("Choose the folder this chat works in")} aria-label={folder ? tr("Project folder: {0}. Change it.", [folder.name]) : tr("Select a folder")} onClick={() => void run(() => chooseChatFolder(chatId ?? (() => newSession().id)))}>
      <Icon name="folder" size={15}/><span>{label}</span>
    </button>
    {folder && chatId ? <button type="button" className="folderchip__x" disabled={busy || disabled} title={tr("Use the default folder")} aria-label={tr("Use the default folder")} onClick={() => void run(() => setChatFolder(chatId, null))}><Icon name="x" size={12}/></button> : null}
  </div>;
}

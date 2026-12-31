import { tr } from './i18n';
import type { IconName } from '../components/ui';

/** The question and its one muted line for an approval card. The host names a sentence (server/agent/ask.mjs); the words are here, translated. */
export interface Ask { id: string; params?: (string | number)[]; why?: string; detail?: string; closed?: string }

export function askQuestion(ask: Ask): string {
  const p = (ask.params ?? []).map(String);
  switch (ask.id) {
    case 'open-known-folder': return tr("Open your {0} folder in File Explorer?", p);
    case 'open-folder': return tr("Open the folder {0} in File Explorer?", p);
    case 'open-file': return tr("Open the file {0}?", p);
    case 'open-explorer': return tr("Open File Explorer?");
    case 'run-program': return tr("Run a program: {0}?", p);
    case 'run-script': return tr("Run the script {0}?", p);
    case 'run-steps': return tr("Run {0} steps on your computer?", p);
    case 'run-command': return tr("Run a command on your computer?");
    case 'delete': return tr("Delete {0}?", p);
    case 'create-file': return tr("Create the file {0}?", p);
    case 'create-folder': return tr("Create the folder {0}?", p);
    case 'write-file': return tr("Write to the file {0}?", p);
    case 'change-file': return tr("Change the file {0}?", p);
    case 'copy': return tr("Copy {0}?", p);
    case 'move': return tr("Move {0}?", p);
    case 'rename': return tr("Rename {0}?", p);
    case 'git': return tr("Run git {0}?", p);
    case 'install': return tr("Install packages with {0}?", p);
    case 'save-rule': return tr('Save this rule for future chats in this workspace?');
    case 'forget-rule': return tr('Remove this saved rule from this workspace?');
    case 'stop-task': return tr("Stop a background task?");
    case 'open-page': return tr("Open the web page {0}?", p);
    case 'desktop-open-app': return tr("Open the app {0}?", p);
    case 'desktop-close-app': return tr("Close the app {0}?", p);
    case 'desktop-click': return tr("{0} on your screen?", p);
    case 'desktop-type': return tr("Type into an app on your screen?");
    case 'desktop-keys': return tr("Press {0} on your keyboard?", p);
    case 'desktop-steps': return tr("Run {0} desktop actions?", p);
    case 'desktop-script': return tr("Run a desktop automation script?");
    case 'desktop-read-clipboard': return tr("Read your clipboard?");
    case 'desktop-write-clipboard': return tr("Replace your clipboard?");
    case 'desktop-menu': return tr("Use the app menu {0}?", p);
    case 'desktop-control': return tr("Control your desktop ({0})?", p);
    case 'use-tool': return tr("Use the connected tool {0}?", p);
    default: return tr("Use the tool {0}?", p);
  }
}

function askWhy({ why }: Ask): string | null {
  switch (why) {
    case 'opens-window': return tr("A window will open. Nothing is changed.");
    case 'run-program-why': return tr("It can change your computer.");
    case 'delete-why': return tr("It is removed from your computer.");
    case 'replaces-if-exists': return tr("Replaces the file if it already exists.");
    case 'adds-to-file': return tr("Adds to the end of the file.");
    case 'changes-repo': return tr("It changes the project's files or history.");
    case 'install-why': return tr("It downloads software and changes your computer.");
    case 'run-steps-why': return tr("More than one thing happens. Details shows each step.");
    case 'run-command-why': return tr("Details shows exactly what it does.");
    case 'use-tool-why': return tr("It can act on the service you connected.");
    case 'desktop-action-why': return tr("Strata will interact with another app via Cua Driver. Details shows the exact target.");
    case 'desktop-close-why': return tr("It force-closes that app. Unsaved work in it may be lost.");
    case 'desktop-clipboard-read-why': return tr("The text currently copied to your clipboard will be sent to the assistant.");
    case 'too-far': return tr("It goes through links or very many folders. One of them can be closed to the assistant.");
    default: return null;
  }
}

/** The muted line under the question: the folder or file for "open" questions, otherwise what to know before answering. */
export function askSub({ closed, ...ask }: Ask): string {
  // A place that is closed to the assistant comes first: a yes opens it, or deletes it with the rest.
  if (closed) return [['delete', 'move', 'rename'].includes(ask.id) ? tr("This includes {0}, which is closed to the assistant.", [closed]) : tr("It can also open {0}, which is closed to the assistant.", [closed]), askSub(ask)].filter(Boolean).join(' ');
  const why = askWhy(ask);
  if (ask.id.startsWith('open-') && ask.detail) return ask.detail;
  // The question names the file only; the folder it lies in must be readable too.
  if (['create-file', 'write-file', 'delete'].includes(ask.id) && ask.detail && ask.detail !== ask.params?.[0]) return [ask.detail, why].filter(Boolean).join(' · ');
  if (ask.id.startsWith('desktop-') && ask.detail && ask.detail !== ask.params?.[0]) return [ask.detail, why].filter(Boolean).join(' · ');
  return why ?? ask.detail ?? '';
}

export function askIcon(ask: Ask): IconName {
  if (ask.id.startsWith('open-')) return ask.id === 'open-page' ? 'link' : 'folder';
  if (ask.id === 'delete' || ask.id === 'desktop-close-app') return 'trash';
  if (['create-file', 'write-file', 'change-file', 'copy', 'move', 'rename'].includes(ask.id)) return 'file';
  if (ask.id === 'create-folder') return 'folder-plus';
  if (['run-program', 'run-script', 'run-steps', 'run-command', 'git', 'install'].includes(ask.id) || ask.id.startsWith('desktop-')) return 'bolt';
  return 'tool';
}

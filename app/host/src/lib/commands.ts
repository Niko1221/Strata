import { bindingFor, bindingEqual, eventBinding, type Binding } from './shortcut-bindings';
/** Shared action descriptors for keyboard shortcuts, palette and chat commands. */
import type { IconName } from '../components/ui';
import type { Route } from './router';
import {
  exportConversation, getState, go, newSession, pushToast, resumeNewDraft,
  selectSession, openModelHelp,
  setFocus, setNavOpen, setPalette, setShortcuts, setSettingsSection,
  toggleFocus, toggleRail, unloadChatModel,
} from './store';
import { nativeState } from './native';
import { chatInstance } from './no-model';
import { recentChats } from './recent-chats';
import { openChatHistory } from './chat-history';
import { FIND_EVENT } from './find-in-chat';

export const MOD = /Mac|iPhone|iPad/.test(navigator.platform) ? '⌘' : 'Ctrl';
interface AppCommand {
  id: string;
  label: string;
  icon: IconName;
  group: 'Session' | 'Engine' | 'Navigation' | 'Model' | 'Chat';
  hint?: string;
  keywords?: string;
  key?: string;
  binding?: Binding | null;
  shift?: boolean;
  alt?: boolean;
  slash?: string[];
  palette?: boolean;
  danger?: boolean;
  available?: () => boolean;
  unavailable?: string;
  run: () => void;
}
export const DESTINATIONS: { route: Route; label: string; icon: IconName; keywords: string; key: string; slash?: string }[] = [
  { route: 'chat', label: 'Chat', icon: 'chat', keywords: 'conversation prompt ask', key: '1' },
  { route: 'monitor', label: 'Monitor', icon: 'activity', keywords: 'stats performance speed hardware', key: '2', slash: 'monitor' },
  { route: 'serving', label: 'Serving', icon: 'link', keywords: 'api server endpoint openai anthropic port', key: '3', slash: 'serve' },
  { route: 'models', label: 'Models', icon: 'models', keywords: 'download weights gguf choose tune engine parameters context sampling', key: '4', slash: 'model' },
  { route: 'tasks', label: 'Tasks', icon: 'clock', keywords: 'schedule recurring loop automation', key: '6', slash: 'tasks' },
  { route: 'skills', label: 'Skills', icon: 'skills', keywords: 'instructions prompts abilities', key: '7', slash: 'skills' },
  { route: 'settings', label: 'Settings', icon: 'settings', keywords: 'preferences text size', key: '8' },
];
/** A model that is still loading is stopped where its progress shows. */
function modelLoaded() {
  const model = chatInstance(nativeState());
  return model ? model.status === 'ready' || model.status === 'error' : !!getState().library?.loaded;
}
export const APP_COMMANDS: AppCommand[] = [
  { id: 'new', label: 'New chat', hint: 'Start a new conversation; keep this one', group: 'Session', key: 'n', icon: 'new-chat', slash: ['new'], run: () => go('chat', resumeNewDraft('command') ? undefined : newSession().id) },
  { id: 'palette', label: 'Command palette', group: 'Session', key: 'k', icon: 'search', palette: false, run: () => setPalette(!getState().paletteOpen) },
  { id: 'history', label: 'Search chats', keywords: 'history conversations messages archived', group: 'Chat', key: 'h', shift: true, icon: 'search', run: () => openChatHistory() },
  { id: 'find', label: 'Find in chat', hint: 'Search text inside the open conversation', keywords: 'find search ctrl+f text message', group: 'Chat', key: 'f', icon: 'search', available: () => !window.location.hash || window.location.hash === '#/' || window.location.hash.startsWith('#/chat'), unavailable: 'Open a chat first.', run: () => window.dispatchEvent(new Event(FIND_EVENT)) },
  { id: 'sidebar', label: 'Show or hide sidebar', group: 'Session', key: 'b', icon: 'panel', run: () => {
    const state = getState();
    if (state.focus) setFocus(false);
    if (window.matchMedia('(max-width: 1279px)').matches) setNavOpen(!state.navOpen);
    else if (!state.focus || state.rail) toggleRail();
  } },
  { id: 'settings', label: 'Settings', group: 'Session', key: ',', icon: 'settings', palette: false, run: () => go('settings') },
  { id: 'shortcuts', label: 'Keyboard shortcuts', keywords: 'keys bindings help', group: 'Session', key: '/', icon: 'bolt', run: () => setShortcuts(!getState().shortcutsOpen) },
  { id: 'dictation', label: 'Start or stop dictation', hint: 'Speak into the message box without sending', keywords: 'speech microphone voice transcribe', group: 'Session', key: 'd', shift: true, icon: 'mic', available: () => window.location.hash.startsWith('#/chat') && !getState().streaming, unavailable: 'Open a chat and wait for the current response to finish.', run: () => window.dispatchEvent(new Event('strata:dictation')) },
  { id: 'unload', label: 'Unload model', hint: 'Frees model memory', keywords: 'eject stop vram', group: 'Engine', key: 'u', shift: true, icon: 'stop', danger: true, available: modelLoaded, unavailable: 'No model is loaded.', run: () => void unloadChatModel() },
  { id: 'go:tuning', label: 'Model settings', group: 'Navigation', icon: 'engine', key: '5', alt: true, palette: false, slash: ['tune'], run: () => go('tuning') },
  { id: 'monitor', label: 'Open Monitor', group: 'Engine', key: 'm', shift: true, icon: 'activity', palette: false, run: () => go('monitor') },
  { id: 'focus', label: 'Focus on the conversation', group: 'Session', key: 'f', shift: true, icon: 'chat', run: () => { go('chat', getState().activeSession ?? undefined); toggleFocus(); } },
  { id: 'export', label: 'Export conversation', hint: 'Download the active conversation as Markdown', keywords: 'save download markdown', group: 'Session', icon: 'download', slash: ['export'], available: () => getState().sessions.some(s => s.id === getState().activeSession && s.messages.length > 0), unavailable: 'Open a conversation with messages first.', run: () => exportConversation() },
  { id: 'model-help', label: 'Model help', hint: 'Check this computer, choose a model or connect an API', keywords: 'setup install engine download resume', group: 'Model', icon: 'info', slash: ['model-help', 'setup'], run: () => openModelHelp(true) },
];

/** All model version changes happen on the Model screen. */
export function commandBinding(c: AppCommand) {
  return bindingFor(c.id, c.key ? {key: c.key, mod: true, shift: !!c.shift, alt: !!c.alt} : null);
}
export function getCommands({ includeRecent = true } = {}): AppCommand[] {
  const state = getState();
  const slots = includeRecent ? recentChats(state.sessions, state.activeSession) : [];
  const commands: AppCommand[] = [
    ...APP_COMMANDS,
    ...Array.from({ length: includeRecent ? 6 : 0 }, (_, index) => ({ id: `chat:slot:${index + 1}`, label: `Chat ${index + 1}`, icon: 'chat' as const, group: 'Chat' as const, key: String(index + 1), hint: slots[index]?.title, available: () => !!recentChats(getState().sessions, getState().activeSession)[index], unavailable: 'No saved chat in this position.', run: () => { const session = recentChats(getState().sessions, getState().activeSession)[index]; if (session) { selectSession(session.id); go('chat', session.id); } } })),
    ...DESTINATIONS.map(d => ({ id: `go:${d.route}`, label: d.label, icon: d.icon, keywords: d.keywords, key: d.key, alt: true, group: 'Navigation' as const, slash: d.slash ? [d.slash] : undefined, run: () => go(d.route) })),
    { id: 'theme', label: 'Appearance', keywords: 'settings theme system light dark colours', icon: 'sun', group: 'Navigation', run: () => { setSettingsSection('Appearance'); go('settings'); } },

  ];
  return commands.map(c=>({...c,binding:commandBinding(c)}));
}
export function runCommand(command: AppCommand | string) {
  const action = typeof command === 'string' ? getCommands().find(c => c.id === command) : command;
  if (!action) return;
  if (action.available && !action.available()) { pushToast('error', action.unavailable ?? 'This action is unavailable.'); return; }
  action.run();
}
export function getSlashCommands() {
  return getCommands({ includeRecent: false }).filter(c => c.slash?.length && (!c.available || c.available())).flatMap(c => (c.slash ?? []).map(alias => ({
    id: `${c.id}:${alias}`, label: `/${alias}`, hint: c.hint ?? `Open ${c.label}`, icon: c.icon, run: () => runCommand(c),
  })));
}
export function handleAppShortcut(e: KeyboardEvent) {
  if (e.defaultPrevented || e.isComposing || getState().shortcutsOpen) return;
  // The dialog owns keyboard input. Global commands must not change the page behind a draft.
  if ((e.target as HTMLElement)?.closest?.('.dialog-surface')) return;
  const meta = e.metaKey || e.ctrlKey;
  const typing = (e.target as HTMLElement)?.matches('input, textarea, [contenteditable="true"]');
  if (!meta) {
    if (e.key === '?' && !typing) { e.preventDefault(); setShortcuts(true); }
    if (e.key === 'Escape') {
      const state = getState();
      if (state.paletteOpen) setPalette(false);
      else if (state.shortcutsOpen) setShortcuts(false);
      else if (state.navOpen) setNavOpen(false);
      else if (state.focus) setFocus(false);
    }
    return;
  }
  // Never override native text undo/redo while focused inside an input or composer (#7390).
  if (typing && (e.key === 'z' || e.key === 'Z' || e.key === 'y' || e.key === 'Y') && !e.altKey) return;
  const pressed = eventBinding(e);
  const command = getCommands().find(c => bindingEqual(c.binding ?? null, pressed));
  if (command) { e.preventDefault(); runCommand(command); }
}

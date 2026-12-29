import { tr } from './i18n';

export interface Destination {
  panel: string;
  section: string;
  label: string;
  target: string;
  aliases?: string;
  hint?: string;
}

const tools = [
  ['shell', 'Run commands'],
  ['files', 'Read and change files'],
  ['find', 'Find files and text'],
  ['jobs', 'Long-running jobs'],
  ['fetch', 'Open web pages'],
  ['search', 'Search the web'],
  ['helpers', 'Helper assistants'],
  ['goals', 'Goals'],
  ['questions', 'Questions for you'],
  ['todo', 'To-do list'],
  ['skills', 'Skills'],
  ['present', 'Show results'],
] as const;

/** Public labels only. No browsing provider lists, reading credentials or mounting inactive editors. */
export const editorDestinations: Destination[] = [
  {
    panel: 'Models',
    section: 'API connections',
    label: 'Model providers',
    target: 'provider',
    aliases: 'api key provider connection settings base url protocol remote server add model provider custom model api',
  },
  {
    panel: 'Tools',
    section: 'Web search',
    label: 'Search provider',
    target: 'web',
    aliases: 'web search results api key duckduckgo bing',
  },
  {
    panel: 'Tools',
    section: 'Web search',
    label: 'Let the assistant search the web without asking',
    target: 'webAsk',
    aliases: 'manual permission',
  },
  { panel: 'Tools', section: 'Web browser', label: 'Control a browser', target: 'browser', aliases: 'use a web browser' },
  {
    panel: 'Tools',
    section: 'Safety & advanced',
    label: 'Blocked folders',
    target: 'blocked',
    aliases: 'block directory file path access safety permission',
  },
  { panel: 'Tools', section: 'Safety & advanced', label: 'Run as administrator', target: 'admin', aliases: 'admin windows' },
  {
    panel: 'Tools',
    section: 'Your own tools',
    label: 'Add a tool',
    target: 'custom',
    aliases: 'tool server mcp custom commands instructions',
  },
  ...tools.map(([key, label], i) => ({
    panel: 'Tools',
    section: i < 4 ? 'On this computer' : i < 6 ? 'On the web' : 'Working on bigger jobs',
    label,
    target: 'tool-' + key,
    aliases: 'permissions',
  })),
  {
    panel: 'Tools',
    section: 'Working on bigger jobs',
    label: 'Helpers on online models',
    target: 'paidHelpers',
    aliases: 'paid cost money api subagent helper permission privacy local',
  },
  {
    panel: 'Storage',
    section: 'Storage',
    label: 'Models folder',
    target: 'folder',
    aliases: 'model directory change move path drive',
  },
  {
    panel: 'Storage',
    section: 'Storage',
    label: 'Downloaded models',
    target: 'installed-models',
    aliases: 'model files free space disk delete remove',
  },
  { panel: 'About', section: 'Update', label: 'Check for updates', target: 'updates', aliases: 'engine version' },
  { panel: 'About', section: 'Update', label: 'Installed engines', target: 'diagnostics', aliases: 'diagnostics' },
  { panel: 'About', section: 'About', label: 'Privacy', target: 'privacy', aliases: 'telemetry data' },
];

export function searchSettings(query: string, destinations: Destination[]) {
  const q = query.trim().toLowerCase();
  if (!q) return [];
  const terms = q.split(/\s+/);
  return destinations
    .flatMap(item => {
      const labels = [tr(item.label), item.label].map(s => s.toLowerCase());
      const words = [item.panel, item.section, item.hint || ''];
      const all = [...labels, ...words, ...words.map(s => tr(s)), item.aliases || ''].join(' ').toLowerCase();
      if (!terms.every(term => all.includes(term))) return [];
      const score = labels.includes(q) ? 0 : labels.some(label => label.includes(q)) ? 1 : item.aliases?.includes(q) ? 2 : 3;
      return [{ item, score }];
    })
    .sort((a, b) => a.score - b.score)
    .map(hit => hit.item);
}

/** Fields in async panels can arrive after selection. Never move focus again once the user moved on. */
export function revealSetting(root: HTMLElement, key: string, unavailable: () => void) {
  let timer: ReturnType<typeof setTimeout>;
  const observer = new MutationObserver(reveal);
  const stop = () => {
    observer.disconnect();
    clearTimeout(timer);
    document.removeEventListener('pointerdown', stop, true);
    document.removeEventListener('keydown', stop, true);
  };
  function reveal() {
    const target = Array.from(root.querySelectorAll<HTMLElement>('[data-settings-target]')).find(
      el => el.dataset.settingsTarget === key && !el.closest('[hidden]'),
    );
    if (!target) return false;
    const field = target.closest<HTMLElement>('.field') ?? target;
    for (let el: HTMLElement | null = target; el && el !== root; el = el.parentElement) {
      if (el instanceof HTMLDetailsElement) el.open = true;
    }
    const selector = 'button:not(:disabled), input:not(:disabled), textarea:not(:disabled), summary, [tabindex]';
    const control = target.matches(selector) ? target :
      target.querySelector<HTMLElement>('[role="radio"][aria-checked="true"]:not(:disabled)') ?? target.querySelector<HTMLElement>(selector);
    if (!control && target.querySelector('[role=status]') && !target.querySelector('[role=alert]')) return false;
    stop();
    if (!control) field.tabIndex = -1;
    field.dataset.found = '';
    (control ?? field).focus({ preventScroll: true });
    field.scrollIntoView({ block: 'center', behavior: 'instant' });
    return true;
  }
  if (!reveal()) {
    observer.observe(root, {
      childList: true,
      subtree: true,
      attributes: true,
      attributeFilter: ['disabled', 'data-settings-target'],
    });
    document.addEventListener('pointerdown', stop, true);
    document.addEventListener('keydown', stop, true);
    timer = setTimeout(() => {
      stop();
      unavailable();
    }, 3000);
  }
  return () => {
    stop();
    root.querySelector('[data-found]')?.removeAttribute('data-found');
  };
}

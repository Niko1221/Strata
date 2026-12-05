import { useApp } from '../core/store';
import { useTelemetry } from '../core/telemetry';
import { Badge } from '../ui/Badge';
import { Icon } from '../ui/Icon';

const titles: Record<string, { eyebrow: string; title: string }> = {
  stats: { eyebrow: 'The Strats', title: 'Stats' },
  chat: { eyebrow: 'The Strats', title: 'Chat' },
  models: { eyebrow: 'The Strats', title: 'Models' },
  settings: { eyebrow: 'The Strats', title: 'Settings' },
};

export function Topbar({ onPalette }: { onPalette: () => void }) {
  const { route, resolvedTheme, setTheme, setNavOpen } = useApp();
  const { live, telemetry } = useTelemetry();
  const heading = titles[route] ?? titles.stats;

  return (
    <header className="topbar">
      <button type="button" className="icon-btn topbar__menu" aria-label="Open navigation" onClick={() => setNavOpen(true)}>
        <Icon name="panel" size={19} />
      </button>
      <div className="topbar__title">
        <span className="eyebrow">{heading.eyebrow}</span>
        <h1>{heading.title}</h1>
      </div>
      <div className="topbar__actions">
        <Badge tone={live ? 'accent' : 'muted'} dot>{live ? 'Live' : telemetry.source === 'offline' ? 'Host offline' : 'Demo data'}</Badge>
        <button type="button" className="cmdbtn" onClick={onPalette} aria-label="Open command palette">
          <Icon name="search" size={16} />
          <span>Search</span>
          <kbd>⌘K</kbd>
        </button>
        <button type="button" className="icon-btn" aria-label={resolvedTheme === 'dark' ? 'Switch to light mode' : 'Switch to dark mode'} title={resolvedTheme === 'dark' ? 'Switch to light mode' : 'Switch to dark mode'} onClick={() => setTheme(resolvedTheme === 'dark' ? 'light' : 'dark')}>
          <Icon name={resolvedTheme === 'dark' ? 'sun' : 'moon'} size={18} />
        </button>
      </div>
    </header>
  );
}

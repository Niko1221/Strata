import { useEffect, useMemo, useRef, useState } from 'react';
import { useApp } from '../core/store';
import { useTelemetry } from '../core/telemetry';
import { Icon, type IconName } from '../ui/Icon';

interface Command {
  id: string;
  label: string;
  hint: string;
  icon: IconName;
  run: () => void;
}

export function CommandPalette({ open, onClose }: { open: boolean; onClose: () => void }) {
  const { navigate, resolvedTheme, setTheme, openThermal } = useApp();
  const { refresh } = useTelemetry();
  const [query, setQuery] = useState('');
  const [index, setIndex] = useState(0);
  const input = useRef<HTMLInputElement>(null);

  const commands = useMemo<Command[]>(() => [
    { id: 'stats', label: 'Go to Stats', hint: 'Telemetry overview', icon: 'stats', run: () => navigate('stats') },
    { id: 'chat', label: 'Go to Chat', hint: 'Talk to the loaded model', icon: 'chat', run: () => navigate('chat') },
    { id: 'models', label: 'Go to Models', hint: 'Library, fit and load', icon: 'models', run: () => navigate('models') },
    { id: 'settings', label: 'Go to Settings', hint: 'Budget, consent and appearance', icon: 'settings', run: () => navigate('settings') },
    { id: 'theme', label: resolvedTheme === 'dark' ? 'Switch to light mode' : 'Switch to dark mode', hint: 'Appearance', icon: resolvedTheme === 'dark' ? 'sun' : 'moon', run: () => setTheme(resolvedTheme === 'dark' ? 'light' : 'dark') },
    { id: 'thermal', label: 'Temperature permission…', hint: 'Allow or review the die sensor', icon: 'thermometer', run: openThermal },
    { id: 'refresh', label: 'Refresh telemetry', hint: 'Read the host and thermal helper now', icon: 'refresh', run: () => { void refresh(); } },
  ], [navigate, openThermal, refresh, resolvedTheme, setTheme]);

  const filtered = commands.filter((command) => `${command.label} ${command.hint}`.toLowerCase().includes(query.trim().toLowerCase()));

  useEffect(() => {
    if (!open) return;
    setQuery('');
    setIndex(0);
    const timer = window.setTimeout(() => input.current?.focus(), 30);
    return () => window.clearTimeout(timer);
  }, [open]);

  useEffect(() => {
    if (!open) return;
    const onKey = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        event.preventDefault();
        onClose();
      }
    };
    document.addEventListener('keydown', onKey);
    return () => document.removeEventListener('keydown', onKey);
  }, [open, onClose]);

  if (!open) return null;

  const run = (command: Command | undefined) => {
    if (!command) return;
    command.run();
    onClose();
  };

  return (
    <div className="modal palette" onMouseDown={(event) => { if (event.target === event.currentTarget) onClose(); }}>
      <div className="palette__surface" role="dialog" aria-modal="true" aria-label="Command palette">
        <div className="palette__search">
          <Icon name="search" size={18} />
          <input
            ref={input}
            value={query}
            placeholder="Type a command…"
            aria-label="Search commands"
            onChange={(event) => { setQuery(event.target.value); setIndex(0); }}
            onKeyDown={(event) => {
              if (event.key === 'ArrowDown') {
                event.preventDefault();
                setIndex((value) => Math.min(filtered.length - 1, value + 1));
              } else if (event.key === 'ArrowUp') {
                event.preventDefault();
                setIndex((value) => Math.max(0, value - 1));
              } else if (event.key === 'Enter') {
                event.preventDefault();
                run(filtered[index]);
              }
            }}
          />
          <kbd>esc</kbd>
        </div>
        <div className="palette__list" role="listbox" aria-label="Commands">
          {filtered.length ? filtered.map((command, position) => (
            <button
              key={command.id}
              type="button"
              role="option"
              aria-selected={position === index}
              className={`palette__item ${position === index ? 'is-active' : ''}`.trim()}
              onMouseEnter={() => setIndex(position)}
              onClick={() => run(command)}
            >
              <span className="palette__icon"><Icon name={command.icon} size={18} /></span>
              <span className="palette__label"><strong>{command.label}</strong><small>{command.hint}</small></span>
              {position === index ? <span className="palette__enter"><Icon name="arrow-up" size={14} /></span> : null}
            </button>
          )) : <p className="palette__empty">No matching command.</p>}
        </div>
        <footer className="palette__foot">
          <span><kbd>↑</kbd><kbd>↓</kbd> navigate</span>
          <span><kbd>↵</kbd> run</span>
          <span><kbd>esc</kbd> close</span>
        </footer>
      </div>
    </div>
  );
}

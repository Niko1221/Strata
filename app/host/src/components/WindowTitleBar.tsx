import { createContext, useContext, useEffect, useState, type MouseEvent } from 'react';
import { api } from '../lib/client';
import { tr } from '../lib/i18n';
import { runCommand } from '../lib/commands';
import { href } from '../lib/router';
import { setNavOpen } from '../lib/store';
import { Brand } from './Brand';
import { Icon } from './ui';

type WindowAction = 'drag' | 'minimize' | 'toggle-maximize' | 'close';

interface WindowStateResponse {
  available?: boolean;
  maximized?: boolean;
}

/** Portal host for Chat top-right controls (... options + right-sidebar toggle) inside the unified desktop titlebar. */
export const TitleBarChatSlot = createContext<HTMLDivElement | null>(null);
export const useTitleBarChatSlot = () => useContext(TitleBarChatSlot);

async function sendWindowAction(action: WindowAction): Promise<WindowStateResponse | null> {
  try {
    return await api.post<WindowStateResponse>('/api/shell/window', { action });
  } catch {
    return null;
  }
}

/**
 * Unified borderless top chrome for desktop mode (Windows borderless with native shadow/Aero Snap;
 * macOS Overlay titlebar with left traffic-light inset). Merges Strata brand + Search + Sidebar toggle
 * on the top-left and Chat actions (... & right-sidebar toggle) left of Windows — □ × controls on the top-right.
 */
export function WindowTitleBar({
  title,
  platform,
  sidebarCollapsed = false,
  onChatSlot,
}: {
  title: string;
  platform?: string;
  sidebarCollapsed?: boolean;
  onChatSlot?: (el: HTMLDivElement | null) => void;
}) {
  const [maximized, setMaximized] = useState(false);
  const isMac = platform === 'darwin';

  useEffect(() => {
    let alive = true;
    void api.get<WindowStateResponse>('/api/shell/window').then(state => {
      if (alive && typeof state?.maximized === 'boolean') setMaximized(state.maximized);
    }).catch(() => undefined);
    const onState = (event: Event) => {
      const detail = (event as CustomEvent<{ maximized?: boolean }>).detail;
      if (typeof detail?.maximized === 'boolean') setMaximized(detail.maximized);
    };
    window.addEventListener('strata:window-state', onState);
    return () => {
      alive = false;
      window.removeEventListener('strata:window-state', onState);
    };
  }, []);

  function onDragMouseDown(event: MouseEvent<HTMLDivElement>) {
    if (event.button !== 0) return;
    if ((event.target as HTMLElement).closest('button, a, input, [data-no-drag]')) return;
    if (event.detail === 2) {
      void sendWindowAction('toggle-maximize').then(res => {
        if (typeof res?.maximized === 'boolean') setMaximized(res.maximized);
      });
      return;
    }
    void sendWindowAction('drag');
  }

  return (
    <div
      className="window-titlebar"
      data-platform={isMac ? 'darwin' : 'win32'}
      data-sidebar-collapsed={sidebarCollapsed || undefined}
      data-tauri-drag-region=""
      onMouseDown={onDragMouseDown}
      aria-label={title}
    >
      <div className="window-titlebar__left" data-tauri-drag-region="">
        <a
          className="window-titlebar__brand"
          href={href('chat')}
          data-no-drag=""
          aria-label={tr('Strata — open chat')}
          onClick={() => setNavOpen(false)}
        >
          <Brand variant="lockup" height={22} decorative />
        </a>
        <div className="window-titlebar__nav-actions" data-no-drag="">
          <button
            type="button"
            className="window-titlebar__icon nav-search-open"
            aria-label={tr('Search chats')}
            title={tr('Search chats')}
            aria-haspopup="dialog"
            onClick={() => runCommand('history')}
          >
            <Icon name="search" size={16} />
          </button>
          <button
            type="button"
            className="window-titlebar__icon"
            aria-label={tr(sidebarCollapsed ? 'Show sidebar' : 'Hide sidebar')}
            title={tr(sidebarCollapsed ? 'Show sidebar' : 'Hide sidebar')}
            aria-controls="app-sidebar"
            onClick={() => runCommand('sidebar')}
          >
            <Icon name="panel" size={17} />
          </button>
        </div>
      </div>
      <div className="window-titlebar__drag" data-tauri-drag-region="" />
      <div className="window-titlebar__right">
        <div ref={onChatSlot} className="window-titlebar__chat-actions" data-no-drag="" />
        {!isMac && (
          <div className="window-titlebar__controls" data-no-drag="">
            <button
              type="button"
              className="window-titlebar__btn"
              aria-label={tr('Minimize window')}
              title={tr('Minimize window')}
              onClick={() => void sendWindowAction('minimize')}
            >
              <svg viewBox="0 0 12 12" width="11" height="11" aria-hidden="true">
                <path d="M2 6h8" stroke="currentColor" strokeWidth="1.2" strokeLinecap="round" />
              </svg>
            </button>
            <button
              type="button"
              className="window-titlebar__btn"
              aria-label={tr(maximized ? 'Restore window' : 'Maximize window')}
              title={tr(maximized ? 'Restore window' : 'Maximize window')}
              onClick={() => void sendWindowAction('toggle-maximize').then(res => {
                if (typeof res?.maximized === 'boolean') setMaximized(res.maximized);
              })}
            >
              {maximized ? (
                <svg viewBox="0 0 12 12" width="11" height="11" aria-hidden="true">
                  <rect x="2" y="3.5" width="6.5" height="6.5" rx="1" fill="none" stroke="currentColor" strokeWidth="1.15" />
                  <path d="M4 3.5V2.6c0-.33.27-.6.6-.6h4.8c.33 0 .6.27.6.6v4.8c0 .33-.27.6-.6.6h-.9" fill="none" stroke="currentColor" strokeWidth="1.15" />
                </svg>
              ) : (
                <svg viewBox="0 0 12 12" width="11" height="11" aria-hidden="true">
                  <rect x="2.2" y="2.2" width="7.6" height="7.6" rx="1" fill="none" stroke="currentColor" strokeWidth="1.15" />
                </svg>
              )}
            </button>
            <button
              type="button"
              className="window-titlebar__btn window-titlebar__btn--close"
              aria-label={tr('Close window')}
              title={tr('Close window')}
              onClick={() => void sendWindowAction('close')}
            >
              <svg viewBox="0 0 12 12" width="11" height="11" aria-hidden="true">
                <path d="M2.5 2.5l7 7M9.5 2.5l-7 7" stroke="currentColor" strokeWidth="1.2" strokeLinecap="round" />
              </svg>
            </button>
          </div>
        )}
      </div>
    </div>
  );
}

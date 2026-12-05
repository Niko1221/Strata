import { useApp } from '../core/store';
import { useTelemetry } from '../core/telemetry';
import { fmt, modelDisplayName } from '../core/format';
import { Icon, type IconName } from '../ui/Icon';

const items: Array<{ route: 'stats' | 'chat' | 'models' | 'settings'; label: string; icon: IconName; hint: string }> = [
  { route: 'stats', label: 'Stats', icon: 'stats', hint: 'Live telemetry' },
  { route: 'chat', label: 'Chat', icon: 'chat', hint: 'Talk to the model' },
  { route: 'models', label: 'Models', icon: 'models', hint: 'Library and fit' },
  { route: 'settings', label: 'Settings', icon: 'settings', hint: 'Budget and consent' },
];

export function Sidebar() {
  const { route, navigate, collapsed, toggleCollapsed, navOpen, setNavOpen, resolvedTheme, setTheme } = useApp();
  const { telemetry, thermal, live } = useTelemetry();
  const pressure = thermal?.pressure ?? 'nominal';
  const pressureTone = pressure === 'critical' ? 'danger' : pressure === 'serious' ? 'warn' : pressure === 'fair' ? 'info' : 'accent';

  return (
    <aside className={`sidebar ${collapsed ? 'is-collapsed' : ''} ${navOpen ? 'is-open' : ''}`.trim()} aria-label="Main navigation">
      <div className="sidebar__brand">
        <button type="button" className="brand" onClick={() => navigate('stats')} aria-label="The Strats home">
          <img src={`/brand/strata-mark-${resolvedTheme}.svg`} alt="" width={30} height={30} />
          {!collapsed ? (
            <span className="brand__text">
              <strong>The Strats</strong>
              <small>by Strata</small>
            </span>
          ) : null}
        </button>
        <button type="button" className="icon-btn sidebar__collapse" aria-label={collapsed ? 'Expand sidebar' : 'Collapse sidebar'} title={collapsed ? 'Expand sidebar' : 'Collapse sidebar'} onClick={toggleCollapsed}>
          <Icon name="panel" size={18} />
        </button>
        <button type="button" className="icon-btn sidebar__close" aria-label="Close navigation" onClick={() => setNavOpen(false)}>
          <Icon name="x" size={18} />
        </button>
      </div>

      <nav className="sidebar__nav">
        {items.map((item) => (
          <button
            key={item.route}
            type="button"
            className={`navitem ${route === item.route ? 'is-active' : ''}`.trim()}
            aria-current={route === item.route ? 'page' : undefined}
            title={collapsed ? item.label : undefined}
            onClick={() => navigate(item.route)}
          >
            <span className="navitem__icon"><Icon name={item.icon} size={19} /></span>
            {!collapsed ? (
              <span className="navitem__text">
                <span>{item.label}</span>
                <small>{item.hint}</small>
              </span>
            ) : null}
            {!collapsed && item.route === 'chat' ? <span className="navitem__badge">3</span> : null}
          </button>
        ))}
      </nav>

      <div className="sidebar__spacer" />

      <div className={`sidebar__model ${collapsed ? 'is-icon' : ''}`.trim()}>
        <button type="button" className="modelchip" onClick={() => navigate('models')} title={`${modelDisplayName(telemetry.model)} · ${fmt(telemetry.decodeTps, 1)} tok/s`}>
          <span className="modelchip__mark"><Icon name="chip" size={19} /></span>
          {!collapsed ? (
            <span className="modelchip__text">
              <strong>{modelDisplayName(telemetry.model)}</strong>
              <small>{live ? 'Live' : telemetry.source === 'offline' ? 'Offline' : 'Demo'} · {fmt(telemetry.decodeTps, 1)} tok/s</small>
            </span>
          ) : null}
          <span className={`modelchip__dot modelchip__dot--${pressureTone}`} title={`Thermal pressure: ${pressure}`} />
        </button>
      </div>

      <div className="sidebar__foot">
        <button type="button" className="icon-btn" aria-label={resolvedTheme === 'dark' ? 'Switch to light mode' : 'Switch to dark mode'} title={resolvedTheme === 'dark' ? 'Switch to light mode' : 'Switch to dark mode'} onClick={() => setTheme(resolvedTheme === 'dark' ? 'light' : 'dark')}>
          <Icon name={resolvedTheme === 'dark' ? 'sun' : 'moon'} size={18} />
        </button>
        {!collapsed ? <span className="sidebar__version">v0.1.0 · fork</span> : null}
        {!collapsed ? <span className={`sidebar__pressure sidebar__pressure--${pressureTone}`}>{pressure}</span> : null}
      </div>
    </aside>
  );
}

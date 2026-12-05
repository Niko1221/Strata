import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState, type ReactNode } from 'react';
import { DEFAULT_SETTINGS, type Consent, type Route, type Settings, type Theme } from './types';

type ToastTone = 'info' | 'success' | 'warn' | 'danger';
export interface Toast {
  id: number;
  message: string;
  tone: ToastTone;
}

interface Persisted {
  theme?: Theme;
  settings?: Partial<Settings>;
  consent?: Consent;
  collapsed?: boolean;
}

interface AppValue {
  route: Route;
  theme: Theme;
  resolvedTheme: 'light' | 'dark';
  collapsed: boolean;
  navOpen: boolean;
  settings: Settings;
  consent: Consent;
  toasts: Toast[];
  thermalOpen: boolean;
  navigate: (route: Route) => void;
  setTheme: (theme: Theme) => void;
  toggleCollapsed: () => void;
  setNavOpen: (open: boolean) => void;
  updateSettings: (patch: Partial<Settings>) => void;
  setConsent: (consent: Consent) => void;
  toast: (message: string, tone?: ToastTone) => void;
  dismissToast: (id: number) => void;
  openThermal: () => void;
  closeThermal: () => void;
}

const ROUTES: Route[] = ['stats', 'chat', 'models', 'settings'];
const KEY = 'thestats.prefs.v1';

function readPersisted(): Persisted {
  try {
    return JSON.parse(localStorage.getItem(KEY) || '{}') as Persisted;
  } catch {
    return {};
  }
}

function routeFromHash(): Route {
  const value = window.location.hash.replace(/^#\/?/, '') as Route;
  return ROUTES.includes(value) ? value : 'stats';
}

const AppContext = createContext<AppValue | null>(null);

export function AppProvider({ children }: { children: ReactNode }) {
  const persisted = useRef(readPersisted());
  const [route, setRoute] = useState<Route>(routeFromHash);
  const [settings, setSettings] = useState<Settings>(() => ({ ...DEFAULT_SETTINGS, ...persisted.current.settings, theme: persisted.current.theme ?? persisted.current.settings?.theme ?? DEFAULT_SETTINGS.theme }));
  const [consent, setConsentState] = useState<Consent>(persisted.current.consent ?? 'unknown');
  const [collapsed, setCollapsed] = useState(persisted.current.collapsed ?? false);
  const [navOpen, setNavOpen] = useState(false);
  const [thermalOpen, setThermalOpen] = useState(false);
  const [toasts, setToasts] = useState<Toast[]>([]);
  const [systemDark, setSystemDark] = useState(() => window.matchMedia('(prefers-color-scheme: dark)').matches);
  const nextToast = useRef(1);

  const resolvedTheme: 'light' | 'dark' = settings.theme === 'system' ? (systemDark ? 'dark' : 'light') : settings.theme;

  useEffect(() => {
    const media = window.matchMedia('(prefers-color-scheme: dark)');
    const listener = (event: MediaQueryListEvent) => setSystemDark(event.matches);
    media.addEventListener('change', listener);
    return () => media.removeEventListener('change', listener);
  }, []);

  useEffect(() => {
    document.documentElement.dataset.theme = resolvedTheme;
    const meta = document.querySelector('meta[name="theme-color"]');
    if (meta) meta.setAttribute('content', resolvedTheme === 'dark' ? '#0e1113' : '#f9fafb');
  }, [resolvedTheme]);

  useEffect(() => {
    const data: Persisted = { theme: settings.theme, settings, consent, collapsed };
    try { localStorage.setItem(KEY, JSON.stringify(data)); } catch { /* storage may be unavailable */ }
  }, [settings, consent, collapsed]);

  useEffect(() => {
    const onHash = () => setRoute(routeFromHash());
    window.addEventListener('hashchange', onHash);
    if (!window.location.hash) window.history.replaceState(null, '', '#/stats');
    return () => window.removeEventListener('hashchange', onHash);
  }, []);

  const navigate = useCallback((next: Route) => {
    setRoute(next);
    setNavOpen(false);
    if (window.location.hash !== `#/${next}`) window.location.hash = `#/${next}`;
  }, []);

  const setTheme = useCallback((theme: Theme) => {
    setSettings((current) => ({ ...current, theme }));
  }, []);

  const toggleCollapsed = useCallback(() => setCollapsed((value) => !value), []);
  const updateSettings = useCallback((patch: Partial<Settings>) => {
    setSettings((current) => ({ ...current, ...patch }));
  }, []);
  const setConsent = useCallback((next: Consent) => setConsentState(next), []);

  const dismissToast = useCallback((id: number) => {
    setToasts((current) => current.filter((item) => item.id !== id));
  }, []);

  const toast = useCallback((message: string, tone: ToastTone = 'info') => {
    const id = nextToast.current++;
    setToasts((current) => [...current.slice(-3), { id, message, tone }]);
    window.setTimeout(() => dismissToast(id), 4200);
  }, [dismissToast]);
  const openThermal = useCallback(() => setThermalOpen(true), []);
  const closeThermal = useCallback(() => setThermalOpen(false), []);

  const value = useMemo<AppValue>(() => ({
    route,
    theme: settings.theme,
    resolvedTheme,
    collapsed,
    navOpen,
    settings,
    consent,
    toasts,
    thermalOpen,
    navigate,
    setTheme,
    toggleCollapsed,
    setNavOpen,
    updateSettings,
    setConsent,
    toast,
    dismissToast,
    openThermal,
    closeThermal,
  }), [route, settings, resolvedTheme, collapsed, navOpen, consent, toasts, thermalOpen, navigate, setTheme, toggleCollapsed, updateSettings, setConsent, toast, dismissToast, openThermal, closeThermal]);

  return <AppContext.Provider value={value}>{children}</AppContext.Provider>;
}

export function useApp(): AppValue {
  const value = useContext(AppContext);
  if (!value) throw new Error('useApp must be used inside AppProvider');
  return value;
}

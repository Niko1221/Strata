import { Suspense } from 'react';
import { lazyScreen } from '../lib/lazy-screen';
import '../styles/model-library.css';
import '../styles/model-interactions.css';
import { tr } from '../lib/i18n';
import { Icon } from './ui';

export type ModelView = 'library' | 'discover' | 'engines' | 'api';

// Only fetch the catalog UI after keyboard or pointer intent. A failed
// speculative request must not replace the ordinary lazy-screen error path.
export function warmDiscover() { void import('./ModelDiscover').catch(() => undefined); }

export function ModelTabs({ view, onChange, downloadedCount }: { view: ModelView; onChange: (view: ModelView) => void; downloadedCount?: number }) {
    const views = [
        ['library', 'layers', tr('My models')],
        ['discover', 'search', tr('Discover')],
        ['engines', 'engine', tr('Engines')],
        ['api', 'link', tr('API connections')],
    ] as const;
    return <nav className="model-tabs" aria-label={tr('Models')}>
        {views.map(([key, icon, label]) => <button key={key} type="button" aria-current={key === view ? 'page' : undefined}
            onFocus={key === 'discover' ? warmDiscover : undefined}
            onPointerEnter={key === 'discover' ? warmDiscover : undefined}
            onClick={() => onChange(key)}>
            <Icon name={icon} size={16}/>
            <span data-label={label}>{label}</span>
            {key === 'library' && typeof downloadedCount === 'number' && downloadedCount > 0 &&
              <span className="model-tabs__badge" aria-label={tr('{0} downloaded', [downloadedCount])}>{downloadedCount}</span>}
        </button>)}
    </nav>;
}

const SettingsModels = lazyScreen(() => import('./SettingsModels'), module => module.SettingsModels);

export function ModelConnections() {
    return <Suspense fallback={<p role="status">{tr('Loading…')}</p>}><SettingsModels embedded/></Suspense>;
}

const EngineList = lazyScreen(() => import('./SettingsEngine'), module => module.SettingsEngine);

export function ModelEngines() {
    return <Suspense fallback={<p role="status">{tr('Loading…')}</p>}><EngineList/></Suspense>;
}

import { useEffect, useState } from 'react';
import { tr } from '../lib/i18n';
import { api } from '../lib/client';
import { useNative } from '../lib/native';
import { releaseVersionBadge } from '../lib/app-version';
import { pauseForUpdate, resumeAfterUpdate } from '../lib/agent-pause';
import { useInstalledVersions, useLastUpdateCheck, useStrataUpdateWaiting } from '../lib/update-check';
import { go, setNavOpen, setSettingsSection } from '../lib/store';
import { Btn, Icon } from './ui';

/**
 * Celebratory update card in the left sidebar footer when a newer Strata release is waiting
 * (or while agents are paused for an update). Replaces the technical header button so the chat
 * toolbar stays calm and people immediately see where to review and install the new release.
 */
export function SidebarUpdateCard({ collapsed }: { collapsed: boolean }) {
  const [paused, setPaused] = useState(false);
  const [pausing, setPausing] = useState(false);
  const updateWaiting = useStrataUpdateWaiting();
  const native = useNative();
  const lastCheck = useLastUpdateCheck(useInstalledVersions());

  useEffect(() => {
    let alive = true;
    api.get<{ paused?: boolean }>('/api/agent/status').then(s => { if (alive) setPaused(s.paused === true); }, () => { /* keep default */ });
    const changed = (e: Event) => setPaused((e as CustomEvent<boolean>).detail === true);
    window.addEventListener('strata:agents-paused', changed);
    return () => { alive = false; window.removeEventListener('strata:agents-paused', changed); };
  }, []);

  if (!paused && !updateWaiting) return null;

  const rawVer = lastCheck?.strata?.latestVersion ?? native?.engine?.updateAvailable?.app ?? null;
  const verBadge = rawVer ? releaseVersionBadge(rawVer) : null;

  const openUpdates = () => {
    setNavOpen(false);
    setSettingsSection('About');
    go('settings');
  };

  const togglePause = async () => {
    setPausing(true);
    try {
      if (paused) { if (await resumeAfterUpdate()) setPaused(false); }
      else if (await pauseForUpdate()) setPaused(true);
    } finally {
      setPausing(false);
    }
  };

  if (collapsed) {
    return (
      <button
        type="button"
        className="navitem nav-update-rail"
        data-paused={paused || undefined}
        title={tr(paused ? 'Resume agents' : 'Update available')}
        aria-label={tr(paused ? 'Resume agents' : 'Update available')}
        onClick={paused ? () => void togglePause() : openUpdates}
      >
        <Icon name={paused ? 'refresh' : 'download'} size={18}/>
        <i className="nav-update__dot" aria-hidden="true"/>
      </button>
    );
  }

  return (
    <section className="nav-update" data-paused={paused || undefined} aria-label={tr("Update available")}>
      <button type="button" className="nav-update__main" onClick={openUpdates} title={tr("Check for updates")}>
        <span className="nav-update__badge" aria-hidden="true">
          <Icon name={paused ? 'refresh' : 'download'} size={15}/>
          <i className="nav-update__dot"/>
        </span>
        <span className="nav-update__copy">
          <span className="nav-update__head">
            <strong>{tr("Update available")}</strong>
            {verBadge ? <span className="nav-update__ver">{verBadge}</span> : null}
          </span>
          <small>{tr("Get update")}</small>
        </span>
      </button>
      <div className="nav-update__actions">
        {(paused || updateWaiting) && <Btn size="sm" icon={paused ? 'refresh' : 'pause'} disabled={pausing} title={tr(paused ? 'Let the paused agents work again' : 'Save progress and pause all agents for an update')} onClick={togglePause}>{tr(paused ? 'Resume agents' : 'Pause for update')}</Btn>}
      </div>
    </section>
  );
}

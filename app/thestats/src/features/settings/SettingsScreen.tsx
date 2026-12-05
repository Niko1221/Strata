import { useEffect, useState } from 'react';
import { useApp } from '../../core/store';
import { fmt } from '../../core/format';
import { Badge } from '../../ui/Badge';
import { Button } from '../../ui/Button';
import { Card, CardHead } from '../../ui/Card';
import { Field } from '../../ui/Field';
import { Icon } from '../../ui/Icon';
import { Segmented } from '../../ui/Segmented';
import { MachineModeControl } from '../machineguard/MachineModeControl';
import { CapControl } from '../machineguard/CapControl';
import { useMachineGuardState } from '../machineguard/useMachineGuardState';
import { useTelemetry } from '../../core/telemetry';
import { linkOpenCode, opencodeStatus, setMachineGuardSettings, unlinkOpenCode, type OpenCodeStatus } from '../../core/host';
import type { Theme } from '../../core/types';

export function SettingsScreen() {
  const { settings, updateSettings, setTheme, consent, setConsent, openThermal, toast } = useApp();
  const { thermal, readDie, readingDie } = useTelemetry();
  const pressure = thermal?.pressure ?? 'nominal';
  const die = thermal?.die;
  const { guard, setGuard } = useMachineGuardState();

  const readNow = async () => {
    const result = await readDie();
    if (result.ok && result.celsius != null) toast(`Die temperature ${result.celsius.toFixed(1)} °C`, 'success');
    else toast(result.reason ?? 'No die temperature was available.', 'warn');
  };

  const togglePowerGuard = async () => {
    try {
      const state = await setMachineGuardSettings({ powerGuard: !(guard?.powerGuard ?? false) });
      setGuard(state);
      if (state.powerGuard) toast('Watching package power. Normal mode can now back down near 30 W.', 'success');
      else if (!state.powerStarting) toast('Power watching stopped.', 'info');
    } catch {
      toast('The host is not reachable, so power watching cannot change.', 'warn');
    }
  };

  const [ocStatus, setOcStatus] = useState<OpenCodeStatus | null>(null);
  const [ocBusy, setOcBusy] = useState(false);

  useEffect(() => {
    let cancelled = false;
    void opencodeStatus().then((s) => { if (!cancelled && s) setOcStatus(s); });
    return () => { cancelled = true; };
  }, []);

  const linkOpenCodeNow = async () => {
    setOcBusy(true);
    try {
      const result = await linkOpenCode();
      setOcStatus({ configPath: result.configPath, linked: true, models: result.models });
      toast(`Linked ${result.models.length} model${result.models.length === 1 ? '' : 's'} to OpenCode as provider "strata". Restart OpenCode to pick it up.`, 'success');
    } catch (error) {
      toast(error instanceof Error ? error.message : 'The models could not be linked to OpenCode.', 'danger');
    } finally {
      setOcBusy(false);
    }
  };

  const unlinkOpenCodeNow = async () => {
    setOcBusy(true);
    try {
      await unlinkOpenCode();
      setOcStatus((s) => (s ? { ...s, linked: false, models: [] } : s));
      toast('Removed the "strata" provider from OpenCode. Your other providers are untouched.', 'success');
    } catch (error) {
      toast(error instanceof Error ? error.message : 'The provider could not be removed.', 'danger');
    } finally {
      setOcBusy(false);
    }
  };

  const reset = () => {
    try { localStorage.removeItem('thestats.prefs.v1'); } catch { /* ignore */ }
    window.location.reload();
  };

  return (
    <div className="screen settings">
      <header className="hero">
        <div className="hero__text">
          <span className="eyebrow">Preferences</span>
          <h1>Settings that stay out of the way.</h1>
          <p>Appearance, the memory ceiling, the thermal guard, and the one permission that matters.</p>
        </div>
      </header>

      <div className="settings-grid">
        <Card>
          <CardHead title="Appearance" hint="The whole shell follows this" icon={<Icon name="sun" size={18} />} />
          <Field label="Theme" hint="System follows macOS. The choice is saved in this browser.">
            <Segmented<Theme>
              ariaLabel="Theme"
              value={settings.theme}
              onChange={(value) => setTheme(value)}
              options={[{ value: 'light', label: 'Light' }, { value: 'dark', label: 'Dark' }, { value: 'system', label: 'System' }]}
            />
          </Field>
          <div className="settings-row">
            <div><strong>Demo data when offline</strong><span>Keep the shell useful when the Strata host is not running.</span></div>
            <button
              type="button"
              role="switch"
              aria-checked={settings.demoWhenOffline}
              className={`switch ${settings.demoWhenOffline ? 'is-on' : ''}`.trim()}
              onClick={() => updateSettings({ demoWhenOffline: !settings.demoWhenOffline })}
            >
              <span />
            </button>
          </div>
        </Card>

        <Card>
          <CardHead title="Machine budget" hint="The engine's own ceiling, not a wish" icon={<Icon name="memory" size={18} />} />
          <MachineModeControl onGuardState={setGuard} />
          <div className="settings-row">
            <div>
              <strong>Power back-down{guard?.powerStarting ? ' · waiting for administrator approval…' : ''}</strong>
              <span>macOS hides package power from ordinary apps. Turning this on asks for your administrator password once, then reads it read-only with powermetrics so Normal mode can watch the ~30 W line. Nothing is installed, and turning it off kills the reader.</span>
            </div>
            <button
              type="button"
              role="switch"
              aria-checked={guard?.powerGuard ?? false}
              aria-label="Power back-down"
              className={`switch ${guard?.powerGuard ? 'is-on' : ''}`.trim()}
              disabled={!guard || Boolean(guard?.powerStarting)}
              onClick={() => void togglePowerGuard()}
            >
              <span />
            </button>
          </div>
          {guard?.powerError ? <p className="fine">{guard.powerError}</p> : null}
          <CapControl />
          <Field label={`Thermal guard · ${settings.thermalLimitC} °C`} hint={settings.mode === 'sport' ? 'Off in Sport+: the guard is disregarded in this mode.' : 'Back off first, pause if it stays hot, resume five degrees under. The fanless Air still throttles; the guard just makes it graceful.'}>
            <input
              className="range"
              type="range"
              min={80}
              max={100}
              step={1}
              value={settings.thermalLimitC}
              disabled={settings.mode === 'sport'}
              aria-label="Thermal guard limit"
              onChange={(event) => updateSettings({ thermalLimitC: Number(event.target.value) })}
            />
          </Field>
          <div className="budget-summary">
            <div><span>Cap</span><strong>{fmt(settings.capGb, 1)} GB</strong></div>
            <div><span>Guard</span><strong>{settings.mode === 'sport' ? 'off (Sport+)' : `${settings.thermalLimitC} °C`}</strong></div>
            <div><span>Pressure</span><strong>{pressure}</strong></div>
            <div><span>Swap</span><strong>{guard?.swapUsedMb != null ? `${fmt(guard.swapUsedMb / 1024, 1)} GB` : '—'}</strong></div>
            <div><span>Power</span><strong>{guard?.powerW != null ? `${fmt(guard.powerW, 0)} W` : 'not reported'}</strong></div>
            <div><span>Effective cap</span><strong>{guard ? `${fmt(guard.effectiveCapGb, 1)} GB` : `${fmt(settings.capGb, 1)} GB`}</strong></div>
          </div>
          {guard && guard.reducedGb > 0 ? (
            <p className="fine">Backed down {fmt(guard.reducedGb, 1)} GB ({(guard.reason ?? guard.lastAction).includes('power') ? 'power' : 'swap'}) — effective cap {fmt(guard.effectiveCapGb, 1)} GB until swap/power calm down.</p>
          ) : null}
          {settings.mode === 'normal' ? (
            <p className="fine">In Normal mode the host backs the effective cap down when swap reaches 1 GB or power nears 30 W, and restores it as things calm. On Apple Silicon the engine reports no power number, so until Power back-down is on, only swap is watched.</p>
          ) : null}
          <p className="fine">The cap is a launch setting. Changing it here records the choice; the engine reads it when the next model starts.</p>
        </Card>

        <Card className="permission-card">
          <CardHead
            title="Temperature permission"
            hint="Consent first, always"
            icon={<Icon name="shield" size={18} />}
            action={<Badge tone={consent === 'granted' ? 'accent' : consent === 'denied' ? 'muted' : 'warn'} dot>{consent === 'granted' ? 'granted' : consent === 'denied' ? 'pressure only' : 'not asked'}</Badge>}
          />
          <div className="permission-grid">
            <div className="permission-item">
              <span className="permission-item__icon"><Icon name="gauge" size={18} /></span>
              <div><strong>Thermal pressure</strong><span>No permission. Updates every two seconds.</span></div>
              <Badge tone={pressure === 'critical' ? 'danger' : pressure === 'serious' ? 'warn' : pressure === 'fair' ? 'info' : 'accent'}>{pressure}</Badge>
            </div>
            <div className="permission-item">
              <span className="permission-item__icon"><Icon name="thermometer" size={18} /></span>
              <div><strong>Battery sensor</strong><span>A real sensor, no prompt.</span></div>
              <strong>{thermal?.batteryCelsius != null ? `${fmt(thermal.batteryCelsius, 1)} °C` : '—'}</strong>
            </div>
            <div className="permission-item">
              <span className="permission-item__icon"><Icon name="cpu" size={18} /></span>
              <div><strong>CPU / GPU die</strong><span>One administrator prompt. Nothing is installed.</span></div>
              <strong>{die ? `${fmt(die.celsius, 1)} °C` : '—'}</strong>
            </div>
          </div>
          <div className="row-actions">
            <Button variant="primary" icon="shield" onClick={openThermal}>{consent === 'granted' ? 'Review permission' : 'Allow temperature readings'}</Button>
            {consent === 'granted' ? <Button variant="secondary" icon="refresh" loading={readingDie} onClick={() => { void readNow(); }}>Read die now</Button> : null}
            {consent !== 'denied' ? <Button variant="ghost" onClick={() => { setConsent('denied'); updateSettings({ thermalPrompted: true }); toast('Using thermal pressure only.', 'info'); }}>Use pressure only</Button> : null}
          </div>
          <p className="fine">The password goes to macOS, not to The Strats. A dismissed prompt changes nothing. macOS may not expose a die sensor at all on recent Apple silicon; the card says so instead of inventing a number.</p>
        </Card>

        <Card>
          <CardHead
            title="OpenCode"
            hint="Use this Mac's models inside OpenCode"
            icon={<Icon name="command" size={18} />}
            action={<Badge tone={ocStatus?.linked ? 'accent' : 'muted'} dot>{ocStatus ? (ocStatus.linked ? 'linked' : 'not linked') : 'checking…'}</Badge>}
          />
          <p className="fine">
            {ocStatus
              ? ocStatus.linked
                ? `Linked · ${ocStatus.models.length} model${ocStatus.models.length === 1 ? '' : 's'} (${ocStatus.models.join(', ') || 'none'}) · ${ocStatus.configPath}`
                : `Not linked · would write ${ocStatus.configPath}`
              : 'Checking the OpenCode config…'}
          </p>
          <div className="row-actions">
            <Button variant="primary" icon="command" loading={ocBusy} onClick={() => void linkOpenCodeNow()}>Link models to OpenCode</Button>
            <Button variant="ghost" loading={ocBusy} disabled={!ocStatus?.linked} onClick={() => void unlinkOpenCodeNow()}>Unlink</Button>
          </div>
          <p className="fine">Adds one <code>strata</code> provider pointing at this app's local API (<code>127.0.0.1:47837/v1</code>) with every installed model. Your other providers and settings stay untouched, a timestamped backup is written first, and an invalid config is refused rather than overwritten. Restart OpenCode after linking so it picks the models up. A model answers in OpenCode while it is loaded here.</p>
        </Card>

        <Card>
          <CardHead title="About" hint="The fork, in one place" icon={<Icon name="sparkles" size={18} />} />
          <div className="about">
            <div className="about__mark"><img src="/brand/strata-mark-light.svg" alt="" width={36} height={36} /></div>
            <div>
              <h3>The Strats <span className="muted">v0.1.0</span></h3>
              <p>A modular front end for Strata. The stats screen, the model library, the chat shell and the consent-first thermal helper are separate pieces.</p>
            </div>
          </div>
          <div className="about__links">
            <a href="https://github.com/Giathinh1234/Strata" target="_blank" rel="noreferrer"><Icon name="external" size={15} /> Fork on GitHub</a>
            <button type="button" onClick={reset}><Icon name="refresh" size={15} /> Reset preferences</button>
          </div>
          <p className="fine">The original Strata shell lives in <code>app/host</code>. This fork lives in <code>app/thestats</code> and reuses the same host API and brand.</p>
        </Card>
      </div>
    </div>
  );
}

import { useState } from 'react';
import { useApp } from '../../core/store';
import { useTelemetry } from '../../core/telemetry';
import { fmt } from '../../core/format';
import { Badge } from '../../ui/Badge';
import { Button } from '../../ui/Button';
import { Icon } from '../../ui/Icon';
import { Modal } from '../../ui/Modal';

export function ThermalPermissionDialog() {
  const { thermalOpen, closeThermal, consent, setConsent, updateSettings, toast } = useApp();
  const { thermal, readDie, readingDie } = useTelemetry();
  const [result, setResult] = useState<{ tone: 'ok' | 'warn'; text: string } | null>(null);

  const pressure = thermal?.pressure ?? 'nominal';
  const battery = thermal?.batteryCelsius;
  const die = thermal?.die;

  const allow = async () => {
    setConsent('granted');
    updateSettings({ thermalPrompted: true });
    setResult(null);
    const reading = await readDie();
    if (reading.ok && reading.celsius != null) {
      setResult({ tone: 'ok', text: `Die temperature: ${reading.celsius.toFixed(1)} °C. It is a one-shot reading; press Read again whenever you want a fresh one.` });
      toast(`Die temperature ${reading.celsius.toFixed(1)} °C`, 'success');
    } else if (reading.denied) {
      setConsent('denied');
      setResult({ tone: 'warn', text: 'The administrator prompt was dismissed. Nothing changed, and no reading was taken.' });
    } else {
      setResult({ tone: 'warn', text: reading.reason ?? 'macOS did not expose a die temperature on this Mac. Thermal pressure and the battery sensor are still live.' });
    }
  };

  const pressureOnly = () => {
    setConsent('denied');
    updateSettings({ thermalPrompted: true });
    toast('Using thermal pressure only. You can change this in Settings.', 'info');
    closeThermal();
  };

  const notNow = () => {
    updateSettings({ thermalPrompted: true });
    closeThermal();
  };

  return (
    <Modal
      open={thermalOpen}
      title="Temperature readings"
      onClose={closeThermal}
      width={560}
      actions={result ? (
        <Button variant="primary" onClick={closeThermal}>Done</Button>
      ) : (
        <>
          <Button variant="ghost" onClick={notNow}>Not now</Button>
          <Button variant="secondary" onClick={pressureOnly}>Use pressure only</Button>
          <Button variant="primary" icon="shield" loading={readingDie} onClick={() => { void allow(); }}>Allow once</Button>
        </>
      )}
    >
      <p className="lede">
        The Strats asks before it reads a temperature. There are three tiers, and only the last one needs your permission.
      </p>

      <div className="tiers">
        <div className="tier">
          <span className="tier__icon"><Icon name="gauge" size={19} /></span>
          <div className="tier__text">
            <strong>Thermal pressure</strong>
            <span>Nominal, fair, serious or critical. No permission, read every two seconds.</span>
          </div>
          <Badge tone={pressure === 'critical' ? 'danger' : pressure === 'serious' ? 'warn' : pressure === 'fair' ? 'info' : 'accent'}>{pressure}</Badge>
        </div>

        <div className="tier">
          <span className="tier__icon"><Icon name="thermometer" size={19} /></span>
          <div className="tier__text">
            <strong>Battery sensor</strong>
            <span>A real temperature sensor, exposed by macOS without a prompt.</span>
          </div>
          <strong className="tier__value">{battery != null ? `${fmt(battery, 1)} °C` : '—'}</strong>
        </div>

        <div className="tier">
          <span className="tier__icon"><Icon name="cpu" size={19} /></span>
          <div className="tier__text">
            <strong>CPU / GPU die</strong>
            <span>macOS gives this only to a process with administrator approval. The Strats never installs a helper or stores the password.</span>
          </div>
          {die ? <strong className="tier__value">{fmt(die.celsius, 1)} °C</strong> : <Badge tone="muted">permission required</Badge>}
        </div>
      </div>

      {result ? <div className={`notice notice--${result.tone}`} role="status">{result.text}</div> : null}

      <p className="fine">
        {consent === 'denied'
          ? 'Pressure-only mode is on. You can grant permission later from Settings.'
          : 'Allow once opens the standard macOS administrator dialog. The password goes to macOS, not to The Strats.'}
      </p>
    </Modal>
  );
}

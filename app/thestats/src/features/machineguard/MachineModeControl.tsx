import { useEffect, useRef, useState } from 'react';
import { useApp } from '../../core/store';
import { useTelemetry } from '../../core/telemetry';
import { autoCapGb } from './autoCap';
import { setMachineGuardSettings, type MachineGuardState } from '../../core/host';
import { Button } from '../../ui/Button';
import { Field } from '../../ui/Field';
import { Modal } from '../../ui/Modal';
import { Segmented } from '../../ui/Segmented';
import type { MachineMode } from '../../core/types';

/** Cap/thermal presets applied when a mode is selected. */
export const MODE_PRESETS: Record<MachineMode, { capGb: number; thermalLimitC: number }> = {
  normal: { capGb: 7.9, thermalLimitC: 95 },
  performance: { capGb: 12.0, thermalLimitC: 95 },
  sport: { capGb: 12.0, thermalLimitC: 95 },
};

/**
 * The mode toggle (Normal / Performance / Sport+) plus the timed Sport+
 * acknowledgement prompt. Shared by Settings and the Models performance
 * box so both stay identical. Keeps the host machine-guard in step with
 * the persisted choice while mounted (only one screen is mounted at a
 * time, and the effect cleans up on unmount).
 */
export function MachineModeControl({ onGuardState }: { onGuardState?: (state: MachineGuardState) => void }) {
  const { settings, updateSettings, toast } = useApp();
  const { telemetry } = useTelemetry();
  const capForMode = (mode: MachineMode) => (settings.capAuto ? autoCapGb(mode, telemetry.memoryTotalGb) : MODE_PRESETS[mode].capGb);
  const [sportOpen, setSportOpen] = useState(false);
  const [sportWait, setSportWait] = useState(5);
  const guardStateRef = useRef(onGuardState);
  guardStateRef.current = onGuardState;

  // Keep the host guard in step with the persisted mode/cap/thermal choice.
  useEffect(() => {
    const timer = window.setTimeout(() => {
      void setMachineGuardSettings({ mode: settings.mode, capGb: settings.capGb, thermalLimitC: settings.thermalLimitC })
        .then((state) => guardStateRef.current?.(state))
        .catch(() => { /* host offline: the guard simply has no settings to apply */ });
    }, 400);
    return () => window.clearTimeout(timer);
  }, [settings.mode, settings.capGb, settings.thermalLimitC]);

  // Sport+ countdown: the confirm button stays disabled for five seconds.
  useEffect(() => {
    if (!sportOpen) return;
    const timer = window.setTimeout(() => { document.querySelector<HTMLElement>('.sport-cancel')?.focus(); }, 60);
    const countdown = window.setInterval(() => setSportWait((value) => (value <= 1 ? 0 : value - 1)), 1000);
    return () => { window.clearTimeout(timer); window.clearInterval(countdown); };
  }, [sportOpen]);

  const applyMode = (mode: MachineMode) => {
    if (mode === 'sport' && settings.mode !== 'sport') {
      setSportWait(5);
      setSportOpen(true);
      return;
    }
    updateSettings({ mode, capGb: capForMode(mode), thermalLimitC: MODE_PRESETS[mode].thermalLimitC });
  };

  const confirmSport = () => {
    updateSettings({ mode: 'sport', capGb: capForMode('sport'), thermalLimitC: MODE_PRESETS.sport.thermalLimitC });
    setSportOpen(false);
    toast('Sport+ is on. The thermal guard and swap/power back-down are off.', 'warn');
  };

  return (
    <>
      <Field label="Mode" hint="Normal backs the cap down on swap/power. Performance never does. Sport+ turns the safety features off.">
        <Segmented<MachineMode>
          ariaLabel="Machine mode"
          value={settings.mode}
          onChange={applyMode}
          options={[
            { value: 'normal', label: 'Normal mode' },
            { value: 'performance', label: 'Performance mode' },
            { value: 'sport', label: 'Sport+' },
          ]}
        />
      </Field>

      <Modal
        open={sportOpen}
        title="Turn on Sport+?"
        tone="warn"
        onClose={() => setSportOpen(false)}
        actions={(
          <>
            <Button variant="secondary" className="sport-cancel" onClick={() => setSportOpen(false)}>Cancel</Button>
            <Button variant="primary" disabled={sportWait > 0} onClick={confirmSport}>{sportWait > 0 ? `Wait ${sportWait}s…` : 'Enable Sport+'}</Button>
          </>
        )}
      >
        <p className="lede">Sport+ disregards every safety feature that protects your Mac&apos;s lifespan. The thermal guard turns off and swap/power RAM back-down never runs.</p>
        <p>The Mac can run hotter and louder, macOS may throttle it, and running this way can shorten the battery&apos;s life and the Mac&apos;s life. Normal and Performance keep those protections.</p>
        <p className="fine">Take the five seconds. Cancel leaves everything exactly as it is.</p>
      </Modal>
    </>
  );
}

import { useEffect } from 'react';
import { useApp } from '../../core/store';
import { fmt } from '../../core/format';
import { Field } from '../../ui/Field';
import { useTelemetry } from '../../core/telemetry';
import { autoCapGb } from './autoCap';

/**
 * The process-cap slider plus its Auto switch, shared by Settings and the
 * Models memory-selector card. Auto derives the cap from the current mode
 * and this Mac's RAM (see autoCap.ts); dragging the slider turns Auto off.
 */
export function CapControl() {
  const { settings, updateSettings } = useApp();
  const { telemetry } = useTelemetry();
  const totalGb = telemetry.memoryTotalGb;
  const autoGb = autoCapGb(settings.mode, totalGb);

  useEffect(() => {
    if (settings.capAuto && Math.abs(settings.capGb - autoGb) > 0.05) {
      updateSettings({ capGb: autoGb });
    }
    // capGb deliberately excluded: this effect settles it, then stops.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [settings.capAuto, settings.mode, totalGb]);

  return (
    <>
      <Field
        label={`Process cap · ${fmt(settings.capGb, 1)} GB`}
        hint={settings.capAuto
          ? `Auto · ${settings.mode === 'sport' ? 'Sport+ takes the whole machine' : settings.mode === 'normal' ? 'Normal leaves 8 GB for macOS and the expert arena' : 'Performance leaves 4 GB for macOS'} (${fmt(autoGb, 1)} GB here). Dragging the slider turns Auto off.`
          : '7.9 GB leaves macOS room on a 16 GB Mac. 12.0 GB is the engine plan used by the measured runs.'}
      >
        <input
          className="range"
          type="range"
          min={5}
          max={16}
          step={0.1}
          value={Math.min(16, settings.capGb)}
          aria-label="Process memory cap"
          onChange={(event) => updateSettings({ capGb: Number(event.target.value), capAuto: false })}
        />
      </Field>
      <div className="settings-row">
        <div>
          <strong>Auto cap</strong>
          <span>Best fit for the current mode, recomputed for this Mac. Normal protects macOS and keeps experts resident; Sport+ disregards the ceiling.</span>
        </div>
        <button
          type="button"
          role="switch"
          aria-checked={settings.capAuto}
          aria-label="Auto process cap"
          className={`switch ${settings.capAuto ? 'is-on' : ''}`.trim()}
          onClick={() => updateSettings(settings.capAuto ? { capAuto: false } : { capAuto: true, capGb: autoGb })}
        >
          <span />
        </button>
      </div>
    </>
  );
}

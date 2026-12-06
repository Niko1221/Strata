/**
 * PLATFORM (telemetry shape): power extraction from monitor/telemetry
 * objects — the adapter an app writes when its engine already reports
 * watts. Pure functions over plain objects; null means unreported.
 * On Apple Silicon with a unified GPU, engines commonly report no watts:
 * null is the honest answer, never an invented number.
 */

/**
 * Extract total power (W) from `{ hardware: { powerW } }` (the shape
 * The Strats' host monitor emits).
 * @param {unknown} monitor
 * @returns {number|null}
 */
export function extractPowerW(monitor) {
  const value = monitor?.hardware?.powerW;
  return typeof value === 'number' && Number.isFinite(value) && value >= 0 ? value : null;
}

/**
 * Sum per-device watts when an engine reports them per GPU instead of a
 * total. Nulls are skipped; all-null (or empty) is null, not 0.
 * @param {Array<{powerW?: unknown}>} [devices]
 * @returns {number|null}
 */
export function sumDevicePowerW(devices) {
  if (!Array.isArray(devices) || devices.length === 0) return null;
  let total = 0;
  let seen = false;
  for (const device of devices) {
    const value = device?.powerW;
    if (typeof value === 'number' && Number.isFinite(value) && value >= 0) {
      total += value;
      seen = true;
    }
  }
  return seen ? total : null;
}

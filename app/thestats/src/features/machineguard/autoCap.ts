import type { MachineMode } from '../../core/types';

const round1 = (v: number) => Math.round(v * 10) / 10;
const clamp = (v: number, min: number, max: number) => Math.min(max, Math.max(min, round1(v)));

/**
 * The Auto process cap for a mode on this Mac. `totalRamGb` is GiB as the
 * host monitor reports it (hw.memsize / 2^30, despite the field name):
 * - Normal: leave 8 GiB for macOS and the expert arena, floored at 5 GB
 *   (on an 8 GiB machine that is the 5 GB floor, leaving 3 GiB free).
 * - Performance: leave 4 GiB.
 * - Sport+: disregard the ceiling entirely — the whole machine.
 * The host guard's swap/power back-down still applies on top in Normal.
 */
export function autoCapGb(mode: MachineMode, totalRamGb: number): number {
  const ramGiB = totalRamGb > 0 ? totalRamGb : 16;
  if (mode === 'normal') return clamp(ramGiB - 8, 5, 12);
  if (mode === 'performance') return clamp(ramGiB - 4, 5, 16);
  return clamp(ramGiB, 5, 64);
}

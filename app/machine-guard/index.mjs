/**
 * Barrel export. Layer rule (Doom-style): core/ is platform-independent and
 * imports nothing; platform/ holds the OS calls; runtime/ holds state.
 * Apps import from here for convenience, or import a single layer directly
 * (e.g. only `core/guard.mjs` when porting to a non-Node device).
 */
export {
  GUARD_DEFAULTS,
  MODE_PRESETS,
  decideBackdown,
  normalizeMode,
  sportAckReady,
  sportAckRemainingMs,
} from './core/guard.mjs';
export { MachineGuard } from './runtime/controller.mjs';
export { parseLinuxSwapUsedMb } from './platform/linux.mjs';
export { parseSwapUsageMb, readSwapUsedMb } from './platform/macos.mjs';
export { extractPowerW, sumDevicePowerW } from './platform/telemetry.mjs';

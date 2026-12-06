/**
 * Minimal adopter demo: a fake app (read it as "a game like Doom", a CLI,
 * or a desktop shell) wiring machine-guard to its own loop.
 * Run: npm run example   (from app/machine-guard/)
 * No real sensors are read; readings are scripted to show the decisions.
 */
import { MachineGuard, MODE_PRESETS, sportAckReady } from '../index.mjs';

let now = 1_000_000;
const guard = new MachineGuard({ mode: 'normal', now: () => now }); // Normal mode, preset 7.9 GB

// The fake app applies effectiveCapGb at its next load boundary only
// (model load / level load / next job) — never mid-operation.
guard.on((s) => console.log(`  -> apply at next load: cap ${s.effectiveCapGb.toFixed(1)} GB (${s.reason})`));

const script = [
  { label: 'idle desktop', swapUsedMb: 120, powerW: 9 },
  { label: 'level loading, swap crosses 1 GB', swapUsedMb: 1400, powerW: 17 },
  { label: 'still over after cooldown, steps again', swapUsedMb: 1600, powerW: 19 },
  { label: 'power close to 30 W', swapUsedMb: 900, powerW: 29 },
  { label: 'cooled down', swapUsedMb: 200, powerW: 14 },
];

for (const step of script) {
  now += 31_000; // > cooldown between rows
  const s = guard.tick({ swapUsedMb: step.swapUsedMb, powerW: step.powerW });
  console.log(
    `${step.label}: swap=${step.swapUsedMb}MB power=${step.powerW}W -> ${s.lastAction} (${s.reason}), effectiveCap=${s.effectiveCapGb.toFixed(1)} GB`,
  );
}

console.log('\nSport+ gate (fake clock):');
const openedAt = now;
console.log(`  at +3s ready=${sportAckReady(openedAt, openedAt + 3_000)} (confirm stays disabled)`);
console.log(`  at +5s ready=${sportAckReady(openedAt, openedAt + 5_000)} (confirm unlocks)`);
console.log(`  sport preset: cap=${MODE_PRESETS.sport.capGb} GB, thermalGuard=${MODE_PRESETS.sport.thermalGuard}, backdown=${MODE_PRESETS.sport.backdown}`);

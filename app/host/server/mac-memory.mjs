/**
 * The app side of the macOS resident-memory mode.
 *
 * The numbers come from `strata_control/mac_memory.py`; this module only
 * decides whether the mode is supported and applies a plan to a launch copy.
 * Saved run configs and arguments are never mutated.
 */

export function supportsMacMemory({ platform, arch, ramGb } = {}) {
  return platform === 'darwin' && arch === 'arm64' && Number(ramGb) >= 16;
}

const gb = value => `${Number(value).toFixed(1)}`;

export function formatPlanEnv(plan) {
  const env = { STRATA_METAL_KEEP_FREE_GB: gb(plan.keep_free_gb) };
  if (plan.arena_gb !== null && plan.arena_gb !== undefined) env.STRATA_METAL_ARENA_GB = gb(plan.arena_gb);
  return env;
}

export function applyMacMemory(cfg, plan, { at = new Date().toISOString() } = {}) {
  const out = { ...cfg, env: { ...(cfg.env ?? {}), ...formatPlanEnv(plan) } };
  if (plan.arena_gb === null || plan.arena_gb === undefined) delete out.env.STRATA_METAL_ARENA_GB;
  // A bigger arena only helps if what sits beside it stops eating the cap.
  // The same rule lives in `strata_control/mac_memory.py` (apply()).
  const args = [...(cfg.args ?? [])];
  const has = name => args.includes(name);
  if (plan.context_tokens && !has('--max-context') && !has('--ctx-size') && !has('-c')) {
    args.push('--max-context', String(plan.context_tokens));
  }
  if (plan.vision === false && !has('--vision')) args.push('--vision', 'off');
  out.args = args;
  out.ui_mac_memory = {
    mode: plan.mode,
    target_resident_gb: plan.target_resident_gb,
    control_reserve_mb: 300,
    keep_free_gb: plan.keep_free_gb,
    arena_gb: plan.arena_gb ?? null,
    system_floor_gb: plan.system_floor_gb,
    verify_resident: true,
    at,
  };
  return out;
}

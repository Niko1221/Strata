import { tr } from './i18n';

/** What Control's strata_reset_model plan holds (strata_control/model_reset.py plan()): the structured part only. The plan's own text is written for the Terminal and for an agent
 *  ("... call again with confirm=true", internal key names such as ui_resource_baseline), so the Reset dialog never shows it; it builds its sentences from these fields. */
export interface ResetPlan {
  was?: { user_args?: unknown; env?: Record<string, unknown>; app_captured?: string[]; expert_settings?: Record<string, unknown>; other_keys?: string[]; engine_path?: string } | null;
  presets?: unknown[] | null;
  calibration?: unknown;
  profiles_kept?: string[] | null;
}

/** The plain name of an Expert-panel key; a key with no plain name is left out of the list (it still goes back to the default). */
const NAMES: Record<string, string> = {
  parallel: 'Requests at once', drafting: 'Drafting', mtp: 'Drafting', ling_mtp: 'Drafting', q4_mtp: 'Drafting', qwen4_mtp_mode: 'Drafting', ling_skip: 'Layer skipping', q4_loop: 'Loop',
  lazy_load: 'Unload when idle', idle_unload_s: 'Unload when idle', prompt_cache_spread: 'Prompt cache', effort: 'Reasoning level', thinking: 'Reasoning level',
  reasoning_budget_tokens: 'Reasoning level', vision_tokens: 'Read pictures', vision_min_tokens: 'Read pictures', sampling: 'Sampling', vram_reserve_mib: 'Graphics memory kept free',
};

/** The sentences of the Reset dialog: what goes back to the defaults, and what stays. Plain words only. */
export function resetPlanLines(plan: ResetPlan | null | undefined): { header: string; changes: string[]; kept: string[] } {
  const was = plan?.was ?? {};
  const changes: string[] = [];
  const nonEmpty = (v: unknown) => !!v && (Array.isArray(v) ? v.length > 0 : typeof v === 'object' ? Object.keys(v as object).length > 0 : true);
  if (nonEmpty(was.user_args)) changes.push(tr("Extra engine options you added"));
  if (nonEmpty(was.env)) changes.push(tr("Extra environment settings you added"));
  if (nonEmpty(was.app_captured)) changes.push(tr("Choices the app saved for this model"));
  const named = [...new Set(Object.keys(was.expert_settings ?? {}).map(k => NAMES[k]).filter((n): n is string => !!n))];
  if (named.length) changes.push(tr("Your choices for: {0}", [named.map(n => tr(n)).join(', ')]));
  if (nonEmpty(was.other_keys)) changes.push(tr("Settings an older version of Strata added"));
  if (nonEmpty(was.engine_path)) changes.push(tr("An engine path from an older install"));
  const presets = Array.isArray(plan?.presets) ? plan!.presets!.length : 0;
  if (presets > 0) changes.push(tr("Saved tunings for this model: {0}", [presets]));
  if (plan?.calibration) changes.push(tr("The saved tuning for this PC"));
  changes.push(tr("The model's saved start settings, which are written again when it is prepared"));
  const kept = [tr("Kept: your model files, prepared files, draft layers, picture readers, the engine and the app's own preferences.")];
  const profiles = (plan?.profiles_kept ?? []).filter(p => typeof p === 'string' && p);
  if (profiles.length) kept.push(tr("Saved profiles that read this model's settings stay: {0}.", [profiles.join(', ')]));
  return { header: tr("What goes back to Strata's current defaults for this model:"), changes, kept };
}

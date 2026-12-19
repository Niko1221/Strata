/**
 * How many helpers one chat may have at once (Settings > Helpers & subagents). Automatic, the default, lets the engine's request slots
 * decide; the four numbers cap it lower or higher. The host applies the choice through maxActiveSubagents (server/agent/profile.mjs),
 * with the same four values (server/agent/children.mjs maxHelpersCap); a change reaches the next message when the assistant restarts.
 */
export const MAX_HELPER_COUNTS = [2, 4, 8, 16] as const;
export type MaxHelperCount = typeof MAX_HELPER_COUNTS[number];
export const validMaxHelpers = (value: unknown): MaxHelperCount | null => MAX_HELPER_COUNTS.find(m => m === value) ?? null;
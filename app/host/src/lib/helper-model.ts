/**
 * The model a helper starts on when no model is named (Settings > Helpers & subagents). "Automatic", the default, keeps the model of the
 * current chat. A choice names one local instance or one saved API model; the host resolves it to a route (server/agent/profile.mjs) and
 * drops one that no longer matches, so a removed model cannot leave helpers pointing at nothing.
 */
export type HelperModelChoice = { instanceId: string } | { connectionId: string; modelId: string };
export const helperModelKey = (choice: HelperModelChoice | null): string => {
  if (choice == null) return 'inherit';
  if ('instanceId' in choice) return `local:${choice.instanceId}`;
  return `api:${choice.connectionId}:${choice.modelId}`;
};
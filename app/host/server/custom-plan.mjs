/** A custom build's install plan must use that build, not its base model's catalog entry.
 *
 *  The Models screen lists an installed custom build as a version of its parent model (`withCustomBuilds` in the UI). Its
 *  `id` is the run config tag while `model` is the base model, so the plan/install args name the base model only. When the
 *  Load fast-path does not match (a changed context or picture setting, a settings epoch that asks for a refresh), the host
 *  planned the official build of that base model and setup could start a full download of it (#4726, #8186). The run config
 *  of the custom build already names every file it needs; this resolves the plan back to it.
 *
 *  `customId` is the selected version's id (the run config tag) and is not an installer option: it is removed here.
 *  A row that is not a custom build, or that lacks a base family/model, leaves the arguments as they were.
 */
export function resolveCustomTarget(args, rows) {
  const id = typeof args?.customId === 'string' ? args.customId : '';
  if (!id) return args;
  const row = (rows ?? []).find(r => r?.custom === true && r?.model === id);
  if (!row || typeof row.base_family !== 'string' || !row.base_family || typeof row.base_model !== 'string' || !row.base_model) return args;
  const out = { ...args, family: row.base_family, model: row.base_model };
  if (typeof row.display_name === 'string' && row.display_name) out.custom_label = row.display_name;
  else if (typeof row.model_name === 'string' && row.model_name) out.custom_label = row.model_name;
  if (typeof row.ownGgufDir === 'string' && row.ownGgufDir) out.gguf_dir = row.ownGgufDir;
  else if (typeof row.custom_source === 'string' && row.custom_source) out.gguf_dir = row.custom_source;
  delete out.customId;
  return out;
}

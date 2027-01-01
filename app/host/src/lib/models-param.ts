/** #7014: the Models page opened from a picker row (#/models/<id>) selects that version, so "Load" is not pressed for another model by mistake. */
export interface ParamFamily { family: string; sizes: { id: string; model?: string; sourceFamily?: string; files_on_disk?: boolean }[] }

/** The family and version a Models route parameter names (a version id as the catalog lists it), or null when it names nothing the page offers. */
export function versionForParam(families: ParamFamily[], param: string | null | undefined): { family: string; id: string } | null {
  const id = String(param ?? '').trim();
  if (!id) return null;
  for (const f of families) {
    const size = f.sizes.find(s => s.id === id);
    if (size) return { family: f.family, id: size.id };
  }
  return null;
}

export interface InitialModelOptions {
  currentModel?: string | null;
  lastLoadedModel?: string | null;
  readyIds: ReadonlySet<string>;
  recommendation?: { family?: string | null; model?: string | null } | null;
}

/**
 * Initial family/version for the Models tab when nothing is explicitly selected yet (#11827 / #10154):
 * 1. Currently loaded default instance
 * 2. Last-used model (`lastLoadedModel`), if still present in the catalog/installed list
 * 3. First installed ready model
 * 4. First model with files on disk
 * 5. Catalog recommendation
 * 6. First catalog entry
 */
export function initialModelSelection(
  families: ParamFamily[],
  opts: InitialModelOptions,
): { family: string; sizeId: string } | null {
  const nonEmpty = families.filter(f => f.sizes.length > 0);
  if (!nonEmpty.length) return null;
  const current = versionForParam(nonEmpty, opts.currentModel);
  if (current) return { family: current.family, sizeId: current.id };
  const last = versionForParam(nonEmpty, opts.lastLoadedModel);
  if (last) return { family: last.family, sizeId: last.id };
  const installedFamily = nonEmpty.find(f => f.sizes.some(s => opts.readyIds.has(s.id)));
  if (installedFamily) {
    const first = installedFamily.sizes.find(s => opts.readyIds.has(s.id)) ?? installedFamily.sizes[0];
    return { family: installedFamily.family, sizeId: first.id };
  }
  const diskFamily = nonEmpty.find(f => f.sizes.some(s => s.files_on_disk));
  if (diskFamily) {
    const first = diskFamily.sizes.find(s => s.files_on_disk) ?? diskFamily.sizes[0];
    return { family: diskFamily.family, sizeId: first.id };
  }
  const rec = opts.recommendation;
  if (rec?.family || rec?.model) {
    const recFamily = nonEmpty.find(f =>
      (rec.family && (f.family === rec.family || f.sizes.some(s => s.sourceFamily === rec.family)))
      || (!rec.family && rec.model && f.sizes.some(s => s.model === rec.model)));
    if (recFamily) {
      const first = (rec.model ? recFamily.sizes.find(s => s.model === rec.model) : undefined) ?? recFamily.sizes[0];
      return { family: recFamily.family, sizeId: first.id };
    }
  }
  return { family: nonEmpty[0].family, sizeId: nonEmpty[0].sizes[0].id };
}

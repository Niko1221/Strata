/** #7014: the Models page opened from a picker row (#/models/<id>) selects that version, so "Load" is not pressed for another model by mistake. */
export interface ParamFamily { family: string; sizes: { id: string; sourceFamily?: string }[] }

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

export interface InitialFamily {
  family: string;
  sizes: { id: string; model?: string; sourceFamily?: string; files_on_disk?: boolean }[];
}

/** Pick the initial family/version shown on the Models tab when no model is currently selected.
 *  Order: currently loaded default instance -> last model loaded -> first ready installed model ->
 *  first model with files on disk -> catalog recommendation -> first catalog entry. */
export function initialModelSelection(
  families: InitialFamily[],
  opts: {
    currentModel?: string | null;
    lastLoadedModel?: string | null;
    readyIds: ReadonlySet<string>;
    recommendation?: { family?: string | null; model?: string | null } | null;
  },
): { family: string; sizeId: string } | null {
  if (!families.length) return null;
  const byId = (id: string | null | undefined) => {
    const want = String(id ?? '').trim();
    if (!want) return null;
    for (const f of families) {
      const s = f.sizes.find(x => x.id === want);
      if (s) return { family: f.family, sizeId: s.id };
    }
    return null;
  };
  const loaded = byId(opts.currentModel);
  if (loaded) return loaded;
  const last = byId(opts.lastLoadedModel);
  if (last) return last;
  const rec = opts.recommendation ?? {};
  const f =
    families.find(x => x.sizes.some(s => opts.readyIds.has(s.id))) ??
    families.find(x => x.sizes.some(s => s.files_on_disk)) ??
    families.find(x => x.family === rec.family || x.sizes.some(s => s.sourceFamily === rec.family)) ??
    families[0];
  if (!f) return null;
  const s =
    f.sizes.find(x => opts.readyIds.has(x.id)) ??
    f.sizes.find(x => x.files_on_disk) ??
    f.sizes.find(x => x.model === rec.model) ??
    f.sizes[0];
  return { family: f.family, sizeId: s?.id ?? '' };
}

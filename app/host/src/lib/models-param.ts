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

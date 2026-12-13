/**
 * Load model: just load, or prepare again first?  (W1-14, owner: "Load just loads".)  The Models page sends the `load` operation when the installed model is exactly what the page shows; any real change of a
 * choice (context, K/V, pictures, low RAM, the draft layer, Loop) or an older settings epoch sends the install (setup runs again and applies it).  This is the condition the page always had, moved here
 * unchanged so a test can run it; what changed is that Control now reports the context of a Qwen4 .strata tier (`--max-ctx`), which made `context === installed.context` false for every one of them.
 */
export interface LoadInstalled {
  ready?: boolean;
  settings_epoch?: { refresh?: boolean } | null;
  context?: number | null;
  images?: string | null;
  kv?: string | null;
  lowRamMode?: string | null;
  draftLayer?: boolean | null;
  q4Loop?: string | null;
}
export interface LoadChoices {
  context: number;
  vision: string;
  kv: string;
  lowRam: string;
  lingMtp: string;
  q4Loop: string;
  imagesOffered: boolean;         // the selected version reads pictures at all
  picturesByLoad: boolean;        // its picture files are fetched by the Load itself (packaged app, fetchesPictures)
  isLingSelected: boolean;
  isQ4Selected: boolean;
  q4Own: boolean;                 // a Qwen4 .strata tier (it has the Loop choice)
  tunedKv?: string;
  tunedLowRam?: string;
}
export function loadsAsIs(installed: LoadInstalled | undefined, c: LoadChoices): boolean {
  return !!installed?.ready && !installed.settings_epoch?.refresh && c.context === installed.context
    && (!c.imagesOffered || c.vision === 'no' || c.picturesByLoad || (!!installed.images && installed.images !== 'off'))
    && (!installed.kv || c.kv === installed.kv || c.kv === c.tunedKv)
    && (c.lowRam === (installed.lowRamMode ?? 'auto') || c.lowRam === c.tunedLowRam)
    && !((c.isLingSelected || c.isQ4Selected) && c.lingMtp === 'on' && installed.draftLayer === false)
    && !(c.q4Own && c.q4Loop === 'on' && installed.q4Loop !== 'on');
}

/**
 * Load model: just load, or prepare again first?  (W1-14, owner: "Load just loads".)  The Models page sends the `load` operation when the installed model is exactly what the page shows; any real change of a
 * choice (context, K/V, pictures, low RAM, the draft layer, Loop) or an older settings epoch sends the install (setup runs again and applies it).  This is the condition the page always had, moved here
 * unchanged so a test can run it (except the pictures clause, defect D: a Qwen4 model whose config has no picture setting at all is NOT loaded as it is when the page wants pictures: its Load cannot add the picture reader
 * (Qwen4 on the main route, a GGUF build or a Mac reads pictures with a "vision" section that only setup writes), so it prepares again with Read pictures on; the other families' Load still fetches the files itself); what changed is that Control now reports the context of a Qwen4 .strata tier (`--max-ctx`), which made `context === installed.context` false for every one of them.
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
  /** Control's word for a Qwen4 .strata model that runs on strata-q4-lite and that the route rule now sends to the main engine (strata_control/qwen4_move.py): `ok` = the free disk and the picture reader allow the one-time move now. */
  move?: { ok?: boolean; note?: string | null; minutes?: number; pictures_dropped?: boolean } | null;
  q4Ple?: string | null;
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
  q4Ple?: string;                 // the word table (PLE) the page shows for a kquants build or GSQ-RCO-IQ3_S (absent elsewhere): another table than the saved one prepares again (setup fetches only the missing table)
}
/**
 * One engine (owner, 2026-12-14): the FIRST Load of a model that Control says moves to the main engine (`installed.move.ok`) is not a plain load: it answers `install` (one job with progress: the one-time move, then the
 * model runs on the main engine); the Load after it is a plain `load` again (the move is gone from the row).  A move that the disk or the engine package does not allow now (`move` present, `ok` false) leaves the model on
 * strata-q4-lite: the decision stays `load`, no job, and the page says why in one line (moveNote).
 */
export function movesToMain(installed: LoadInstalled | undefined): boolean {
  return !!installed?.move?.ok;
}
/** The one plain line the Models page shows when the move is wanted but not possible now (short disk, no picture reader): Control's own sentence, or null. */
export function moveNote(installed: LoadInstalled | undefined): string | null {
  return installed?.move && !installed.move.ok && installed.move.note ? installed.move.note : null;
}
/** The move is the ONLY reason this Load is not a plain load: nothing the person changed on the page asks for a new setup, so the move job (not the whole setup) runs and the model loads on the main engine. */
export function movesOnly(installed: LoadInstalled | undefined, c: LoadChoices): boolean {
  return movesToMain(installed) && loadsAsIs({ ...installed, move: null }, c);
}
export function loadsAsIs(installed: LoadInstalled | undefined, c: LoadChoices): boolean {
  return !!installed?.ready && !installed.settings_epoch?.refresh && !movesToMain(installed) && c.context === installed.context
    && (!c.imagesOffered || c.vision === 'no' || (!!installed.images && installed.images !== 'off') || (c.picturesByLoad && !c.isQ4Selected))
    && (!installed.kv || c.kv === installed.kv || c.kv === c.tunedKv)
    && (c.lowRam === (installed.lowRamMode ?? 'auto') || c.lowRam === c.tunedLowRam)
    && !((c.isLingSelected || c.isQ4Selected) && c.lingMtp === 'on' && installed.draftLayer === false)
    && !(c.q4Own && c.q4Loop === 'on' && installed.q4Loop !== 'on')
    && !(c.q4Ple !== undefined && c.q4Ple !== (installed.q4Ple ?? 'default'));
}

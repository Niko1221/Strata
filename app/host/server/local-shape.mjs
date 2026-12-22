/**
 * A model file the person keeps in their own folder, and which of Strata's own engines runs it.
 *
 * The Models screen's local-file page (NativeLocalModel) installs such a file through Strata Control: Control reads the
 * file, names the family and the closest published build, and setup writes a run config that starts `strata-inkling` on
 * the file where it is. Nothing is copied and the person's folder is never written to.
 *
 * A second route reaches the same files: "Other local models" (LocalModelImport) registers a `.strata` or `.gguf` file
 * from any folder as a local model variant of the host's own library, and `POST /api/models/<id>/load` starts it. That
 * route used to know only the Qwen engine and the explicitly chosen llama-server adapters, so a file of a family
 * Strata's own engines run was refused ("choose a verified llama-server adapter") or pushed onto PrismML. An
 * Inkling-2-Mini the person picked from their own folder therefore could not be started, while the very same file
 * started fine from the folder Strata manages. This module is the decision that route asks, so the answer is the same
 * for both.
 */
import { GLIMMER_DEFAULT_CONTEXT, GLIMMER_FAMILY, isGlimmerFamily } from './glimmer.mjs';
import { isQwen4Family, QWEN4_ARCH, QWEN4_FAMILY } from './qwen4.mjs';
import { customLabel } from './local-models.mjs';

export const UNIVERSAL_FAMILY = 'universal';

/** The families whose model files one of Strata's own engines starts from the person's own folder (a Control local preview names them).
 *  qwen4exp_q4_lite: the fork's Qwen4-35B-A3B shape engine (the GSQ/IQ3 kernel build), named by the dense descriptor for 40- and 41-block files. */
export const SHAPE_ENGINE_FAMILIES = Object.freeze(['inkling-2-mini', QWEN4_ARCH, QWEN4_FAMILY, GLIMMER_FAMILY, UNIVERSAL_FAMILY]);

/**
 * The family of a Control local-file preview when the files are plausible and one of Strata's own engines runs them,
 * else null. Never throws on a partial or failed preview.
 */
export function shapeEngineFamily(preview) {
  if (!preview || preview.file_set_status !== 'plausible') return null;
  const family = preview.candidate_selection?.family;
  return typeof family === 'string' && SHAPE_ENGINE_FAMILIES.includes(family) ? family : null;
}

/**
 * The install arguments that start a local file on its own engine, from the folder it is in (`gguf_dir` is the file
 * itself: setup reads the model beside it). `displayName` is the name the person gave the file, used for a custom
 * build; Control's own suggestion is the fallback. Returns null when this is not one of Strata's own engines.
 */
export function localShapeInstall(preview, { path, displayName, context = 32768 } = {}) {
  const family = shapeEngineFamily(preview);
  if (!family || typeof path !== 'string' || !path.trim()) return null;
  const selection = preview.candidate_selection ?? {};
  const custom = selection.custom === true;
  const label = customLabel(displayName) || customLabel(selection.suggested_label);
  return {
    family,
    model: selection.model,
    gguf_dir: path,
    context: isGlimmerFamily(family) && context === 32768 ? GLIMMER_DEFAULT_CONTEXT : context,
    // Qwen4 has no image input on this release (the fork's Windows build): a stray mmproj beside
    // the weights must not ask setup for pictures it cannot serve.
    vision: isQwen4Family(family) ? 'no' : (preview.reads_pictures === true ? 'yes' : 'no'),
    ...(custom && label ? { custom_label: label, drafting: 'auto' } : {}),
  };
}
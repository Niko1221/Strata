/**
 * The HTTP status a refused model load answers with.
 *
 * A load this host refuses - the machine has too little free memory, the K/V precision is not one this model takes, the
 * model files are gone - is a condition the person can act on, exactly like the other refusals of the same route
 * ("Download this model before loading it.", "Strata runs models on its own engine..."), which all answer 409. The
 * request handler used to let the refusal escape: its own catch-all turned it into 500 Internal Server Error, so every
 * client and the page's own error handling read a broken server where the server had in fact said, in plain words, what
 * to do. One place decides, so the answer cannot drift between the routes again.
 */

/** The refusal a load answers with: 409 Conflict, with the engine's own words. */
export function loadRefusal(error) {
  const message = String(error?.message ?? error ?? '').trim();
  return { status: 409, message };
}
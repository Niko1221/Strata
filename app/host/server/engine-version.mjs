/**
 * Does the installed engine read a model's files? The catalog (tools/strata_mcp.py, from setup.py's MODELS) names the first engine
 * that does (`engine_min`, e.g. Gyro: 0.1.45.1, because its expert files are native_experts v5 and the released 0.1.45 stops at v4).
 * An older engine would start the download and then fail on the files, so the app says "needs a newer engine" first.
 */
export function parseEngineVersion(value) {
  const m = /^\s*v?(\d+(?:\.\d+){0,3})/.exec(String(value ?? ''));
  return m ? m[1].split('.').map(Number) : null;
}

/** True when `installed` is known and older than `minimum`. An engine built from this checkout ('local') or one whose version cannot be read is never called too old. */
export function engineTooOld(installed, minimum, source = null) {
  if (!minimum || source === 'local') return false;
  const have = parseEngineVersion(installed), need = parseEngineVersion(minimum);
  if (!have || !need) return false;
  for (let i = 0; i < 4; i++) {
    const a = have[i] ?? 0, b = need[i] ?? 0;
    if (a !== b) return a < b;
  }
  return false;
}

/** A size that names the program it runs on (Qwen4's .strata builds: `strata-q4-lite` inside the q4_lite engine folder, `engine_has_program` from the catalog) needs a newer engine
 *  when the installed folder lacks it. Only an explicit false counts: a catalog without the field, or null (no engine installed yet), never marks a size. */
export function lacksProgram(size) {
  return size?.engine_has_program === false;
}

/** The catalog with `needsNewerEngine` on every size the installed engine cannot read. */
export function markEngine(catalog, engine) {
  if (!catalog || !Array.isArray(catalog.families)) return catalog;
  const version = engine?.version ?? null, source = engine?.source ?? null;
  return { ...catalog, families: catalog.families.map(f => ({ ...f, sizes: (f.sizes ?? []).map(s => ({ ...s, needsNewerEngine: lacksProgram(s) || engineTooOld(version, s.engine_min, source) })) })) };
}

/** The plain sentence for a refused install or load, or null when the engine is new enough. */
export function engineRefusal(catalog, modelId, engine, { action = null } = {}) {
  const size = catalog?.families?.flatMap(f => f.sizes ?? []).find(s => s.id === modelId);
  if (size?.nemochonk && (size.offered === false || size.nemochonk.shipped === false)) return size.offered_note || size.nemochonk.backend_words || 'NemoChonk-Nano-95B-A7B has no engine for this computer in this release yet.';   // nemochonk_family.SHIPPED_BACKENDS
  // #11457: locally installed Glimmer legacy GGUFs have offered: false (not offered for new downloads) even when the engine ships and runs them.
  if (size?.glimmer && (size.glimmer.shipped === false || (size.offered === false && action !== 'load' && !size.installed))) return size.offered_note || size.glimmer.backend_words || 'Meta Muse-Glimmer 1.5 30B has no engine for this computer in this release yet.';   // glimmer_family.SHIPPED_BACKENDS
  if (size?.dsv41 && (size.offered === false || size.dsv41.shipped === false)) return size.offered_note || size.dsv41.backend_words || 'DeepSeek-V4.1-Flash-1214 has no engine for this computer in this release yet.';   // dsv41_family.SHIPPED_BACKENDS
  if (!size?.needsNewerEngine) return null;
  if (lacksProgram(size)) return `This model needs a newer engine: ${size.model} runs on a program the installed engine does not have yet. Update the engine in Models → Engines, then try again.`;
  return `This model needs a newer engine: ${size.model} needs engine ${size.engine_min} or newer, and this one is ${engine?.version}. Update the engine in Models → Engines, then try again.`;
}

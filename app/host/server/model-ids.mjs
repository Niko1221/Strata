/** #6778 / #6621: which model names a client sends are Strata's own catalog ids. The same rule as `strata serve` (terminal/serve/server.py check_model):
 *  a request that names one of these but not the loaded model gets a clear "not loaded" answer, while a placeholder another app sends ("gpt-4o", "claude-5-5-sonnet") is still
 *  served by the one loaded model (#5312). */
const PREFIXES = ['inkling-2-mini', 'hy4-flash', 'ling-3.2-air', 'nemochonk', 'muse-glimmer', 'glimmer-', 'deepseek-v4.1-flash', 'deepseek41', 'qwen4-35b-a3b', 'qwen3.8-flash-next', 'qwen3.6-', 'qwen3.5-', 'ornith-1.5-'];
const SIZE_NAME = /^(?:(?:ud-)?i?q\d_[0-9a-z_]+(?:-v\d+)?|sq-\d+|gyro-[a-z]|gsq-rco-(?:chips-)?(?:[0-9.]+|i?q\d_[0-9a-z_]+)(?:-abliterated)?)$/;
const FAMILIES = [
  ['qwen3.8-flash-next', /^qwen3\.8-flash-next(?=-|$)/],
  ['qwen3.6-35b-a3b', /^qwen3\.6-35b-a3b(?=-|$)/],
  ['ornith-1.5-35b-a3b', /^ornith-1\.5-35b-a3b(?=-|$)/],
  ['hy4-flash', /^hy4-flash(?=-|$)/],
  ['inkling-2-mini', /^inkling-2-mini(?=-|$)/],
  ['ling-3.2-air', /^ling-3\.2-air(?=-|$)/],
  ['nemochonk', /^nemochonk(?:-nano-95b-a7b)?(?=-|$)/],
  ['muse-glimmer', /^(?:muse-glimmer(?:-1\.5-30b)?|glimmer)(?=-|$)/],
  ['deepseek41', /^(?:deepseek-v4\.1-flash(?:-1214)?|deepseek41)(?=-|$)/],
  ['qwen4-35b-a3b', /^qwen4-35b-a3b(?=-|$)/],
];
const ARCH_FAMILY = {
  hy4flash: 'hy4-flash',
  'hy4-flash': 'hy4-flash',
  inkling2_loop: 'inkling-2-mini',
  ling32: 'ling-3.2-air',
  nemochonk: 'nemochonk',
  'muse-glimmer': 'muse-glimmer',
  deepseek41: 'deepseek41',
  qwen4exp_q4_lite: 'qwen4-35b-a3b',
};

function parseModelName(name) {
  const raw = String(name ?? '').trim().toLowerCase();
  if (!raw) return { raw: '', family: null, bare: '' };
  for (const [family, re] of FAMILIES) {
    const match = re.exec(raw);
    if (match) {
      const rest = raw.slice(match[0].length);
      return { raw, family, bare: rest.startsWith('-') ? rest.slice(1) : raw };
    }
  }
  return { raw, family: null, bare: raw };
}

export const modelFamily = name => parseModelName(name).family;

export const instanceFamily = instance => {
  if (!instance || typeof instance !== 'object') return null;
  for (const name of [instance.apiModelId, instance.model]) {
    const family = modelFamily(name);
    if (family) return family;
  }
  const arch = typeof instance.arch === 'string' ? instance.arch.trim().toLowerCase() : '';
  return ARCH_FAMILY[arch] ?? null;
};

export const looksLikeStrataModelId = name => {
  if (typeof name !== 'string') return false;
  const asked = name.trim().toLowerCase();
  return !!asked && (PREFIXES.some(p => asked.startsWith(p)) || SIZE_NAME.test(asked));
};

/** True when `asked` is the loaded model's name with or without its family prefix ("qwen3.8-flash-next-iq3_s" and "iq3_s").
 *  #11829: when both sides identify a family (either via prefix or `loadedFamily` context for a bare alias), the canonical families must match. */
export const sameModelName = (asked, loaded, loadedFamily = null) => {
  const a = parseModelName(asked);
  const l = parseModelName(loaded);
  if (!a.raw || !l.raw || !a.bare || !l.bare) return false;
  if (a.raw === l.raw) return true;
  const effectiveLoadedFamily = l.family ?? (loadedFamily ? (modelFamily(loadedFamily) ?? loadedFamily) : null);
  if (a.family && effectiveLoadedFamily && a.family !== effectiveLoadedFamily) return false;
  return a.bare === l.bare;
};

/** Match `asked` against a loaded instance's `apiModelId` and `aliases`, keeping bare aliases scoped to the instance's family (#11829). */
export const matchesLoadedInstance = (asked, instance) => {
  const family = instanceFamily(instance);
  return [instance?.apiModelId, ...(instance?.aliases ?? [])].some(n => sameModelName(asked, n, family));
};

export const notLoadedMessage = (asked, loadedIds) => {
  const shown = String(asked).slice(0, 80);
  const ids = (loadedIds ?? []).filter(Boolean);
  if (!ids.length) return `The model "${shown}" is not loaded.`;
  return `The model "${shown}" is not loaded; currently serving ${ids.map(i => `"${i}"`).join(', ')}. Load "${shown}" in Strata, or send one of the loaded names as "model".`;
};

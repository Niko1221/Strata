import { statSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { flagValue } from './native-user-args.mjs';
import {
  HY4_DFLY_FILE,
  HY4_GGUF_LEGACY_MODELS,
  HY4_GSQ_RCO_DFLY_FILE,
  withoutHy4GgufDrafting,
} from './hy4.mjs';

// Only named engine adapters can turn a choice into arguments. A downloaded
// file, a model title or a label supplied by the UI never adds a capability.
const labels = new Map([
  ['mtp', 'MTP'], ['dflash2', 'DFlash2'], ['dspark', 'DSpark-3'],
  ['dfly2.1', 'DFly2.1'], ['dfly2', 'DFly2'], ['dfly', 'DFly']
]);

export function draftList(rows, supported, auto) {
  const options = [];
  for (const row of rows ?? []) {
    const id = row?.id;
    if (!supported.includes(id) || !labels.has(id) || options.some(o => o.id === id)) continue;
    if (!['ready', 'download', 'unavailable'].includes(row.state)) continue;
    options.push({id, label: labels.get(id), state: row.state,
      ...(row.state === 'download' && Number.isFinite(row.gb) && row.gb >= 0 ? {gb: row.gb} : {}),
      ...(row.state === 'unavailable' && typeof row.reason === 'string' ? {reason: row.reason} : {})});
  }
  return {options, auto: options.some(o => o.id === auto && o.state === 'ready') ? auto : 'off'};
}

function optValue(args, flag) {
  const value = flagValue(args, flag);
  return value && !value.startsWith('--') ? value : null;
}

function fileHere(file, repo, minBytes = 0) {
  if (!file) return false;
  try {
    const full = resolve(repo, file);
    const s = statSync(full);
    if (!s.isFile()) return false;
    if (minBytes > 0) {
      if (s.size <= minBytes) return false;
      try { if (statSync(full + '.part').isFile()) return false; } catch {}
      return true;
    }
    return s.size > 0;
  } catch { return false; }
}

export function companionList(cfg, engine, repo) {
  const id = engine.family === 'glimmer' ? 'dflash2' : 'dspark';
  const base = optValue(cfg.args, '--model');
  const prepared = optValue(cfg.args, engine.flag) || cfg[engine.draft];
  const file = prepared || (base && join(dirname(base), engine.file));
  return draftList([{id, state: fileHere(file, repo) ? 'ready' : 'unavailable',
    reason: 'Prepare the companion file with this model first.'}], [id], prepared ? id : 'off');
}

const HY4_DFLY_MIN_BYTES = 100_000_000;
const HY4_DFLY_ALT_FILE = 'dfly-Q8_0.gguf';
const HY4_MTP_TRUNK_RE = /(?:^|[-_.])mtp(?:[-_.]|$)/i;
const HY4_LEGACY_MTP_MODELS = new Set(HY4_GGUF_LEGACY_MODELS.map(m => m.toLowerCase()));
const HY4_MTP_UNAVAILABLE_REASON = 'This GGUF trunk has no built-in MTP head; use DFly2.1.';

export function normalizeHyDraft(value) {
  const v = String(value ?? '').trim().toLowerCase();
  if (v === 'dfly' || v === 'dfly21' || v === 'dfly2.1') return 'dfly2.1';
  return v;
}

function isMetalHy4(cfg) {
  const backend = String(cfg?.backend ?? '').trim().toLowerCase();
  if (backend === 'metal') return true;
  if (backend) return false;
  const exe = String(cfg?.exe ?? '');
  const modelName = String(cfg?.model_name ?? '').trim().toLowerCase();
  return /(^|[\\/._:-])metal(?:[\\/._-]|$)/i.test(exe) || modelName === 'hy4-flash-metal';
}

function hyDraftCliToken(cfg, existingDraft, requested) {
  const backend = String(cfg?.backend ?? '').trim().toLowerCase();
  const exe = String(cfg?.exe ?? '');
  if (isMetalHy4(cfg)) {
    return requested === 'dfly' && existingDraft === 'dfly' ? 'dfly' : 'dfly21';
  }
  if (existingDraft && existingDraft.startsWith('dfly')) return existingDraft;
  if (backend === 'sycl' || /(^|[\\/._:-])sycl(?:[\\/._-]|$)/i.test(exe)) return 'dfly21';
  if (backend === 'hip' || /(^|[\\/._:-])hip(?:[\\/._-]|$)/i.test(exe)) return 'dfly2.1';
  return 'dfly';
}

function hyMtpReady(cfg) {
  const args = Array.isArray(cfg?.args) ? cfg.args.map(String) : [];
  if (args.includes('--mtp')) return true;
  if (Array.isArray(cfg?.args_written) && cfg.args_written.map(String).includes('--mtp')) return true;
  if (Array.isArray(cfg?.auto_args) && cfg.auto_args.map(String).includes('--mtp')) return true;
  if (cfg?.mtp === true || Number(cfg?.mtp_resident_bytes) > 0) return true;
  const nativeFile = optValue(args, '--native');
  const nativeName = nativeFile ? String(nativeFile).split(/[\\/]/).pop() : null;
  for (const raw of [cfg?.hy4_gguf_build, cfg?.model_name, cfg?.model, cfg?.base_model, nativeName]) {
    if (!raw) continue;
    const text = String(raw).trim();
    const norm = text.replace(/^hy4(?:\.1)?-flash[-_]/i, '').replace(/\.gguf$/i, '').toLowerCase();
    if (HY4_LEGACY_MTP_MODELS.has(norm) || HY4_MTP_TRUNK_RE.test(text)) return true;
  }
  return false;
}

function hyDraft(cfg, repo) {
  const args = cfg?.args ?? [];
  const base = optValue(args, '--native');
  const dir = base ? dirname(base) : null;
  const existing = optValue(args, '--draft-model');
  const existingDraft = optValue(args, '--draft');
  const candidates = [
    { file: existing, minBytes: 0 },
    { file: cfg?.hy4_dfly, minBytes: 0 },
    ...(dir ? [
      { file: join(dir, HY4_GSQ_RCO_DFLY_FILE), minBytes: HY4_DFLY_MIN_BYTES },
      { file: join(dir, HY4_DFLY_FILE), minBytes: HY4_DFLY_MIN_BYTES },
      { file: join(dir, HY4_DFLY_ALT_FILE), minBytes: HY4_DFLY_MIN_BYTES },
    ] : []),
  ];
  const seen = new Set();
  let found = null;
  for (const cand of candidates) {
    if (!cand.file) continue;
    const key = resolve(repo, cand.file);
    if (seen.has(key)) continue;
    seen.add(key);
    if (fileHere(cand.file, repo, cand.minBytes)) {
      found = cand.file;
      break;
    }
  }
  return {
    id: 'dfly2.1',
    file: found,
    here: Boolean(found),
    existingDraft,
    metal: isMetalHy4(cfg),
    mtpReady: hyMtpReady(cfg),
  };
}

export function hyDraftList(cfg, repo) {
  const { id, here, mtpReady } = hyDraft(cfg, repo);
  const auto = here ? id : (mtpReady ? 'mtp' : 'off');
  return draftList([
    mtpReady
      ? { id: 'mtp', state: 'ready' }
      : { id: 'mtp', state: 'unavailable', reason: HY4_MTP_UNAVAILABLE_REASON },
    { id, state: here ? 'ready' : 'unavailable',
      reason: 'Prepare the matching DFly file with this model first.' },
  ], ['mtp', id], auto);
}

// Work on a runtime copy. Do not lose the saved path when switching to MTP or Off.
export function applyHyDraft(cfg, repo, requested) {
  const { id, file, here, existingDraft, metal, mtpReady } = hyDraft(cfg, repo);
  const norm = normalizeHyDraft(requested);
  const choice = norm === 'auto' ? (here ? id : (mtpReady ? 'mtp' : 'off')) : norm;
  if (choice === 'mtp' && !mtpReady) {
    throw new Error(here
      ? 'Built-in MTP is unavailable for this GGUF trunk. Choose DFly2.1 or Off.'
      : 'Built-in MTP is unavailable for this GGUF trunk. Choose Off.');
  }
  if (!['off', 'mtp', id].includes(choice) || (choice === id && !here)) {
    throw new Error(mtpReady
      ? 'This drafter is unavailable for this model. Choose MTP or Off.'
      : 'This drafter is unavailable for this model. Choose Off.');
  }
  const args = withoutHy4GgufDrafting(cfg.args);
  if (choice === 'mtp') {
    const tokens = optValue(cfg.args, '--draft-tokens');
    if (metal) {
      args.push('--mtp');
      if (tokens) args.push('--draft-tokens', tokens);
    } else {
      args.push('--mtp', '--draft-tokens', tokens || '3');
    }
  }
  if (choice === id) {
    const cliDraft = hyDraftCliToken(cfg, existingDraft, requested);
    args.push('--draft', cliDraft, '--draft-model', file);
    if (metal) {
      const tokens = optValue(cfg.args, '--draft-tokens');
      if (tokens) args.push('--draft-tokens', tokens);
    } else {
      const max = optValue(cfg.args, '--draft-max');
      if (max) args.push('--draft-max', max);
      args.push('--draft-window', optValue(cfg.args, '--draft-window') || 'confidence');
    }
  }
  cfg.args = args;
  cfg.drafting = choice;
}

export function offerDeclined(config, kind) {
  const scoped = config?.ui_drafter_declined;
  return Array.isArray(scoped) ? scoped.includes(kind) : config?.ui_drafter_offer === 'declined';
}

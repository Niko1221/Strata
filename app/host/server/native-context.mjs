/** Runtime configuration helpers for installed model run configs (#12262).
 *  Updates context window, KV cache precision, and low-RAM mode directly in a model's run config
 *  without requiring weight-file re-preparation or triggering unknown-key warnings. */
import { rmSync } from 'node:fs';
import { basename, dirname, join, resolve } from 'node:path';
import { isHy4Gguf } from './hy4.mjs';
import { isLing32 } from './ling32.mjs';
import { isNemochonk } from './nemochonk.mjs';
import { isGlimmer, GLIMMER_KV_FORMATS } from './glimmer.mjs';
import { isDsv41 } from './dsv41.mjs';
import { isQwen4, qwen4RunsOnMainEngine } from './qwen4.mjs';
import { isNativeStrata } from './native-strata.mjs';
import { USER_KEY, WRITTEN_KEY, capture as captureUserArgs, flagValue, groups, flat, flagOf, merge as mergeUserArgs } from './native-user-args.mjs';

export const MIN_CONTEXT_TOKENS = 1024;
export const MAX_CONTEXT_TOKENS = 16777216;

export function validContextTokens(value) {
  return typeof value === 'number' && Number.isSafeInteger(value) && value >= MIN_CONTEXT_TOKENS && value <= MAX_CONTEXT_TOKENS;
}

/** CLI context flags accepted by each engine (matches terminal/strata_control/models.py:context_flags). */
export function contextFlagsFor(config) {
  if (isHy4Gguf(config)) return ['--context', '--max-context'];
  if (isLing32(config)) return ['--ctx'];
  if (isNemochonk(config)) return ['--ctx', '--max-context'];
  if (isGlimmer(config)) return ['--ctx', '--max-context', '--capacity'];
  if (isDsv41(config)) return ['--max-context', '--ctx'];
  if (isQwen4(config)) return qwen4RunsOnMainEngine(config) ? ['--max-context', '--max-ctx', '--ctx'] : ['--max-ctx', '--max-context', '--ctx'];
  return ['--max-context'];
}

/** Read the configured context window (in tokens) from a model's run config args + user_args. */
export function readContextFromConfig(config) {
  if (!config || typeof config !== 'object') return undefined;
  const words = mergeUserArgs(config.args ?? [], captureUserArgs(config));
  for (const flag of contextFlagsFor(config)) {
    const raw = flagValue(words, flag);
    if (!raw || !/^\d+$/.test(String(raw))) continue;
    const n = Number(raw);
    if (validContextTokens(n)) return n;
  }
  return undefined;
}

function replaceFlagInArgs(args, flagsToRemove, targetFlag, value) {
  const removeSet = new Set(flagsToRemove);
  const gs = groups(args);
  const out = [];
  let replaced = false;
  for (const g of gs) {
    const f = flagOf(g);
    if (removeSet.has(f)) {
      if (!replaced && value !== null && value !== undefined && f === targetFlag) {
        out.push([targetFlag, String(value)]);
        replaced = true;
      }
      continue;
    }
    out.push(g);
  }
  if (!replaced && value !== null && value !== undefined) {
    out.push([targetFlag, String(value)]);
  }
  return flat(out);
}

function stripFlags(args, flags) {
  const removeSet = new Set(flags);
  return flat(groups(args).filter(g => !removeSet.has(flagOf(g))));
}

/** Return a copy of `config` with the conversation context flag updated in args / args_written and cleared from user_args. */
export function withContext(config, context) {
  if (!validContextTokens(context)) {
    throw new Error(`Conversation context must be a whole number from ${MIN_CONTEXT_TOKENS} to ${MAX_CONTEXT_TOKENS}.`);
  }
  const flags = contextFlagsFor(config);
  const currentArgs = Array.isArray(config.args) ? config.args.map(String) : [];
  const existingFlag = flags.find(f => flagValue(currentArgs, f) !== null) ?? flags[0];
  const next = { ...config, ui_context_chosen: true };
  next.args = replaceFlagInArgs(currentArgs, flags, existingFlag, context);
  if (Array.isArray(config[USER_KEY])) {
    const cleaned = stripFlags(config[USER_KEY], flags);
    if (cleaned.length) next[USER_KEY] = cleaned;
    else delete next[USER_KEY];
  }
  if (Array.isArray(config[WRITTEN_KEY])) {
    next[WRITTEN_KEY] = replaceFlagInArgs(config[WRITTEN_KEY], flags, existingFlag, context);
  }
  return next;
}

const GENERAL_KV_VALUES = ['fp16', 'int8', 'q4_0', 'k8v4'];
const HY4_GGUF_KV_VALUES = ['fp16', 'int8'];
const QWEN4_KV_VALUES = ['fp16', 'int8', 'k8v4', 'q4_0'];

/** Return a copy of `config` with `--kv` updated in args / args_written and cleared from user_args. */
export function withKv(config, kv) {
  const raw = kv === null || kv === undefined ? 'auto' : String(kv).trim().toLowerCase();
  const clear = raw === '' || raw === 'auto';
  if (!clear) {
    const allowed = isGlimmer(config) ? GLIMMER_KV_FORMATS
      : isHy4Gguf(config) ? HY4_GGUF_KV_VALUES
      : isQwen4(config) ? QWEN4_KV_VALUES
      : GENERAL_KV_VALUES;
    if (!allowed.includes(raw)) throw new Error(`Unsupported KV cache format: ${kv}`);
  }
  const currentArgs = Array.isArray(config.args) ? config.args.map(String) : [];
  const next = { ...config };
  next.args = replaceFlagInArgs(currentArgs, ['--kv'], '--kv', clear ? null : raw);
  if (Array.isArray(config[USER_KEY])) {
    const cleaned = stripFlags(config[USER_KEY], ['--kv']);
    if (cleaned.length) next[USER_KEY] = cleaned;
    else delete next[USER_KEY];
  }
  if (Array.isArray(config[WRITTEN_KEY])) {
    next[WRITTEN_KEY] = replaceFlagInArgs(config[WRITTEN_KEY], ['--kv'], '--kv', clear ? null : raw);
  }
  return next;
}

const LOW_RAM_FLAGS = ['--resident-experts', '--mmap-experts'];

function applyLowRamFlags(args, mode) {
  const cleaned = (Array.isArray(args) ? args : []).map(String).filter(a => !LOW_RAM_FLAGS.includes(a));
  if (mode === 'resident') cleaned.push('--resident-experts');
  else if (mode === 'mmap') cleaned.push('--mmap-experts');
  return cleaned;
}

/** Return a copy of `config` with low-RAM expert placement flags updated (auto | resident | mmap). */
export function withLowRam(config, lowRam) {
  const mode = String(lowRam ?? 'auto').trim().toLowerCase();
  if (!['auto', 'resident', 'mmap'].includes(mode)) throw new Error('Choose Automatic, Keep experts in RAM, or Read experts from disk.');
  if (isNativeStrata(config)) return config;
  const next = { ...config };
  next.args = applyLowRamFlags(config.args, mode);
  if (Array.isArray(config[USER_KEY])) {
    const cleaned = stripFlags(config[USER_KEY], LOW_RAM_FLAGS);
    if (cleaned.length) next[USER_KEY] = cleaned;
    else delete next[USER_KEY];
  }
  if (Array.isArray(config[WRITTEN_KEY])) {
    next[WRITTEN_KEY] = applyLowRamFlags(config[WRITTEN_KEY], mode);
  }
  return next;
}

const MISSING_PATH_ERROR = /\bENOENT\b|no such file|cannot find the (?:file|path)|system cannot find|no installed model|not found|does not exist|not exist/i;

export function isMissingDriveError(text) {
  return MISSING_PATH_ERROR.test(String(text ?? ''));
}

/**
 * #12251: When a model's storage drive was renamed or disconnected (`!row.ready && !(diskGb > 0)`),
 * safely remove only the orphaned `strata-*.json` run config (+ `.bak`) inside Strata's own install directory.
 * Never touches user model files or anything outside `installDir`.
 */
export function dropOrphanedRunConfig(row, installDir) {
  if (!row || row.ready || Number(row.diskGb) > 0) return false;
  const candidate = row.configPath ?? (row.config ? join(installDir, row.config) : null);
  if (!candidate || !/^strata-[a-z0-9_.-]+\.json$/i.test(basename(candidate))) return false;
  try {
    if (dirname(resolve(candidate)) !== resolve(installDir)) return false;
  } catch {
    return false;
  }
  rmSync(candidate, { force: true });
  rmSync(candidate + '.bak', { force: true });
  return true;
}

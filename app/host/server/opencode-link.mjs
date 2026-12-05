/**
 * Link The Strats' local models into OpenCode as a `strata` provider.
 *
 * OpenCode providers are declared in ~/.config/opencode/opencode.json
 * ({provider: {id: {npm, name, options:{baseURL}, models}}}). This module
 * merges one provider entry pointing at this host's own OpenAI-compatible
 * API (/v1) into that file — preserving every other provider/setting —
 * and backs the file up before each write. An unparseable existing config
 * is refused outright rather than clobbered.
 */
import { copyFileSync, existsSync, mkdirSync, readFileSync, renameSync, writeFileSync } from 'node:fs';
import { homedir } from 'node:os';
import { dirname, join } from 'node:path';

export function opencodeConfigPath(env = process.env, home = homedir()) {
  return env.OPENCODE_CONFIG_FILE || join(env.XDG_CONFIG_HOME || join(home, '.config'), 'opencode', 'opencode.json');
}

export function buildStrataProvider(models, baseURL) {
  const modelMap = {};
  for (const m of models) {
    if (m?.id) modelMap[m.id] = { name: m.name || m.id };
  }
  return {
    npm: '@ai-sdk/openai-compatible',
    name: 'The Strats (local)',
    options: { baseURL, apiKey: 'strata-local' },
    models: modelMap,
  };
}

export function mergeStrataProvider(config, provider) {
  const next = { ...(config || {}) };
  next.$schema = next.$schema || 'https://opencode.ai/config.json';
  next.provider = { ...(next.provider || {}), strata: provider };
  return next;
}

export function removeStrataProvider(config) {
  const next = { ...(config || {}) };
  if (next.provider) {
    next.provider = { ...next.provider };
    delete next.provider.strata;
  }
  return next;
}

function readConfig(path) {
  if (!existsSync(path)) return {};
  const raw = readFileSync(path, 'utf8');
  try {
    const parsed = JSON.parse(raw);
    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) throw new Error('top level is not an object');
    return parsed;
  } catch (err) {
    throw new Error(`Refusing to modify ${path}: it is not valid JSON (${err.message}). Fix it or remove it, then link again.`);
  }
}

function writeConfig(path, config) {
  mkdirSync(dirname(path), { recursive: true });
  let backup = null;
  if (existsSync(path)) {
    backup = `${path}.bak-strats-${new Date().toISOString().replace(/[:.]/g, '-')}`;
    copyFileSync(path, backup);
  }
  const tmp = `${path}.tmp-strats`;
  writeFileSync(tmp, `${JSON.stringify(config, null, 2)}\n`);
  renameSync(tmp, path);
  return backup;
}

export function opencodeStatus(path = opencodeConfigPath()) {
  let models = [];
  try {
    const config = readConfig(path);
    models = Object.keys(config.provider?.strata?.models ?? {});
  } catch { /* invalid config: reported as not linked, link will refuse with the reason */ }
  return { configPath: path, linked: models.length > 0, models };
}

export function linkOpenCode(models, baseURL, path = opencodeConfigPath()) {
  const provider = buildStrataProvider(models, baseURL);
  const ids = Object.keys(provider.models);
  if (!ids.length) throw new Error('No installed models to link yet — load or install a model in The Strats first.');
  const backup = writeConfig(path, mergeStrataProvider(readConfig(path), provider));
  return { configPath: path, models: ids, backup };
}

export function unlinkOpenCode(path = opencodeConfigPath()) {
  const config = readConfig(path);
  const had = Boolean(config.provider?.strata);
  const backup = writeConfig(path, removeStrataProvider(config));
  return { configPath: path, removed: had, backup };
}

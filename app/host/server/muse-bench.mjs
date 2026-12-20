import { execFile } from 'node:child_process';
import { isAbsolute } from 'node:path';
import { promisify } from 'node:util';

const execute = promisify(execFile);
let running = false;

// Only the local operator can configure paths. HTTP clients select a preset.
export function presets(env = process.env) {
  if (![env.STRATA_MUSE_PYTHON, env.STRATA_MUSE_SCRIPT, env.STRATA_MUSE_ENGINE].every(p => p && isAbsolute(p))) return [];
  const keys = ['dense', 'moe4'].filter(key => isAbsolute(env['STRATA_MUSE_' + key.toUpperCase()] || ''));
  if (keys.includes('moe4') && isAbsolute(env.STRATA_MUSE_JULIETTA_LAYER0 || '')) keys.push('julietta');
  return keys;
}

export async function benchmark(key, prompt = '', env = process.env, launch = execute) {
  if (!presets(env).includes(key)) throw new Error('Unknown Muse-Glimmer preset');
  if (running) throw new Error('Muse-Glimmer benchmark already running');
  const args = ['-I', env.STRATA_MUSE_SCRIPT, '--engine', env.STRATA_MUSE_ENGINE,
    '--model-path', env[key === 'dense' ? 'STRATA_MUSE_DENSE' : 'STRATA_MUSE_MOE4']];
  for (const flag of ['device', 'gpus', 'qsa-index', 'vram-budget-mib', 'ram-budget-mib', 'nvme-dir']) {
    const value = env['STRATA_MUSE_' + flag.replaceAll('-', '_').toUpperCase()];
    if (value) args.push('--' + flag, value);
  }
  if (key === 'julietta') {
    args.push('--julietta-layer0', env.STRATA_MUSE_JULIETTA_LAYER0);
  }
  if (env.STRATA_MUSE_VRAM_ONLY === '1') args.push('--vram-only');
  if (typeof prompt !== 'string' || prompt.length > 12000 || prompt.includes('\0')) throw new Error('Invalid prompt');
  if (prompt) args.push('--prompt-env');
  running = true;
  try {
    const {stdout} = await launch(env.STRATA_MUSE_PYTHON, args, { windowsHide: true, env: {...process.env, STRATA_MUSE_INPUT: prompt} });
    return JSON.parse(stdout);
  } finally {
    running = false;
  }
}

export const busy = () => running;

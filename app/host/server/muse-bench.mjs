import { execFile } from 'node:child_process';
import { basename, dirname, isAbsolute, join, resolve } from 'node:path';
import { promisify } from 'node:util';

const execute = promisify(execFile);
let running = false;

export const dsv41 = 'dsv41-1214';
const q8 = 'moe4-q8_0';
const q8Route = q8 + '-julietta';
const q8Draft = q8 + '-draft';
const q8Both = q8Route + '-draft';
const q8Key = key => key === q8 || key === q8Route || key === q8Draft || key === q8Both;
const configured = path => typeof path === 'string' && !path.includes('\0') && isAbsolute(path);
const identity = path => process.platform === 'win32' ? resolve(path).toLowerCase() : resolve(path);

// A native-only packaged app deliberately drops inherited executable paths.
// Derive both workers from the selected Control and use its verified CUDA engine.
export async function localRuntime(bundle, control, env = process.env) {
  if (env.STRATA_PACKAGED !== '1' || env.STRATA_NATIVE_ONLY !== '1') return env;
  const local = {...env};
  for (const key of ['STRATA_MUSE_SCRIPT','STRATA_MUSE_PYTHON','STRATA_MUSE_ENGINE']) delete local[key];
  if (!configured(bundle?.dir) || !configured(bundle?.python) || !control ||
      ![local.STRATA_MUSE_DENSE,local.STRATA_MUSE_MOE4,local.STRATA_MUSE_MOE4_Q8_0,local.STRATA_MUSE_DSV41_1214].some(configured)) return local;
  const status = await control.engine({backend:'cuda'}).catch(()=>null);
  const engine = status?.engine;
  if (!status?.usable || engine?.backend !== 'cuda' || engine.id !== 'strata-engine' ||
      !configured(engine.exe) || !configured(engine.root) ||
      !['strata.exe','strata'].includes(engine.entrypoint) ||
      identity(engine.exe) !== identity(join(engine.root,engine.entrypoint))) return local;
  local.STRATA_MUSE_PYTHON = bundle.python;
  local.STRATA_MUSE_SCRIPT = join(bundle.dir,'strata_cli','muse_bench.py');
  local.STRATA_MUSE_ENGINE = engine.exe;
  return local;
}

// Only the local operator can configure paths. HTTP clients select a preset.
export function presets(env = process.env) {
  if (![env.STRATA_MUSE_PYTHON, env.STRATA_MUSE_SCRIPT, env.STRATA_MUSE_ENGINE].every(configured)) return [];
  const table = env.STRATA_MUSE_MOE4_Q8_0;
  const hasQ8 = configured(table);
  const keys = ['dense', 'moe4'].filter(key => {
    const path = env['STRATA_MUSE_' + key.toUpperCase()];
    return configured(path) && !(hasQ8 && identity(path) === identity(table));
  });
  // Different quantizations have different routers. A proposal file must
  // be explicitly selected for the Q8 vocabulary, even if it is also used by Q4.
  const q8Name = path => /(?:^|[-_. ])Q8_0(?:[._ -]|$)/i.test(basename(path));
  const draftKeys = configured(env.STRATA_MUSE_JULIETTA_DRAFT)
    ? keys.filter(key => !q8Name(env['STRATA_MUSE_' + key.toUpperCase()])).map(key => key + '-draft') : [];
  if (hasQ8) {
    keys.push(q8);
    const router = env.STRATA_MUSE_JULIETTA_Q8_LAYER0;
    const q4Router = env.STRATA_MUSE_JULIETTA_LAYER0;
    if (configured(router) && (!configured(q4Router) || identity(router) !== identity(q4Router))) keys.push(q8Route);
    const proposal = env.STRATA_MUSE_JULIETTA_Q8_DRAFT;
    if (configured(proposal)) {
      draftKeys.push(q8Draft);
      if (keys.includes(q8Route) && identity(proposal) !== identity(router)) draftKeys.push(q8Both);
    }
  }
  if (keys.includes('moe4') && !q8Name(env.STRATA_MUSE_MOE4) && configured(env.STRATA_MUSE_JULIETTA_LAYER0)) keys.push('julietta');
  const deepseek = env.STRATA_MUSE_DSV41_1214;
  if (configured(deepseek) && ![table,env.STRATA_MUSE_DENSE,env.STRATA_MUSE_MOE4]
    .some(path => configured(path) && identity(path) === identity(deepseek))) keys.push(dsv41);
  return [...keys, ...draftKeys];
}

// Both entry points share the configured Muse index. A manual off choice wins.
export function modelArgs(key, env, useQsa = true) {
  if (!presets(env).includes(key)) throw new Error('Unknown Muse-Glimmer preset');
  if (key === dsv41) return ['--model-path', env.STRATA_MUSE_DSV41_1214];
  const dense = key === 'dense' || key === 'dense-draft';
  const model = q8Key(key) ? env.STRATA_MUSE_MOE4_Q8_0 : dense ? env.STRATA_MUSE_DENSE : env.STRATA_MUSE_MOE4;
  const args = ['--model-path', model];
  if (key === q8Route || key === q8Both) args.push('--julietta-layer0', env.STRATA_MUSE_JULIETTA_Q8_LAYER0);
  if (key === q8Draft || key === q8Both) args.push('--julietta-draft', env.STRATA_MUSE_JULIETTA_Q8_DRAFT);
  else if (key === 'julietta') args.push('--julietta-layer0', env.STRATA_MUSE_JULIETTA_LAYER0);
  else if (key.endsWith('-draft')) args.push('--julietta-draft', env.STRATA_MUSE_JULIETTA_DRAFT);
  const engram = q8Key(key) ? env.STRATA_MUSE_JULIETTA_Q8_ENGRAM : env.STRATA_MUSE_JULIETTA_ENGRAM;
  if (key.endsWith('-draft') && configured(engram)) args.push('--julietta-engram', engram);
  if (configured(env.STRATA_MUSE_ENGRAM_CORR_FILE)) {
    args.push('--engram-corr', env.STRATA_MUSE_ENGRAM_CORR_FILE);
    if (configured(env.STRATA_MUSE_DSV41_SHARD3)) args.push('--dsv41-shard3', env.STRATA_MUSE_DSV41_SHARD3);
  }
  const index = env.STRATA_MUSE_QSA_INDEX;
  if (useQsa === false) args.push('--qsa-index', 'off');
  else if (index || q8Key(key)) args.push('--qsa-index', index || 'auto');
  return args;
}

// The DeepSeek runner owns its tokenizer, sparse attention and expert layout.
// Keep the PCI order. A saved Muse-only budget or sidecar is never a DS option.
export function workerEnv(key, env) {
  if (key !== dsv41) return env;
  return Object.fromEntries(Object.entries(env).filter(([name]) =>
    !/^STRATA_MUSE_(?:QSA_|JULIETTA_|VRAM_|RAM_|NVME_|EXPERT_OVERLAY|DRAFT|LOOKUP|VERIFY_PIPELINE|ENGRAM_CORR|Q4D4_MAP)/i.test(name)));
}

export async function deepSeekPackInfo(env = process.env, launch = execute) {
  if (running) throw Error('Another model operation is active');
  const args = ['-I','-B',join(dirname(env.STRATA_MUSE_SCRIPT),'muse_chat.py'),'info',
    '--engine',env.STRATA_MUSE_ENGINE,...modelArgs(dsv41,env)];
  running = true;
  try {
    const {stdout} = await launch(env.STRATA_MUSE_PYTHON,args,
      {env:workerEnv(dsv41,env),windowsHide:true,timeout:45000,maxBuffer:1024*1024});
    const {loadable,missing,short} = JSON.parse(stdout);
    if (typeof loadable !== 'boolean' || ![missing,short].every(v => Number.isSafeInteger(v) && v>=0)
      || (loadable && (missing || short))) throw Error('Invalid DeepSeek file report');
    return {loadable,missing,short};
  } finally { running = false; }
}

export function placementArgs(env, chosen, key) {
  const args = [];
  const gpus = chosen?.map(c => c.bus).join(',') || env.STRATA_MUSE_GPUS;
  if (gpus) args.push('--gpus', gpus);
  else if (env.STRATA_MUSE_DEVICE) args.push('--device', env.STRATA_MUSE_DEVICE);
  if (env.STRATA_MUSE_CTX) args.push('--ctx', String(env.STRATA_MUSE_CTX));
  if (key === dsv41) return args;
  if (env.STRATA_MUSE_VRAM_BUDGET_MIB) args.push('--vram-budget-mib', env.STRATA_MUSE_VRAM_BUDGET_MIB);
  if (env.STRATA_MUSE_VRAM_ONLY === '1') args.push('--vram-only');
  else {
    if (env.STRATA_MUSE_RAM_BUDGET_MIB) args.push('--ram-budget-mib', env.STRATA_MUSE_RAM_BUDGET_MIB);
    if (env.STRATA_MUSE_NVME_DIR) args.push('--nvme-dir', env.STRATA_MUSE_NVME_DIR);
  }
  return args;
}

export async function benchmark(key, prompt = '', env = process.env, launch = execute, useQsa = true) {
  if (running) throw new Error('Muse-Glimmer benchmark already running');
  const args = ['-I', env.STRATA_MUSE_SCRIPT, '--engine', env.STRATA_MUSE_ENGINE,
    ...modelArgs(key, env, useQsa), ...placementArgs(env, undefined, key)];
  if (typeof prompt !== 'string' || prompt.length > 12000 || prompt.includes('\0')) throw new Error('Invalid prompt');
  if (prompt) args.push('--prompt-env');
  running = true;
  try {
    // Respect options removed by museSelection (notably a stale VRAM-only flag).
    const child = {...workerEnv(key,env), STRATA_MUSE_INPUT:prompt};
    const {stdout} = await launch(env.STRATA_MUSE_PYTHON, args, { windowsHide:true, env:child });
    return JSON.parse(stdout);
  } finally {
    running = false;
  }
}

export const busy = () => running;

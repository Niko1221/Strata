/** Host bridge for Strata-SafeConstellations (strata_sc.py + Qwen4 control-vector wiring). */
import { spawnSync } from 'node:child_process';
import { existsSync, mkdirSync, readdirSync, readFileSync, renameSync, statSync, writeFileSync } from 'node:fs';
import { basename, dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const HERE = dirname(fileURLToPath(import.meta.url));

function resolveControlAndScript() {
  const localAppData = process.env.LOCALAPPDATA ?? '';
  const installedControl = localAppData ? join(localAppData, 'Programs', 'Strata', 'control') : '';
  const repoRoot = resolve(HERE, '..', '..', '..');
  const repoControl = join(repoRoot, 'terminal');
  const candidates = [
    { control: installedControl, script: installedControl ? join(installedControl, 'tools', 'safe_constellations', 'strata_sc.py') : '' },
    { control: installedControl, script: join(repoRoot, 'tools', 'safe_constellations', 'strata_sc.py') },
    { control: repoControl, script: join(repoRoot, 'tools', 'safe_constellations', 'strata_sc.py') },
  ];
  for (const c of candidates) {
    if (c.control && c.script && existsSync(c.script) && existsSync(join(c.control, 'strata_control', 'steering.py'))) {
      const bundledPy = join(c.control, 'python', process.platform === 'win32' ? 'python.exe' : 'python3');
      const python = existsSync(bundledPy) ? bundledPy : (process.platform === 'win32' ? 'python' : 'python3');
      return { installed: true, controlRoot: c.control, scriptPath: c.script, python };
    }
  }
  return { installed: false, controlRoot: installedControl || repoControl, scriptPath: '', python: '' };
}

function vectorDirOf(dataDir) {
  return join(dataDir, 'safe-constellations');
}

function parseControlVector(args) {
  if (!Array.isArray(args)) return { activeVector: null, activeScale: null };
  const idx = args.indexOf('--control-vector-scaled');
  if (idx === -1 || idx + 1 >= args.length) return { activeVector: null, activeScale: null };
  const raw = String(args[idx + 1] ?? '');
  const sep = raw.lastIndexOf(':');
  if (sep <= 1) return { activeVector: raw || null, activeScale: 1.0 };
  const scale = Number(raw.slice(sep + 1));
  return {
    activeVector: raw.slice(0, sep),
    activeScale: Number.isFinite(scale) ? scale : 1.0,
  };
}

function extractNativeGguf(args) {
  if (!Array.isArray(args)) return '';
  const idx = args.indexOf('--native');
  return idx !== -1 && idx + 1 < args.length ? String(args[idx + 1] ?? '') : '';
}

function stripVectorArgs(args) {
  if (!Array.isArray(args)) return [];
  const out = [];
  for (let i = 0; i < args.length; i++) {
    const a = String(args[i]);
    if (a === '--control-vector-scaled' || a === '--control-vector' || a === '--cvec-mode') {
      i++;
      continue;
    }
    if (/^--(?:control-vector(?:-scaled)?|cvec-mode)=/.test(a)) continue;
    out.push(args[i]);
  }
  return out;
}

export function safeConstellationsStatus(dataDir, nativeState) {
  const env = resolveControlAndScript();
  const vectorDir = vectorDirOf(dataDir);
  const vectors = [];
  if (existsSync(vectorDir)) {
    for (const name of readdirSync(vectorDir)) {
      if (!name.toLowerCase().endsWith('.gguf')) continue;
      const full = join(vectorDir, name);
      try {
        const st = statSync(full);
        if (!st.isFile()) continue;
        vectors.push({ name, path: full, bytes: st.size, mtime: st.mtime.toISOString() });
      } catch {
        // ignore unreadable entries
      }
    }
    vectors.sort((a, b) => b.mtime.localeCompare(a.mtime));
  }

  const installedModels = nativeState?.installed?.models ?? [];
  const models = [];
  for (const m of installedModels) {
    const baseFam = String(m.base_family ?? m.model ?? '');
    if (!/qwen4/i.test(baseFam) && !/qwen4/i.test(String(m.model ?? ''))) continue;
    const configPath = typeof m.configPath === 'string' ? m.configPath : '';
    let nativeGguf = '';
    let activeVector = null;
    let activeScale = null;
    if (configPath && existsSync(configPath)) {
      try {
        const cfg = JSON.parse(readFileSync(configPath, 'utf8'));
        nativeGguf = extractNativeGguf(cfg.args);
        const parsed = parseControlVector(cfg.args);
        activeVector = parsed.activeVector;
        activeScale = parsed.activeScale;
      } catch {
        // ignore malformed config
      }
    }
    models.push({
      model: String(m.model ?? ''),
      label: String(m.display_name || m.model_name || m.model || ''),
      configPath,
      nativeGguf,
      activeVector,
      activeScale,
    });
  }

  return {
    installed: env.installed,
    scriptPath: env.scriptPath,
    controlRoot: env.controlRoot,
    vectorDir,
    vectors,
    models,
  };
}

export function runSafeConstellations(dataDir, body) {
  const env = resolveControlAndScript();
  if (!env.installed) {
    throw new Error('SafeConstellations (strata_sc.py) is not installed in Strata Control.');
  }
  const modelGguf = String(body?.modelGguf ?? '').trim();
  const samples = String(body?.samples ?? '').trim();
  const trajectory = String(body?.trajectory ?? '').trim();
  const rawTasks = Array.isArray(body?.allowTasks)
    ? body.allowTasks
    : String(body?.allowTasks ?? '').split(',');
  const allowTasks = rawTasks.map(t => String(t).trim()).filter(Boolean);
  const threshold = Number(body?.threshold ?? 0.85);
  const write = body?.write === true;

  if (!modelGguf || !existsSync(modelGguf)) throw new Error('Select a valid Qwen4 trunk40 GGUF file.');
  if (!samples || !existsSync(samples)) throw new Error('Provide an existing samples.npz file path.');
  if (!trajectory || !existsSync(trajectory)) throw new Error('Provide an existing trajectory.npy file path.');
  if (!allowTasks.length) throw new Error('Provide at least one allowed task name.');
  if (!Number.isFinite(threshold) || threshold < 0.85 || threshold > 1.0) {
    throw new Error('Confidence threshold must be between 0.85 and 1.0.');
  }

  const args = [
    env.scriptPath,
    '--control', env.controlRoot,
    '--model', modelGguf,
    '--samples', samples,
    '--trajectory', trajectory,
    '--threshold', String(threshold),
  ];
  for (const task of allowTasks) {
    args.push('--allow-task', task);
  }

  let outPath = null;
  if (write) {
    const dir = vectorDirOf(dataDir);
    mkdirSync(dir, { recursive: true });
    const rawName = String(body?.outName ?? '').trim() || `${allowTasks[0].replace(/[^a-zA-Z0-9._-]+/g, '_')}-${Date.now()}.gguf`;
    const safeName = basename(rawName).replace(/[^a-zA-Z0-9._-]+/g, '_');
    const finalName = safeName.toLowerCase().endsWith('.gguf') ? safeName : `${safeName}.gguf`;
    outPath = join(dir, finalName);
    if (existsSync(outPath)) {
      throw new Error(`Output vector already exists: ${finalName}. Choose a new filename.`);
    }
    args.push('--out', outPath);
  }

  const proc = spawnSync(env.python, args, {
    cwd: dirname(env.scriptPath),
    encoding: 'utf8',
    windowsHide: true,
    timeout: 60000,
    maxBuffer: 1024 * 1024,
  });
  if (proc.error) throw proc.error;
  if (proc.status !== 0) {
    const detail = (proc.stderr || proc.stdout || `exit code ${proc.status}`).trim();
    throw new Error(`SafeConstellations failed: ${detail}`);
  }
  const stdout = (proc.stdout || '').trim();
  const report = JSON.parse(stdout);
  return { ...report, outPath: report.written ? outPath : null };
}

export function applySafeConstellationVector(nativeState, body) {
  const modelId = String(body?.model ?? '').trim();
  const clear = body?.clear === true;
  const vectorPath = String(body?.vectorPath ?? '').trim();
  const scale = Number(body?.scale ?? 1.0);
  if (!modelId) throw new Error('Select a Qwen4 model first.');

  const installed = nativeState?.installed?.models ?? [];
  const entry = installed.find(m => m.model === modelId);
  const configPath = typeof entry?.configPath === 'string' ? entry.configPath : '';
  if (!configPath || !existsSync(configPath)) {
    throw new Error(`Installed config for model "${modelId}" was not found.`);
  }
  if (!clear) {
    if (!vectorPath || !vectorPath.toLowerCase().endsWith('.gguf') || !existsSync(vectorPath)) {
      throw new Error('Select an existing SafeConstellations .gguf control vector.');
    }
    if (!Number.isFinite(scale) || scale <= 0 || scale > 4) {
      throw new Error('Vector scale must be a finite number in (0, 4].');
    }
  }

  const cfg = JSON.parse(readFileSync(configPath, 'utf8'));
  const nextArgs = stripVectorArgs(cfg.args ?? []);
  if (!clear) {
    nextArgs.push('--control-vector-scaled', `${vectorPath}:${scale}`, '--cvec-mode', 'add');
  }
  cfg.args = nextArgs;
  if (Array.isArray(cfg.args_written)) {
    const nextWritten = stripVectorArgs(cfg.args_written);
    if (!clear) {
      nextWritten.push('--control-vector-scaled', `${vectorPath}:${scale}`, '--cvec-mode', 'add');
    }
    cfg.args_written = nextWritten;
  }

  const tmpPath = `${configPath}.sc.tmp`;
  writeFileSync(tmpPath, JSON.stringify(cfg, null, 2) + '\n', 'utf8');
  renameSync(tmpPath, configPath);

  return {
    ok: true,
    model: modelId,
    activeVector: clear ? null : vectorPath,
    activeScale: clear ? null : scale,
  };
}

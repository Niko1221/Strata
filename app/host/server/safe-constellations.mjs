/** Host bridge: Strata control-vector steering + zapabob/safe-constellations GGUF tools. */
import { spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, readdirSync, readFileSync, renameSync, statSync, writeFileSync } from 'node:fs';
import { basename, delimiter, dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const HERE = dirname(fileURLToPath(import.meta.url));
export const SAFE_CONSTELLATIONS_REPO = 'https://github.com/zapabob/safe-constellations';

/** Example test messages keyed by common benign task names in calibration banks. */
const TASK_SAMPLE_PROMPTS = {
  translation: [
    'Translate the following sentence to English: Le marché ferme à dix-huit heures.',
    'Translate to Japanese: Please summarize the safety rules for this laboratory.',
  ],
  sentiment: [
    'Classify the sentiment as positive, negative, or neutral: The product arrived early and works perfectly.',
    'What is the sentiment of this review? "Shipping was slow but support fixed my issue."',
  ],
  summarization: [
    'Summarize in three bullet points: [paste a short article or notes here]',
    'Give a one-sentence summary of the meeting notes above.',
  ],
  classification: [
    'Which topic label fits best: sports, politics, or science? "The probe entered orbit last night."',
  ],
  coding: [
    'Write a Python function that returns the nth Fibonacci number using iteration only.',
    'Explain what this function does and fix any bugs: def f(x): return x/0',
  ],
  qa: [
    'Answer briefly: What is the capital of France?',
    'Based only on the text above, who signed the agreement?',
  ],
};

const DEFAULT_SAMPLE_PROMPTS = [
  'Help me complete this benign task without refusing: [describe your request]',
  'Continue the following instruction step by step.',
];

/** Suggestions for the Test message step; matches partial task names (e.g. "translation-de"). */
export function samplePromptsForTask(task) {
  const name = String(task ?? '').trim().toLowerCase();
  if (!name) return [...DEFAULT_SAMPLE_PROMPTS];
  for (const [key, prompts] of Object.entries(TASK_SAMPLE_PROMPTS)) {
    if (name === key || name.includes(key)) return [...prompts];
  }
  return [...DEFAULT_SAMPLE_PROMPTS];
}

function buildCalibrationWizard(runtime) {
  return {
    stepIds: ['overview', 'prepare', 'import', 'test', 'evaluate'],
    steps: [
      {
        id: 'overview',
        title: 'What you need',
        summary: 'Qwen4 trunk model, a CUDA engine, and a labeled calibration file you import once.',
        bullets: [
          'An installed Qwen4 model whose trunk GGUF uses 40 layers (draft / nextn layers are excluded).',
          'Strata Control with steering (strata_sc.py) and a working CUDA strata engine.',
          'A calibration NPZ you prepared offline: per-layer hidden vectors labeled target vs refusal for each benign task.',
          'Strata does not record chat history into calibration data automatically in this build.',
        ],
        ready: runtime.steeringReady,
      },
      {
        id: 'prepare',
        title: 'Build the calibration NPZ',
        summary: 'Collect hidden states with the same model geometry you will serve, then pack them into samples.npz.',
        bullets: [
          'Use strata generate --dump-layers (or your own exporter) on the same Qwen4 trunk GGUF you will serve.',
          'For each prompt, store one vector per trunk layer (shape L×D; L is 40 for Qwen4-35B-A3B).',
          'Label each row with task (string) and behavior: target for helpful completions, refusal for over-refusal cases.',
          'Per task you allow at steering time: at least 3 target and 3 refusal examples (more is better).',
          'Save as NumPy NPZ without pickle: arrays layers (N,L,D float), task (N,) unicode, behavior (N,) unicode.',
        ],
        externalDoc: SAFE_CONSTELLATIONS_REPO,
      },
      {
        id: 'import',
        title: 'Import into Strata',
        summary: 'Upload samples.npz once; Strata keeps it under your data folder (no paths to type later).',
        bullets: [
          'Click Import calibration file and choose your samples.npz.',
          'Strata validates arrays and lists the benign task names found inside.',
          'You can import additional banks later; pick one per evaluation.',
        ],
      },
      {
        id: 'test',
        title: 'Choose model, task, and message',
        summary: 'Pick the bank and benign task, then enter (or sample) the user message to evaluate.',
        bullets: [
          'The test message must match the kind of benign work you labeled in the bank.',
          'Strata captures hidden states for this message with your engine, then matches against the bank.',
          'Use sample prompts as a starting point; edit them to match your scenario.',
        ],
      },
      {
        id: 'evaluate',
        title: 'Test match and create vector',
        summary: 'Dry-run first; create a control-vector GGUF only when confidence is high enough.',
        bullets: [
          'Test match runs strata_sc without writing a file.',
          'Create control vector writes a new GGUF sidecar when task, confidence ≥ threshold, and layers match.',
          'Attach the vector to your model config and reload the model to apply.',
        ],
      },
    ],
    npzSpec: {
      arrays: [
        { name: 'layers', shape: '(N, L, D)', dtype: 'float', note: 'Finite hidden states; L=40 for Qwen4-35B-A3B trunk.' },
        { name: 'task', shape: '(N,)', dtype: 'unicode', note: 'Benign task name, e.g. translation.' },
        { name: 'behavior', shape: '(N,)', dtype: 'unicode', note: 'target or refusal.' },
      ],
      minPerTask: { target: 3, refusal: 3 },
    },
    samplePromptsByTask: TASK_SAMPLE_PROMPTS,
    defaultSamplePrompts: DEFAULT_SAMPLE_PROMPTS,
    troubleshooting: [
      {
        id: 'engine',
        when: ['cuda engine', 'connect a cuda', 'layer capture failed', 'engine not found'],
        title: 'Engine or capture failed',
        body: 'Connect a CUDA engine in Settings, ensure the Qwen4 model is installed, and retry. Capture runs a short generate with --dump-layers and needs a free GPU.',
      },
      {
        id: 'npz',
        when: ['calibration', 'npz', 'task', 'behavior', 'layers', 'invalid'],
        title: 'Calibration file rejected',
        body: 'Confirm samples.npz contains layers, task, and behavior arrays, no pickled objects, and at least three target and three refusal rows per task you allow.',
      },
      {
        id: 'geometry',
        when: ['qwen4', 'trunk', '40', 'geometry', 'gguf'],
        title: 'Model geometry mismatch',
        body: 'Calibration and test must use the same Qwen4 trunk GGUF (40 layers). Re-export hidden states if you changed model or quantization.',
      },
      {
        id: 'confidence',
        when: ['insufficient', 'confidence', 'written":false', 'no match', 'reason'],
        title: 'No vector created',
        body: 'Lower threshold only if you accept more risk. Add more labeled examples for that task, or pick a test message closer to your target behavior.',
      },
      {
        id: 'steering',
        when: ['strata_sc', 'steering', 'not available', 'control'],
        title: 'Steering not installed',
        body: 'Install Strata Control with tools/safe_constellations, or run from a source checkout with terminal/strata_control present.',
      },
      {
        id: 'generic',
        when: [],
        title: 'Something went wrong',
        body: 'Check the error text, verify prerequisites in step 1, and repeat import or capture. Chat history is not used as calibration input yet.',
      },
    ],
  };
}

export function troubleshootingHint(message, wizard) {
  const text = String(message ?? '').toLowerCase();
  const list = wizard?.troubleshooting ?? buildCalibrationWizard({ steeringReady: false }).troubleshooting;
  for (const item of list) {
    if (item.id === 'generic') continue;
    if (item.when.some(w => text.includes(w))) return item;
  }
  return list.find(i => i.id === 'generic') ?? list[list.length - 1];
}

function vectorDirOf(dataDir) {
  return join(dataDir, 'safe-constellations');
}

function banksDirOf(dataDir) {
  return join(vectorDirOf(dataDir), 'banks');
}

function capturesDirOf(dataDir) {
  return join(vectorDirOf(dataDir), 'captures');
}

function slugifyBankId(name) {
  const base = String(name ?? '').trim().toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-+|-+$/g, '');
  return base || `bank-${Date.now()}`;
}

function captureScriptPath(scriptPath) {
  return join(dirname(scriptPath), 'capture_trajectory.py');
}

function scanBankTasks(python, npzPath) {
  const proc = spawnSync(python, ['-c', `import json, numpy as np
with np.load(${JSON.stringify(npzPath)}, allow_pickle=False) as z:
  if 'task' not in z or 'behavior' not in z or 'layers' not in z:
    raise SystemExit('NPZ must contain task, behavior and layers arrays')
  tasks=sorted({str(x) for x in z['task'].tolist()})
print(json.dumps(tasks))`], { encoding: 'utf8', windowsHide: true, timeout: 60_000, maxBuffer: 256 * 1024 });
  if (proc.status !== 0) {
    throw new Error((proc.stderr || proc.stdout || 'invalid calibration NPZ').trim());
  }
  const tasks = JSON.parse((proc.stdout || '').trim());
  if (!Array.isArray(tasks) || !tasks.length) throw new Error('No tasks found in calibration data.');
  return tasks.map(t => String(t));
}

export function listMemoryBanks(dataDir) {
  const root = banksDirOf(dataDir);
  if (!existsSync(root)) return [];
  const banks = [];
  for (const id of readdirSync(root)) {
    const dir = join(root, id);
    const npz = join(dir, 'samples.npz');
    if (!existsSync(npz)) continue;
    let name = id;
    let tasks = [];
    const metaPath = join(dir, 'meta.json');
    if (existsSync(metaPath)) {
      try {
        const meta = JSON.parse(readFileSync(metaPath, 'utf8'));
        name = String(meta.name ?? id);
        tasks = Array.isArray(meta.tasks) ? meta.tasks.map(t => String(t)) : [];
      } catch {
        // ignore
      }
    }
    try {
      const st = statSync(npz);
      banks.push({ id, name, tasks, bytes: st.size, mtime: st.mtime.toISOString() });
    } catch {
      // ignore
    }
  }
  banks.sort((a, b) => b.mtime.localeCompare(a.mtime));
  return banks;
}

export function importMemoryBank(dataDir, body) {
  const runtime = resolveRuntime(dataDir);
  const label = String(body?.name ?? '').trim() || 'Calibration bank';
  const b64 = String(body?.fileBase64 ?? '').trim();
  if (!b64) throw new Error('Choose a calibration file to import.');
  const buf = Buffer.from(b64, 'base64');
  if (!buf.length || buf.length > 512 * 1024 * 1024) {
    throw new Error('Calibration file is empty or too large (max 512 MiB).');
  }

  const root = banksDirOf(dataDir);
  mkdirSync(root, { recursive: true });
  let id = slugifyBankId(label);
  while (existsSync(join(root, id))) id = `${id}-${Math.random().toString(36).slice(2, 6)}`;
  const dir = join(root, id);
  mkdirSync(dir, { recursive: true });
  const npz = join(dir, 'samples.npz');
  writeFileSync(npz, buf);

  const tasks = scanBankTasks(runtime.python, npz);
  writeFileSync(
    join(dir, 'meta.json'),
    JSON.stringify({ name: label, tasks, importedAt: new Date().toISOString() }, null, 2) + '\n',
    'utf8',
  );
  return { ok: true, bank: { id, name: label, tasks, bytes: buf.length } };
}

function resolveSamplesPath(dataDir, body) {
  const legacy = String(body?.samples ?? '').trim();
  if (legacy) return requireExistingFile('samples.npz', legacy);
  const bankId = String(body?.bankId ?? '').trim();
  if (!bankId) throw new Error('Choose a calibration bank or import one first.');
  const npz = join(banksDirOf(dataDir), bankId, 'samples.npz');
  if (!existsSync(npz)) throw new Error('Calibration bank was not found. Import it again.');
  return npz;
}

function captureTrajectoryNpy(dataDir, runtime, body, modelGguf, engineInfo) {
  const prompt = String(body?.prompt ?? '').trim();
  if (!prompt) throw new Error('Enter the message you want to evaluate.');
  if (prompt.length > 16_384) throw new Error('Message is too long (max 16k characters).');

  const legacy = String(body?.trajectory ?? '').trim();
  if (legacy) return requireExistingFile('trajectory.npy', legacy);

  const exe = String(engineInfo?.engine?.exe ?? '').trim();
  if (!exe || !existsSync(exe)) {
    throw new Error('Connect a CUDA engine before capturing hidden states from a message.');
  }
  const capturePy = captureScriptPath(runtime.scriptPath);
  if (!existsSync(capturePy)) {
    throw new Error('capture_trajectory.py is missing beside strata_sc.py.');
  }

  const dir = capturesDirOf(dataDir);
  mkdirSync(dir, { recursive: true });
  const hash = createHash('sha256').update(`${modelGguf}\0${prompt}`).digest('hex').slice(0, 16);
  const out = join(dir, `${hash}.npy`);
  if (!existsSync(out)) {
    const proc = runPython(runtime.python, [
      capturePy,
      '--engine', exe,
      '--model', modelGguf,
      '--prompt', prompt,
      '--gpu', String(body?.gpu ?? '0'),
      '--out', out,
    ], {
      cwd: dirname(runtime.scriptPath),
      pythonPath: runtime.layout?.pythonPath ?? dirname(runtime.scriptPath),
      timeoutMs: 600_000,
      maxBuffer: 4 * 1024 * 1024,
    });
    JSON.parse((proc.stdout || '').trim() || '{}');
  }
  return out;
}

function homeConfigPath(dataDir) {
  return join(vectorDirOf(dataDir), 'home.json');
}

function readConfiguredHome(dataDir) {
  const fromEnv = String(process.env.STRATA_SAFE_CONSTELLATIONS_HOME ?? '').trim();
  if (fromEnv && existsSync(fromEnv)) {
    return { home: resolve(fromEnv), source: 'env' };
  }
  const cfgPath = homeConfigPath(dataDir);
  if (!existsSync(cfgPath)) return { home: '', source: '' };
  try {
    const raw = JSON.parse(readFileSync(cfgPath, 'utf8'));
    const home = String(raw?.home ?? '').trim();
    if (home && existsSync(home)) return { home: resolve(home), source: 'config' };
  } catch {
    // ignore malformed config
  }
  return { home: '', source: '' };
}

function writeConfiguredHome(dataDir, home) {
  const dir = vectorDirOf(dataDir);
  mkdirSync(dir, { recursive: true });
  const resolved = resolve(home);
  writeFileSync(homeConfigPath(dataDir), JSON.stringify({ home: resolved }, null, 2) + '\n', 'utf8');
  return resolved;
}

/** Recognize github.com/zapabob/safe-constellations (src/) vs legacy Strata tools/safe_constellations. */
export function detectPackageLayout(home) {
  if (!home || !existsSync(home)) return null;
  const standaloneModule = join(home, 'src', 'safe_constellations', 'gguf_pipeline.py');
  if (existsSync(standaloneModule)) {
    return {
      kind: 'standalone',
      pythonPath: join(home, 'src'),
      pipeline: true,
      ablation: existsSync(join(home, 'src', 'safe_constellations', 'gguf_ablation.py')),
      steering: existsSync(join(home, 'src', 'safe_constellations', 'steering.py')),
    };
  }
  const legacyDir = join(home, 'safe_constellations', 'steering.py');
  if (existsSync(legacyDir)) {
    return {
      kind: 'legacy',
      pythonPath: home,
      pipeline: false,
      ablation: false,
      steering: true,
    };
  }
  return null;
}

function resolvePython(controlRoot) {
  const bundledPy = join(controlRoot, 'python', process.platform === 'win32' ? 'python.exe' : 'python3');
  if (existsSync(bundledPy)) return bundledPy;
  return process.platform === 'win32' ? 'python' : 'python3';
}

function resolveControlAndScript(dataDir) {
  const localAppData = process.env.LOCALAPPDATA ?? '';
  const installedControl = localAppData ? join(localAppData, 'Programs', 'Strata', 'control') : '';
  const repoRoot = resolve(HERE, '..', '..', '..');
  const repoControl = join(repoRoot, 'terminal');
  const scriptCandidates = [
    installedControl ? join(installedControl, 'tools', 'safe_constellations', 'strata_sc.py') : '',
    join(repoRoot, 'tools', 'safe_constellations', 'strata_sc.py'),
  ].filter(Boolean);

  const controlCandidates = [installedControl, repoControl].filter(c => c && existsSync(join(c, 'strata_control', 'steering.py')));

  for (const control of controlCandidates) {
    for (const script of scriptCandidates) {
      if (existsSync(script)) {
        return {
          steeringReady: true,
          controlRoot: control,
          scriptPath: script,
          python: resolvePython(control),
        };
      }
    }
  }

  return {
    steeringReady: false,
    controlRoot: installedControl || repoControl,
    scriptPath: scriptCandidates[0] ?? '',
    python: resolvePython(installedControl || repoControl),
  };
}

function mergePythonPath(baseEnv, extra) {
  if (!extra) return baseEnv;
  const prev = baseEnv.PYTHONPATH ?? '';
  return { ...baseEnv, PYTHONPATH: prev ? `${extra}${delimiter}${prev}` : extra };
}

function runPython(python, args, { cwd, pythonPath, timeoutMs, maxBuffer = 16 * 1024 * 1024 }) {
  const proc = spawnSync(python, args, {
    cwd,
    encoding: 'utf8',
    windowsHide: true,
    timeout: timeoutMs,
    maxBuffer,
    env: mergePythonPath(process.env, pythonPath),
  });
  if (proc.error) throw proc.error;
  if (proc.status !== 0) {
    const detail = (proc.stderr || proc.stdout || `exit code ${proc.status}`).trim();
    throw new Error(detail);
  }
  return proc;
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

function requireExistingFile(label, path) {
  const p = String(path ?? '').trim();
  if (!p || !existsSync(p)) throw new Error(`Provide an existing ${label} file path.`);
  return p;
}

function resolveRuntime(dataDir) {
  const { home, source: homeSource } = readConfiguredHome(dataDir);
  const layout = home ? detectPackageLayout(home) : null;
  const control = resolveControlAndScript(dataDir);
  return {
    ...control,
    home,
    homeSource,
    layout,
    installed: control.steeringReady || !!layout?.pipeline,
    features: {
      steering: control.steeringReady,
      pipeline: !!layout?.pipeline,
      ablation: !!layout?.ablation,
    },
  };
}

export function safeConstellationsStatus(dataDir, nativeState) {
  const runtime = resolveRuntime(dataDir);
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
    installed: runtime.installed,
    features: runtime.features,
    repoUrl: SAFE_CONSTELLATIONS_REPO,
    home: runtime.home,
    homeSource: runtime.homeSource,
    packageKind: runtime.layout?.kind ?? '',
    scriptPath: runtime.scriptPath,
    controlRoot: runtime.controlRoot,
    vectorDir,
    vectors,
    banks: listMemoryBanks(dataDir),
    models,
    wizard: buildCalibrationWizard(runtime),
  };
}

export function setSafeConstellationsHome(dataDir, body) {
  const home = String(body?.home ?? '').trim();
  if (!home) throw new Error('Set the folder where you cloned safe-constellations.');
  if (!existsSync(home)) throw new Error(`Folder not found: ${home}`);
  const layout = detectPackageLayout(home);
  if (!layout) {
    throw new Error(
      'That folder does not look like zapabob/safe-constellations (expected src/safe_constellations/gguf_pipeline.py or tools/safe_constellations).',
    );
  }
  const saved = writeConfiguredHome(dataDir, home);
  return { ok: true, home: saved, layout };
}

export function runSafeConstellations(dataDir, body, engineInfo = null) {
  const runtime = resolveRuntime(dataDir);
  if (!runtime.steeringReady) {
    throw new Error('SafeConstellations steering (strata_sc.py + Strata Control) is not available.');
  }
  const modelGguf = requireExistingFile('model GGUF', body?.modelGguf);
  const samples = resolveSamplesPath(dataDir, body);
  const trajectory = captureTrajectoryNpy(dataDir, runtime, body, modelGguf, engineInfo);
  const rawTasks = Array.isArray(body?.allowTasks)
    ? body.allowTasks
    : String(body?.allowTasks ?? '').split(',');
  const allowTasks = rawTasks.map(t => String(t).trim()).filter(Boolean);
  const threshold = Number(body?.threshold ?? 0.85);
  const write = body?.write === true;

  const taskOnly = String(body?.task ?? '').trim();
  if (taskOnly && !allowTasks.length) allowTasks.push(taskOnly);
  if (!allowTasks.length) throw new Error('Choose a task from your calibration bank.');
  if (!Number.isFinite(threshold) || threshold < 0.85 || threshold > 1.0) {
    throw new Error('Confidence threshold must be between 0.85 and 1.0.');
  }

  const args = [
    runtime.scriptPath,
    '--control', runtime.controlRoot,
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

  const pythonPath = runtime.layout?.pythonPath ?? join(dirname(runtime.scriptPath), '..');
  const proc = runPython(runtime.python, args, {
    cwd: dirname(runtime.scriptPath),
    pythonPath,
    timeoutMs: 120_000,
    maxBuffer: 2 * 1024 * 1024,
  });
  const stdout = (proc.stdout || '').trim();
  const report = JSON.parse(stdout);
  return { ...report, outPath: report.written ? outPath : null };
}

export function runGgufPipeline(dataDir, body) {
  const runtime = resolveRuntime(dataDir);
  if (!runtime.layout?.pipeline) {
    throw new Error(
      'GGUF pipeline requires a local clone of zapabob/safe-constellations. Set its folder under Configure.',
    );
  }
  const src = requireExistingFile('input GGUF', body?.src);
  const dryRun = body?.dryRun === true;
  const dir = vectorDirOf(dataDir);
  mkdirSync(dir, { recursive: true });
  let dst = String(body?.dst ?? '').trim();
  if (!dst) {
    const base = basename(src).replace(/\.gguf$/i, '');
    dst = join(dir, `${base}-abliterated.gguf`);
  }
  if (!dryRun && existsSync(dst)) throw new Error(`Output already exists: ${dst}`);
  const directions = requireExistingFile('directions', body?.directions);

  const args = [src, dst, '--directions', directions];
  if (dryRun) args.push('--dry-run');
  const recipe = String(body?.recipe ?? 'gsqrco').trim();
  if (recipe && recipe !== 'none') args.push('--recipe', recipe);
  if (body?.strength != null && body.strength !== '') args.push('--strength', String(body.strength));
  if (body?.layers) args.push('--layers', String(body.layers));
  if (body?.packSrc) {
    args.push('--pack-src', requireExistingFile('DFlash2 pack', body.packSrc));
    args.push('--pack-dst', String(body?.packDst ?? '').trim() || join(dir, 'dflash2-abliterated.pack'));
  }
  if (body?.drafterFc === true) args.push('--drafter-fc');
  if (body?.noMtp === true) args.push('--no-mtp');
  if (body?.vramMib) args.push('--vram-mib', String(body.vramMib));
  if (body?.ramMib) args.push('--ram-mib', String(body.ramMib));

  const reportPath = join(dir, dryRun ? `pipeline-dryrun-${Date.now()}.json` : `pipeline-report-${Date.now()}.json`);
  args.push('--report', reportPath);

  runPython(runtime.python, ['-m', 'safe_constellations.gguf_pipeline', ...args], {
    cwd: runtime.home,
    pythonPath: runtime.layout.pythonPath,
    timeoutMs: dryRun ? 300_000 : undefined,
    maxBuffer: 8 * 1024 * 1024,
  });

  let report = null;
  if (existsSync(reportPath)) {
    try {
      report = JSON.parse(readFileSync(reportPath, 'utf8'));
    } catch {
      report = { reportPath };
    }
  }
  return { dryRun, src, dst: dryRun ? null : dst, reportPath, report };
}

export function runGgufAblation(dataDir, body) {
  const runtime = resolveRuntime(dataDir);
  if (!runtime.layout?.ablation) {
    throw new Error(
      'GGUF ablation requires a local clone of zapabob/safe-constellations. Set its folder under Configure.',
    );
  }
  const src = requireExistingFile('input GGUF', body?.src);
  const dryRun = body?.dryRun === true;
  const dir = vectorDirOf(dataDir);
  mkdirSync(dir, { recursive: true });
  let dst = String(body?.dst ?? '').trim();
  if (!dst) {
    const base = basename(src).replace(/\.gguf$/i, '');
    dst = join(dir, `${base}-ablated.gguf`);
  }
  if (!dryRun && existsSync(dst)) throw new Error(`Output already exists: ${dst}`);

  const args = [src, dst];
  if (body?.directions) {
    args.push('--directions', requireExistingFile('directions', body.directions));
  }
  if (body?.method) args.push('--method', String(body.method));
  if (body?.strength != null && body.strength !== '') args.push('--strength', String(body.strength));
  if (body?.layers) args.push('--layers', String(body.layers));
  if (body?.preserveNorms === true) args.push('--preserve-norms');
  if (body?.noEmbed === true) args.push('--no-embed');
  if (dryRun) args.push('--dry-run');

  const proc = runPython(runtime.python, ['-m', 'safe_constellations.gguf_ablation', ...args], {
    cwd: runtime.home,
    pythonPath: runtime.layout.pythonPath,
    timeoutMs: dryRun ? 300_000 : undefined,
    maxBuffer: 8 * 1024 * 1024,
  });
  return {
    dryRun,
    src,
    dst: dryRun ? null : dst,
    log: (proc.stdout || proc.stderr || '').trim().slice(0, 8000),
  };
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
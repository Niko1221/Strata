/**
 * Permanent AV/AMSI Regression Guard (#12270).
 *
 * Prevents reintroducing known antivirus/AMSI-triggering PowerShell patterns across the Desktop App,
 * Harness staging patches, NSIS installer, START-HERE.bat, and migrated Terminal Python modules:
 * - `-EncodedCommand` / `-enc `
 * - `[scriptblock]::Create`
 * - `Add-Type -TypeDefinition` (inline C# / `csc.exe` compilation)
 * - `[Console]::OutputEncoding` / `$OutputEncoding =` preambles
 * - `-ExecutionPolicy Bypass` / `PSExecutionPolicyPreference: 'Bypass'`
 * - `$env:STRATA_SHELL` fileless stager & `NonPublic,Instance` `DisposingEvent` reflection
 * - `Invoke-WebRequest` download cradles in `.bat`/`.cmd`/`.nsi`
 * - Unauthorized `powershell.exe` / `pwsh.exe` subprocess spawns outside explicit user-command paths
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, readdirSync, readFileSync } from 'node:fs';
import { join, relative, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const HOST_ROOT = resolve(fileURLToPath(new URL('..', import.meta.url)));
const REPO_ROOT = resolve(HOST_ROOT, '..', '..');

function walkFiles(dir, exts, skipDirs = new Set(['node_modules', 'target', 'dist', 'tests', '__pycache__', '.git'])) {
  if (!existsSync(dir)) return [];
  const out = [];
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    if (entry.isDirectory()) {
      if (!skipDirs.has(entry.name)) out.push(...walkFiles(join(dir, entry.name), exts, skipDirs));
    } else if (exts.some(ext => entry.name.endsWith(ext))) {
      out.push(join(dir, entry.name));
    }
  }
  return out;
}

const APP_SOURCE_FILES = [
  ...walkFiles(join(REPO_ROOT, 'app', 'host', 'server'), ['.mjs', '.js']),
  ...walkFiles(join(REPO_ROOT, 'app', 'desktop', 'scripts'), ['.mjs', '.js']),
  ...walkFiles(join(REPO_ROOT, 'app', 'desktop', 'src-tauri'), ['.rs', '.nsi', '.nsh']),
  ...(existsSync(join(REPO_ROOT, 'START-HERE.bat')) ? [join(REPO_ROOT, 'START-HERE.bat')] : []),
];

const MIGRATED_TERMINAL_FILES = [
  'terminal/setup.py',
  'terminal/serve/telemetry.py',
  'terminal/strata_cli/launch/access.py',
  'terminal/strata_control/tune_machine.py',
  'terminal/tools/strata_mcp.py',
].map(p => join(REPO_ROOT, p)).filter(existsSync);

const ALL_TERMINAL_PY = walkFiles(join(REPO_ROOT, 'terminal'), ['.py']).filter(f => {
  const rel = relative(REPO_ROOT, f).replaceAll('\\', '/');
  return !rel.includes('/tests/') && !/\/test_[^/]+\.py$/.test(rel) && !/_test\.py$/.test(rel) && !rel.startsWith('terminal/tools/dflash2/');
});

/** Strip comment-only lines so docstrings explaining what was removed do not false-positive. */
function codeWithoutPureCommentLines(source, ext) {
  return source.split(/\r?\n/).map(line => {
    const t = line.trim();
    if (ext === '.rs' || ext === '.mjs' || ext === '.js') {
      if (t.startsWith('//') || t.startsWith('*') || t.startsWith('/*')) return '';
    } else if (ext === '.nsi' || ext === '.nsh') {
      if (t.startsWith(';') || t.startsWith('#')) return '';
    } else if (ext === '.bat' || ext === '.cmd') {
      if (/^(?:rem\b|::)/i.test(t)) return '';
    } else if (ext === '.py') {
      if (t.startsWith('#')) return '';
    }
    return line;
  }).join('\n');
}

const FORBIDDEN_AMSI_PATTERNS = [
  { name: '-EncodedCommand', re: /(?:^|[\s"'`])-EncodedCommand\b|(?:^|[\s"'`])-enc\s/i },
  { name: '[scriptblock]::Create', re: /\[scriptblock\]::Create\b/i },
  { name: 'Add-Type -TypeDefinition', re: /Add-Type\s+[^;\n]*-TypeDefinition\b/i },
  { name: 'OutputEncoding preamble', re: /\[Console\]::OutputEncoding\b|\$OutputEncoding\s*=/i },
  { name: 'ExecutionPolicy Bypass', re: /ExecutionPolicy\s+Bypass\b|PSExecutionPolicyPreference['"\s:=]+['"]?Bypass/i },
  { name: 'STRATA_SHELL stager / NonPublic reflection', re: /\bSTRATA_SHELL\b|NonPublic,Instance|DisposingEvent/i },
];

test('zero AMSI/AV-triggering PowerShell patterns across Desktop App, Harness staging, NSIS, and START-HERE.bat (#12270)', () => {
  const hits = [];
  for (const file of APP_SOURCE_FILES) {
    const ext = file.slice(file.lastIndexOf('.')).toLowerCase();
    const rel = relative(REPO_ROOT, file).replaceAll('\\', '/');
    let code = codeWithoutPureCommentLines(readFileSync(file, 'utf8'), ext);
    // harness-shell-command.mjs holds the upstream PREAMBLE_OLD string solely as the search target being deleted.
    if (rel === 'app/desktop/scripts/harness-shell-command.mjs') {
      assert.match(code, /\[PREAMBLE_OLD,\s*'const ENCODING_PREAMBLE = "";'\]/);
      code = code.replace(/^const PREAMBLE_OLD = .*$/m, '');
    }
    for (const { name, re } of FORBIDDEN_AMSI_PATTERNS) {
      if (re.test(code)) hits.push(`${rel}: forbidden ${name}`);
    }
    if ((ext === '.bat' || ext === '.cmd' || ext === '.nsi' || ext === '.nsh') && /Invoke-WebRequest/i.test(code)) {
      hits.push(`${rel}: forbidden Invoke-WebRequest download cradle`);
    }
  }
  assert.deepEqual(hits, [], `Found forbidden AV/AMSI trigger patterns:\n${hits.join('\n')}`);
});

test('zero unauthorized host powershell.exe spawns in Desktop App, Rust shell, NSIS, or START-HERE.bat (#12270)', () => {
  // Only explicit user-invoked command executors may reference powershell.exe:
  // 1) app/host/server/agent/custom-command-run.mjs (user-configured custom PowerShell command tool)
  // 2) app/desktop/src-tauri/src/win32_bridge.rs (user-consented Run-as-Administrator via ShellExecuteExW("runas"))
  // 3) app/desktop/scripts/harness-shell-command.mjs (Harness shell executor fallback)
  const ALLOWED = new Set([
    'app/host/server/agent/custom-command-run.mjs',
    'app/desktop/src-tauri/src/win32_bridge.rs',
    'app/desktop/scripts/harness-shell-command.mjs',
  ]);
  const SPAWN_PS = /(?:\b(?:spawn|spawnSync|execFile|execFileSync|Command::new|nsExec::Exec\w*|ExecWait)\s*\([^)\n]*['"`]powershell(?:\.exe)?['"`])|(?:^|\s)powershell(?:\.exe)?\s+-/im;
  const hits = [];
  for (const file of APP_SOURCE_FILES) {
    const rel = relative(REPO_ROOT, file).replaceAll('\\', '/');
    if (ALLOWED.has(rel)) continue;
    const ext = file.slice(file.lastIndexOf('.')).toLowerCase();
    const code = codeWithoutPureCommentLines(readFileSync(file, 'utf8'), ext);
    if (SPAWN_PS.test(code)) hits.push(`${rel}: unauthorized powershell spawn`);
  }
  assert.deepEqual(hits, [], `Found unauthorized PowerShell spawns:\n${hits.join('\n')}`);
});

test('migrated Terminal Python modules spawn zero PowerShell processes and contain zero AMSI triggers (#12270)', () => {
  const PS_SUBPROC = /\[\s*["']powershell(?:\.exe)?["']/i;
  const hits = [];
  for (const file of MIGRATED_TERMINAL_FILES) {
    const rel = relative(REPO_ROOT, file).replaceAll('\\', '/');
    const code = codeWithoutPureCommentLines(readFileSync(file, 'utf8'), '.py');
    if (PS_SUBPROC.test(code)) hits.push(`${rel}: powershell subprocess spawn`);
    for (const { name, re } of FORBIDDEN_AMSI_PATTERNS) {
      if (re.test(code)) hits.push(`${rel}: forbidden ${name}`);
    }
  }
  assert.deepEqual(hits, [], `Found PowerShell/AMSI violations in migrated Terminal modules:\n${hits.join('\n')}`);
});

test('all production Terminal Python sources contain zero high-severity AMSI triggers (#12270)', () => {
  const SEVERE = FORBIDDEN_AMSI_PATTERNS.filter(p => p.name !== 'OutputEncoding preamble');
  const hits = [];
  for (const file of ALL_TERMINAL_PY) {
    const rel = relative(REPO_ROOT, file).replaceAll('\\', '/');
    const code = codeWithoutPureCommentLines(readFileSync(file, 'utf8'), '.py');
    for (const { name, re } of SEVERE) {
      if (re.test(code)) hits.push(`${rel}: forbidden ${name}`);
    }
  }
  assert.deepEqual(hits, [], `Found high-severity AMSI triggers in terminal/:\n${hits.join('\n')}`);
});

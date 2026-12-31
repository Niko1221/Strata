/**
 * Cleanroom MIT shell self-termination guard.
 *
 * Refuses agent shell commands that would kill the Strata host, parent desktop app,
 * or any active engine subprocess so automated commands cannot sever their own runtime.
 * Pure string analysis — zero subprocess spawns, zero AV/AMSI triggers.
 */

export const DEFAULT_PROTECTED_NAMES = Object.freeze([
  'strata',
  'strata-desktop',
  'strata-glimmer',
  'strata-hy4',
  'strata-hy4-gguf',
  'strata-nemochonk',
  'strata-q4-lite',
  'strata-inkling',
  'strata-ling32',
  'strata-dsv41',
  'strata-vision',
]);

const KILL_VERB_RE = /\b(?:taskkill|tskill|stop-process|spps|pkill|killall|kill)\b/i;
const WMIC_TERM_RE = /\bwmic\b[\s\S]*?\bprocess\b[\s\S]*?\b(?:delete|call\s+terminate)\b/i;
const CIM_TERM_RE = /\b(?:get-ciminstance|get-wmiobject)\b[\s\S]*?\bwin32_process\b[\s\S]*?(?:\bterminate\b|\bremove-ciminstance\b|\bstop-process\b)/i;
const PIPE_PROC_RE = /\b(?:get-process|gps|ps)\b/i;
const PIPE_KILL_RE = /(?:^|\s)(?:stop-process|spps|kill)\b|\$\w*\.kill\s*\(\s*\)|\.terminate\s*\(\s*\)/i;

/**
 * Strip single- and double-quoted regions for verb detection, recording quoted strings separately.
 * Handles PowerShell doubled quotes ('it''s') and backslash escapes inside double quotes.
 */
function maskCommand(text) {
  let out = '';
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (ch !== '"' && ch !== "'") {
      out += ch;
      continue;
    }
    const q = ch;
    let j = i + 1;
    while (j < text.length) {
      if (q === '"' && text[j] === '\\' && j + 1 < text.length) {
        j += 2;
        continue;
      }
      if (text[j] === q) {
        if (text[j + 1] === q) {
          j += 2;
          continue;
        }
        break;
      }
      j++;
    }
    out += ' '.repeat(Math.max(1, Math.min(j, text.length - 1) - i + 1));
    i = j;
  }
  return out;
}

/**
 * Split a command into top-level compound segments on ;, &&, ||, \r, \n outside quotes.
 */
function splitSegments(text) {
  const segments = [];
  let start = 0;
  let quote = null;
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (quote) {
      if (quote === '"' && ch === '\\' && i + 1 < text.length) {
        i++;
        continue;
      }
      if (ch === quote) {
        if (text[i + 1] === quote) {
          i++;
          continue;
        }
        quote = null;
      }
      continue;
    }
    if (ch === '"' || ch === "'") {
      quote = ch;
      continue;
    }
    if (ch === ';' || ch === '\r' || ch === '\n') {
      const part = text.slice(start, i).trim();
      if (part) segments.push(part);
      start = i + 1;
      continue;
    }
    if ((ch === '&' && text[i + 1] === '&') || (ch === '|' && text[i + 1] === '|')) {
      const part = text.slice(start, i).trim();
      if (part) segments.push(part);
      start = i + 2;
      i++;
    }
  }
  const tail = text.slice(start).trim();
  if (tail) segments.push(tail);
  return segments;
}

/**
 * Split a segment on single pipe '|' characters outside quotes (ignoring '||').
 */
function splitPipeline(segment) {
  const stages = [];
  let start = 0;
  let quote = null;
  for (let i = 0; i < segment.length; i++) {
    const ch = segment[i];
    if (quote) {
      if (quote === '"' && ch === '\\' && i + 1 < segment.length) {
        i++;
        continue;
      }
      if (ch === quote) {
        if (segment[i + 1] === quote) {
          i++;
          continue;
        }
        quote = null;
      }
      continue;
    }
    if (ch === '"' || ch === "'") {
      quote = ch;
      continue;
    }
    if (ch === '|' && segment[i + 1] !== '|' && segment[i - 1] !== '|') {
      const part = segment.slice(start, i).trim();
      if (part) stages.push(part);
      start = i + 1;
    }
  }
  const tail = segment.slice(start).trim();
  if (tail) stages.push(tail);
  return stages;
}

function unquote(token) {
  const s = String(token ?? '').trim();
  if ((s.startsWith('"') && s.endsWith('"')) || (s.startsWith("'") && s.endsWith("'"))) {
    return s.slice(1, -1).trim();
  }
  return s;
}

function stripExe(name) {
  return String(name ?? '').trim().toLowerCase().replace(/\.exe$/i, '');
}

function escapeRegExp(s) {
  return s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

/**
 * Match a candidate process/image name or wildcard pattern against protected app names.
 */
function matchProtectedName(rawCandidate, protectedNames) {
  const cleaned = stripExe(unquote(rawCandidate));
  if (!cleaned || cleaned === '*' || cleaned === '.*') return null;

  for (const name of protectedNames) {
    if (cleaned === name) return unquote(rawCandidate);
  }

  if (/[*?]/.test(cleaned)) {
    const pattern = '^' + cleaned.split(/(\*|\?)/).map(part => {
      if (part === '*') return '.*';
      if (part === '?') return '.';
      return escapeRegExp(part);
    }).join('') + '$';
    let re;
    try {
      re = new RegExp(pattern, 'i');
    } catch {
      return null;
    }
    for (const name of protectedNames) {
      if (re.test(name)) return unquote(rawCandidate);
    }
    return null;
  }

  // Regex-style pattern commonly passed to pkill (e.g. strata.*)
  if (cleaned.includes('.*') || cleaned.includes('^strata') || cleaned.includes('strata$')) {
    try {
      const re = new RegExp(cleaned, 'i');
      for (const name of protectedNames) {
        if (re.test(name)) return unquote(rawCandidate);
      }
    } catch {
      // Ignore invalid regex patterns.
    }
  }
  return null;
}

/**
 * Match a list of comma-separated names or PIDs (e.g. Stop-Process -Name a,b or -Id 123,456).
 */
function tokenizeArgs(text) {
  const tokens = [];
  const re = /"((?:\\.|""|[^"])*)"|'((?:''|[^'])*)'|(\S+)/g;
  let m;
  while ((m = re.exec(text)) !== null) {
    tokens.push(m[1] !== undefined ? m[1] : m[2] !== undefined ? m[2] : m[3]);
  }
  return tokens;
}

function checkPidSet(rawValue, pidSet) {
  if (!pidSet.size) return null;
  const parts = String(rawValue ?? '').split(/[,\s]+/);
  for (const p of parts) {
    const cleaned = unquote(p);
    if (/^\d+$/.test(cleaned)) {
      const n = Number(cleaned);
      if (pidSet.has(n)) return `PID ${n}`;
    }
  }
  return null;
}

function checkNameList(rawValue, protectedNames) {
  const parts = String(rawValue ?? '').split(',');
  for (const p of parts) {
    const hit = matchProtectedName(p, protectedNames);
    if (hit) return hit;
  }
  return null;
}

function inspectTextForTargets(text, pidSet, protectedNames, mode = 'any') {
  const tokens = tokenizeArgs(text);
  if (!tokens.length) return null;
  const head = stripExe(tokens[0].replace(/^.*[\\/]/, ''));

  // taskkill /IM <name> or /PID <pid>
  if (head === 'taskkill') {
    for (let i = 1; i < tokens.length; i++) {
      const t = tokens[i].toLowerCase();
      if ((t === '/im' || t === '-im') && tokens[i + 1]) {
        const hit = checkNameList(tokens[i + 1], protectedNames);
        if (hit) return hit;
        i++;
      } else if (t.startsWith('/im:') || t.startsWith('-im:')) {
        const hit = checkNameList(tokens[i].slice(4), protectedNames);
        if (hit) return hit;
      } else if ((t === '/pid' || t === '-pid') && tokens[i + 1]) {
        const hit = checkPidSet(tokens[i + 1], pidSet);
        if (hit) return hit;
        i++;
      } else if (t.startsWith('/pid:') || t.startsWith('-pid:')) {
        const hit = checkPidSet(tokens[i].slice(5), pidSet);
        if (hit) return hit;
      }
    }
    return null;
  }

  // tskill <pid|name>
  if (head === 'tskill') {
    for (let i = 1; i < tokens.length; i++) {
      const t = tokens[i];
      if (t.startsWith('/')) continue;
      const pidHit = checkPidSet(t, pidSet);
      if (pidHit) return pidHit;
      const nameHit = matchProtectedName(t, protectedNames);
      if (nameHit) return nameHit;
    }
    return null;
  }

  // Stop-Process / spps / PowerShell kill / Get-Process / gps
  if (head === 'stop-process' || head === 'spps' || head === 'get-process' || head === 'gps') {
    for (let i = 1; i < tokens.length; i++) {
      const t = tokens[i].toLowerCase();
      if ((t === '-name' || t === '-processname') && tokens[i + 1]) {
        const hit = checkNameList(tokens[i + 1], protectedNames);
        if (hit) return hit;
        i++;
      } else if (t.startsWith('-name:') || t.startsWith('-processname:')) {
        const hit = checkNameList(tokens[i].slice(t.indexOf(':') + 1), protectedNames);
        if (hit) return hit;
      } else if ((t === '-id' || t === '-pid') && tokens[i + 1]) {
        const hit = checkPidSet(tokens[i + 1], pidSet);
        if (hit) return hit;
        i++;
      } else if (t.startsWith('-id:') || t.startsWith('-pid:')) {
        const hit = checkPidSet(tokens[i].slice(t.indexOf(':') + 1), pidSet);
        if (hit) return hit;
      } else if (!t.startsWith('-')) {
        // Positional arg: Stop-Process 1234 or Get-Process strata*
        const pidHit = checkPidSet(tokens[i], pidSet);
        if (pidHit) return pidHit;
        const nameHit = checkNameList(tokens[i], protectedNames);
        if (nameHit) return nameHit;
      }
    }
    return null;
  }

  // pkill / killall
  if (head === 'pkill' || head === 'killall') {
    for (let i = 1; i < tokens.length; i++) {
      const t = tokens[i];
      if (t === '-s' || t === '-u' || t === '-g' || t === '-P' || t === '--signal') {
        i++;
        continue;
      }
      if (t.startsWith('-')) continue;
      const hit = matchProtectedName(t, protectedNames);
      if (hit) return hit;
    }
    return null;
  }

  // kill (POSIX or PowerShell alias for Stop-Process)
  if (head === 'kill') {
    for (let i = 1; i < tokens.length; i++) {
      const t = tokens[i];
      const tl = t.toLowerCase();
      if (tl === '-s' || tl === '--signal') {
        i++;
        continue;
      }
      if (tl === '-id' || tl === '-pid') {
        const hit = checkPidSet(tokens[i + 1], pidSet);
        if (hit) return hit;
        i++;
        continue;
      }
      if (tl === '-name' || tl === '-processname') {
        const hit = checkNameList(tokens[i + 1], protectedNames);
        if (hit) return hit;
        i++;
        continue;
      }
      if (tl.startsWith('-id:') || tl.startsWith('-pid:')) {
        const hit = checkPidSet(t.slice(tl.indexOf(':') + 1), pidSet);
        if (hit) return hit;
        continue;
      }
      if (tl.startsWith('-name:') || tl.startsWith('-processname:')) {
        const hit = checkNameList(t.slice(tl.indexOf(':') + 1), protectedNames);
        if (hit) return hit;
        continue;
      }
      if (t.startsWith('-')) continue;
      const pidHit = checkPidSet(t, pidSet);
      if (pidHit) return pidHit;
      if (mode === 'any') {
        const nameHit = checkNameList(t, protectedNames);
        if (nameHit) return nameHit;
      }
    }
    return null;
  }

  // wmic / cim / filter clauses: name='strata.exe' or ProcessId=1234
  if (WMIC_TERM_RE.test(text) || CIM_TERM_RE.test(text)) {
    const nameRe = /\bname\s*(?:=|-eq|-like|-match)\s*(?:'([^']*)'|"([^"]*)"|([^\s),;]+))/gi;
    let m;
    while ((m = nameRe.exec(text)) !== null) {
      const raw = m[1] ?? m[2] ?? m[3] ?? '';
      const hit = matchProtectedName(raw, protectedNames);
      if (hit) return hit;
    }
    const pidRe = /\bprocessid\s*(?:=|-eq)\s*(\d+)/gi;
    while ((m = pidRe.exec(text)) !== null) {
      const hit = checkPidSet(m[1], pidSet);
      if (hit) return hit;
    }
    return null;
  }

  // Downstream grep/where-object filter inside a kill pipeline
  if (mode === 'pipeline-filter') {
    const eqRe = /(?:name|processname)\s*(?:=|-eq|-like|-match)\s*(?:'([^']*)'|"([^"]*)"|([^\s),;]+))/gi;
    let m;
    while ((m = eqRe.exec(text)) !== null) {
      const raw = m[1] ?? m[2] ?? m[3] ?? '';
      const hit = matchProtectedName(raw, protectedNames);
      if (hit) return hit;
    }
    if (head === 'grep' || head === 'egrep' || head === 'fgrep' || head === 'findstr') {
      for (let i = 1; i < tokens.length; i++) {
        if (tokens[i].startsWith('-')) continue;
        const hit = matchProtectedName(tokens[i], protectedNames);
        if (hit) return hit;
      }
    }
  }

  return null;
}

/**
 * Determine whether a shell command would terminate Strata or its running model engine.
 * @param {string} command
 * @param {{ hostPid?: number, parentPid?: number, enginePids?: number[], appNames?: readonly string[] }} [options]
 * @returns {{ blocked: boolean, reason: string|null, matched: string|null }}
 */
export function isSelfTerminationCommand(command, options = {}) {
  const none = { blocked: false, reason: null, matched: null };
  if (typeof command !== 'string' || !command.trim()) return none;

  const hostPid = Number(options.hostPid ?? process.pid);
  const parentPid = Number(options.parentPid ?? process.ppid);
  const enginePids = Array.isArray(options.enginePids) ? options.enginePids : [];
  const pidSet = new Set();
  for (const raw of [hostPid, parentPid, ...enginePids]) {
    const n = Number(raw);
    if (Number.isInteger(n) && n > 0) pidSet.add(n);
  }

  const rawNames = Array.isArray(options.appNames) && options.appNames.length
    ? options.appNames
    : DEFAULT_PROTECTED_NAMES;
  const protectedNames = rawNames.map(stripExe).filter(Boolean);

  const segments = splitSegments(command);
  for (const segment of segments) {
    const masked = maskCommand(segment);
    const hasVerb = KILL_VERB_RE.test(masked) || WMIC_TERM_RE.test(masked) || CIM_TERM_RE.test(masked);
    if (!hasVerb) continue;

    // Direct termination commands in WMIC/CIM form.
    if (WMIC_TERM_RE.test(masked) || CIM_TERM_RE.test(masked)) {
      const hit = inspectTextForTargets(segment, pidSet, protectedNames, 'any');
      if (hit) {
        return {
          blocked: true,
          matched: hit,
          reason: `Nothing ran. This command would terminate Strata or its running model engine (${hit}). Use Strata controls to stop or reload models instead.`,
        };
      }
      continue;
    }

    const stages = splitPipeline(segment);
    const maskedStages = stages.map(maskCommand);
    const hasPipeKill = stages.length > 1 && maskedStages.some(s => PIPE_KILL_RE.test(s));
    const hasPipeProc = stages.length > 1 && maskedStages.some(s => PIPE_PROC_RE.test(s));

    // Check every individual termination stage directly.
    for (let i = 0; i < stages.length; i++) {
      if (!KILL_VERB_RE.test(maskedStages[i])) continue;
      const hit = inspectTextForTargets(stages[i], pidSet, protectedNames, 'any');
      if (hit) {
        return {
          blocked: true,
          matched: hit,
          reason: `Nothing ran. This command would terminate Strata or its running model engine (${hit}). Use Strata controls to stop or reload models instead.`,
        };
      }
    }

    // Check pipelines like: Get-Process strata* | Stop-Process, or ps aux | grep strata | awk ... | xargs kill
    if (hasPipeProc && hasPipeKill) {
      for (const stage of stages) {
        const hit = inspectTextForTargets(stage, pidSet, protectedNames, 'pipeline-filter');
        if (hit) {
          return {
            blocked: true,
            matched: hit,
            reason: `Nothing ran. This command would terminate Strata or its running model engine (${hit}). Use Strata controls to stop or reload models instead.`,
          };
        }
      }
    }
  }

  return none;
}

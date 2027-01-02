'use strict';
// Format check for issues and pull requests (see CONTRIBUTING.md and .github/ISSUE_TEMPLATE/*.yml).
// Pure functions only: no network, no filesystem. Used by intake.yml and reopen.yml through reset-bot.js.

const AREAS = ['Engine', 'GUI', 'TUI', 'Benchmark', 'Docs', 'Other'];
const TITLE_RE = new RegExp('^\\[(' + AREAS.join('|') + ')\\] \\S');
const NO_ANSWER = /^(_no response_|none|n\/a|na|-|todo|tbd|\.|\?)$/i;
const NOT_RUN_LABELS = /^\*\*(passed|failed|not run)\s*:?\*\*\s*:?/gim;
const NA_START_RE = /^(?:n\/a|na|none)\b/i;
const NA_REASON_RE = /^(?:n\/a|na|none)\b(?:\s*(?:—|–|--|-|:|\(|\|)\s*|\s+)(.*)$/i;

const LATEST_RELEASE_LABEL = 'the latest Strata release (0.2.36+)';
// Version the reopened work must be tested on.
const CURRENT_VERSION_RE = /\b0\.2\.\d+|0\.2\.0-beta/i;
// Any version or commit.
const ANY_VERSION_RE = /\bv?\d+\.\d+(\.\d+)*(-[a-z0-9.]+)?\b|\b[0-9a-f]{7,40}\b|\bcommit\b/i;
const HARDWARE_RE = /\b(rtx|gtx|geforce|quadro|tesla|radeon|rx ?\d|instinct|arc|a\d{3,4}|b\d{2,3}|apple|m[1-5]( pro| max| ultra)?|nvidia|amd|intel|gpu|cpu|vram|\d+ ?gb|ram|windows|linux|ubuntu|debian|fedora|arch|macos|mac os|wsl)\b/i;
const REVISION_RE = /0\.2\.\d|beta|\bmain\b|\b[0-9a-f]{7,40}\b/i;
const COMMAND_EVIDENCE_RE = /`[^`\n]{3,}`|\b(?:python3?|pytest|ctest|cmake|ninja|npm|node|cargo|nvcc|hipcc|icpx|make|bash|sh|pwsh|powershell|strata|tools\/check|check_no_ggml|check_no_mmq|\.\/build)\b|(?:^|\s)--[a-z0-9][a-z0-9-]*\b/i;

const MAX_UNSCOPED_FILES = 15;
const MAX_UNSCOPED_LINES = 600;
const ISSUE_LINK_RE = /(?:https?:\/\/github\.com\/[^\s)\]]+\/issues\/\d+|#\d+\b)/i;

function stripComments(text) {
  return String(text || '').replace(/<!--[\s\S]*?-->/g, '');
}

function hasAreaPrefix(title) {
  return TITLE_RE.test(String(title || ''));
}

// Issue forms and PR templates render as "##/### Label\n\nvalue". Returns { label: value }.
function parseSections(body) {
  const out = {};
  let cur = null;
  for (const line of stripComments(body).split(/\r?\n/)) {
    const m = /^#{1,6}\s+(.+?)\s*#*\s*$/.exec(line);
    if (m) {
      cur = m[1].trim();
      out[cur] = '';
    } else if (cur !== null) {
      out[cur] += line + '\n';
    }
  }
  for (const k of Object.keys(out)) out[k] = out[k].trim();
  return out;
}

function realText(value) {
  const t = String(value || '').replace(NOT_RUN_LABELS, '').replace(/\s+/g, ' ').trim();
  return NO_ANSWER.test(t) ? '' : t;
}

// Validates a PR template section value. Accepts "n/a — <reason>" (and "none — <reason>") when
// allowNaWithReason is true, while rejecting bare "n/a", bare "none", or missing reasons.
function sectionAnswer(value, { allowNaWithReason = true, minChars = 10 } = {}) {
  const t = realText(value);
  if (!t) return { ok: false, text: '', isNa: false };
  if (NA_START_RE.test(t)) {
    const m = NA_REASON_RE.exec(t);
    const reason = m ? m[1].replace(/[)\]]+$/, '').trim() : '';
    const validReason = Boolean(reason) && !NO_ANSWER.test(reason) && reason.length >= 4;
    if (!allowNaWithReason || !validReason) {
      return { ok: false, text: t, isNa: true };
    }
    return { ok: true, text: t, isNa: true };
  }
  return { ok: t.length >= minChars, text: t, isNa: false };
}

function findSection(sections, re) {
  for (const k of Object.keys(sections)) if (re.test(k)) return { key: k, value: sections[k] };
  return null;
}

// Required parts of each issue form: [display name, heading regex, minimum characters of real text].
const FORMS = {
  bug: {
    detect: /what happened/i,
    parts: [
      ['Area', /^area$/i, 2],
      ['Model / Engine Family', /model\s*\/\s*engine family/i, 2],
      ['Desktop app, Terminal or source?', /desktop app, terminal or source/i, 2],
      ['What happened', /what happened/i, 20],
      ['Reproduction status', /reproduction status/i, 2],
      ['Strata version', /strata version/i, 3],
      ['Graphics card, memory and system', /graphics card|memory and system/i, 3],
    ],
    needsCurrentVersion: 'Strata version',
  },
  feature: {
    detect: /what do you want to do/i,
    parts: [
      ['Area', /^area$/i, 2],
      ['What do you want to do?', /what do you want to do/i, 20],
    ],
  },
  question: {
    detect: /your question/i,
    parts: [
      ['Area', /^area$/i, 2],
      ['Your question', /your question/i, 15],
    ],
  },
  benchmark: {
    detect: /what did you measure/i,
    parts: [
      ['Model / Engine Family', /model\s*\/\s*engine family/i, 2],
      ['What did you measure, or what went wrong', /what did you measure/i, 30],
      ['Reproduction status', /reproduction status/i, 2],
    ],
    needsCurrentVersionInBody: true,
  },
};

function checkIssue({ title, body, labels = [], mode = 'intake' }) {
  const missing = [];
  if (!hasAreaPrefix(title)) {
    missing.push('Start the title with its area: [Engine], [GUI], [TUI], [Benchmark], [Docs] or [Other], then a short description. Example: "[Engine] decode stops after 2 minutes".');
  }
  const text = stripComments(body);
  const sections = parseSections(text);
  const labelSet = new Set(labels.map((l) => String(l).toLowerCase()));
  const needCurrent = mode === 'reopen';

  let formKey = null;
  for (const [key, f] of Object.entries(FORMS)) {
    if (findSection(sections, f.detect)) { formKey = key; break; }
  }

  if (formKey) {
    const form = FORMS[formKey];
    for (const [name, re, min] of form.parts) {
      const s = findSection(sections, re);
      if (!s || realText(s.value).length < min) missing.push('Fill in "' + name + '".');
    }
    if (needCurrent && form.needsCurrentVersion) {
      const s = findSection(sections, /strata version/i);
      if (s && realText(s.value) && !CURRENT_VERSION_RE.test(s.value)) {
        missing.push('Re-test on ' + LATEST_RELEASE_LABEL + ' and put that version in "' + form.needsCurrentVersion + '". If it no longer happens, say so in a comment instead.');
      }
    }
    if (needCurrent && form.needsCurrentVersionInBody && !CURRENT_VERSION_RE.test(text)) {
      missing.push('Say which Strata version you measured on. Re-measure on ' + LATEST_RELEASE_LABEL + ' if you can.');
    }
    return { ok: missing.length === 0, missing, kind: formKey };
  }

  // Free-form text (older issues, blank issues).
  const plain = realText(text);
  const lenient = labelSet.has('enhancement') || labelSet.has('question');
  if (plain.length < (lenient ? 40 : 80)) {
    missing.push('Describe it in the issue body: what happened, what you expected, and the exact error if there is one. The issue forms (New issue > Bug report) list what to include.');
  }
  if (!lenient) {
    if (!ANY_VERSION_RE.test(text)) missing.push('Add the Strata version (Settings > About, or `strata --version`).');
    else if (needCurrent && !CURRENT_VERSION_RE.test(text)) missing.push('Re-test on ' + LATEST_RELEASE_LABEL + ' and name that version in the issue. If it no longer happens, say so in a comment instead.');
    if (!HARDWARE_RE.test(text)) missing.push('Add your graphics card with its VRAM, your RAM and your operating system.');
  }
  return { ok: missing.length === 0, missing, kind: 'free-form' };
}

function checkPull({ title, body, mode = 'intake', diffStats = null }) {
  const missing = [];
  if (!hasAreaPrefix(title)) {
    missing.push('Start the title with its area: [Engine], [GUI], [TUI], [Benchmark], [Docs] or [Other], then a short description. Example: "[Engine] fix decode stop on long prompts".');
  }
  const text = stripComments(body);
  const sections = parseSections(text);

  const problem = findSection(sections, /^problem\s+and\s+result$/i);
  const scope = findSection(sections, /^scope\s+and\s+cleanroom$/i);
  const validation = findSection(sections, /^validation$/i);
  const quality = findSection(sections, /^quality\s+and\s+parity$/i);
  const limits = findSection(sections, /^limits$/i);
  const related = findSection(sections, /^related\s+discussion$/i);

  const problemAns = problem ? sectionAnswer(problem.value, { allowNaWithReason: false, minChars: 20 }) : { ok: false };
  if (!problemAns.ok) {
    missing.push('Fill in "## Problem and result": what triggered the change and how it behaves before and after (use the PR template in full, in order — do not delete or replace headings).');
  }

  const scopeAns = scope ? sectionAnswer(scope.value, { allowNaWithReason: true, minChars: 10 }) : { ok: false };
  if (!scopeAns.ok) {
    missing.push('Fill in "## Scope and cleanroom": confirm single-engine/area scope, cleanroom checks (no ggml/llama.cpp/MMQ), and human review of any AI-assisted code, or write "n/a — <reason>".');
  }

  const valAns = validation ? sectionAnswer(validation.value, { allowNaWithReason: false, minChars: 20 }) : { ok: false };
  if (!valAns.ok) {
    missing.push('Fill in "## Validation": exact commands, commit SHA or Strata version, hardware/OS, and observed results (keep Passed, Failed and Not run apart).');
  } else {
    const valRaw = validation.value;
    const hasEvidence = ANY_VERSION_RE.test(valRaw) || COMMAND_EVIDENCE_RE.test(valRaw);
    if (!hasEvidence) {
      missing.push('Include the exact command(s) run and the commit SHA or Strata version in "## Validation".');
    } else if (mode === 'reopen' && !REVISION_RE.test(valRaw)) {
      missing.push('Say in "## Validation" which revision you tested (commit SHA, main, or ' + LATEST_RELEASE_LABEL + ') and re-run your checks.');
    }
  }

  const qualityAns = quality ? sectionAnswer(quality.value, { allowNaWithReason: true, minChars: 10 }) : { ok: false };
  if (!qualityAns.ok) {
    missing.push('Fill in "## Quality and parity": public quality results (quant_quality.py, force_check.py gate on neutral text, or the 454-question paired suite) or Golden-36 KLD/top-1 + parity, or write "n/a — <reason>" (bare "n/a" is not accepted).');
  }

  const limitsAns = limits ? sectionAnswer(limits.value, { allowNaWithReason: true, minChars: 10 }) : { ok: false };
  if (!limitsAns.ok) {
    missing.push('Fill in "## Limits": known limitations or remaining work, or write "n/a — <reason>" (bare "n/a" or "none" is not accepted).');
  }

  if (diffStats && typeof diffStats === 'object') {
    const files = Number(diffStats.files) || 0;
    const lines = Number(diffStats.lines) || 0;
    if (files > MAX_UNSCOPED_FILES || lines > MAX_UNSCOPED_LINES) {
      const hasIssueLink = Boolean(related && ISSUE_LINK_RE.test(related.value));
      if (!hasIssueLink) {
        missing.push('Large PR (' + files + ' files, ' + lines + ' lines changed): link a maintainer-approved issue (for example `#123` or the issue URL) in "## Related discussion", or split this into smaller focused PRs (<= ' + MAX_UNSCOPED_FILES + ' files and <= ' + MAX_UNSCOPED_LINES + ' lines).');
      }
    }
  }

  return { ok: missing.length === 0, missing, kind: 'pull' };
}

function checkItem({ isPull, ...rest }) {
  return isPull ? checkPull(rest) : checkIssue(rest);
}

function checklist(missing) {
  return missing.map((m) => '- [ ] ' + m).join('\n');
}

const CONTRIB = 'https://github.com/Niko1221/Strata/blob/main/.github/CONTRIBUTING.md';

function intakeComment(isPull, missing) {
  return [
    'Thanks for the ' + (isPull ? 'pull request' : 'issue') + '. To keep the tracker readable, every item needs an area prefix in the title and the parts of the ' + (isPull ? 'pull request template' : 'issue form') + ' filled in. This one is missing:',
    '',
    checklist(missing),
    '',
    'Edit the ' + (isPull ? 'pull request' : 'issue') + ' (title and description) and this note goes away on its own. If it is still missing parts in 5 days it will be closed, which is not a rejection: fix it and comment `/reopen`.',
    '',
    'Details: [CONTRIBUTING.md](' + CONTRIB + ')',
  ].join('\n');
}

function reopenMissingComment(isPull, missing) {
  return [
    'Not reopened yet. Still missing:',
    '',
    checklist(missing),
    '',
    'Edit the ' + (isPull ? 'pull request' : 'issue') + ' and comment `/reopen` again. Details: [CONTRIBUTING.md](' + CONTRIB + ')',
  ].join('\n');
}

function reopenOkComment(isPull) {
  return 'Reopened, thank you. A maintainer will pick it up from here.' + (isPull ? ' If it conflicts with main, rebase it first; that speeds up review.' : '');
}

function staleComment(isPull) {
  return [
    'Closing this ' + (isPull ? 'pull request' : 'issue') + ' because it still did not follow the format after 5 days. That is housekeeping, not a rejection.',
    '',
    'To bring it back: fix the title (area prefix) and the missing parts, then comment `/reopen`. A check runs and reopens it, or tells you what is still missing. See [CONTRIBUTING.md](' + CONTRIB + ').',
  ].join('\n');
}

module.exports = {
  AREAS, TITLE_RE, MAX_UNSCOPED_FILES, MAX_UNSCOPED_LINES,
  hasAreaPrefix, parseSections, stripComments, realText, sectionAnswer,
  checkIssue, checkPull, checkItem, checklist,
  intakeComment, reopenMissingComment, reopenOkComment, staleComment,
};

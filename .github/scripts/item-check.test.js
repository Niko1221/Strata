'use strict';
const test = require('node:test');
const assert = require('node:assert');
const c = require('./item-check');
const bot = require('./reset-bot');

const bugForm = (over = {}) => {
  const f = {
    'Area': '[Engine]  (speed, kernels, models, the server and API)',
    'Model / Engine Family': 'NemoChonk-Nano-95B-A7B',
    'Desktop app, Terminal or source?': 'Terminal (the `strata` command)',
    'What happened': 'Decode stops after two minutes with "CUDA error 700". I expected it to continue.',
    'Smallest steps or command that reproduce it': '_No response_',
    'Reproduction status': 'Reproduced locally',
    'Strata version': 'Strata 0.2.36 | engine 0.1.87',
    'Graphics card, memory and system': 'RTX 5070 12 GB | 64 GB RAM | Windows 11',
    ...over,
  };
  return Object.entries(f).map(([k, v]) => `### ${k}\n\n${v}`).join('\n\n');
};

const benchmarkForm = (over = {}) => {
  const f = {
    'Model / Engine Family': 'Qwen4-35B-A3B',
    'What did you measure, or what went wrong': 'RTX 4090 24 GB | 64 GB RAM | Ubuntu 24.04 | Strata 0.2.36: decode 42.1 tok/s, prefill 1180 tok/s with strata launch.',
    'Reproduction status': 'Measured locally',
    ...over,
  };
  return Object.entries(f).map(([k, v]) => `### ${k}\n\n${v}`).join('\n\n');
};

test('title prefix', () => {
  assert.ok(c.hasAreaPrefix('[Engine] fix decode'));
  assert.ok(c.hasAreaPrefix('[Docs] x'));
  assert.ok(!c.hasAreaPrefix('Engine fix'));
  assert.ok(!c.hasAreaPrefix('[engine] fix'));
  assert.ok(!c.hasAreaPrefix('[Engine]'));
  assert.ok(!c.hasAreaPrefix('[Engine] '));
  assert.ok(!c.hasAreaPrefix('[Area] foo'));
  assert.ok(!c.hasAreaPrefix(''));
  assert.ok(!c.hasAreaPrefix(undefined));
});

test('filled bug form passes in both modes', () => {
  for (const mode of ['intake', 'reopen']) {
    const r = c.checkIssue({ title: '[Engine] decode stops', body: bugForm(), labels: ['bug'], mode });
    assert.deepStrictEqual(r.missing, []);
    assert.strictEqual(r.kind, 'bug');
  }
});

test('bug form: missing parts including Model / Engine Family are named', () => {
  const r = c.checkIssue({
    title: 'decode stops',
    body: bugForm({ 'Model / Engine Family': '_No response_', 'Strata version': '_No response_', 'What happened': 'bad' }),
  });
  assert.ok(!r.ok);
  assert.ok(r.missing.some((m) => /title/i.test(m)));
  assert.ok(r.missing.some((m) => m.includes('Model / Engine Family')));
  assert.ok(r.missing.some((m) => m.includes('What happened')));
  assert.ok(r.missing.some((m) => m.includes('Strata version')));
});

test('benchmark form requires Model / Engine Family and 0.2.x on reopen', () => {
  assert.deepStrictEqual(c.checkIssue({ title: '[Benchmark] RTX 4090 Qwen4', body: benchmarkForm(), mode: 'reopen' }).missing, []);
  const noFam = c.checkIssue({ title: '[Benchmark] RTX 4090 Qwen4', body: benchmarkForm({ 'Model / Engine Family': '_No response_' }) });
  assert.ok(!noFam.ok);
  assert.ok(noFam.missing.some((m) => m.includes('Model / Engine Family')));
  const oldBench = c.checkIssue({
    title: '[Benchmark] RTX 4090 Qwen4',
    body: benchmarkForm({ 'What did you measure, or what went wrong': 'RTX 4090 24 GB | Ubuntu 24.04 | Strata 0.1.44: decode 28.0 tok/s, prefill 600 tok/s.' }),
    mode: 'reopen',
  });
  assert.ok(!oldBench.ok);
  assert.ok(oldBench.missing.some((m) => m.includes('0.2.36+')));
});

test('reopen needs a 0.2 version, intake does not', () => {
  const body = bugForm({ 'Strata version': 'Strata 0.1.44' });
  assert.ok(c.checkIssue({ title: '[Engine] x y', body, mode: 'intake' }).ok);
  const r = c.checkIssue({ title: '[Engine] x y', body, mode: 'reopen' });
  assert.ok(!r.ok);
  assert.ok(r.missing.some((m) => m.includes('0.2.36+')));
  // Older 0.2.x versions remain accepted by CURRENT_VERSION_RE.
  assert.ok(c.checkIssue({ title: '[Engine] x y', body: bugForm({ 'Strata version': 'Strata 0.2.28' }), mode: 'reopen' }).ok);
});

test('html comments and placeholders do not count', () => {
  const r = c.checkIssue({ title: '[Engine] x y', body: bugForm({ 'What happened': '<!-- describe -->' }) });
  assert.ok(r.missing.some((m) => m.includes('What happened')));
});

test('feature and question forms (Model / Engine Family optional on feature)', () => {
  const f = '### Area\n\n[GUI]  (the desktop app)\n\n### What do you want to do?\n\nLet me pin a model to the top of the list in the app.';
  assert.ok(c.checkIssue({ title: '[GUI] pin models', body: f, mode: 'reopen' }).ok);
  const fWithFam = '### Area\n\n[Engine]\n\n### Model / Engine Family\n\nNemoChonk-Nano-95B-A7B\n\n### What do you want to do?\n\nExpose per-layer offload stats in status JSON.';
  assert.ok(c.checkIssue({ title: '[Engine] offload stats', body: fWithFam, mode: 'reopen' }).ok);
  assert.ok(!c.checkIssue({ title: '[GUI] pin models', body: '### Area\n\n[GUI]\n\n### What do you want to do?\n\n_No response_' }).ok);
  const q = '### Area\n\n[Other]\n\n### Your question\n\nHow do I move the model folder to another drive?';
  assert.ok(c.checkIssue({ title: '[Other] model folder', body: q }).ok);
});

test('free-form issue', () => {
  const good = 'Strata 0.2.36 on an RTX 3060 12 GB with 32 GB RAM on Linux: the server hangs when I send two requests at once. Expected both to finish.';
  assert.ok(c.checkIssue({ title: '[Engine] hang on two requests', body: good, mode: 'reopen' }).ok);
  assert.ok(!c.checkIssue({ title: '[Engine] hang', body: 'it crashes', mode: 'intake' }).ok);
  const old = good.replace('0.2.36', '0.1.40');
  assert.ok(c.checkIssue({ title: '[Engine] hang', body: old, mode: 'intake' }).ok);
  assert.ok(!c.checkIssue({ title: '[Engine] hang', body: old, mode: 'reopen' }).ok);
  assert.ok(c.checkIssue({ title: '[Other] idea', body: 'It would help if the app remembered my last model between runs, today I pick it again.', labels: ['enhancement'], mode: 'reopen' }).ok);
});

const prBody = (over = {}) => {
  const p = {
    problem: 'Decode stopped on prompts above 8k because the stop check read the wrong length. Now it continues cleanly.',
    related: 'n/a - standalone bug fix',
    scope: 'Touched only engine/src/core; python tools/check_no_ggml.py --sources clean; human-reviewed every line.',
    approach: 'Fix the stop-length calculation without adding new env vars or touching other engines.',
    validation: '**Passed:** `ctest -R decode`, commit abcdef1, RTX 3060 12 GB Ubuntu 24.04, 12 of 12.\n\n**Failed:** none observed\n\n**Not run:** HIP build (no AMD GPU)',
    quality: 'Golden-36 KLD delta 0.0000 vs baseline; greedy and speculative decoding 100% bit-exact.',
    limits: 'Only verified on CUDA 13; HIP and SYCL builds are listed under Not run.',
    ...over,
  };
  return [
    '## Problem and result\n<!-- hint -->\n' + p.problem,
    '## Related discussion\n' + p.related,
    '## Scope and cleanroom\n' + p.scope,
    '## Approach\n' + p.approach,
    '## Validation\n' + p.validation,
    '## Quality and parity\n' + p.quality,
    '## Limits\n' + p.limits,
  ].join('\n\n');
};

test('filled PR passes in intake and reopen modes', () => {
  assert.deepStrictEqual(c.checkPull({ title: '[Engine] fix stop', body: prBody(), mode: 'intake' }).missing, []);
  assert.deepStrictEqual(c.checkPull({ title: '[Engine] fix stop', body: prBody(), mode: 'reopen' }).missing, []);
});

test('PR accepts n/a with a real reason in optional sections and rejects bare n/a or none', () => {
  const docsOk = prBody({
    scope: 'n/a - docs and .github templates only, no engine files touched',
    validation: '**Passed:** `python tools/check --only docs`, commit 498e834, Windows 11, 7 passed.\n\n**Failed:** none observed\n\n**Not run:** GPU builds (docs only)',
    quality: 'n/a - docs only',
    limits: 'n/a - self-contained documentation update',
  });
  assert.deepStrictEqual(c.checkPull({ title: '[Docs] clarify rules', body: docsOk }).missing, []);

  // Also accept colon / parentheses / dash variants with a reason
  const variantsOk = prBody({
    quality: 'N/A: test-only script change',
    limits: 'none - only touches CI scripts',
  });
  assert.deepStrictEqual(c.checkPull({ title: '[Other] update intake test', body: variantsOk }).missing, []);

  // Bare "n/a", bare "none", and empty "n/a -" must fail
  const bareNa = prBody({ quality: 'n/a', limits: 'none', scope: 'n/a -' });
  const r = c.checkPull({ title: '[Docs] bad na', body: bareNa });
  assert.ok(!r.ok);
  assert.ok(r.missing.some((m) => m.includes('Scope and cleanroom')));
  assert.ok(r.missing.some((m) => m.includes('Quality and parity')));
  assert.ok(r.missing.some((m) => m.includes('Limits')));

  // Problem and result cannot be n/a even with a reason
  const naProblem = prBody({ problem: 'n/a - just a quick cleanup patch' });
  const rp = c.checkPull({ title: '[Engine] cleanup', body: naProblem });
  assert.ok(!rp.ok);
  assert.ok(rp.missing.some((m) => m.includes('Problem and result')));
});

test('untouched PR template fails and names every missing required section', () => {
  const tpl = '## Problem and result\n<!-- What triggered -->\n\n## Scope and cleanroom\n\n## Validation\n<!-- cmds -->\n\n**Passed:**\n<!-- x -->\n\n**Failed:**\n\n**Not run:**\n\n## Quality and parity\n\n## Limits\n';
  const r = c.checkPull({ title: '[Engine] fix stop', body: tpl });
  assert.ok(!r.ok);
  assert.ok(r.missing.some((m) => m.includes('Problem and result')));
  assert.ok(r.missing.some((m) => m.includes('Scope and cleanroom')));
  assert.ok(r.missing.some((m) => m.includes('Validation')));
  assert.ok(r.missing.some((m) => m.includes('Quality and parity')));
  assert.ok(r.missing.some((m) => m.includes('Limits')));
});

test('PR: empty body and bad title fail', () => {
  const r = c.checkPull({ title: 'fix', body: null });
  assert.ok(!r.ok);
  assert.ok(r.missing.length >= 6);
});

test('PR rejects free-form AI summary that deleted or replaced the template', () => {
  const aiSummary = [
    '## Summary',
    'This pull request fixes a crash when the context is above 8k because the length was read from the wrong field. Before it aborted, after it continues cleanly across all workloads.',
    '## Test Plan',
    'I built it on CUDA and ran the decode test suite and everything passed with great results.',
  ].join('\n\n');
  const r = c.checkPull({ title: '[Engine] fix crash', body: aiSummary });
  assert.ok(!r.ok);
  assert.ok(r.missing.some((m) => m.includes('Problem and result')));
  assert.ok(r.missing.some((m) => m.includes('Scope and cleanroom')));
  assert.ok(r.missing.some((m) => m.includes('Validation')));
  assert.ok(r.missing.some((m) => m.includes('Quality and parity')));
  assert.ok(r.missing.some((m) => m.includes('Limits')));
});

test('PR validation requires command or revision evidence, and reopen requires revision', () => {
  const vague = prBody({ validation: '**Passed:** I tried it and it worked for me on my machine, looked fine.' });
  const rIntake = c.checkPull({ title: '[Engine] x y', body: vague, mode: 'intake' });
  assert.ok(!rIntake.ok);
  assert.ok(rIntake.missing.some((m) => m.includes('Validation')));

  // Command evidence passes intake, but reopen still requires an explicit revision (commit/main/0.2.x)
  const cmdOnly = prBody({ validation: '**Passed:** `pytest terminal/tests/terminal/test_stop.py` passed 12/12 on Ubuntu 24.04.' });
  assert.ok(c.checkPull({ title: '[Engine] x y', body: cmdOnly, mode: 'intake' }).ok);
  const rReopen = c.checkPull({ title: '[Engine] x y', body: cmdOnly, mode: 'reopen' });
  assert.ok(!rReopen.ok);
  assert.ok(rReopen.missing.some((m) => m.includes('0.2.36+')));
});

test('oversized PR requires a linked issue in Related discussion', () => {
  const noIssue = prBody({ related: 'n/a - no issue opened' });
  // Small PR passes without an issue link
  assert.ok(c.checkPull({ title: '[Engine] small fix', body: noIssue, diffStats: { files: 3, lines: 120 } }).ok);
  // >15 files fails without linked issue
  const tooManyFiles = c.checkPull({ title: '[Engine] big refactor', body: noIssue, diffStats: { files: 16, lines: 200 } });
  assert.ok(!tooManyFiles.ok);
  assert.ok(tooManyFiles.missing.some((m) => m.includes('Large PR') && m.includes('Related discussion')));
  // >600 lines fails without linked issue
  const tooManyLines = c.checkPull({ title: '[Engine] big patch', body: noIssue, diffStats: { files: 4, lines: 601 } });
  assert.ok(!tooManyLines.ok);
  assert.ok(tooManyLines.missing.some((m) => m.includes('Large PR')));
  // Linked via #123 passes
  const withHash = prBody({ related: 'Scope agreed in #412.' });
  assert.ok(c.checkPull({ title: '[Engine] big patch', body: withHash, diffStats: { files: 20, lines: 900 } }).ok);
  // Linked via GitHub issue URL passes
  const withUrl = prBody({ related: 'Approved in https://github.com/Niko1221/Strata/issues/412' });
  assert.ok(c.checkPull({ title: '[Engine] big patch', body: withUrl, diffStats: { files: 20, lines: 900 } }).ok);
});

test('messages', () => {
  const m = c.intakeComment(false, ['a', 'b']);
  assert.ok(m.includes('- [ ] a') && m.includes('/reopen') && m.includes('CONTRIBUTING.md'));
  assert.ok(c.staleComment(true).includes('/reopen'));
});

// handlers with a fake GitHub client
function fake(calls, extra = {}) {
  const rest = {
    issues: {
      getLabel: async () => ({}),
      createLabel: async (a) => calls.push(['createLabel', a.name]),
      addLabels: async (a) => calls.push(['addLabels', a.labels]),
      removeLabel: async (a) => calls.push(['removeLabel', a.name]),
      createComment: async (a) => calls.push(['comment', a.body]),
      update: async (a) => calls.push(['update', a.state]),
      get: async () => ({ data: extra.live }),
      listEvents: async () => {},
      listForRepo: async () => {},
    },
    pulls: { get: async () => ({ data: { mergeable_state: 'clean', ...(extra.pr || {}) } }) },
  };
  return { rest, paginate: async (fn) => (fn === rest.issues.listEvents ? (extra.events || []) : (extra.items || [])) };
}
const core = { info() {} };
const repo = { owner: 'o', repo: 'r' };

test('intake labels and comments once', async () => {
  const calls = [];
  const item = { number: 1, title: 'bad', body: '', labels: [], user: { type: 'User' }, author_association: 'NONE' };
  await bot.intake({ github: fake(calls), context: { repo, payload: { action: 'opened', issue: item } }, core });
  assert.deepStrictEqual(calls.map((c) => c[0]), ['addLabels', 'comment']);
  calls.length = 0;
  item.labels = [{ name: 'needs-format' }];
  await bot.intake({ github: fake(calls), context: { repo, payload: { action: 'edited', issue: item } }, core });
  assert.deepStrictEqual(calls, []);
});

test('intake flags oversized PR without linked issue and clears when issue is linked', async () => {
  const calls = [];
  const pr = {
    number: 9,
    title: '[Engine] wide change',
    body: prBody({ related: 'n/a - standalone' }),
    labels: [],
    user: { type: 'User' },
    author_association: 'NONE',
    changed_files: 18,
    additions: 500,
    deletions: 250,
  };
  await bot.intake({ github: fake(calls), context: { repo, payload: { action: 'opened', pull_request: pr } }, core });
  assert.deepStrictEqual(calls.map((x) => x[0]), ['addLabels', 'comment']);
  assert.ok(calls[1][1].includes('Large PR'));

  calls.length = 0;
  pr.labels = [{ name: 'needs-format' }];
  pr.body = prBody({ related: 'Scope agreed in #900' });
  await bot.intake({ github: fake(calls), context: { repo, payload: { action: 'edited', pull_request: pr } }, core });
  assert.deepStrictEqual(calls.map((x) => x[0]), ['removeLabel', 'comment']);
});

test('intake clears the label when edited into shape', async () => {
  const calls = [];
  const item = { number: 1, title: '[Engine] x y', body: bugForm(), labels: [{ name: 'needs-format' }], user: { type: 'User' } };
  await bot.intake({ github: fake(calls), context: { repo, payload: { action: 'edited', issue: item } }, core });
  assert.deepStrictEqual(calls.map((c) => c[0]), ['removeLabel', 'comment']);
});

test('reopen: ignores strangers, reopens the author when it passes', async () => {
  const issue = { number: 5, state: 'closed', user: { login: 'amy' }, labels: [] };
  let calls = [];
  const comment = { body: '/reopen', user: { login: 'bob', type: 'User' }, author_association: 'NONE' };
  await bot.reopen({ github: fake(calls), context: { repo, payload: { issue, comment } }, core });
  assert.deepStrictEqual(calls, []);

  const live = { number: 5, title: '[Engine] x y', body: bugForm(), labels: [] };
  comment.user.login = 'amy';
  await bot.reopen({ github: fake(calls, { live }), context: { repo, payload: { issue, comment } }, core });
  assert.deepStrictEqual(calls.map((c) => c[0]), ['update', 'removeLabel', 'comment']);
  assert.strictEqual(calls[0][1], 'open');

  calls = [];
  live.title = 'no prefix';
  await bot.reopen({ github: fake(calls, { live }), context: { repo, payload: { issue, comment } }, core });
  assert.deepStrictEqual(calls.map((c) => c[0]), ['comment']);
  assert.ok(calls[0][1].includes('Not reopened'));
});

test('sweep closes only old flagged items', async () => {
  const calls = [];
  const old = new Date(Date.now() - 6 * 86400000).toISOString();
  const fresh = new Date(Date.now() - 1 * 86400000).toISOString();
  const mk = (n, created) => ({ number: n, title: 'bad', body: '', labels: [{ name: 'needs-format' }], created_at: created });
  const gh = fake(calls, { items: [mk(1, old), mk(2, fresh)] });
  await bot.sweep({ github: gh, context: { repo }, core });
  assert.deepStrictEqual(calls.map((c) => c[0]), ['comment', 'update']);
});

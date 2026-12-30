// The owner's rule for the Models page card of Qwen4-35B-A3B: Conversation context, Drafting and Computer use, plus Loop (2 steps) with its info popover, and no explanatory paragraphs
// (no "Memory plan", no fit note, no tier note, no draft-layer sentence).  Q4-UD reported the Memory-plan paragraph again on int-0227 before the hotfix GUI commits (887b5f65ff, 3c38880af4) were merged;
// this pins the card so it cannot come back: Qwen4Plan renders the Loop select only, and every paragraph the card can show is excluded for Qwen4 (or belongs to another family).
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';

const root = join(import.meta.dirname, '..');
// A Windows checkout may be CRLF (core.autocrlf): functionSource below looks for the LF-only end of a function, so read the file with LF.
const card = readFileSync(join(root, 'src/components/NativeModels.tsx'), 'utf8').replace(/\r\n/g, '\n');

function functionSource(name) {
  const start = card.indexOf(`function ${name}(`);
  assert.ok(start >= 0, `${name} is in NativeModels.tsx`);
  const end = card.indexOf('\n}\n', start);
  return card.slice(start, end + 3);
}

// 12-15 (the coordinator): the word table's explanation is on the page, not only in a tooltip: with Full precision chosen its one line (and the PC disk line) sits under the select, as the
// Context memory select's hint does.  It is the select's own description, not a card paragraph: shown only for that choice.
test('Qwen4Plan renders the Loop select with its info popover, the word table select where a build offers it, and nothing else', () => {
  const plan = functionSource('Qwen4Plan');
  assert.match(plan, /tr\("Loop \(2 steps\)"\)\}<LoopInfo\/>/);
  assert.equal((plan.match(/<Select /g) ?? []).length, 2, 'two selects: Loop, and the word table (0.2.32: the kquants builds and GSQ-RCO-IQ3_S, only when Control lists ple_options)');
  assert.match(plan, /pleOptions\.length \?/, 'the word table select only for a build that offers the choice');
  assert.equal((plan.match(/<small /g) ?? []).length, 1, 'one description: the chosen word table\'s');
  assert.match(plan, /picked && picked\.id !== 'default' && q4\.ple_hint \? <small className="muted native-ple-hint">/, 'only with Full precision chosen');
  for (const forbidden of [/<p[ >]/, /native-spill-note/, /Memory plan/i, /notes/, /Drafting/, /Context memory/, /className="small/, /Icon /, /mtp/i, /kv/i]) {
    assert.doesNotMatch(plan, forbidden, String(forbidden));
  }
});

test('every paragraph of the card is kept away from a Qwen4 selection (or is another family\'s)', () => {
  const lines = card.split('\n').filter(l => /native-spill-note|native-commit-note/.test(l));
  assert.ok(lines.length >= 4, 'the card still has its paragraphs for the other families');
  for (const line of lines) {
    const ok = /!isQ4Selected|!isHy4Selected/.test(line) || /selectedSize\?\.hy4/.test(line) || /native-commit-note/.test(line);
    assert.ok(ok, `a paragraph that a Qwen4 card could show: ${line.trim().slice(0, 140)}`);
  }
});

test('the Qwen4 plan and its strings are not in the card any more', () => {
  assert.doesNotMatch(card, /q4\.notes|q4\.mode === 'short'|installedMtp|mtpPaused/);
  const terminal = readFileSync(join(root, '../../terminal/strata_cli/launch/settings.py'), 'utf8');
  assert.doesNotMatch(terminal, /short = mode == "drive"/, 'the launch screen has no short-memory line for the GGUF builds');
});

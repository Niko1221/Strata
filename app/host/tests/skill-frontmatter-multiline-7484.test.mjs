/**
 * #7484: a SKILL.md whose front matter writes `description` over several lines (a plain continuation, a folded `>` or a literal `|` block)
 * reached the agent's catalogue cut at the first line. `parseSkillFile` read only the text after the colon, so the routing words
 * ("Activate when ...") on the continuation lines were lost before the app wrote its copy of the skill.
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { parseSkillFile } from '../server/skill-files.mjs';

test('a plain description that wraps onto indented lines is read whole', () => {
  const text = [
    '---',
    'name: demo-skill',
    'display-name: Demo Skill',
    'description: First half of a description long enough to wrap onto a second',
    '  line in the file. Activate when the user asks about demo.',
    '---',
    '',
    'Body text.',
    '',
  ].join('\n');
  const parsed = parseSkillFile(text);
  assert.equal(parsed.description, 'First half of a description long enough to wrap onto a second line in the file. Activate when the user asks about demo.');
  assert.equal(parsed.body, 'Body text.');
});

test('a folded (>) description block is read whole, lines joined with spaces', () => {
  const text = '---\nname: folded\ndescription: >\n  Diagnose pipeline failures.\n  Activate when the user asks about ComfyUI.\n---\n\nBody.\n';
  assert.equal(parseSkillFile(text).description, 'Diagnose pipeline failures. Activate when the user asks about ComfyUI.');
});

test('a literal (|) description block keeps its line breaks', () => {
  const text = '---\nname: literal\ndescription: |\n  first line\n  second line\n---\n\nBody.\n';
  assert.equal(parseSkillFile(text).description, 'first line\nsecond line');
});

test('a single-line description is unchanged', () => {
  const text = '---\nname: one\ndescription: Just one line. Activate when asked.\n---\n\nBody.\n';
  assert.equal(parseSkillFile(text).description, 'Just one line. Activate when asked.');
});

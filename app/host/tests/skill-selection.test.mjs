/** The app is localised: a German prompt must not reach a skill through its articles alone. */
import test from 'node:test';
import assert from 'node:assert/strict';
import { selectSkills } from '../server/skill-selection.mjs';

const skills = [
  { id: 'check', name: 'Strata check', enabled: true, description: 'Strata-Prüfungen laufen lassen; Gate vor dem Merge.', triggers: ['check laufen', 'ganzen gate'], body: 'Run the gate.' },
  { id: 'grill', name: 'Plan grill', enabled: true, description: 'Vor dem Bauen so lange fragen, bis jeder Zweig des Plans entschieden ist, dann Glossar und ADRs festhalten.', triggers: ['löchere mich', 'hinterfrage den plan'], body: 'Interview.' },
  { id: 'review', name: 'Review', enabled: true, description: 'Two-axis review of a change since a fixed point.', triggers: ['review this'], body: 'Review.' },
];

test('a German request picks the skill it names, not one that shares its articles', () => {
  assert.deepEqual(selectSkills(skills, 'Bitte den check laufen lassen und sagen, ob das grün ist', 'w').map(s => s.id), ['check']);
});

test('a German request does not pick a second skill on its articles alone', () => {
  // Before the German stopwords this picked "Plan grill" as well: den, vor and dem were features.
  assert.deepEqual(selectSkills(skills, 'Starte den ganzen Gate vor dem Merge', 'w').map(s => s.id), ['check']);
});

test('German function words alone do not pick a skill', () => {
  assert.deepEqual(selectSkills(skills, 'Das ist den und vor dem so', 'w').map(s => s.id), []);
});

test('English selection is unchanged', () => {
  assert.deepEqual(selectSkills(skills, 'please review this function', 'w').map(s => s.id), ['review']);
});

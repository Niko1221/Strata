const STOPWORDS = new Set([
  'the', 'and', 'for', 'with', 'this', 'that', 'from', 'into', 'over', 'after', 'before',
  'what', 'when', 'where', 'which', 'would', 'could', 'should', 'have', 'has', 'had',
  'please', 'thanks', 'now', 'just', 'only', 'also', 'again', 'some', 'more', 'make',
  'give', 'tell', 'show', 'look', 'check', 'plain', 'question', 'hello', 'there', 'about',
  'file', 'files', 'code', 'using', 'used', 'need', 'want', 'like',
]);

const INTENT_SYNONYMS = [
  ['review', 'audit', 'inspect', 'correctness', 'defect', 'defects', 'bug', 'bugs', 'leak', 'leaks', 'boundary'],
  ['readme', 'documentation', 'docstring', 'docstrings', 'changelog', 'guide'],
  ['commit', 'commits', 'git', 'conventional'],
  ['refactor', 'cleanup', 'simplify', 'restructure', 'modularize'],
  ['test', 'tests', 'testing', 'spec', 'fuzz', 'invariant', 'invariants', 'coverage'],
];

const INTENT_MAP = new Map();
INTENT_SYNONYMS.forEach((group, idx) => {
  for (const w of group) INTENT_MAP.set(w, `intent:${idx}`);
});

function stemToken(w) {
  if (w.length <= 4) return w;
  return w.replace(/(?:ing|tion|sion|ment|ness)$/u, '').replace(/(?:ies)$/u, 'y').replace(/(?:es|ed|s)$/u, '');
}

function contentFeatures(text) {
  const words = (String(text ?? '').toLowerCase().match(/[\p{L}\p{N}_]{3,}/gu) ?? [])
    .filter(w => !STOPWORDS.has(w));
  const features = new Set();
  for (const w of words) {
    const stem = stemToken(w);
    if (!STOPWORDS.has(stem)) features.add(`s:${stem}`);
    const intent = INTENT_MAP.get(w) ?? INTENT_MAP.get(stem);
    if (intent) features.add(intent);
  }
  return { wordCount: words.length, features };
}

function matchesSkillSemantically(skill, msgInfo) {
  if (msgInfo.wordCount < 4 || msgInfo.features.size < 2) return false;
  const skillText = [skill.name ?? '', skill.description ?? '', ...(Array.isArray(skill.triggers) ? skill.triggers : [])].join(' ');
  const skillInfo = contentFeatures(skillText);
  if (!skillInfo.features.size) return false;
  let overlap = 0;
  let hasIntentMatch = false;
  for (const feat of msgInfo.features) {
    if (skillInfo.features.has(feat)) {
      overlap++;
      if (feat.startsWith('intent:')) hasIntentMatch = true;
    }
  }
  return overlap >= 3 || (hasIntentMatch && overlap >= 2);
}

/** The phrase as words of its own: "commit" is not in "committee". Only a letter or digit at an edge of the phrase needs a border (scripts without spaces have none). */
function hasPhrase(text, phrase) {
  const edge = c => /[a-z0-9]/.test(c ?? '');
  for (let at = text.indexOf(phrase); at >= 0; at = text.indexOf(phrase, at + 1)) {
    if (!(edge(phrase[0]) && edge(text[at - 1])) && !(edge(phrase.at(-1)) && edge(text[at + phrase.length]) && !/^e?s(?![a-z0-9])/.test(text.slice(at + phrase.length)))) return true;
  }
  return false;
}

/** Match enabled instructions within their saved workspace scope (exact trigger substring first, then deterministic semantic+lexical overlap). */
export function selectSkills(skills, message, workspaceId) {
  const text = String(message ?? '').toLowerCase();
  const msgInfo = contentFeatures(text);
  return skills.filter(skill => {
    if (!skill.enabled || skill.manualOnly || (skill.onlyIn && skill.onlyIn !== workspaceId)) return false;
    if (typeof skill.body !== 'string' || !skill.body.trim()) return false;
    const exactTrigger = skill.triggers?.some(trigger => trigger && hasPhrase(text, String(trigger).toLowerCase()));
    if (exactTrigger) return true;
    return matchesSkillSemantically(skill, msgInfo);
  });
}

export function skillInstructions(skills) {
  return skills.map(skill => `Skill: ${skill.name}\n${skill.body.trim()}`).join('\n\n');
}

/**
 * Skills are chosen by the words of the message, so they must not sit in the system prompt: that is the head of every prompt, and a head that
 * changes with the message makes the engine read the whole conversation again (#6781, #6789). They go at the end of the user message they were
 * chosen for. The choice is a pure function of that message's text, so `historyWithSkills` gives every earlier user message of the history the
 * same block it had when it was the newest one: each request's prompt then starts with the previous request's, byte for byte.
 */
export function withSkills(skills, message, workspaceId) {
  if (typeof message !== 'string') return message;
  const block = skillInstructions(selectSkills(skills, message, workspaceId));
  return block ? `${message}\n\n[Instructions for this message]\n${block}` : message;
}

export function historyWithSkills(skills, history, workspaceId) {
  if (!Array.isArray(history) || !skills?.length) return history;
  return history.map(m => (m && m.role === 'user' && typeof m.content === 'string' ? { ...m, content: withSkills(skills, m.content, workspaceId) } : m));
}

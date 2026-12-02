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

/** Match enabled instructions within their saved workspace scope. */

/** Cap for skills with empty triggers (always-on). Keeps the system prompt bounded. */
export const ALWAYS_ON_SKILL_CAP = 5;

function triggerList(skill) {
  return (Array.isArray(skill.triggers) ? skill.triggers : [])
    .map(t => String(t ?? '').trim().toLowerCase())
    .filter(Boolean);
}

function matchesMessage(skill, text) {
  const triggers = triggerList(skill);
  if (triggers.some(trigger => text.includes(trigger))) return 'trigger';
  const name = String(skill.name ?? '').trim().toLowerCase();
  if (name && text.includes(name)) return 'name';
  return null;
}

/**
 * Select skills for a turn.
 * - Enabled + workspace scope required.
 * - Trigger phrase or skill name in the message → include.
 * - Empty trigger list → always-on (capped), so people do not have to memorize phrases.
 */
export function selectSkills(skills, message, workspaceId, { includeAlwaysOn = true } = {}) {
  const text = String(message ?? '').toLowerCase();
  const msgInfo = contentFeatures(text);
  const scoped = (skills ?? []).filter(skill => skill.enabled
    && (!skill.onlyIn || skill.onlyIn === workspaceId)
    && typeof skill.body === 'string' && skill.body.trim());

  const hit = [];
  const always = [];
  for (const skill of scoped) {
    const how = matchesMessage(skill, text) || matchesSkillSemantically(skill, msgInfo);
    if (how) hit.push(skill);
    else if (includeAlwaysOn && triggerList(skill).length === 0) always.push(skill);
  }

  const out = [...hit];
  for (const skill of always) {
    if (out.length >= ALWAYS_ON_SKILL_CAP) break;
    if (!out.includes(skill)) out.push(skill);
  }
  return out;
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

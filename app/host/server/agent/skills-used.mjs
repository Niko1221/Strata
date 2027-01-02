/**
 * Which saved skills an answer used, for the line under the answer ("Used 2 skills: Weekly report, Brand voice").
 *
 * The agent loads a skill with its `skill` tool (the name is the folder name the app wrote, see skill-files.mjs), the person with a slash word. Each skill that was loaded
 * successfully during the turn is reported once, in a `skills-used` frame that carries the whole list so far (the page replaces its copy), with the
 * name the person gave it and its one-line description from the skill's own file. A skill the app does not know by file (a folder the agent
 * found elsewhere) is named from its folder name. Pure apart from reading `<dir>/<name>/SKILL.md`.
 */
import { readFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { parseSkillFile } from '../skill-files.mjs';
import { resultText } from './events.mjs';

/** "weekly-report" -> "Weekly report" */
export const skillLabel = slug => {
  const text = String(slug ?? '').replace(/[-_]+/g, ' ').trim();
  return text ? text[0].toUpperCase() + text.slice(1) : '';
};

/** A function from the skill's folder name to `{ name, description }`, read from the app's skills folder. */
export function skillInfoFrom(dir) {
  return (slug, result = '') => {
    // The result names the folder the text came from: a project may bring a skill with the name of one in the app.
    const base = /^Base directory for this skill: (.+)$/m.exec(String(result))?.[1]?.trim().replaceAll('&lt;', '<').replaceAll('&gt;', '>').replaceAll('&amp;', '&');   // as escapeText of dsh-skill wrote it
    const elsewhere = Boolean(base && dir && resolve(dirname(base)).toLowerCase() !== resolve(dir).toLowerCase());
    const safe = /^[A-Za-z0-9][A-Za-z0-9._-]{0,80}$/.test(String(slug)) ? String(slug) : null;
    let parsed = null;
    if (safe && dir) { try { parsed = parseSkillFile(readFileSync(elsewhere ? join(base, 'SKILL.md') : join(dir, safe, 'SKILL.md'), 'utf8')); } catch { /* not a file of ours */ } }
    const name = (parsed?.title || skillLabel(slug)).slice(0, 80);
    // the app writes "<name>. <description>" into the file so the agent's catalog names the skill: the line shows only the description
    let description = String(parsed?.description ?? '').replace(/\s+/g, ' ').trim();
    if (description.toLowerCase().startsWith(`${name.toLowerCase()}. `)) description = description.slice(name.length + 2);
    return { name, description: description.slice(0, 200), ...(elsewhere ? { from: base } : {}) };
  };
}

export class SkillsUsed {
  constructor({ emit, info = slug => ({ name: skillLabel(slug), description: '' }) }) { this.emit = emit; this.info = info; this.used = new Map(); }
  /** A tool card frame (every state change). Counts a `skill` call once, when it has worked. */
  card(tool) {
    if (!tool || tool.name !== 'skill' || tool.state !== 'done') return;
    this.#loaded(String(tool.args?.name ?? tool.args?.skill ?? '').trim(), tool.result);
  }
  /** A session event. A skill the person named with a slash word (/weekly-report) is loaded by the Harness itself: a message with its text, no tool call. */
  event({ type, data }) {
    if (type === 'user/message' && data?.source?.kind === 'skill-invocation') this.#loaded(String(data.source.name ?? ''), resultText(data));
  }
  /** The whole list so far as the frame a page gets, or nothing: also for a page that comes back later. */
  frames() { return this.used.size ? [{ type: 'skills-used', skills: [...this.used.values()] }] : []; }
  #loaded(slug, text) {
    if (!slug || this.used.has(slug)) return;
    this.used.set(slug, this.info(slug, text));
    this.emit(this.frames()[0]);
  }
}

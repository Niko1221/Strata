/** Which app skills a chat gets, decided by the folder its session was made in, instead of by rewriting the one folder all chats share. */
import { resolve, sep } from 'node:path';
export const name = 'strata-skills';
export const inject = ['skills'];
const form = p => { const s = resolve(p); return process.platform === 'win32' ? s.toLowerCase() : s; };
const inside = (path, root) => { const at = form(path), top = form(root); return at === top || at.startsWith(top.endsWith(sep) ? top : top + sep); };
/** `strata-only-in`: the folder of the skill's project. `strata-not-in`: other projects that lie inside that folder.
 * `strata-also-in`: folders elsewhere that chats of the project chose to work in. */
export function inScope(candidate, cwd) {
  const only = candidate.metadata?.['strata-only-in'];
  if (typeof only !== 'string' || !only) return true;
  const list = key => { try { return JSON.parse(candidate.metadata[key] ?? '[]'); } catch { return []; } };
  if (!cwd) return false;
  return (inside(cwd, only) && !list('strata-not-in').some(root => inside(cwd, root))) || list('strata-also-in').some(root => form(root) === form(cwd));
}
export function apply(ctx) {
  const skills = ctx.skills[Symbol.for('cordis.original')] ?? ctx.skills;
  const original = skills.listLayerCandidates;
  if (typeof original !== 'function') throw new Error('strata-skills: the skill registry changed');
  skills.listLayerCandidates = async function (layer, options) {
    const result = await original.call(this, layer, options);
    // The session's own folder, not the current one: the model can move that with working_directory. (The registry caches per agent.)
    const cwd = options.scope?.session?.header?.cwd ?? options.cwd;
    const entries = result.entries.filter(e => inScope(e.candidate, cwd));
    // A skill switched off in the app must not hide one of the same name from another folder.
    return { ...result, entries: entries.filter(e => e.candidate.invocation?.modelInvocable !== false || e.candidate.invocation?.userInvocable !== false) };
  };
}

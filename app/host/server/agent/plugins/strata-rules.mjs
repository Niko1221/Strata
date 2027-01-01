/** The person's own rules inside Strata's prompt, so that big project files cannot push them out. A section of our own would be dropped (strata-context keeps the persona and the tool servers). */
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { retryLocked } from '../../atomic-file.mjs';
import { currentRoute } from './strata-models.mjs';
export const name = 'strata-rules';
export const inject = ['systemPrompt'];

const LEAST = 6000;
/** The rules as a model with this window (tokens) reads them: at most an eighth of it (4 bytes a token), never less than 6,000 characters, cut at a line end. */
export function fitRules(text, window) {
  const most = window > 0 ? Math.floor(window / 2) : Infinity;
  if (text.length <= LEAST || Buffer.byteLength(text) <= most) return { text, cut: false };
  const head = text.slice(0, Math.max(LEAST, Buffer.from(text).subarray(0, most).toString('utf8').replace(/\uFFFD+$/, '').length));
  const line = head.lastIndexOf('\n');
  return { text: head.slice(0, line > head.length / 2 ? line : head.length).trimEnd(), cut: true };
}

export function apply(ctx) {
  const [file, old] = ['person-rules.md', 'AGENTS.md'].map(name => join(process.env.DSH_HOME ?? '', name));
  const block = text => text && `\n\nThe person you are helping set these rules for every answer:\n${text}`;
  let last;
  /** Held by another program: the rules as last read. Never read yet: the turn ends with the reason. An answer without the rules would break them unseen. */
  function read() {
    const held = () => new Error('Another program is using the file with your rules. Wait a moment, then try again.');
    try { return last = retryLocked(() => readFileSync(file, 'utf8'), last === undefined ? 3000 : 0).replace(/^\uFEFF/, '').trim(); }
    catch (e) { if (e.code !== 'ENOENT') { if (last === undefined) throw held(); return last; } }
    // Rules of 0.2.1 that could not be moved at the start: the Harness reads them itself, right after this, and leaves a held file out without a word.
    try { retryLocked(() => readFileSync(old), 3000); } catch (e) { if (e.code !== 'ENOENT') throw held(); }
    return last = '';
  }
  ctx.systemPrompt.variable('person_rules', () => block(read()));
  // Only here the window can be asked for: a variable is read at once.
  ctx.on('system-prompt/assemble', async (assembly, context, next) => {
    const done = await next(), all = done.variables?.person_rules ? read() : '';
    if (all.length <= LEAST) return done;
    const route = currentRoute(context?.agent);
    const window = (await ctx.get('llm')?.resolveModelInfo(route?.provider, route?.model).catch(() => null))?.context?.contextWindow;
    const { text, cut } = fitRules(all, window);
    return cut ? { ...done, variables: { ...done.variables, person_rules: block(`${text}\n[Shortened for this model: ${text.length} of ${all.length} characters. The rest stands in ${file}. Read it there before work it could be about.]`) } } : done;
  });
}

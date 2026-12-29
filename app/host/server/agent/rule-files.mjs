/**
 * Are the files that hold the permission rules still the ones that were built? The release writes SHA256SUMS beside the host folder; a source
 * copy has none and is not checked. An alarm, not a lock: a Bypass run may change these files, and one that also changes the list is not noticed.
 */
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';

const ROOT = new URL('../../../', import.meta.url);
/** Read once, when the host starts: a run cannot swap the list under a running host. */
const built = (() => { try { return [...readFileSync(new URL('SHA256SUMS', ROOT), 'utf8').matchAll(/^([0-9a-f]{64})  (host\/server\/(?:agent\/.+\.mjs|index\.mjs|request-guard\.mjs))$/gm)]; } catch { return []; } })();

/** `changed`: the rule files that differ from the built ones or are gone. `unread`: the ones that could not be read, also not within `waitMs` (a virus scanner or a backup holds a file for a moment). */
export async function checkRuleFiles(waitMs = 2000) {
  const changed = [], unread = [], until = Date.now() + waitMs;
  for (const [, hash, name] of built) for (;;) {
    try { if (createHash('sha256').update(readFileSync(new URL(name, ROOT))).digest('hex') !== hash) changed.push(name); break; }
    catch (e) {
      if (e.code === 'ENOENT') { changed.push(name); break; }
      if (Date.now() >= until) { unread.push(name); break; }
      await new Promise(r => setTimeout(r, 200));
    }
  }
  return { changed, unread };
}

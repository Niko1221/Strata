/** Used only by the standalone desktop recovery command, outside a running
 * App Host. Keep the existing chat owner lock until the helper exits. */
import { DatabaseSync } from 'node:sqlite';
import { existsSync, lstatSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { homedir } from 'node:os';
import { fileURLToPath } from 'node:url';
import { isDeepStrictEqual } from 'node:util';
import { lockProfile, exceptions } from './chat-migration.mjs';
import { createControl } from './control-runtime.mjs';
import { recoveryEngines, recoveryRecord, transfersBusy } from './update-review.mjs';

export async function inspectRecovery({ data, current, previous, control }) {
  const home = join(data, 'history');
  const owner = lockProfile(home);
  try {
    const set = JSON.parse(readFileSync(recoveryRecord(data, 'app', current), 'utf8'));
    if (set.schema !== 1 || set.chatSchema !== 1 || set.component !== 'app' || set.target !== current || set.app !== previous)
      throw new Error('No matching recovery record.');
    if (existsSync(join(home, 'copying')) || readFileSync(join(home, 'active'), 'utf8').trim() !== 'sqlite')
      throw new Error('The library is migrating or uses a different format.');
    const excluded = exceptions(join(home, 'chats'));
    if (excluded.newer.length || excluded.damaged.length) throw new Error('Some chats need recovery first.');
    const dbPath = join(home, 'library.sqlite');
    if (!lstatSync(dbPath).isFile()) throw new Error('Missing chat database.');
    const db = new DatabaseSync(dbPath, { readOnly: true });
    try {
      if (db.prepare('PRAGMA application_id').get().application_id !== 1398035009 ||
          db.prepare('PRAGMA user_version').get().user_version !== set.chatSchema ||
          db.prepare('PRAGMA quick_check').get().quick_check !== 'ok') throw new Error('Incompatible chat database.');
    } finally { db.close(); }
    const listing = await control.engines();
    const downloads = await control.downloadsList();
    const selections = recoveryEngines(listing);
    if (!downloads || transfersBusy(downloads) || listing.serving || listing.policy_version !== 1 || !control.version || control.version !== set.control ||
        !isDeepStrictEqual(JSON.parse(JSON.stringify(selections)), set.engines) ||
        selections.some(g => g.packages.some(p => (p.active || p.pinned) && !p.identity)))
      throw new Error('Control, pins or engine packages changed, or work is active.');
    return owner;
  } catch (e) { owner.close(); throw e; }
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  try {
    const data = join(process.env.STRATA_HOME || join(homedir(), '.strata'), 'data');
    const lock = await inspectRecovery({ data, current: process.argv[2], previous: process.argv[3], control: createControl() });
    process.stdout.write('ready\n');
    process.stdin.resume();
    process.stdin.once('end', () => lock.close());
  } catch { process.exitCode = 1; }
}

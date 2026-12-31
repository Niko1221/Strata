#!/usr/bin/env node
/** Explicit, offline conversion. Never infer the profile from HOME or launch a model. */
import { existsSync } from 'node:fs';
import { isAbsolute } from 'node:path';
import { parseArgs } from 'node:util';
import { inspectLibrary } from '../server/chat-migration.mjs';
import { libraryPaths, openChatStore } from '../server/chat-library.mjs';

const { values, positionals } = parseArgs({
  allowPositionals: true, options: { 'data-dir': { type: 'string' } },
});
const dir = values['data-dir'];
const [target] = positionals;
if (!dir || !isAbsolute(dir) || positionals.length !== 1 || !['check', 'sqlite', 'rollback'].includes(target)) {
  console.error('Usage: node scripts/chat-storage.mjs check|sqlite|rollback --data-dir /absolute/path/to/Strata/data');
  process.exitCode = 2;
} else if (target === 'check') {
  try { console.log(JSON.stringify(inspectLibrary(libraryPaths(dir)), null, 2)); }
  catch (e) { console.error(e.message); process.exitCode = 1; }
} else {
  let store;
  try {
    const { legacy, mode } = libraryPaths(dir);
    if (!existsSync(mode) && (target !== 'sqlite' || !existsSync(legacy))) {
      throw new Error('No matching chat library was found. Check the data folder.');
    }
    store = await openChatStore({ dir, target });
    const { chats, damaged, newer, conflicts } = store.list();
    console.log(JSON.stringify({ storage: store.incremental ? 'sqlite' : 'rollback', conversations: chats.length,
      conflicts: conflicts.length, damaged: damaged.length, newer: newer.length }));
  } catch (e) {
    console.error(e.message);
    process.exitCode = 1;
  } finally { await store?.close(); }
}

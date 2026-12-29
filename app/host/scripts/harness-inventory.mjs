#!/usr/bin/env node
// Run against an offline profile. No migration, deletion, or transcript reads.
// Count folder names only. A matching name is never permission to remove it.
import { DatabaseSync } from 'node:sqlite';
import { lstatSync, readdirSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

export function inventory(agentDir, includeIds = false) {
  function stat(path) {
    try { return lstatSync(path); }
    catch (e) { if (e.code === 'ENOENT') return null; throw e; }
  }
  function dir(path) {
    const s = stat(path);
    if (s && !s.isDirectory()) throw Error('A profile directory is linked or invalid.');
    return !!s;
  }
  if (!dir(agentDir)) throw Error('Supply an existing agent directory from an offline profile.');
  const result = {
    ownership: 'unavailable', states: {}, folders: 0, matched: 0, unmapped: 0,
    duplicates: 0, skippedLinks: 0, pendingRemoval: 0, missingFolders: null,
  };
  if (includeIds) result.records = [];
  const owners = new Map(), seen = new Set();
  const file = join(agentDir, 'session-ownership.sqlite');
  const dbStat = stat(file);
  if (dbStat) {
    if (!dbStat.isFile() || dbStat.nlink !== 1) throw Error('Invalid ownership database.');
    const db = new DatabaseSync(file, { readOnly: true });
    try {
      db.exec('PRAGMA trusted_schema=OFF; PRAGMA query_only=ON; BEGIN');
      if (db.prepare('PRAGMA user_version').get().user_version !== 1 ||
          db.prepare('PRAGMA quick_check(1)').get().quick_check !== 'ok') throw Error('Cannot verify the ownership database.');
      for (const row of db.prepare('SELECT sessionId,chatId,state,generation FROM sessions').iterate()) {
        if (!['active', 'retired', 'creating', 'child'].includes(row.state)) throw Error('Unknown session state.');
        owners.set(row.sessionId, row);
        result.states[row.state] = (result.states[row.state] ?? 0) + 1;
      }
      result.ownership = 'indexed';
    } finally { db.close(); }
  }
  function folders(parent, visit) {
    if (!dir(parent)) return;
    for (const entry of readdirSync(parent, { withFileTypes: true })) {
      if (entry.isSymbolicLink()) { result.skippedLinks++; continue; }
      if (entry.isDirectory()) visit(entry.name);
    }
  }
  function record(id, staging) {
    result.folders++;
    if (staging) result.pendingRemoval++;
    if (seen.has(id)) result.duplicates++;
    seen.add(id);
    const owner = owners.get(id);
    if (owner) result.matched++;
    else result.unmapped++;
    if (includeIds) result.records.push({ ...(owner ?? {sessionId: id}), staging });
  }
  const home = join(agentDir, 'home');
  if (dir(home)) {
    const sessions = join(home, 'sessions');
    folders(sessions, project => folders(join(sessions, project), id => record(id, false)));
    folders(join(home, 'strata-pending-removal'), id => record(id, true));
  }
  if (result.ownership === 'indexed') {
    result.missingFolders = 0;
    for (const row of owners.values()) if (!seen.has(row.sessionId)) {
      result.missingFolders++;
      if (includeIds) result.records.push({ ...row, missing: true });
    }
  }
  return result;
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const [, , folder, ...flags] = process.argv;
  if (!folder || folder.startsWith('-') || flags.some(flag => flag !== '--ids')) {
    console.error('Usage: node scripts/harness-inventory.mjs <offline-agent-directory> [--ids]');
    process.exitCode = 2;
  } else {
    try { console.log(JSON.stringify(inventory(resolve(folder), flags.includes('--ids')), null, 2)); }
    catch { console.error('Could not inspect this profile. Close Strata and check the folder and database.'); process.exitCode = 1; }
  }
}

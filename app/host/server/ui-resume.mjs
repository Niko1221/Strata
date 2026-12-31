import { ChatStoreError, validChatId } from './chat-store.mjs';

const WEEK = 7 * 86400_000;
const DRAFT = 'strata.chat-draft.';
const FILES = 'strata.unsent-files.';

function valid(key, value) {
  if (typeof key !== 'string' || typeof value !== 'string') return false;
  if (key === 'location') return value === '' || validChatId(value);
  if (key.startsWith(FILES)) return validChatId(key.slice(FILES.length)) && /^(?:[1-9]\d{0,3})?$/.test(value);
  return key.startsWith(DRAFT) && validChatId(key.slice(DRAFT.length)) && value.length <= 65_536;
}

// Small auxiliary table in the profile's existing WAL. It never enters message
// history, search, agent inputs, or exports. Only the storage worker writes it.
export function openResumeJournal(db) {
  if (!db) throw new ChatStoreError('Draft recovery needs the current library.', 409, 'legacy-library');
  db.exec(`CREATE TABLE IF NOT EXISTS ui_resume (
      profile TEXT NOT NULL, key TEXT NOT NULL, value TEXT NOT NULL, edited INTEGER NOT NULL,
      PRIMARY KEY (profile, key)
    );
    CREATE TRIGGER IF NOT EXISTS clear_chat_draft AFTER INSERT ON deleted BEGIN
      DELETE FROM ui_resume WHERE key = 'strata.chat-draft.' || NEW.id OR key = 'strata.unsent-files.' || NEW.id
        OR (key = 'location' AND value = NEW.id);
    END`);
  const purge = db.prepare('DELETE FROM ui_resume WHERE edited < ?');
  const list = db.prepare('SELECT key,value,edited FROM ui_resume WHERE profile=? ORDER BY edited');
  const old = db.prepare('SELECT edited FROM ui_resume WHERE profile=? AND key=?');
  const same = db.prepare('SELECT 1 FROM ui_resume WHERE profile=? AND key=? AND value=?');
  const write = db.prepare(`INSERT INTO ui_resume VALUES (?,?,?,?)
    ON CONFLICT(profile,key) DO UPDATE SET value=excluded.value,edited=excluded.edited`);
  const deleted = db.prepare('SELECT 1 FROM deleted WHERE id=?');
  const prune = db.prepare(`DELETE FROM ui_resume WHERE rowid IN
    (SELECT rowid FROM ui_resume WHERE profile=? AND key LIKE ? ORDER BY edited DESC LIMIT -1 OFFSET 24)`);
  const bound = db.prepare(`DELETE FROM ui_resume WHERE rowid IN
    (SELECT rowid FROM ui_resume ORDER BY edited DESC LIMIT -1 OFFSET 256)`);
  return (profile, edit, now = Date.now()) => {
    if (typeof profile !== 'string' || !/^[a-f0-9-]{36}$/.test(profile))
      throw new ChatStoreError('Unknown draft profile.', 400, 'bad-profile');
    if (edit === undefined) {
      purge.run(now - WEEK);
      return { rows: list.all(profile) };
    }
    const { key, value, edited, base } = edit ?? {};
    if (!valid(key, value) || !Number.isSafeInteger(edited) || edited < now - WEEK || edited > now + 60_000)
      throw new ChatStoreError('Invalid draft.', 400, 'bad-draft');
    const owner = key === 'location' ? value : key.slice(key.startsWith(DRAFT) ? DRAFT.length : FILES.length);
    if (owner && deleted.get(owner)) throw new ChatStoreError('This conversation was deleted.', 409, 'chat-deleted');
    // Keep an empty tombstone on clear. A delayed pre-send edit cannot revive it.
    const current = old.get(profile, key)?.edited ?? 0;
    if (current === edited && same.get(profile, key, value)) return { edited }; // lost acknowledgement
    if (edited <= current || (key !== 'location' && (base ?? 0) !== current))
      throw new ChatStoreError('Draft changed in another window.', 409, 'stale-draft');
    db.exec('BEGIN IMMEDIATE');
    try {
      write.run(profile, key, value, edited);
      if (!current) {
        purge.run(now - WEEK);
        if (key !== 'location') prune.run(profile, (key.startsWith(DRAFT) ? DRAFT : FILES) + '%');
        bound.run();
      }
      db.exec('COMMIT');
    } catch (e) { db.exec('ROLLBACK'); throw e; }
    return { edited };
  };
}

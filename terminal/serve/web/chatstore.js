// Chats are private to this browser origin. Keep the existing "strata"/"chats" format. Revision markers are optional on
// old records. A shared tab may append, rename or delete while this tab is open, so check the marker inside each write.
"use strict";
(function (root) {
  function createChatStore({indexedDB: idb, onProblem = () => {}} = {}) {
    let db = null, opening;
    const revisions = new Map();
    function open() {
      return new Promise((resolve) => {
        let r, blocked = false;
        // Even accessing the property can throw in a storage-restricted browser.
        try { r = (idb === undefined ? root.indexedDB : idb).open("strata", 1); }
        catch { resolve(null); return; }
        r.onupgradeneeded = () => {
          const d = r.result;
          if (!d.objectStoreNames.contains("chats")) d.createObjectStore("chats", {keyPath: "id"});
        };
        r.onsuccess = () => {
          const d = r.result;
          if (blocked || !d.objectStoreNames.contains("chats")) { d.close(); resolve(null); return; }
          d.onversionchange = () => { d.close(); db = null; onProblem("memory"); };
          resolve(d);
        };
        r.onerror = () => resolve(null);
        r.onblocked = () => { blocked = true; resolve(null); };
      });
    }
    function start() {
      if (!opening) opening = open().then((d) => {
        db = d;
        if (!db) onProblem("memory");
        return !!db;
      });
      return opening;
    }
    function all() {
      return new Promise((resolve) => {
        if (!db) { resolve([]); return; }
        // Never treat a failed read as an empty database ready to import into.
        const failed = () => { if (db) db.close(); db = null; onProblem("memory"); resolve([]); };
        try {
          const req = db.transaction("chats", "readonly").objectStore("chats").getAll();
          req.onsuccess = () => {
            const rows = req.result || [];
            for (const c of rows) revisions.set(c.id, c._rev ?? null);
            resolve(rows);
          };
          req.onerror = req.transaction.onabort = failed;
        } catch { failed(); }
      });
    }
    // Read and write in the same serialized transaction. Only advance the local marker at commit, never on a failed
    // request. A deleted record cannot be recreated from a stale tab. A deliberate Undo in the deleting tab may add it.
    function write(id, chat, restore = false, strict = false) {
      if (!db) return Promise.resolve(true); // the visible list is memory-only
      return new Promise((resolve) => {
        let t, problem, conflict = false;
        const rev = Date.now().toString(36) + "-" + Math.random().toString(36).slice(2);
        const fail = (error) => { onProblem(error?.name === "QuotaExceededError" ? "quota" : "failed", id); resolve(false); };
        try {
          t = strict ? db.transaction("chats", "readwrite", {durability:"strict"}) : db.transaction("chats", "readwrite");
          t.onabort = () => {
            if (restore && t.error?.name === "ConstraintError") { onProblem("conflict", id); resolve(false); }
            else fail(problem || t.error);
          };
          t.oncomplete = () => {
            if (conflict) { onProblem("conflict", id); resolve(false); return; }
            if (chat) revisions.set(id, rev); else revisions.delete(id);
            resolve(true);
          };
          const records = t.objectStore("chats");
          if (restore) {
            // Undo follows our committed deletion. Queue the whole write before the page can reload.
            // add() checks absence atomically, so a newer record in another tab cannot be overwritten.
            records.add({...chat, _rev: rev});
            t.commit?.();
            return;
          }
          const read = records.get(id);
          read.onsuccess = () => {
            const current = read.result;
            if ((current ? current._rev ?? null : undefined) !== revisions.get(id)) { conflict = true; return; }
            try {
              if (chat) records.put({...chat, _rev: rev}); else records.delete(id);
            } catch (e) { problem = e; t.abort(); }
          };
        } catch (e) {
          if (t) { problem = e; t.abort(); }
          else fail(e);
        }
      });
    }
    // Look up only the record that conflicted. Do not refresh other
    // revision markers behind the corresponding in-memory transcripts.
    function current(id) {
      return new Promise((resolve,reject) => {
        if (!db) return reject(Error("Unavailable"));
        const req = db.transaction("chats").objectStore("chats").get(id);
        req.onsuccess = () => resolve(req.result);
        req.onerror = () => reject(req.error);
      });
    }
    return {start, all, current, put: (chat, strict) => write(chat.id, chat, false, strict), restore: (chat) => write(chat.id, chat, true), remove: (id) => write(id, null),
            get usable() { return !!db; }};
  }
  const api = {createChatStore};
  root.StrataChatStore = api;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
})(typeof globalThis !== "undefined" ? globalThis : this);

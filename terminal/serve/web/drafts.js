// Unsent work is separate from transcripts and never travels to the model on restore.
// One writer per tab, one record per chat. Typing never copies a photo or scans history.
"use strict";
const StrataDrafts = (() => {
  const uid = () => Array.from(crypto.getRandomValues(new Uint32Array(4)), n => n.toString(36)).join("-");
  const tabKey = "strata.draftTab";
  let db, slot, release, ownsSlot = () => true;
  const owners = new Set(), savedFiles = new Map(), sources = new WeakMap();
  const request = r => new Promise((ok, fail) => {
    r.onsuccess = () => ok(r.result);
    r.onerror = () => fail(r.error);
  });
  const sessionId = () => { try { return sessionStorage.getItem(tabKey); } catch {} };
  const last = () => { try { return localStorage.getItem(tabKey); } catch {} };
  function remember() {
    try { localStorage.setItem(tabKey, slot); } catch {}
  }

  // A duplicated tab can inherit sessionStorage. Never let it share a live writer.
  // LAN HTTP may lack Web Locks. A live tab can answer a presence probe
  // after an unclean exit leaves a marker behind. No draft data is broadcast.
  async function claim(id, temporary) {
    if (!navigator.locks) {
      const key = tabKey + "." + id;
      try {
        const channel = new BroadcastChannel(key);
        if (localStorage.getItem(key)) {
          const busy = await new Promise(resolve => {
            channel.onmessage = () => resolve(true);
            channel.postMessage("active?");
            setTimeout(() => resolve(false), 160);
          });
          if (busy) { channel.close(); return false; }
        }
        if (temporary) {
          channel.close();
          return temporary();
        }
        const token = uid();
        channel.onmessage = e => { if (e.data === "active?") channel.postMessage("active"); };
        localStorage.setItem(key, token);
        // A suspended tab may miss the probe. It loses write access rather
        // than overwriting work after the other document reclaimed the slot.
        ownsSlot = () => { try { return localStorage.getItem(key) === token; } catch { return false; } };
        release = () => {
          channel.close();
          if (ownsSlot()) localStorage.removeItem(key);
        };
      } catch { return false; }
      return true;
    }
    if (temporary) return navigator.locks.request(tabKey + "." + id, {ifAvailable:true}, lock => lock ? temporary() : false);
    return new Promise((resolve, reject) => {
      navigator.locks.request(tabKey + "." + id, {ifAvailable:true}, lock => {
        if (!lock) return resolve(false);
        return new Promise(done => { release = done; resolve(true); });
      }).catch(reject);
    });
  }

  async function start() {
    const open = indexedDB.open("strata-drafts", 1);
    open.onupgradeneeded = () => {
      open.result.createObjectStore("drafts");
      open.result.createObjectStore("files");
    };
    db = await request(open);
    db.onversionchange = () => { db.close(); db = null; };
    const keys = await request(db.transaction("drafts").objectStore("drafts").getAllKeys());
    const available = new Set(keys.map(k => k[1]));
    const mine = sessionId();
    // A reload stays in its own session even if another tab had a newer edit.
    const options = mine ? [mine] : new Set([last(), ...available]);
    for (const id of options) {
      if (id && (mine || available.has(id)) && await claim(id)) { slot = id; break; }
    }
    if (!slot) {
      slot = uid();
      if (!await claim(slot)) throw new Error("Cannot reserve draft storage");
    }
    try { sessionStorage.setItem(tabKey, slot); } catch {}
    for (const [owner, tab] of keys) if (tab === slot) owners.add(owner);
    window.addEventListener("pagehide", e => {
      if (e.persisted) return;
      if (owners.size) remember();
      release?.();
    });
  }

  function pack(draft) {
    const files = draft.attachments.slice(), waiting = [];
    for (let p = draft.pending; p; p = p.next) {
      waiting.push({text:p.text, token:p.token, count:p.files.length + p.images.length});
      files.push(...p.images, ...p.files);
    }
    return {head:{time:Date.now(), text:draft.text, issues:draft.issues, image:draft.image, count:draft.attachments.length, waiting}, files};
  }
  function unpack(head, files) {
    const part = (text, count) => {
      if (typeof text !== "string" || !Number.isSafeInteger(count) || count < 0 || count > files.length) throw Error();
      const items = files.splice(0, count);
      for (const a of items) {
        if (typeof a.name !== "string" || !["file","image"].includes(a.kind)) throw Error();
        if (a.reading && a.source instanceof Blob) {
          sources.set(a, a.source);
          delete a.source;
        } else if (a.reading || (a.kind === "file" ? typeof a.text !== "string" :
            typeof a.url !== "string" || !/^data:image\/[\w.+-]+;base64,/i.test(a.url))) throw Error();
      }
      return items;
    };
    const attachments = part(head.text, head.count);
    let pending = null, tail;
    for (const p of head.waiting) {
      const items = part(p.text, p.count);
      if (items.some(a => a.reading)) throw Error();
      const entry = {text:p.text, token:p.token, mode:"manual", restored:true, images:items.filter(a => a.kind === "image"), files:items.filter(a => a.kind === "file")};
      if (tail) tail.next = entry; else pending = entry;
      tail = entry;
    }
    if (files.length || (head.image && (attachments.length || pending))) throw Error();
    return {text:head.text, image:head.image, attachments, pending,
      issues:Array.isArray(head.issues) ? head.issues.filter(a => typeof a?.name === "string" && typeof a.reason === "string") : []};
  }
  async function read(owner) {
    if (!ownsSlot()) throw Error();
    const key = [owner, slot], tx = db.transaction(["drafts","files"]);
    const [head, files] = await Promise.all(["drafts","files"].map(name => request(tx.objectStore(name).get(key))));
    if (!head) { owners.delete(owner); return null; }
    const draft = unpack(head, files || []);
    const items = pack(draft).files;
    savedFiles.set(owner, items.map(item => ({item, reading:item.reading})));
    return draft;
  }
  function write(owner, draft, removeOwner, strict = false) {
    if (!slot || !db || !ownsSlot()) return Promise.resolve(false);
    const key = [owner, slot], {head, files} = pack(draft);
    const empty = !head.text && !head.image && !head.issues?.length && !files.length && !head.waiting.length;
    if (empty && !owners.has(owner) && !removeOwner) return Promise.resolve(true);
    const before = savedFiles.get(owner);
    const same = before && before.length === files.length &&
      before.every((v,i) => v.item === files[i] && v.reading === files[i].reading);
    // Only reuse a file set after its transaction commits. If a replacement
    // aborts, later typing must never pair text with the old file bytes.
    const snapshot = !same && files.map(item => ({item, reading:item.reading}));
    if (!same) savedFiles.delete(owner);
    return new Promise(resolve => {
      let tx;
      const fail = () => { savedFiles.delete(owner); owners.add(owner); resolve(false); };
      try {
        tx = db.transaction(["drafts","files"], "readwrite", strict ? {durability:"strict"} : {});
        tx.onabort = fail;
        tx.oncomplete = () => {
          if (!empty && !same && owners.has(owner)) savedFiles.set(owner, snapshot);
          resolve(true);
        };
        const heads = tx.objectStore("drafts"), parts = tx.objectStore("files");
        if (removeOwner && removeOwner !== owner) {
          heads.delete([removeOwner,slot]); parts.delete([removeOwner,slot]);
          owners.delete(removeOwner); savedFiles.delete(removeOwner);
        }
        if (empty) {
          heads.delete(key); parts.delete(key);
          savedFiles.delete(owner);
          owners.delete(owner);
        } else {
          heads.put(head,key);
          if (!same) {
            if (files.length) parts.put(files.map(a => a.reading ? {...a,source:sources.get(a)} : a),key);
            else parts.delete(key);
          }
          if (!owners.has(owner)) remember();
          owners.add(owner);
        }
        // All operations are already queued, including on visibility loss.
        tx.commit?.();
      } catch { try { tx?.abort(); } catch {} fail(); }
    });
  }
  // Only enumerate keys on startup and explicit recovery. File bytes stay
  // in IndexedDB until the user chooses the slot they want to recover.
  async function others(current) {
    if (!db || !ownsSlot()) return [];
    const keys = await request(db.transaction("drafts").objectStore("drafts").getAllKeys());
    const locks = await navigator.locks?.query?.().catch(() => null);
    const held = new Set(locks?.held.map(l => l.name));
    return keys.filter(([owner, writer]) => writer === slot ? !current(owner) : !held.has(tabKey + "." + writer));
  }
  async function recover([from,writer], into) {
    if (!db || !ownsSlot() || owners.has(into)) return false;
    const move = () => new Promise(resolve => {
      const tx = db.transaction(["drafts","files"],"readwrite");
      const heads = tx.objectStore("drafts"), parts = tx.objectStore("files");
      const key = [from,writer], dest = [into,slot];
      const head = heads.get(key), files = parts.get(key);
      files.onsuccess = () => {
        if (!head.result) { tx.abort(); return; }
        try {
          unpack(head.result, (files.result || []).slice());
          heads.add(head.result,dest);
          if (files.result) parts.add(files.result,dest);
          heads.delete(key); parts.delete(key);
        } catch { tx.abort(); }
      };
      tx.onabort = () => resolve(false);
      tx.oncomplete = () => {
        if (writer === slot) { owners.delete(from); savedFiles.delete(from); }
        owners.add(into); remember(); resolve(true);
      };
    });
    return writer === slot ? move() : claim(writer,move);
  }
  function forget(owner) {
    owners.delete(owner); savedFiles.delete(owner);
  }
  window.addEventListener("storage", e => {
    if (e.key === "strata.purgedDraft" && e.newValue) forget(e.newValue);
  });
  function remove(owner) {
    if (!db || !slot || !ownsSlot()) return;
    try {
      const tx = db.transaction(["drafts","files"], "readwrite");
      const keys = IDBKeyRange.bound([owner], [owner, []]);
      for (const name of ["drafts","files"]) tx.objectStore(name).delete(keys);
      forget(owner);
      tx.oncomplete = () => {
        try {
          localStorage.setItem("strata.purgedDraft",owner);
          localStorage.removeItem("strata.purgedDraft");
        } catch {}
      };
      tx.commit?.();
    } catch { /* The transcript was already deleted. Its ID is never reused. */ }
  }
  // Same-origin admission for the legacy localStorage transcript. On HTTP
  // a serialized IndexedDB transaction provides the lock Web Locks cannot.
  // A page may reload on top of a checkpoint from another tab. The
  // revision is then current but the answer still belongs to that writer.
  // Never wait behind a running model and send a now-stale request later.
  async function holdTurn(owner) {
    const name = "strata.reply." + owner;
    if (navigator.locks) return new Promise((ok,fail) => {
      navigator.locks.request(name, {ifAvailable:true}, lock => {
        if (!lock) return ok(null);
        return new Promise(release => ok(release));
      }).catch(fail);
    });
    // LAN HTTP has no Web Locks. A live page answers the same presence
    // probe as a draft writer. Revision checks still serialize new writers.
    if (!db || typeof BroadcastChannel === "undefined") return () => {};
    const channel = new BroadcastChannel(name);
    try {
      if (localStorage.getItem(name)) {
        const active = await new Promise(resolve => {
          channel.onmessage = () => resolve(true);
          channel.postMessage("active?");
          setTimeout(() => resolve(false),160);
        });
        if (active) { channel.close(); return null; }
      }
      const token = uid();
      channel.onmessage = e => { if (e.data === "active?") channel.postMessage("active"); };
      localStorage.setItem(name,token);
      return () => {
        channel.close();
        try { if (localStorage.getItem(name) === token) localStorage.removeItem(name); } catch {}
      };
    } catch { channel.close(); return () => {}; }
  }
  async function singleTurn(commit) {
    if (navigator.locks) return navigator.locks.request("strata.single.turn", commit);
    if (!db) return commit();
    return new Promise((resolve, reject) => {
      const tx = db.transaction("drafts","readwrite");
      let ok = false;
      tx.objectStore("drafts").getKey("turn").onsuccess = () => { ok = commit(); };
      tx.oncomplete = () => resolve(ok);
      tx.onabort = () => reject(tx.error);
    });
  }
  return {start, read, write, remove, holdTurn, singleTurn, others, recover, sources, has:owner => owners.has(owner)};
})();

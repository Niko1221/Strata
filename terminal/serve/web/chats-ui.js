// serve/web/chats-ui.js - the chat history on the page: the saved-chats list, and edit / regenerate / go back / branch / undo.
// One design for the proposals in PRs #1787 (list), #2615 (edit, regenerate, undo) and issue #3823 (rewind asks: here or a branch);
// the pure part is serve/web/history.js, the browser store is serve/web/chatstore.js.
//
// Both are opt-in (Chat settings > Chats) and off by default: off, the page keeps the one chat it always had, with "New chat"
// clearing it (and an Undo). Nothing here goes to the server.
//
// This file is loaded before app.js and uses its globals when its functions run: $, esc, icon, node, toast, store, settings,
// messages, attachments, busy, pending, setBusy, renderChat, renderAttachments, autosize, generateReply, suspendPending.
// app.js calls initChats() once, from start().
"use strict";

const H = StrataHistory;
const untitled = () => tr("chat.untitled", "New chat");
const node = (tag, cls, text) => {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text != null) n.textContent = text;
  return n;
};

// ------------------------------------------------------------------ state
let listOn = false;                  // the saved-chats list is on
let chats = [], chat = null, chatId = "";
let sidebarQuery = "", sidebarOpen = true;
let undoState = null;                // one change, in memory until a new question, another chat or a reload
let panel = null;                    // the open "Rewind to here" panel or answer editor: {kind, index, el}
let chatsLoading = true, openedChats = false;
const drafts = new WeakMap();             // fast, synchronous switches within this tab
const placeholders = new WeakSet();
let singleOwner;
const detachedDrafts = new WeakMap();
const draftOwner = () => listOn ? detachedDrafts.get(chat) || "chat:" + chatId : singleOwner;
async function protectDeletedDraft() {
  const owner = draftOwner();
  if (detachedDrafts.has(chat) || !hasDraftWork(composerDraft())) return;
  try {
    if (await chatStore.current(chatId)) return;
    // A deliberate attempt to send from a stale deleted tab creates a new,
    // independent draft. It must not be swept with the old chat's records.
    detachedDrafts.set(chat,"spare:" + H.newChat().id);
    await saveDraft(owner,true);
  } catch { draftIssues.add(owner); draftNotice(); }
}
const composerDraft = () => ({text:$("input").value, attachments, image:imageDraft(), pending,
  issues:fileIssues.get(attachments)});
let submitting = null, requestedChat = "", restoring = false;
function hasDraftWork(d) {
  return !!(d.text || d.attachments.length || d.image || d.pending || d.issues?.length);
}
function keepAside(value) {
  if (!hasDraftWork(value)) return null;
  const key = "spare:" + draftOwner() + ":" + H.newChat().id;
  StrataDrafts.write(key, value).then(ok => {
    if (!ok) { draftIssues.add(draftOwner()); draftNotice(); }
    else reviewDrafts();
  });
  return key;
}
async function reviewDrafts() {
  if (!journalEnabled) return;
  const known = new Set(listOn ? chats.map(c => "chat:" + c.id) : [singleOwner]);
  known.add(draftOwner());
  const keys = await StrataDrafts.others(owner => known.has(owner)).catch(() => []);
  const available = keys.filter(([owner]) => !owner.startsWith("chat:") || !listOn || known.has(owner));
  let btn = $("other-drafts");
  if (!available.length) { btn?.remove(); return; }
  if (!btn) {
    btn = node("button","st-btn st-btn--secondary",tr("draft.review","Review other drafts"));
    btn.id = "other-drafts"; btn.type = "button";
    $("composer-notices").append(btn);
  }
  btn.onclick = async () => {
    if (busy || chatsLoading || panel) return;
    const content = node("div","recover-drafts");
    content.append(node("p","muted small",tr("draft.how","Open a draft in a separate chat. Nothing will be sent.")));
    const select = node("select","st-input");
    if (!listOn) content.append(node("p","muted small",tr("draft.enable","Opening this draft turns on Saved chats.")));
    select.setAttribute("aria-label",btn.textContent);
    available.forEach(([owner],i) => {
      const source = chats.find(c => owner === "chat:" + c.id || owner.startsWith("spare:chat:" + c.id + ":"));
      const label = source ? H.chatTitle(source,untitled()) : owner.startsWith("spare:") ?
        tr("draft.spare","Earlier draft") : tr("draft.elsewhere","Draft from another session");
      select.append(node("option","",(i+1) + " · " + label));
    });
    content.append(select);
    if (!await markdownDialog(btn.textContent, content, tr("draft.recover","Open draft"), btn) || busy || panel || chatsLoading) return;
    const key = available[select.selectedIndex];
    if (!listOn) {
      await setChatList(true,true);
    }
    if (!listOn) return;
    const c = H.newChat();
    c.title = tr("draft.recovered","Recovered draft");
    chatsLoading = true; setBusy(false);
    try {
      if (!chatStore.usable || !await persist(c,true)) return;
      if (!await StrataDrafts.recover(key,"chat:" + c.id)) {
        chatStore.remove(c.id);
        toast("warn",tr("draft.locked","This draft is open in another tab.")); return;
      }
      chats.push(c);
    } finally { chatsLoading = false; setBusy(false); reviewDrafts(); }
    showChat(c);
  };
}
document.addEventListener("visibilitychange", () => { if (!document.hidden && draftReady) reviewDrafts(); });
const draftIssues = new Set(), latestDraftWrites = new Map();
let draftTimer, typingWrite, typedAgain = false, draftReady = false, journalEnabled = false;
// Do not leave a disabled composer when a restricted browser stalls a database open.
async function draftTimeout(job) {
  let timer;
  try {
    return await Promise.race([job, new Promise((_,fail) => {
      timer = setTimeout(() => fail(Error("Draft storage timed out")), 1800);
    })]);
  } finally { clearTimeout(timer); }
}
async function startDrafts() {
  try {
    await draftTimeout(StrataDrafts.start());
    journalEnabled = true;
  } catch { journalEnabled = false; }
}
function draftNotice() {
  const box = $("draft-warning");
  if (!draftIssues.has(draftOwner())) { box?.remove(); return; }
  if (box) return;
  const notice = node("div", "history-undo storage-warning");
  notice.id = "draft-warning";
  notice.setAttribute("role","alert");
  notice.textContent = tr("draft.failed", "Draft recovery is unavailable. Keep this tab open and copy any unsent work.");
  $("composer-notices").append(notice);
}
function saveDraft(removeOwner, strict = false) {
  clearTimeout(draftTimer); draftTimer = null; typedAgain = false;
  if (!draftReady || chatsLoading) return;
  const owner = draftOwner(), value = composerDraft();
  if (submitting) value.pending = {...submitting, next:pending};
  const used = hasDraftWork(value);
  if (!used && !removeOwner && !StrataDrafts.has(owner) && !draftIssues.has(owner)) return;
  // The very first empty row and the replacement after deleting the last chat
  // have no history yet. Store the identity once, never on every keystroke.
  if (used && chat && placeholders.delete(chat)) persist(H.cleanChat(chat), true);
  // The slot belongs to this tab, even if a different tab changed the transcript.
  const result = journalEnabled && StrataDrafts.write(owner, value, removeOwner, strict);
  // A synchronous failure can settle before the previous successful
  // transaction. Only the newest attempt may clear its recovery warning.
  const write = Promise.resolve(result).catch(() => false);
  latestDraftWrites.set(owner,write);
  return write.then(ok => {
    if (latestDraftWrites.get(owner) !== write) return ok;
    latestDraftWrites.delete(owner);
    if (ok || (!used && !StrataDrafts.has(owner))) draftIssues.delete(owner); else draftIssues.add(owner);
    if (owner === draftOwner()) draftNotice();
    return ok;
  });
}
function editDraft() {
  if (!draftReady || chatsLoading) return;
  // Short edits go straight to the journal. Under backpressure only the
  // latest value follows a pending write. Bound copies of very long pastes.
  if ($("input").value.length > 4096 && StrataDrafts.has(draftOwner())) {
    if (!draftTimer) draftTimer = setTimeout(() => saveDraft(),100);
    return;
  }
  if (typingWrite) { typedAgain = true; return; }
  typingWrite = Promise.resolve(saveDraft()).finally(() => {
    typingWrite = null;
    if (typedAgain) editDraft();
  });
}
function flushDraft() {
  if (draftTimer || typedAgain) saveDraft();
}
document.addEventListener("visibilitychange", () => { if (document.hidden) flushDraft(); });
window.addEventListener("pagehide", flushDraft);
function newSingleOwner() {
  if (singleChanged) return;
  singleOwner = "one:" + H.newChat().id;
  store.set("singleOwner", singleOwner);
}
function putDraft(draft) {
  pending = draft?.pending || null;
  $("input").value = draft?.text || "";
  attachments = draft?.attachments || [];
  if (draft?.issues?.length) fileIssues.set(attachments, draft.issues);
  resetImageDraft(draft?.image);
  renderAttachments(); autosize(); renderPending(); draftNotice();
}
// Only a cold switch reads the payload. Keep Send and editing gated until it
// finishes. Never hydrate over input or start a request from a restored queue.
async function restoreDraft() {
  const owner = draftOwner();
  if (!journalEnabled || !StrataDrafts.has(owner)) { draftNotice(); return; }
  restoring = chatsLoading = true;
  setBusy(false);
  const indicator = setTimeout(() => { $("composer-hint").textContent = tr("draft.opening","Opening chat…"); }, 160);
  try {
    const draft = await draftTimeout(StrataDrafts.read(owner));
    if (!draft || owner !== draftOwner()) return;
    // If termination fell between the history commit and draft cleanup,
    // a matching turn is already recorded. Never offer it as a new send.
    const committed = draft.pending?.token && messages.some(m => m.turnId === draft.pending.token);
    if (committed) draft.pending = draft.pending.next || null;
    putDraft(draft);
    if (committed) StrataDrafts.write(owner, draft);
    for (const entry of attachments) if (entry.reading) {
      fileJobs.push({file:StrataDrafts.sources.get(entry), target:attachments, entry});
    }
    runFileJobs();
  } catch { draftIssues.add(owner); draftNotice(); }
  finally {
    clearTimeout(indicator);
    restoring = chatsLoading = false; setBusy(false);
    const id = requestedChat; requestedChat = "";
    if (id && id !== chatId) openChat(id);
  }
}
const failures = new Map();
let singleChanged = false, migratingChat = "", singleSnapshot;
function readSingle() {
  try { return localStorage.getItem("strata.chat"); } catch { return undefined; }
}
function saveSingle(clean) {
  // A background tab may wake before its queued storage event is delivered.
  if (singleChanged || readSingle() !== singleSnapshot || store.get("singleOwner", "one") !== singleOwner) return warnStorage(failures.get("") || "conflict");
  if (!store.set("chat", clean)) return warnStorage("failed");
  singleSnapshot = readSingle();
  if (failures.delete("")) storageWarning();
  return true;
}
// New tabs use the last global selection. A reload in an existing tab resumes its own chat.
function lastChatId() {
  try {
    const id = sessionStorage.getItem("strata.chatId");
    if (id) return id;
  } catch {}
  return store.get("chatId", "");
}
function rememberChat() {
  if (!chatStore.usable) return;
  store.set("chatId", chatId);
  try { sessionStorage.setItem("strata.chatId", chatId); } catch {}
}
function newestChat() {
  return chats.reduce((latest, c) => !latest || c.time > latest.time ? c : latest, null);
}
const unreadable = () => tr("store.unreadable", "Some saved messages couldn’t be read. The original data is still in this browser.");
const validItems = (items) => items == null || (Array.isArray(items) && items.every(i => i && typeof i === "object"));
const readableTurns = (items) => Array.isArray(items) && items.every(m => m && (m.role === "user" || m.role === "assistant") &&
  (m.text == null || typeof m.text === "string") && (m.reasoning == null || typeof m.reasoning === "string") &&
  validItems(m.files) && validItems(m.images) && validItems(m.tools));
window.addEventListener("storage", (e) => {
  if (e.storageArea === localStorage && (e.key === "strata.chat" || e.key === "strata.singleOwner" || e.key === null)) {
    singleChanged = readSingle() !== singleSnapshot || store.get("singleOwner","one") !== singleOwner;
  }
});
function warnStorage(kind, id) {
  const key = kind === "memory" ? "*" : id || "";
  if (failures.get(key) === kind) return;
  failures.set(key, kind);
  storageWarning();
}
function storageWarning() {
  if (listOn) renderSidebarFoot();
  const kind = failures.get(listOn ? chatId : "") || (listOn && failures.get("*"));
  let notice = $("storage-warning");
  if (!kind) { notice?.remove(); return; }
  const title = tr("store.title", "Chat list not saved");
  const saveWarning = kind === "memory" ? tr("store.memory", "This browser will not keep the chat list. It stays in memory until you close the page.")
    : kind === "unreadable" ? unreadable()
    : kind === "quota" ? tr("store.quota", "This browser cannot keep more. The chats on the screen are still there.")
    : kind === "conflict" ? tr("store.stale", "This chat changed in another tab. Review the latest version or keep a separate copy.")
    : tr("store.unsaved", "Not saved. Export the chat and keep a separate copy of unsent text and files.");

  if (!notice) {
    notice = node("div", "history-undo storage-warning");
    notice.id = "storage-warning";
    notice.setAttribute("role", "alert");
    const exportCopy = node("button", "st-btn st-btn--secondary", tr("composer.saveLabel", "Save this chat"));
    exportCopy.type = "button";
    exportCopy.onclick = () => $("export-btn").click();
    notice.append(node("span"), exportCopy);
    $("composer-notices").append(notice);
  }
  if (kind === "conflict" && notice.children.length === 2) {
    const latest = node("button","st-btn st-btn--secondary",tr("store.latest","Open latest"));
    const fork = node("button","st-btn st-btn--secondary",tr("store.fork","Save as new chat"));
    latest.type = fork.type = "button";
    latest.onclick = async () => {
      if (busy || chatsLoading || panel) return;
      const owner = draftOwner();
      if (hasDraftWork(composerDraft()) && !await saveDraft(undefined,true)) return;
      if (owner === draftOwner() && !busy && !chatsLoading) location.reload();
    };
    fork.onclick = () => { if (!busy && !chatsLoading && !panel) preserveConflict(false); };
    notice.append(latest,fork);
  }
  if (kind !== "conflict") while (notice.children.length > 2) notice.lastChild.remove();
  for (const b of [...notice.children].slice(2)) b.disabled = !!busy || !!panel;
  notice.firstChild.textContent = saveWarning;
  notice.title = title;
}
const chatStore = StrataChatStore.createChatStore({onProblem: warnStorage});

function didWrite(id) {
  if (id === migratingChat && chatStore.usable) {
    if (store.get("chatMigration", "") === id) store.set("chatMigration", "");
    migratingChat = "";
  }
  if (failures.delete(id)) storageWarning();
}
function persist(c, createOnly = false, strict = false) {
  sidebarCache = null;
  const id = c.id;
  const write = createOnly ? chatStore.restore(c) : chatStore.put(c, strict);
  return write.then((ok) => { if (ok) didWrite(id); return ok; });
}

// A diverged answer is valuable even if another tab won the original
// revision. Keep a separate branch, never re-create a deleted chat here.
async function preserveConflict(automatic) {
  if (!listOn) {
    if (automatic) return;
    await setChatList(true,true);
    return;
  }
  const old = chat, owner = draftOwner();
  if (!chatStore.usable || failures.get(chatId) !== "conflict") return;
  if (automatic && !await chatStore.current(old.id).catch(() => null)) {
    await protectDeletedDraft();
    return;
  }
  flushDraft();
  chatsLoading = true; setBusy(!!busy);
  const c = {...H.newChat(), messages: messages.slice()};
  try {
    if (!await persist(H.cleanChat(c),true)) return;
    chats.push(c);
    // Keep both in-memory arrays distinct so a later visit to the stale tab
    // cannot append to the new branch, and the conflict fork mints a fresh reasoning scope.
    chat = c; chatId = c.id; messages = c.messages; rememberChat();
    if (pending) pending.mode = "manual";
  } catch { warnStorage("failed",old.id); return; }
  finally { chatsLoading = false; setBusy(!!busy); }
  await saveDraft(owner,true);
  storageWarning(); renderChat();
  toast("info",tr("store.forked","Kept in a separate chat"), pending ?
    tr("chat.conflictQueue","The conversation changed. Your waiting message needs review.") : "");
}

// The open chat owns this array. Never use an incomplete or delayed read to replace it during a turn.
function setMessages(next) {
  messages = next;
  if (chat) chat.messages = next;
}
function saveChat({interrupted = false, reserve = false} = {}) {
  if (chatsLoading) return;
  const clean = H.cleanMessages(messages);
  if (interrupted && busy && busy.msg === messages.at(-1)) {
    const m = clean.at(-1);
    if (!m.text && !m.reasoning && !m.tools?.length) {
      clean.pop();
      if (clean.at(-1)?.role === "user") clean.at(-1).unconfirmed = true;
    }
    else if (m.fromThinking && !m.text.trim() && !m.tools?.length) { delete m.fromThinking; m.stopped = true; }  // still offers to finish
    else {
      m.stopped = m.interrupted = true;
      m.meta = tr("chat.interrupted", "Interrupted");
      if (m.tools) m.tools = m.tools.map((t) => t.state === "running" || t.state === "writing" ? {...t, state:t.state === "running" ? "unknown" : "skipped"} : t);
    }
  }
  if (reserve) return reserveTurn(clean);
  return writeTranscript(clean,interrupted);
}
async function reserveTurn(clean) {
  const turn = busy, owner = draftOwner();
  const release = await StrataDrafts.holdTurn(listOn ? owner : "one");
  if (!release) { warnStorage("conflict",listOn ? chatId : ""); return false; }
  if (busy !== turn || draftOwner() !== owner) { release(); return false; }
  turn.release = release;
  if (!listOn) {
    if (store.get("sampling",{}).chatList && !settings.chatList) {
      warnStorage("conflict"); return false;
    }
    return StrataDrafts.singleTurn(() => saveSingle(clean));
  }
  return writeTranscript(clean,false,true);
}
function writeTranscript(clean,interrupted,reserve = false) {
  if (!listOn) return saveSingle(clean);
  if (reserve && !chatStore.usable) {
    warnStorage("memory");
    return !pending && !submitting?.restored && confirm(tr("store.offline","Local saving is unavailable. Keep this tab open. Send without saving?"));
  }
  placeholders.delete(chat);
  chat.time = Date.now();
  const write = persist({...chat, messages: clean}, false, reserve);
  if (!interrupted || reserve) renderSidebar();
  return write;
}
function stillWriting() {
  if (busy?.image) toast("info", tr("image.working", "Creating image…"), tr("model.imageBusy", "An image is generating. It finishes on its own."));
  else toast("warn", tr("busy.stillWriting", "Still writing"), tr("busy.stopFirst", "Stop the answer first."));
}
function canSwitch() {
  if (chatsLoading || !listOn) return false;
  if (busy) { stillWriting(); return false; }
  if (panel) { toast("warn", tr("hist.finishFirst", "Finish what is open first"), tr("hist.finishFirstText", "Save it or press Cancel.")); return false; }
  return true;
}

// When re-enabling the list, retain the current single-chat transcript even if a different history already exists.
// A new single-chat edit becomes a separate entry rather than silently replacing either transcript.
async function openChats(fromScreen) {
  if (!openedChats) {
    await chatStore.start();
    const rows = await chatStore.all();
    chats = rows.filter(c => typeof c?.id === "string" && (c.title == null || typeof c.title === "string") && readableTurns(c.messages));
    if (chats.length !== rows.length) toast("warn", tr("sidebar.title", "Chats"), unreadable(), 9000);
    openedChats = true;
  }
  // Another tab may have advanced the default chat while this tab was
  // offline. Enabling history must preserve its winner as well as our fork.
  if (fromScreen && readSingle() !== singleSnapshot) {
    const latest = store.get("chat",[]);
    if (readableTurns(latest) && latest.length) {
      const match = JSON.stringify(latest);
      if (!chats.some(c => JSON.stringify(H.cleanMessages(c.messages)) === match)) {
        const winner = {...H.newChat(),messages:latest,time:latest.at(-1).time || Date.now()};
        if (!chatStore.usable || !await persist(H.cleanChat(winner),true)) {
          warnStorage("failed"); return false;
        }
        chats.push(winner);
      }
    }
  }
  const lastId = chatId || lastChatId();
  let c = chats.find((x) => x.id === lastId);
  // If the previous transfer was interrupted, the original single chat still exists in local storage.
  const resume = !fromScreen && store.get("chatMigration", "");
  const transferred = resume && chats.find(x => x.id === resume);
  if (transferred) { c = transferred; store.set("chatMigration", ""); }
  const old = fromScreen || (resume && !transferred) || (!chats.length && !lastId) ? messages : [];
  const hasDraft = fromScreen && hasDraftWork(composerDraft());
  // Never migrate an empty (or different) single-chat payload onto an
  // existing saved draft. A separate destination leaves it recoverable.
  const occupied = fromScreen && c && StrataDrafts.has("chat:" + c.id);
  const fresh = !old.length && store.get("freshOwner","") === singleOwner;
  if (fromScreen && (fresh || occupied) && !hasDraft && !old.length) {
    c = H.newChat(); chats.push(c);
    await persist(c,true);
  }
  if (old.length || hasDraft) {
    const same = !occupied && c && JSON.stringify(H.cleanMessages(c.messages)) === JSON.stringify(H.cleanMessages(old));
    if (!same) {
      c = {...H.newChat(), messages: old, time: old.at(-1)?.time || Date.now()};
      chats.push(c);
      if (old.length && !singleChanged && !failures.has("")) {
        migratingChat = c.id;
        store.set("chatMigration", migratingChat);
      }
      await persist(H.cleanChat(c));
    }
  }
  chat = c || newestChat() || H.newChat();
  if (!chats.includes(chat)) { chats.push(chat); placeholders.add(chat); }
  chatId = chat.id;
  rememberChat();
  setMessages(chat.messages);
}
async function setChatList(on, fromScreen) {
  if (chatsLoading || busy || panel) return;
  const oldOwner = draftOwner();
  flushDraft();
  chatsLoading = true;
  let unlock;
  try {
    if (fromScreen) {
      unlock = await StrataDrafts.holdTurn("one").catch(() => null);
      if (!unlock) { stillWriting(); return false; }
    }
    suspendPending();
    clearUndo();
    if (on) {
      if (await openChats(fromScreen) === false) return false;
    } else {
      // Do not redirect this draft if a different tab owns the default history.
      if (!saveSingle(H.cleanMessages(messages))) return false;
      const next = messages.slice();
      copyReasoningScope(messages, next);
      messages = next;
      chat = null;
      newSingleOwner();
    }
    listOn = on;
    storageWarning();
    $("sidebar").hidden = !on;
    $("new-btn").hidden = on;
    renderChat();
  } finally {
    if (fromScreen) {
      settings.chatList = listOn;
      store.set("sampling",{...settings,samplingVersion:1});
    }
    unlock?.();
    chatsLoading = false;
  }
  if (fromScreen) {
    await saveDraft(oldOwner);
    reviewDrafts();
  }
}

function groupName(key) {
  return {today: tr("group.today", "Today"), yesterday: tr("group.yesterday", "Yesterday"), week: tr("group.week", "Previous 7 days"),
          month: tr("group.month", "Previous 30 days"), older: tr("group.older", "Older")}[key];
}
function chatItem(c, numbers) {
  const t = H.chatTitle(c, untitled()) + (numbers.get(c.id) || "");
  const row = node("div", `chat-item${c.id === chatId ? " on" : ""}`);
  row.dataset.id = c.id;
  row.innerHTML = `<button class="chat-item__title" data-open-chat title="${esc(t)}">${esc(t)}</button>` +
    `<span class="chat-item__actions">` +
    `<button class="st-btn st-btn--icon" data-rename aria-label="${esc(tr("sidebar.rename", "Rename this chat"))}" title="${esc(tr("sidebar.renameShort", "Rename"))}">${icon("edit")}</button>` +
    `<button class="st-btn st-btn--icon" data-delete aria-label="${esc(tr("sidebar.delete", "Delete this chat"))}" title="${esc(tr("sidebar.deleteShort", "Delete"))}">${icon("trash")}</button>` +
    `</span>`;
  if (c.id === chatId) row.querySelector("[data-open-chat]").setAttribute("aria-current", "true");
  return row;
}
const sidebarPage = 80;
let sidebarLimit = sidebarPage, queryTimer, sidebarCache;
function markCurrent(row, on) {
  if (!row) return;
  row.classList.toggle("on", on);
  const title = row.querySelector("[data-open-chat]");
  if (on) title.setAttribute("aria-current", "true");
  else title.removeAttribute("aria-current");
}
function renderSidebar() {
  if (!listOn) return;
  const box = $("sidebar-list");
  if (box.querySelector(".chat-item__input")) return; // a reply finishing must not dismiss a rename
  clearTimeout(queryTimer);
  // A switch changes only two rows. Don't rescan every message or replace a focused list on each selection.
  const day = new Date().toDateString(), lang = document.documentElement.lang;
  const old = sidebarCache;
  if (old && old.count === chats.length && old.day === day && old.lang === lang &&
      old.query === sidebarQuery && old.limit === sidebarLimit) {
    if (old.active !== chatId) {
      markCurrent(old.byId.get(old.active), false);
      markCurrent(old.byId.get(chatId), true);
      old.active = chatId;
    }
    return;
  }
  const byId = new Map();
  const list = H.filterChats(chats, sidebarQuery, untitled());
  const fragment = document.createDocumentFragment();
  if (!list.length) {
    fragment.appendChild(node("p", "muted small sidebar-empty", sidebarQuery.trim() ? tr("sidebar.noMatch", "No chat matches") : tr("sidebar.none", "No chats yet")));
  } else {
    const groups = new Map(), numbers = new Map();
    for (const c of chats) {
      const title = H.chatTitle(c, untitled());
      if (!groups.has(title)) groups.set(title,[]);
      groups.get(title).push(c.id);
    }
    for (const ids of groups.values()) if (ids.length > 1)
      ids.sort().forEach((id,i) => numbers.set(id," · " + (i+1)));
    let group = "";
    for (const c of list.slice(0, sidebarLimit)) {
      const g = H.groupKey(c.time);
      if (g !== group) { group = g; fragment.appendChild(node("p", "sidebar-group", groupName(g))); }
      const row = chatItem(c, numbers);
      byId.set(c.id, row);
      fragment.appendChild(row);
    }
    if (list.length > sidebarLimit) {
      const more = node("button", "st-btn st-btn--secondary", tr("sidebar.more", "Show more chats"));
      more.type = "button";
      more.onclick = () => {
        const firstNew = sidebarLimit;
        sidebarLimit += sidebarPage;
        renderSidebar();
        box.querySelectorAll("[data-open-chat]")[firstNew]?.focus();
      };
      fragment.appendChild(more);
    }
  }
  box.replaceChildren(fragment);
  sidebarCache = {byId, active:chatId, count:chats.length, day, lang, query:sidebarQuery, limit:sidebarLimit};
  renderSidebarFoot();
}
function renderSidebarFoot() {
  const unsaved = failures.size > (failures.has("") ? 1 : 0);
  $("sidebar-foot").textContent = unsaved ? tr("store.title", "Chat list not saved") : tr("sidebar.foot", {one: "{n} chat · kept in this browser", other: "{n} chats · kept in this browser"}, {n: chats.length});
}

function showChat(c) {
  // A read must never become a write. Switching a stale tab back to a chat used to overwrite its newer history.
  clearUndo();
  clearToolMedia();
  const input = $("input");
  // Flush pending text before changing owners. Opening a chat alone never writes its draft.
  suspendPending();
  flushDraft();
  if (hasDraftWork(composerDraft())) drafts.set(chat, composerDraft());
  else drafts.delete(chat);
  const draft = drafts.get(c);
  drafts.delete(c);
  chat = c; chatId = c.id; messages = c.messages;
  rememberChat();
  putDraft(draft);
  storageWarning();
  renderChat();
  if (!draft) restoreDraft();
  document.dispatchEvent(new Event("strata-chat-change"));
}
function openChat(id) {
  if (restoring && listOn && !busy && !panel) { requestedChat = id; return; }
  if (!canSwitch()) return;
  const c = chats.find((x) => x.id === id);
  if (!c) return;
  if (c === chat) { document.dispatchEvent(new Event("strata-chat-change")); return; }
  showChat(c);
}
function addChat(c) {
  chats.push(c);
  persist(H.cleanChat(c), true);
}
function startChat() {
  if (!canSwitch()) return;
  if (!messages.length && !chat.parent && !hasDraftWork(composerDraft())) {
    document.dispatchEvent(new Event("strata-chat-change"));
    $("input").focus();
    return;
  }
  const prev = chatId, c = H.newChat();
  addChat(c);
  showChat(c);
  $("input").focus();
  toast("info", tr("chat.newToast", "New chat"), tr("chat.newToastText", "The one you were in is in the list on the left."), 6000,
        {label: tr("undo", "Undo"), run: () => openChat(prev)});
}
// Read imports in picker order. A delayed file must not navigate away from another turn or replace a stream's target.
async function importChats(files) {
  if (!canSwitch()) return;
  const original = chat, turns = messages, before = messages.length, draft = draftStamp();
  let last;
  for (const file of Array.from(files || [])) {
    let text;
    try { text = await file.text(); }
    catch { toast("warn", tr("sidebar.importFailed", "Nothing to bring back"), file.name, 6000); continue; }
    if (!listOn || chatsLoading) return;
    const c = H.parseChatMarkdown(text);
    if (!c) { toast("warn", tr("sidebar.importFailed", "Nothing to bring back"), tr("sidebar.importFailedText", "This file has no chat turns in it. Choose a file saved with “Save this chat as Markdown”."), 6000); continue; }
    c.title = file.name.replace(/\.(md|markdown|txt)$/i, "");
    if (c.review && !await reviewLegacyChat(c)) continue;
    if (!listOn || chatsLoading) return;
    for (const m of c.messages) if (m.interrupted) m.meta = tr("chat.interrupted", "Interrupted");
    addChat(c);
    last = c;
    toast("info", tr("sidebar.imported", "Chat brought back"), file.name, 6000);
  }
  if (last && chat === original && messages === turns && messages.length === before && sameDraft(draft) &&
      !busy && !pending && !panel) showChat(last);
  else renderSidebar();
}
function draftStamp() {
  return {text:$("input").value, files:attachments.slice(), image:imageDraft()};
}
function sameDraft(stamp) {
  const image = imageDraft();
  return stamp.text === $("input").value && stamp.files.length === attachments.length &&
    stamp.files.every((item,i) => item === attachments[i]) &&
    stamp.image?.size === image?.size && stamp.image?.seed === image?.seed;
}
function purgeDeleted(id) {
  if (!store.get("purge." + id,0)) return;
  StrataDrafts.remove("chat:" + id);
  try { localStorage.removeItem("strata.purge." + id); } catch {}
}
function resumePurges() {
  try {
    for (const key of Object.keys(localStorage)) if (key.startsWith("strata.purge.")) {
      const id = key.slice("strata.purge.".length);
      const until = store.get("purge." + id,0);
      if (until) setTimeout(() => purgeDeleted(id),Math.max(0,until-Date.now()));
    }
  } catch {}
}
function deleteChat(c) {
  if (chatsLoading || !listOn) return;
  const i = chats.indexOf(c), wasOpen = c.id === chatId;
  if (i < 0 || (wasOpen && !canSwitch())) return;
  chats.splice(i, 1);
  sidebarCache = null;
  if (wasOpen) flushDraft();
  const owner = "chat:" + c.id;
  // A chat can be deleted from the sidebar before its draft has ever been
  // opened in this document. Keep that cold copy for the short Undo window.
  const cold = !wasOpen && !drafts.has(c) && StrataDrafts.has(owner)
    ? StrataDrafts.read(owner).catch(() => null) : null;
  let purge;
  const deleted = chatStore.remove(c.id);
  let replacement, unchanged;
  const placeholder = !chats.length;
  if (wasOpen) {
    replacement = newestChat() || H.newChat();
    if (placeholder) { chats.push(replacement); placeholders.add(replacement); }
    showChat(replacement);
    const turns = messages, count = turns.length, draft = draftStamp(), title = replacement.title;
    unchanged = () => messages === turns && messages.length === count && replacement.title === title && sameDraft(draft);
  } else renderSidebar();
  const restore = async (undo) => {
    if (chats.includes(c)) return;
    if (undo) {
      clearTimeout(purge);
      try { localStorage.removeItem("strata.purge." + c.id); } catch {}
      const old = cold ? await cold : drafts.get(c);
      // Show the local version for export even if a different tab has
      // already restored its own copy. Never replace that tab's data.
      const saved = chatStore.restore(H.cleanChat(c));
      saved.then(ok => { if (ok) didWrite(c.id); });
      const recover = async () => {
        if (!await saved) return;
        // A newly typed edit wins over a delayed Undo acknowledgement.
        if (!StrataDrafts.has(owner) && !await StrataDrafts.write(owner, old)) {
          draftIssues.add(owner);
          if (draftOwner() === owner) draftNotice();
        }
      };
      if (old && cold) await recover();
      else if (old) recover();
    }
    chats.splice(Math.min(i, chats.length), 0, c);
    sidebarCache = null;
    if (wasOpen && chat === replacement && listOn && !busy && !panel && !pending && !chatsLoading && unchanged()) {
      // Deleting the only chat creates a temporary empty row. Undo should not leave it behind.
      if (placeholder) chats.splice(chats.indexOf(replacement), 1);
      showChat(c);
    } else renderSidebar();
  };
  deleted.then((ok) => {
    if (!ok) restore(false);
    else {
      didWrite(c.id);
      if (chatStore.usable) {
        const expires = Date.now() + 6200;
        store.set("purge." + c.id,expires);
        purge = setTimeout(() => purgeDeleted(c.id),6200);
      }
    }
  });
  toast("info", tr("chat.deleted", "Chat deleted"), H.chatTitle(c, untitled()), 6000,
        {label: tr("undo", "Undo"), run: () => deleted.then(ok => { if (ok) restore(true); })});
}
// rename: the row turns into a field; Enter or a click outside keeps the name, Escape gives it up
function renameChat(row, c) {
  const title = row.querySelector(".chat-item__title");
  const input = node("input", "st-input chat-item__input");
  input.value = H.chatTitle(c, untitled());
  input.setAttribute("aria-label", tr("sidebar.nameFor", "Name for this chat"));
  title.replaceWith(input);
  input.focus(); input.select();
  let done = false;
  const finish = (keep) => {
    if (done) return;
    done = true;
    if (keep) {
      c.title = input.value.trim();
      if (busy && c === chat) saveChat({interrupted:true});
      else persist(H.cleanChat(c));
    }
    const restore = document.activeElement === input;
    title.textContent = title.title = H.chatTitle(c, untitled());
    input.replaceWith(title);
    // On blur keep the target of an in-progress click or Tab navigation alive.
    if (restore) {
      renderSidebar();
      const current = Array.from($("sidebar-list").querySelectorAll(".chat-item")).find((item) => item.dataset.id === c.id);
      (current?.querySelector("[data-rename]") || $("sidebar-search")).focus();
    }
  };
  const imeKey = StrataIme.watch(input);              // Enter and Escape inside an IME conversion are the IME's (#5071)
  input.addEventListener("keydown", (e) => {
    if (imeKey(e)) return;
    if (e.key === "Enter") { e.preventDefault(); finish(true); }
    else if (e.key === "Escape") { e.preventDefault(); e.stopPropagation(); finish(false); }
  });
  input.addEventListener("blur", () => finish(true));
}
function setSidebar(open, save) {
  sidebarOpen = open;
  $("sidebar").dataset.open = String(open);
  const t = open ? tr("sidebar.collapse", "Collapse the chat list") : tr("sidebar.expand", "Open the chat list");
  $("sidebar-toggle").title = t; $("sidebar-toggle").setAttribute("aria-label", t);
  $("sidebar-toggle").setAttribute("aria-expanded", String(open));
  if (save) store.set("sidebar", open);
}

// a chat that was branched from another says so, and links back while the original is still in the list
function renderParent() {
  const bar = $("chat-parent");
  const p = listOn && chat ? chat.parent : null;
  bar.hidden = !p;
  if (!p) return;
  const alive = chats.some((c) => c.id === p.id);
  bar.innerHTML = "";
  bar.appendChild(node("span", "muted", tr("branch.from", "Branched from “{title}”", {title: p.title})));
  if (alive) {
    const b = node("button", "st-btn st-btn--secondary", tr("branch.open", "Open the original"));
    b.type = "button";
    b.onclick = () => openChat(p.id);
    bar.appendChild(b);
  }
}

// ------------------------------------------------------------------ edit, regenerate, go back (#2615, #3823)
// Every change keeps the messages it replaced for one Undo: a new question, another chat or a reload ends it. The controls
// are off while an answer is written (stop it first), while something is open, and while a message waits to be sent.
const historyLocked = () => !!busy || !!panel || !!pending;
function clearUndo() { undoState = null; renderUndoBar(); }
function renderUndoBar() {
  let el = $("history-undo");
  if (!settings.chatEdit || !undoState) { if (el) el.remove(); return; }
  if (!el) {
    el = node("div", "history-undo");
    el.id = "history-undo";
    el.setAttribute("role", "status");
    el.innerHTML = "<span></span><button type=\"button\" class=\"st-btn st-btn--secondary\"></button>";
    el.querySelector("button").onclick = undoHistory;
    $("composer-notices").prepend(el);
  }
  el.querySelector("span").textContent = undoState.text;
  el.querySelector("button").textContent = tr("undo", "Undo");
  el.querySelector("button").disabled = historyLocked();
}
// replace the messages with `next`; text says what happened, for the Undo bar
function commit(next, text, defer = false) {
  copyReasoningScope(messages, next);
  undoState = {messages, text, inserted: undefined, draftBefore: null};
  setMessages(next);
  if (!defer) saveChat();
  renderChat();
  return undoState;
}
function undoHistory() {
  if (!settings.chatEdit || !undoState || historyLocked()) return false;
  const u = undoState;
  setMessages(u.messages);
  if (u.inserted && sameDraft(u.inserted) && u.draftBefore) {
    $("input").value = u.draftBefore.text;
    attachments = u.draftBefore.attachments;
    resetImageDraft(u.draftBefore.image);
    renderAttachments(); autosize(); saveDraft(u.spare);
    reviewDrafts();
  }
  undoState = null;
  saveChat();
  renderChat();
  $("input").focus();
  return true;
}
const hiddenText = (n) => tr("hist.hidden", {one: "{n} message hidden", other: "{n} messages hidden"}, {n});

function msgActions(m, i) {
  if (!settings.chatEdit || m.imageTask) return null;
  if (busy && busy.msg === m) return null;              // the answer being written has no buttons until it is done
  const row = node("div", "history-actions");
  const lock = historyLocked();
  const add = (label, title, run) => {
    const b = node("button", "st-btn st-btn--secondary", label);
    b.type = "button"; b.title = title; b.disabled = lock; b.onclick = run;
    row.appendChild(b);
  };
  const last = i === messages.length - 1;
  if (m.role === "assistant" || last) {
    add(tr("hist.regenerate", "Regenerate"), tr("hist.regenerateTitle", "Ask for a new answer to this question. Tools may run again."), () => regenerateAt(i));
  }
  if (m.role === "assistant") add(tr("hist.editAnswer", "Edit answer"), tr("hist.editAnswerTitle", "Correct the answer's text. No request is sent."), () => editAnswerAt(i));
  add(tr("hist.rewind", "Rewind to here"), tr("hist.rewindTitle", "Go back to this point in the chat"), () => openRewind(i));
  return row;
}
// true when a history change may start now (and says why not when it may not)
function historyReady() {
  if (!settings.chatEdit || chatsLoading) return false;
  if (busy) { stillWriting(); return false; }
  if (panel) { toast("warn", tr("hist.finishFirst", "Finish what is open first"), tr("hist.finishFirstText", "Save it or press Cancel.")); return false; }
  if (pending) { toast("warn", tr("hist.pendingFirst", "A message is waiting"), tr("hist.pendingFirstText", "Send it or take it back first.")); return false; }
  return true;
}
// the action rows under the messages follow the switch, without replacing any message (an answer may be streaming into one)
function syncActions() {
  for (const el of $("chat").querySelectorAll(".st-msg")) {
    const i = +el.dataset.i;
    const old = el.querySelector(".history-actions");
    if (old) old.remove();
    const row = messages[i] ? msgActions(messages[i], i) : null;
    if (row) el.appendChild(row);
  }
}
function closePanel() {
  if (!panel) return;
  const {el} = panel;
  const open = el.querySelector(".history-panel, .history-editor");
  if (open) open.remove();
  delete el.dataset.editing;
  panel = null;
  setBusy(!!busy);
}
function regenerateAt(i) {
  if (health === unknownModel || !historyReady()) return false;
  const plan = H.regenerate(messages, i);
  if (!plan) return false;
  if (H.lostAttachments(messages[plan.keep.length - 1])) {
    toast("warn", tr("hist.lostTitle", "Attachments need to be added again"), tr("hist.lostText", "This browser kept their names, not their contents. Start a new chat and attach them again."), 7000);
    return false;
  }
  commit(plan.keep, tr("hist.replaced", "The answer was replaced"), true);
  return generateReply();
}

// edit an answer: its text, in place. The old thinking and tool calls go, and so do the messages after it.
function editAnswerAt(i) {
  if (!historyReady() || !messages[i]) return false;
  const m = messages[i], el = $("chat").querySelector(`[data-i="${i}"]`);
  const later = messages.length - i - 1;
  const box = node("div", "history-editor");
  box.innerHTML = "<label></label><textarea class=\"st-input\" rows=\"6\"></textarea><p class=\"muted small\"></p>" +
    "<div class=\"history-editor__actions\"><button type=\"button\" class=\"st-btn st-btn--primary\" data-edit-save></button>" +
    "<button type=\"button\" class=\"st-btn st-btn--secondary\" data-edit-cancel></button></div>";
  const label = tr("hist.editLabel", "Edit the answer");
  box.querySelector("label").textContent = label;
  const input = box.querySelector("textarea");
  input.setAttribute("aria-label", label);
  input.value = m.text || "";
  box.querySelector("p").textContent = (later ? tr("hist.editRemoves", {one: "Saving hides the {n} message after it. ", other: "Saving hides the {n} messages after it. "}, {n: later}) : "") +
    tr("hist.editNote", "The answer's old thinking and tool calls are removed. No request is sent.");
  const save = box.querySelector("[data-edit-save]");
  save.textContent = tr("hist.save", "Save");
  box.querySelector("[data-edit-cancel]").textContent = tr("cancel", "Cancel");
  save.onclick = () => saveAnswerEdit(i, input.value);
  box.querySelector("[data-edit-cancel]").onclick = closePanel;
  const imeKey = StrataIme.watch(input);              // an Escape that cancels an IME conversion does not close the editor (#5071)
  input.onkeydown = (e) => {
    if (imeKey(e)) return;
    if (e.key === "Escape") { e.preventDefault(); e.stopPropagation(); closePanel(); }
    if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) { e.preventDefault(); save.click(); }
  };
  el.dataset.editing = "true";
  el.appendChild(box);
  panel = {kind: "edit", index: i, el};
  setBusy(!!busy);
  input.focus();
  input.scrollIntoView({block: "nearest"});
  return true;
}
function saveAnswerEdit(i, text) {
  if (busy || !panel || panel.kind !== "edit" || panel.index !== i) return false;
  if (typeof text !== "string" || !text.trim()) { toast("warn", tr("hist.empty", "The answer is empty"), tr("hist.emptyText", "Write something before saving.")); return false; }
  const plan = H.editAnswer(messages, i, text, tr("hist.edited", "Edited"));
  if (!plan) return false;
  closePanel();
  commit(plan.keep, plan.hidden ? tr("hist.editedHidden", {one: "Answer edited, {n} message hidden", other: "Answer edited, {n} messages hidden"}, {n: plan.hidden})
                                : tr("hist.editedOnly", "Answer edited"));
  return true;
}

// "Rewind to here" asks what to do (#3823): go back HERE (this chat, with an Undo) or BRANCH (a new chat, this one stays)
function openRewind(i) {
  if (!historyReady() || !messages[i]) return false;
  const m = messages[i], el = $("chat").querySelector(`[data-i="${i}"]`);
  const user = m.role === "user";
  const box = node("div", "history-panel");
  box.setAttribute("role", "group");
  box.setAttribute("aria-label", tr("rewind.title", "Rewind to here"));
  const choice = (label, text, run, primary) => {
    const row = node("div", "history-choice");
    const b = node("button", `st-btn ${primary ? "st-btn--primary" : "st-btn--secondary"}`, label);
    b.type = "button"; b.onclick = run;
    row.appendChild(b);
    row.appendChild(node("span", "muted small", text));
    box.appendChild(row);
  };
  choice(user ? tr("rewind.hereUser", "Edit and send again here") : tr("rewind.hereAnswer", "Continue from here"),
         tr("rewind.consequence","Replacing this chat hides later messages. Undo ends when you send, switch chats or reload."),
         () => rewindHere(i), !listOn);
  const replace = box.lastElementChild;
  if (listOn) {
    choice(tr("rewind.branch", "Branch from here"),
           user ? tr("rewind.branchUserText", "Starts a new chat with the messages before this one, and puts your message in its box. This chat stays as it is.")
                : tr("rewind.branchAnswerText", "Starts a new chat with the messages up to this answer. This chat stays as it is."),
           () => branchHere(i), true);
    box.append(replace);
  } else {
    box.appendChild(node("p", "muted small", tr("rewind.noList", "To start a new chat from here instead, turn on Saved chats in Chat settings.")));
  }
  const cancel = node("button", "st-btn st-btn--secondary", tr("cancel", "Cancel"));
  cancel.type = "button"; cancel.onclick = closePanel;
  box.appendChild(cancel);
  box.onkeydown = (e) => { if (e.key === "Escape") { e.preventDefault(); closePanel(); } };
  el.appendChild(box);
  panel = {kind: "rewind", index: i, el};
  setBusy(!!busy);
  box.querySelector("button").focus();
  box.scrollIntoView({block: "nearest"});
  return true;
}
function fillBox(draft, source) {
  resetImageDraft();
  $("input").value = draft.text;
  attachments = [...draft.images, ...draft.files];
  if (draft.lost) markMissingFiles(source);
  renderAttachments();
  autosize();
  saveDraft();
}
function rewindHere(i) {
  if (!settings.chatEdit || busy || pending || !panel || panel.kind !== "rewind") return false;     // called from the open panel
  const source = messages[i], plan = H.rewind(messages, i);
  if (!plan) return false;
  const draftBefore = composerDraft();
  closePanel();
  const u = commit(plan.keep, plan.hidden ? hiddenText(plan.hidden) : tr("hist.nothingHidden", "Back at this message"));
  if (plan.draft) {
    u.draftBefore = draftBefore;
    u.spare = keepAside(draftBefore);
    fillBox(plan.draft, source); u.inserted = draftStamp();
  }
  $("input").focus();
  return true;
}
function branchHere(i) {
  if (!listOn || busy || pending || !panel || panel.kind !== "rewind") return false;
  const source = messages[i], plan = H.rewind(messages, i);
  if (!plan) return false;
  closePanel();
  const prev = chatId;
  const c = H.branch(chat, plan.keep, plan.keep.length, tr("branch.title", "Branch of {title}", {title: H.chatTitle(chat, untitled())}));
  addChat(c);
  showChat(c);
  if (plan.draft) fillBox(plan.draft, source);
  $("input").focus();
  toast("info", tr("branch.started", "Branch started"), tr("branch.startedText", "The chat you were in is unchanged, in the list on the left."), 8000,
        {label: tr("branch.back", "Back to it"), run: () => openChat(prev)});
  return true;
}

// ------------------------------------------------------------------ wiring (called once by app.js)
function initChats() {
  singleOwner = store.get("singleOwner", "one");
  chatsLoading = false;
  singleSnapshot = readSingle();
  // Language and draft storage initialize asynchronously. Pair history with
  // the exact version we inspected, even if another tab sent during startup.
  try { messages = JSON.parse(singleSnapshot || "[]"); } catch { messages = null; }
  if (!readableTurns(messages) || (!messages.length && singleSnapshot != null && store.get("chat", null) === null)) {
    // Don't automatically overwrite a damaged single-chat record when starting a new conversation.
    messages = [];
    singleChanged = true;
    warnStorage("unreadable");
  }
  $("sidebar-toggle").onclick = () => setSidebar(!sidebarOpen, !matchMedia("(max-width: 760px)").matches);
  $("sidebar-new").onclick = startChat;
  $("sidebar-import").onclick = () => $("sidebar-import-file").click();
  $("sidebar-import-file").addEventListener("change", (e) => { importChats(e.target.files); e.target.value = ""; });
  $("sidebar-search").addEventListener("input", () => {
    sidebarQuery = $("sidebar-search").value;
    sidebarLimit = sidebarPage;
    $("sidebar-list").scrollTop = 0;
    clearTimeout(queryTimer);
    if (sidebarQuery && chats.length > sidebarPage) queryTimer = setTimeout(renderSidebar, 90);
    else renderSidebar();
  });
  $("sidebar-list").addEventListener("click", (e) => {
    // a click inside the rename field is caret placement, not a click on the row: the row's handler would open the chat,
    // which re-renders the list and takes the field away mid-click
    if (e.target.closest(".chat-item__input")) return;
    const row = e.target.closest(".chat-item");
    if (!row) return;
    const c = chats.find((x) => x.id === row.dataset.id);
    if (!c) return;
    if (e.target.closest("[data-delete]")) { deleteChat(c); return; }
    if (e.target.closest("[data-rename]")) { renameChat(row, c); return; }
    openChat(c.id);
  });
  // a narrow screen starts with the list closed so the chat has room
  setSidebar(store.get("sidebar", true) && !matchMedia("(max-width: 760px)").matches, false);
}

// serve/web/history.js - what the chat history does to a list of messages. Pure functions: no page, no storage, no clock of
// their own, so they can be tested alone (serve/test_web_history.js). app.js draws the controls and keeps the state.
//
// One design for five proposals (see docs/DETAILS.md, "The web page"):
//   #2615 (uppet)         edit your question, correct an answer, regenerate, go back, undo
//   #1787 (Scotty-Hudson)  saved chats in a list, kept in this browser (IndexedDB), renamed, deleted, searched
//   #3823 (xvcezrqpbxtpzblrt) "Rewind to here" asks: edit and send again HERE, or BRANCH into a new chat
//   #3550 / #4004           the header's Load / Unload; sending while an answer is being written (app.js)
// A message list is an array of {role, text, time, images, files, reasoning, tools, meta, ...}; an attachment that was read
// in this page has its contents (image url, file text), one that came back from the browser's store has its name only.
"use strict";
(function (root) {
  const TITLE_MAX = 60;

  const newChatId = (now, rnd) => `c${now.toString(36)}${Math.floor(rnd * 1e6).toString(36)}`;
  function newChat(now = Date.now(), rnd = Math.random()) {
    return {id: newChatId(now, rnd), title: "", time: now, messages: []};
  }
  // the name in the list: what the user called it, else the first line of their first question, else the caller's word for "new"
  function chatTitle(c, untitled = "New chat") {
    if (c.title) return c.title;
    const first = (c.messages.find((m) => m.role === "user") || {}).text || "";
    const line = first.indexOf("\n");
    return first.slice(0, line === -1 ? first.length : line).trim().slice(0, TITLE_MAX) || untitled;
  }

  // pictures and files are kept as their names only: a data URL would fill the browser's storage
  // a picture keeps its small preview (thumb) when it has one; records saved before that still clean to names alone
  // (#5998 review) only a preview this page makes is kept: a JPEG data URL of at most THUMB_MAX_CHARS, so a stored chat stays small
  const THUMB_SIDE = 480, THUMB_QUALITY = 0.72, THUMB_MAX_CHARS = 200000, THUMB_WAIT_MS = 5000;
  const validThumb = (t) => typeof t === "string" && t.length <= THUMB_MAX_CHARS && /^data:image\/jpeg;base64,[A-Za-z0-9+/]+=*$/.test(t);
  const cleanMessages = (list) => list.map((m) => ({...m, images: (m.images || []).map((i) => (validThumb(i.thumb) ? {name: i.name, thumb: i.thumb} : {name: i.name})),
                                                    files: (m.files || []).map((f) => ({name: f.name}))}));
  // Null for a failed or unsupported thumbnail. Decode failures can also flag a corrupt original.
  // Never reject or block a draft indefinitely.
  function makeThumb(dataUrl, deps, waitMs = THUMB_WAIT_MS) {
    return new Promise((resolve) => {
      let settled = false;
      const done = (v) => { if (!settled) { settled = true; clearTimeout(timer); resolve(v); } };
      const timer = setTimeout(() => done(null), waitMs);
      try {
        const im = deps.makeImage();
        im.onerror = () => { if (!settled) deps.onDecodeError?.(); done(null); };
        im.onload = () => {
          try {
            const w = im.naturalWidth || im.width, h = im.naturalHeight || im.height;
            if (!(w > 0 && h > 0)) return done(null);
            const s = Math.min(1, THUMB_SIDE / Math.max(w, h));
            const c = deps.makeCanvas();
            c.width = Math.max(1, Math.round(w * s)); c.height = Math.max(1, Math.round(h * s));
            const ctx = c.getContext("2d");
            if (!ctx) return done(null);
            ctx.drawImage(im, 0, 0, c.width, c.height);
            const out = c.toDataURL("image/jpeg", THUMB_QUALITY);
            done(validThumb(out) ? out : null);
          } catch (e) { done(null); }
        };
        im.src = dataUrl;
      } catch (e) { done(null); }
    });
  }
  const cleanChat = (c) => ({...c, messages: cleanMessages(c.messages)});

  // "today" | "yesterday" | "week" | "month" | "older", by calendar days back from now
  function groupKey(t, now = Date.now()) {
    // Group by local calendar day, including 23-hour or 25-hour DST transitions.
    const day = (d) => Date.UTC(d.getFullYear(), d.getMonth(), d.getDate());
    const days = (day(new Date(now)) - day(new Date(t))) / 86400000;
    if (days <= 0) return "today";
    if (days === 1) return "yesterday";
    if (days <= 7) return "week";
    if (days <= 30) return "month";
    return "older";
  }
  // the list for a search box: titles and message text, newest first
  function filterChats(chats, query, untitled) {
    const q = String(query || "").trim().toLowerCase();
    return chats.filter((c) => !q || chatTitle(c, untitled).toLowerCase().includes(q) ||
                               c.messages.some((m) => (m.text || "").toLowerCase().includes(q)))
                .sort((a, b) => b.time - a.time);
  }

  // Can a user turn be sent again as it was? A picture or file that came back from the browser's store has only its name.
  const lostAttachments = (m) => ((m.images || []).filter((x) => !x.url).length + (m.files || []).filter((x) => typeof x.text !== "string").length);
  // what goes back into the message box when a user turn is edited: its text and the attachments that still have contents
  function draftOf(m) {
    return {text: m.text || "",
            images: (m.images || []).filter((x) => x.url).map((x) => ({kind: "image", name: x.name, url: x.url})),
            files: (m.files || []).filter((x) => typeof x.text === "string").map((x) => ({kind: "file", name: x.name, text: x.text})),
            lost: lostAttachments(m)};
  }

  // "Rewind to here" on message i. A user turn goes back into the box and leaves the list; an answer stays and the list ends
  // with it. {keep, draft, hidden}: the messages that stay, the draft for the box (null for an answer), how many are hidden.
  function rewind(messages, i) {
    const m = messages[i];
    if (!m) return null;
    if (m.role === "user") return {keep: messages.slice(0, i), draft: draftOf(m), hidden: messages.length - i};
    return {keep: messages.slice(0, i + 1), draft: null, hidden: messages.length - i - 1};
  }
  // Regenerate the answer at i (or the last user turn): the list up to and including the user turn before it
  function regenerate(messages, i) {
    let u = i;
    while (u >= 0 && messages[u] && messages[u].role !== "user") u--;
    if (u < 0 || !messages[u]) return null;
    return {keep: messages.slice(0, u + 1), hidden: messages.length - u - 1};
  }
  // Edit the answer at i: its text replaced, its thinking, tool calls, error and stats dropped, everything after it hidden
  function editAnswer(messages, i, text, meta = "Edited") {
    const m = messages[i];
    if (!m || m.role !== "assistant") return null;
    return {keep: [...messages.slice(0, i), {role: "assistant", text, time: m.time, meta}], hidden: messages.length - i - 1};
  }
  // A branch: a new chat that starts with a copy of the first `end` messages. The original is not touched. The title says
  // where it came from and stays: the first question does not rename it (the first-message case of #3823).
  function branch(chat, messages, end, title, now = Date.now(), rnd = Math.random()) {
    const copy = JSON.parse(JSON.stringify(messages.slice(0, end)));
    return {...newChat(now, rnd), title, parent: {id: chat.id, title: chatTitle(chat)}, messages: copy};
  }

  // Lengths in UTF-16 code units let Markdown stay readable and verbatim, even if a
  // message contains an entire exported chat. Never scan message text for delimiters.
  const CHAT_HEADER = "<!-- strata-chat:1 -->\n\n";
  const CHAT_END = "<!-- /strata-chat -->\n";
  const TURN_HEADER = /<!-- strata-turn (user|assistant) (\d+) (\d+) ([01]) ([01]) -->\n/y;
  function displayTail(text, stopped, interrupted) {
    let open = null, indent = "";
    for (const line of text.split(/\r\n?|\n/)) {
      if (!open) {
        const marker = line.match(/^ {0,3}(?:[-*+]|\d{1,9}[.)])[ \t]+/);
        indent = marker ? " ".repeat(marker[0].length) : "";
        open = fenceOf(line.slice(indent.length));
      } else if (closesFence(line.slice(line.startsWith(indent) ? indent.length : 0), open)) open = null;
    }
    // Close unfinished code for Markdown readers only. The source length excludes this tail.
    return (open ? "\n" + indent + open : "") +
      (interrupted ? "\n\n*Interrupted*" : stopped ? "\n\n*Stopped*" : "") + "\n\n";
  }
  function traceBlock(label, value) {
    const safe = (s) => String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
    return `<details><summary>${safe(label)}</summary>\n\n<pre>${safe(value)}</pre>\n\n</details>\n\n`;
  }
  function chatMarkdown(messages, model, includeDetails = false) {
    const name = String(model || "Assistant").replace(/[\r\n]+/g, " ");
    const turns = messages.map((m) => {
      const text = m.text || "";
      let prefix = `## ${m.role === "user" ? "You" : name}\n\n`;
      if (includeDetails) {
        if (m.reasoning) prefix += traceBlock("Thinking", m.reasoning);
        for (const t of m.tools || []) {
          const label = `Tool ${t.server ? t.server + " / " : ""}${t.tool || t.name}`;
          prefix += traceBlock(label, JSON.stringify(t.arguments || {}, null, 2) +
            (t.result == null ? "" : "\n\n" + t.result));
        }
      }
      return `<!-- strata-turn ${m.role} ${prefix.length} ${text.length} ${+!!m.stopped} ${+!!m.interrupted} -->\n` +
        prefix + text + displayTail(text, m.stopped, m.interrupted);
    });
    return CHAT_HEADER + turns.join("") + CHAT_END;
  }
  function readChat(text, now, rnd) {
    if (!text.startsWith(CHAT_HEADER)) return null;
    const chat = newChat(now, rnd);
    let at = CHAT_HEADER.length;
    while (!text.startsWith(CHAT_END, at)) {
      TURN_HEADER.lastIndex = at;
      const match = TURN_HEADER.exec(text);
      if (!match) return null;
      const [, role, prefix, length, stopped, interrupted] = match;
      at = TURN_HEADER.lastIndex + Number(prefix);
      const m = {role, text: text.slice(at, at + Number(length)), time: now};
      if (stopped === "1") m.stopped = true;
      if (interrupted === "1") m.interrupted = true;
      at += Number(length);
      const tail = displayTail(m.text, m.stopped, m.interrupted);
      if (!text.startsWith(tail, at)) return null;
      at += tail.length;
      chat.messages.push(m);
    }
    return chat.messages.length && at + CHAT_END.length === text.length ? chat : null;
  }

  // Legacy downloads have no turn markers. Keep the candidate headings around
  // until the user can check which ones were actually part of a message.
  const headingOf = (line) => { const h = line.match(/^## (.+)$/); return h ? h[1].trim() : null; };
  // the two blocks the export writes for itself (app.js, "Save this chat as Markdown")
  const EXPORTED_BLOCK = /^<details>\s*<summary>(?:Thinking|Tool\b[^<]*)<\/summary>/;
  // drop those blocks and keep every other line; `open` counts the block's own <details> still open, so a block that
  // holds a nested one is dropped whole and a line that merely mentions the tag does not close it early
  function dropExportedBlocks(text) {
    const kept = [];
    let open = 0, fence = null;
    for (const line of String(text || "").split("\n")) {
      if (!open) {
        if (fence) { if (closesFence(line, fence)) fence = null; kept.push(line); continue; }
        fence = fenceOf(line);
      }
      const t = line.trim();
      if (open) {
        if (t.startsWith("<details")) open += 1;
        if (t.startsWith("</details>") && --open <= 0) open = 0;
        continue;
      }
      if (EXPORTED_BLOCK.test(t)) { open = t.includes("</details>") ? 0 : 1; continue; }
      kept.push(line);
    }
    return kept;
  }
  const fenceOf = (line) => {
    const f = line.match(/^ {0,3}(`{3,}|~{3,})(.*)$/);
    return f && (f[1][0] === "~" || !f[2].includes("`")) ? f[1] : null;
  };
  const closesFence = (line, open) => {
    const m = line.match(/^ {0,3}(`{3,}|~{3,})[ \t]*$/);
    return !!m && m[1][0] === open[0] && m[1].length >= open.length;
  };
  function legacyMessages(sections, now) {
    const messages = [];
    for (const {role, heading, body} of sections) {
      if (role === "section") messages.at(-1).text += "\n" + heading + "\n" + body;
      else messages.push({role, text: body, time: now});
    }
    for (const m of messages) m.text = m.text.trim();
    return messages.filter((m) => m.text);
  }
  function parseChatMarkdown(text, now = Date.now(), rnd = Math.random()) {
    text = String(text || "").replace(/^\uFEFF/, "");
    // A damaged or unsupported framed file must never fall back to guessing speakers.
    if (text.startsWith("<!-- strata-chat:")) return readChat(text, now, rnd);
    if (text.includes("<!-- strata-turn ") || text.includes(CHAT_END)) return null;
    const lines = dropExportedBlocks(text.replace(/\r\n?/g, "\n"));
    const sections = [];
    let fence = null, model = null, ambiguous = false;
    for (const line of lines) {
      if (fence) {
        if (closesFence(line, fence)) fence = null;
      } else {
        fence = fenceOf(line);
        const name = headingOf(line);
        if (name) {
          if (name !== "You" && !model) model = name;
          const role = name === "You" ? "user" : name === model ? "assistant" : "section";
          if (role !== (sections.length % 2 ? "assistant" : "user")) ambiguous = true;
          sections.push({role, heading: line, lines: []});
          continue;
        }
      }
      if (sections.length) sections.at(-1).lines.push(line);
    }
    for (const s of sections) {
      s.body = s.lines.join("\n");
      delete s.lines;
      if (!s.body.trim()) ambiguous = true;
    }
    const messages = legacyMessages(sections, now);
    if (!messages.length) return null;
    const chat = {...newChat(now, rnd), messages};
    if (ambiguous || fence || sections.length > 2) chat.review = sections;
    return chat;
  }

  // #5508: Stop stays a plain stop. A reply Stop left with thinking and no answer can be finished on request: the last reply of the
  // chat, stopped by the person (not cut by an interjection), no error, no tool calls, not finished this way already, and nothing running.
  const FINISH_CHARS = 6000;
  function canFinishFromThinking(messages, m, busy = false) {
    return !busy && !!m && m.role === "assistant" && !!m.stopped && !m.interrupted && !m.error && !m.fromThinking && !!m.reasoning &&
      !String(m.text || "").trim() && !(m.tools || []).length && messages[messages.length - 1] === m;
  }
  // The one user turn the finishing request adds after the history: what was worked out (its last FINISH_CHARS characters) and the
  // request for the answer alone. It goes with thinking off, so the model reads its answer off this instead of thinking again.
  function finishTurn(reasoning, max = FINISH_CHARS) {
    const text = String(reasoning || "");
    const worked = text.length > max ? `…${text.slice(-max)}` : text;
    return {role: "user", content: "Your reasoning was cut off before you answered. This is what you worked out so far:\n\n" +
      `${worked}\n\nAnswer my last question now, briefly, from this. Do not reason again.`};
  }

  const api = {TITLE_MAX, newChat, chatTitle, cleanMessages, cleanChat, groupKey, filterChats, lostAttachments, draftOf, rewind,
               regenerate, editAnswer, branch, THUMB_MAX_CHARS, validThumb, makeThumb, chatMarkdown, parseChatMarkdown, legacyMessages, FINISH_CHARS, canFinishFromThinking, finishTurn};
  root.StrataHistory = api;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
})(typeof globalThis !== "undefined" ? globalThis : this);

"use strict";
const $ = id => document.getElementById(id);
const theme = matchMedia("(prefers-color-scheme: dark)");
const narrow = matchMedia("(max-width: 880px)");
const keyName = "strata.monitor.key";
let apiKey = "", preference = "";
try { apiKey = sessionStorage.getItem(keyName) || ""; } catch {}
try { preference = localStorage.getItem("strata.theme"); } catch {}
function applyTheme() {
  const dark = preference === "dark" || (preference !== "light" && theme.matches);
  document.documentElement.dataset.theme = dark ? "dark" : "light";
}
theme.addEventListener("change", applyTheme);
window.addEventListener("storage", event => {
  if (event.key === "strata.theme" || !event.key) { preference = event.newValue; applyTheme(); }
});
applyTheme();

let records = [], selected = null, detail = null, pane = "input";
let operating = false, actionError = "", timer, polling, reading, copyTimer;
let unavailable = false, listStatus = "Connecting…";
const denied = error => error.status === 401 || error.status === 403;
const seconds = n => Number.isFinite(n) && n >= 0 ? n.toFixed(2) + " s" : "—";
const speed = n => Number.isFinite(n) && n >= 0 ? n.toFixed(1) : "—";
const active = r => !["completed", "error", "disconnected"].includes(r.state);
// Use engine timings and exclude single tokens, for which there is no decode interval.
function averageDecodeSpeed(rows) {
  let tokens = 0, ms = 0;
  for (const r of rows) {
    const t = r.timings;
    if (!t) continue;
    const n = t.predicted_n, d = t.predicted_ms;
    if (Number.isFinite(n) && Number.isFinite(d) && n >= 2 && d > 0) { tokens += n; ms += d; }
  }
  return ms > 0 ? tokens / (ms / 1000) : null;
}
function text(id, value) { const el = $(id); if (el.textContent !== String(value)) el.textContent = value; }
function notice(message) { $("error").hidden = !message; text("error", message || ""); }

async function api(path, controller, post = false) {
  const timeout = setTimeout(() => controller.abort(), post ? 300000 : 12000);
  try {
    const headers = apiKey ? {Authorization:"Bearer " + apiKey} : {};
    const options = {headers, signal:controller.signal, cache:"no-store"};
    if (post) { headers["Content-Type"] = "application/json"; options.method = "POST"; options.body = "{}"; }
    const response = await fetch(path, options);
    const value = await response.json().catch(() => null);
    if (!response.ok) throw Object.assign(new Error(value?.error?.message || "HTTP " + response.status), {status:response.status});
    if (!value) throw new Error("Missing response");
    return value;
  } finally { clearTimeout(timeout); }
}

function auth(open) {
  $("auth").hidden = !open;
  $("key").setAttribute("aria-expanded", String(open));
  if (!open) $("api-key").value = "";
}

// Keep existing buttons so a two-second poll never drops keyboard focus or scroll position.
const buttons = new Map();
const time = new Intl.DateTimeFormat(undefined,{timeStyle:"medium"});
function list() {
  const query = $("search").value.trim().toLowerCase(), filter = $("filter").value;
  const visible = records.filter(r => (filter === "all" || (filter === "active" ? active(r) :
    filter === "error" ? ["error","disconnected"].includes(r.state) : r.state === filter)) &&
    (!query || [r.id, r.path, r.model].join(" ").toLowerCase().includes(query)));
  const ids = new Set(visible.map(r => r.id));
  if (selected && !visible.some(r => r.id === selected.id && r.started_at === selected.started_at)) {
    if ($("detail").contains(document.activeElement)) $("search").focus();
    closeDetail(false);
  }
  for (const [id, button] of buttons) if (!ids.has(id)) {
    if (button === document.activeElement) $("search").focus();
    button.remove(); buttons.delete(id);
  }
  $("no-results").hidden = !!visible.length;
  $("reset-filters").hidden = !!visible.length || !records.length;
  if (!visible.length) text("empty-label", listStatus || (records.length ? "No matching requests." : "No requests yet. API calls will appear here."));
  let previous = $("no-results");
  const focus = document.activeElement;
  const stop = $("requests").contains(focus) ? focus : buttons.get(selected?.id);
  for (const [i,r] of visible.entries()) {
    let b = buttons.get(r.id);
    if (!b) {
      b = document.createElement("button");
      b.className = "request";
      b.dataset.request = r.id;
      const row = document.createElement("span");
      row.className = "row";
      const when = document.createElement("span");
      const tag = document.createElement("span");
      tag.className = "tag";
      row.append(when, tag);
      const endpoint = document.createElement("span");
      endpoint.className = "endpoint";
      const meta = document.createElement("span");
      meta.className = "small";
      b.append(row, endpoint, meta);
      b.setAttribute("aria-controls","selection");
      buttons.set(r.id, b);
    }
    const label = [r.id,seconds(r.wallclock_s),r.stream ? "Stream" : "JSON",r.http_status && "HTTP " + r.http_status].filter(Boolean).join(" · ");
    const stamp = [r.started_at,r.path,r.state,label].join("\n");
    if (b.stamp !== stamp) {
      b.stamp = stamp;
      const [row,endpoint,meta] = b.children;
      row.firstChild.textContent = Number.isFinite(r.started_at) ? time.format(r.started_at * 1000) : "—";
      row.lastChild.textContent = r.state;
      row.lastChild.className = "tag " + r.state;
      endpoint.textContent = "POST " + r.path;
      meta.textContent = label;
    }
    if (previous.nextSibling !== b) previous.after(b);
    previous = b;
    const pressed = String(selected?.id === r.id);
    if (b.getAttribute("aria-pressed") !== pressed) b.setAttribute("aria-pressed", pressed);
    const tab = (stop ? b === stop : i === 0) ? 0 : -1;
    if (b.tabIndex !== tab) b.tabIndex = tab;
  }
}
$("reset-filters").onclick = () => {
  $("search").value = "";
  $("filter").value = "all";
  $("search").focus();
  list();
};
$("requests").onclick = event => {
  const b = event.target.closest(".request");
  const r = b && records.find(item => String(item.id) === b.dataset.request);
  if (!r) return;
  if (selected?.id === r.id) return closeDetail(true);
  closeDetail(false);
  selected = r;
  b.setAttribute("aria-pressed","true");
  $("workspace").classList.add("inspecting");
  $("selection").hidden = false; $("no-selection").hidden = true;
  text("detail-title", r.id + " · " + r.path);
  text("detail-time", Number.isFinite(r.started_at) ? new Date(r.started_at * 1000).toLocaleString() : "");
  text("detail-status", r.state); $("detail-status").className = "tag " + r.state;
  text("detail-message","Loading details…");
  if (narrow.matches) {
    $("close-detail").focus({preventScroll:true});
    $("detail").scrollIntoView({block:"start"});
  }
  showDetail();
};
function clearBody() {
  clearTimeout(copyTimer);
  detail = null;
  $("detail-body").hidden = $("copy").disabled = true;
  for (const id of ["content","content-note","detail-error","copy-result"]) text(id,"");
  for (const field of $("detail-body").querySelectorAll(".fact b")) field.textContent = "";
}
function closeDetail(restore) {
  reading?.abort(); reading = null;
  const button = buttons.get(selected?.id);
  button?.setAttribute("aria-pressed","false");
  selected = null;
  unavailable = false;
  clearBody();
  $("selection").hidden = true;
  $("no-selection").hidden = false; $("workspace").classList.remove("inspecting");
  for (const id of ["detail-title","detail-time","detail-status","detail-message"]) text(id,"");
  if (restore) (button || $("search")).focus();
}
$("close-detail").onclick = () => closeDetail(true);

function content() {
  if (!detail) return;
  const raw = detail[pane];
  let value = typeof raw === "string" ? raw : raw == null ? "" : JSON.stringify(raw, null, 2);
  if (pane === "output" && /^\s*[\[{]/.test(value)) {
    try { value = JSON.stringify(JSON.parse(value), null, 2); } catch {}
  }
  $("copy").disabled = !value;
  text("content", value || (pane === "response" && detail.stream ? "Streamed response. See Output for the model’s answer." : "No content."));
  const note = {input:"Original request body.",output:detail.error ? "Raw model output. The API returned an error." : "Model answer. JSON is formatted for readability.",
    reasoning:"Reasoning, when enabled.",response:"API response body."};
  text("content-note", note[pane] + (detail[pane + "_truncated"] ? " Only the first 256K characters were captured." : ""));
}
async function showDetail() {
  // A completed capture can be large. Fetch it once per selection, never on every tick.
  if (!selected || reading || unavailable || (detail && !active(detail))) return;
  const request = reading = new AbortController();
  try {
    const value = await api("/api/requests?id=" + encodeURIComponent(selected.id), request);
    if (request !== reading) return;
    if (value.id !== selected.id || value.started_at !== selected.started_at) {
      closeDetail(true);
      return;
    }
    const first = !detail;
    const redraw = first || value[pane] !== detail[pane] || value.state !== detail.state ||
      value[pane + "_truncated"] !== detail[pane + "_truncated"];
    detail = value;
    text("detail-message",""); $("detail-body").hidden = false;
    text("detail-status", value.state); $("detail-status").className = "tag " + value.state;
    text("detail-wall", seconds(value.wallclock_s ?? (active(value) ? Date.now()/1000 - value.started_at : null)));
    text("detail-load", seconds(value.load_s)); text("detail-queue", seconds(value.queue_s)); text("detail-first", seconds(value.first_token_s));
    text("detail-prompt", value.usage?.prompt_tokens ?? value.usage?.input_tokens ?? "—");
    text("detail-tokens", value.usage?.completion_tokens ?? value.usage?.output_tokens ?? "—");
    text("detail-speed", speed(value.timings?.predicted_n < 2 ? null : value.timings?.predicted_per_second));
    text("detail-format", value.response_format?.type || value.response_format || "text");
    $("detail-error").hidden = !value.error; text("detail-error", value.error?.message || value.error || "");
    if (redraw) content();
    if (first) $("content").scrollTop = 0;
  } catch (error) {
    if (request !== reading) return;
    if (denied(error)) return disconnected(true);
    if ($("detail-body").contains(document.activeElement)) $("close-detail").focus();
    clearBody();
    unavailable = error.status === 404;
    text("detail-message", unavailable ? "This request is no longer available. Choose another request." : "Couldn’t load details. Retrying…");
  } finally { if (reading === request) reading = null; }
}

function stopPoll() { clearTimeout(timer); polling?.abort(); polling = null; }
// Forget the preceding server response immediately, including while a new key is being checked.
function clearReadings(message, state) {
  stopPoll();
  closeDetail(false);
  listStatus = message;
  records = []; list();
  text("updated",message);
  text("loaded",state); $("model-state").className = "value";
  for (const id of ["model","count","wall","speed","active"]) text(id,"—");
  $("load").disabled = $("unload").disabled = true;
  $("load").hidden = $("unload").hidden = true;
}
function disconnected(locked) {
  const hadFocus = $("workspace").contains(document.activeElement);
  clearReadings(locked ? "API key required" : "Disconnected · retrying", locked ? "Locked" : "Offline");
  if (locked) auth(true);
  if (hadFocus) $(locked ? "api-key" : "search").focus();
  notice(locked ? "Enter a valid server API key to connect." : "Can’t reach the API. Check that the server is running.");
  if (!locked && !document.hidden) timer = setTimeout(refresh, 4000);
}
async function refresh() {
  stopPoll();
  if (operating || document.hidden) return;
  const request = polling = new AbortController();
  try {
    const [status, history] = await Promise.all([api("/v1/status",request), api("/api/requests",request)]);
    if (polling !== request) return;
    if (!Array.isArray(history.requests)) throw new Error("Missing request list");
    listStatus = "";
    records = history.requests;
    const loaded = history.loaded ?? status.loaded;
    const inflight = Math.max(status.activity?.in_flight || 0, records.filter(active).length);
    const loading = records.some(r => r.state === "loading");
    text("loaded", loading ? "Loading…" : inflight ? "In use" : loaded ? "Loaded" : "Unloaded");
    $("model-state").className = "value " + (inflight ? "busy" : loaded ? "loaded" : "");
    text("model", status.model || "—"); text("count", records.length);
    text("active", inflight ? inflight + " active or queued" : !loaded && (history.auto_load ?? status.auto_load) ? "Auto-load on request" : "No active requests");
    const finished = records.filter(r => !active(r));
    text("wall",seconds(finished[0]?.wallclock_s)); text("speed",speed(averageDecodeSpeed(finished)));
    $("load").hidden = Boolean(loaded); $("unload").hidden = !loaded;
    $("load").disabled = Boolean(inflight) || loaded !== false;
    $("unload").disabled = Boolean(inflight) || loaded !== true;
    list(); showDetail();
    text("updated","Updated " + time.format(Date.now()));
    notice(actionError);
    timer = setTimeout(refresh, 2000);
  } catch (error) { if (polling === request) disconnected(denied(error)); }
}

async function control(load) {
  if (operating || $(load ? "load" : "unload").disabled) return;
  if (!load && !confirm("Unload the model to free GPU memory? The next request will load it again.")) return;
  stopPoll(); operating = true; actionError = ""; notice("");
  $("load").disabled = $("unload").disabled = $("key").disabled = true;
  auth(false);
  text("loaded",load ? "Loading…" : "Unloading…");
  let locked = false;
  try {
    const value = await api(load ? "/load" : "/unload", new AbortController(), true);
    if (value.status === "busy") actionError = "Model is in use. Try again when requests finish.";
    else if (value.status === "unsupported") actionError = "This server doesn’t support that action.";
    else if (value.error) actionError = value.error.message || "The server could not complete this action.";
  } catch (error) {
    locked = denied(error);
    actionError = error.name === "AbortError" ? "Action timed out. Check model status before retrying." : error.message;
  } finally {
    operating = $("key").disabled = false;
    if (locked) disconnected(true); else refresh();
  }
}
$("load").onclick = () => control(true); $("unload").onclick = () => control(false);
$("key").onclick = () => { auth($("auth").hidden); if (!$("auth").hidden) $("api-key").focus(); };
$("auth").onsubmit = event => {
  event.preventDefault();
  if (operating) return;
  apiKey = $("api-key").value.trim().replace(/^Bearer\s+/i,"").trim();
  actionError = "";
  try { if (apiKey) sessionStorage.setItem(keyName, apiKey); else sessionStorage.removeItem(keyName); }
  catch { if (apiKey) actionError = "Browser storage is unavailable. Re-enter the key after reloading."; }
  auth(false); $("key").focus();
  clearReadings("Connecting…","Connecting…");
  notice(""); refresh();
};
$("search").oninput = list; $("filter").onchange = list;
document.addEventListener("keydown",event => {
  if (event.key !== "Escape" || event.isComposing) return;
  if (!$("auth").hidden) { auth(false); $("key").focus(); }
  else if (selected && event.target !== $("search")) closeDetail(true);
});

// Roving focus avoids tabbing through as many as 100 requests before reaching their content.
$("requests").onkeydown = event => {
  const b = event.target.closest(".request");
  if (!b) return;
  const next = {ArrowDown:b.nextElementSibling,ArrowUp:b.previousElementSibling,
    Home:$("no-results").nextElementSibling,End:$("requests").lastElementChild}[event.key];
  if (!next || next.hidden || next.tagName !== "BUTTON") return;
  event.preventDefault(); next.focus();
};
$("requests").onfocusin = event => {
  if (!event.target.classList.contains("request")) return;
  const old = $("requests").querySelector('.request[tabindex="0"]');
  if (old) old.tabIndex = -1;
  event.target.tabIndex = 0;
};
const tabs = Array.from(document.querySelectorAll("[data-pane]"));
function selectTab(button) {
  pane = button.dataset.pane;
  for (const tab of tabs) { tab.setAttribute("aria-selected", String(tab === button)); tab.tabIndex = tab === button ? 0 : -1; }
  $("content").setAttribute("aria-labelledby",button.id);
  text("copy-result",""); content(); $("content").scrollTop = 0;
}
tabs.forEach((button,i) => {
  button.onclick = () => selectTab(button);
  button.onkeydown = event => {
    const index = {ArrowRight:i+1,ArrowLeft:i-1,Home:0,End:tabs.length-1}[event.key];
    if (!Number.isInteger(index)) return;
    event.preventDefault();
    const next = tabs[(index+tabs.length)%tabs.length];
    selectTab(next); next.focus();
  };
});
selectTab(tabs[0]);
$("copy").onclick = async () => {
  const request = selected, tab = pane;
  const value = $("content").textContent;
  const current = () => selected === request && tab === pane && detail && value === $("content").textContent;
  clearTimeout(copyTimer);
  try {
    await navigator.clipboard.writeText(value);
    if (!current()) return;
    text("copy-result","Copied");
    copyTimer = setTimeout(() => text("copy-result",""), 1500);
  } catch {
    if (!current()) return;
    $("content").focus(); getSelection()?.selectAllChildren($("content"));
    text("copy-result","Text selected. Copy manually.");
  }
};
document.addEventListener("visibilitychange", () => {
  if (document.hidden) { stopPoll(); reading?.abort(); reading = null; }
  else refresh();
});
refresh();

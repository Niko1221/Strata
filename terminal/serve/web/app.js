// serve/web/app.js - the Strata web app: Chat, Monitor, About. No framework, no network beyond this server.
// The Monitor tab rebuilds PR #22's dashboard idea (code-martin) on the server's own /metrics.
"use strict";

const $ = (id) => document.getElementById(id);
const SPRITE = "web/sprite.svg";
const icon = (name, cls = "st-icon") => `<svg class="${cls}" aria-hidden="true"><use href="${SPRITE}#i-${name}"/></svg>`;
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
// A live dashboard reuses the same few precisions and time formats for every sample.
const numberFormats = new Map();
function fmt(n, d = 0) {
  if (n == null || n === "" || !Number.isFinite(Number(n))) return "–";
  if (!numberFormats.has(d)) numberFormats.set(d, new Intl.NumberFormat(undefined, {maximumFractionDigits:d, minimumFractionDigits:d}));
  return numberFormats.get(d).format(n);
}
const clockTime = new Intl.DateTimeFormat(undefined, {hour:"2-digit", minute:"2-digit"});
const requestTime = new Intl.DateTimeFormat(undefined, {hour:"2-digit", minute:"2-digit", second:"2-digit"});
const percent = (part, total) => Number.isFinite(part) && Number.isFinite(total) && total > 0
  ? Math.max(0, Math.min(100, 100 * part / total)) : null;
const kfmt = (n) => (n == null ? "–" : n >= 1000 ? `${fmt(n / 1000, n >= 10000 ? 0 : 1)}k` : fmt(n));
// a context size: 32768 -> "32K" (powers of two), else like kfmt
const ctxfmt = (n) => (n && n % 1024 === 0 ? `${fmt(n / 1024)}K` : kfmt(n));
const gb = (b, d = 1) => (b == null ? "–" : fmt(b / 1073741824, d));   // memory: binary GB, as Windows shows it

// Interactive popover card for caller attribution and live queue inspection.
const tipBox = document.createElement("div"); tipBox.id = "caller-pop"; tipBox.setAttribute("role", "tooltip"); tipBox.hidden = true; document.body.append(tipBox);
let tipOn = null, tipX = -1, tipY = -1, tipHover = false, tipHideTimer = null, tipPlacement = null, tipPinned = false;
let lastTipContent = null;
let expandedTaskKey = null;
const tipCards = new Map();
const reqCallers = new Map();
function resolveTipCardHtml(key) {
  if (!key) return "";
  if (tipCards.has(key)) return tipCards.get(key);
  if (reqCallers.has(key)) return renderCallerCardHtml(reqCallers.get(key));
  return "";
}
function tipHasContent(el) {
  return Boolean(el && el.dataset.callerCard && (tipCards.has(el.dataset.callerCard) || reqCallers.has(el.dataset.callerCard)));
}
function cancelHideTip() {
  if (tipHideTimer != null) { clearTimeout(tipHideTimer); tipHideTimer = null; }
}
function scheduleHideTip(ms = 180) {
  if (tipPinned) return;
  cancelHideTip();
  tipHideTimer = setTimeout(() => { tipHideTimer = null; if (!tipHover && !tipPinned) hideTip(); }, ms);
}
function showTip(el, keepPlacement = false) {
  cancelHideTip();
  const sameEl = el === tipOn;
  if (tipOn && tipOn !== el) tipOn.removeAttribute("aria-describedby");
  tipOn = el;
  el.setAttribute("aria-describedby", "caller-pop");
  const cardHtml = resolveTipCardHtml(el.dataset.callerCard);
  if (!cardHtml) { hideTip(); return; }
  if (cardHtml !== lastTipContent) {
    tipBox.innerHTML = cardHtml;
    lastTipContent = cardHtml;
  }
  tipBox.hidden = false;
  const r = el.getBoundingClientRect(), w = tipBox.offsetWidth, h = tipBox.offsetHeight;
  const left = Math.max(8, Math.min(r.left + (r.width - w) / 2, innerWidth - w - 8));
  let below;
  if (keepPlacement && sameEl && tipPlacement) {
    below = tipPlacement === "below";
  } else {
    below = r.top - h - 8 < 8;
    tipPlacement = below ? "below" : "above";
  }
  let top = below ? r.bottom + 6 : r.top - h - 6;
  top = Math.max(8, Math.min(top, innerHeight - h - 8));
  tipBox.style.left = `${left}px`; tipBox.style.top = `${top}px`;
}
function refreshTip() {
  if (!tipOn) return;
  if (!tipOn.isConnected && !tipHover && tipX >= 0 && tipY >= 0) {
    const under = document.elementFromPoint(tipX, tipY);
    const next = under && under.closest ? under.closest("[data-caller-card]") : null;
    if (tipHasContent(next)) { showTip(next, true); return; }
  }
  if (!tipOn.isConnected || !tipHasContent(tipOn)) { hideTip(); return; }
  showTip(tipOn, true);
}
const hideTip = () => {
  cancelHideTip();
  if (tipOn) tipOn.removeAttribute("aria-describedby");
  tipOn = null; tipHover = false; tipPlacement = null; tipPinned = false; expandedTaskKey = null;
  lastTipContent = null;
  tipBox.hidden = true;
};
tipBox.addEventListener("mouseenter", () => { tipHover = true; cancelHideTip(); });
tipBox.addEventListener("mouseleave", () => { tipHover = false; scheduleHideTip(180); });
tipBox.addEventListener("click", (e) => {
  const row = e.target.closest && e.target.closest("[data-expand-key]");
  if (!row) return;
  e.stopPropagation();
  const k = row.dataset.expandKey;
  expandedTaskKey = expandedTaskKey === k ? null : k;
  if (lastMetrics) render(lastMetrics);
});
const imeKey = StrataIme.watch(document);
tipBox.addEventListener("keydown", (e) => {
  if (imeKey(e)) return;
  if (e.key !== "Enter" && e.key !== " ") return;
  const row = e.target.closest && e.target.closest("[data-expand-key]");
  if (!row) return;
  e.preventDefault();
  e.stopPropagation();
  const k = row.dataset.expandKey;
  expandedTaskKey = expandedTaskKey === k ? null : k;
  if (lastMetrics) render(lastMetrics);
});
document.addEventListener("pointermove", (e) => { tipX = e.clientX; tipY = e.clientY; }, {passive: true});
document.addEventListener("mouseover", (e) => {
  tipX = e.clientX; tipY = e.clientY;
  if (tipPinned) return;
  if (e.target === tipBox || tipBox.contains(e.target)) {
    tipHover = true; cancelHideTip(); return;
  }
  const el = e.target.closest && e.target.closest("[data-caller-card]");
  if (!tipHasContent(el)) {
    if (tipOn) scheduleHideTip(180);
    return;
  }
  cancelHideTip();
  if (el === tipOn) return;
  expandedTaskKey = null;
  showTip(el, false);
});
document.addEventListener("click", (e) => {
  if (e.target === tipBox || tipBox.contains(e.target)) return;
  const trigger = e.target.closest && e.target.closest("#pill[data-caller-card], #state-badges[data-caller-card]");
  if (trigger && tipHasContent(trigger)) {
    e.stopPropagation();
    if (tipPinned && tipOn === trigger) { hideTip(); return; }
    tipPinned = true;
    showTip(trigger, false);
    return;
  }
  if (tipPinned) hideTip();
});
document.addEventListener("keydown", (e) => {
  if (imeKey(e)) return;
  if (e.key === "Escape" && tipOn) { hideTip(); return; }
  if (e.key !== "Enter" && e.key !== " ") return;
  const trigger = e.target && e.target.closest && e.target.closest("#pill[data-caller-card], #state-badges[data-caller-card]");
  if (trigger && tipHasContent(trigger)) {
    e.preventDefault();
    if (tipPinned && tipOn === trigger) { hideTip(); return; }
    tipPinned = true;
    showTip(trigger, false);
  }
});
document.addEventListener("mouseleave", () => { tipHover = false; if (!tipPinned) hideTip(); });
addEventListener("scroll", (e) => {
  if (e.target === tipBox || (e.target && tipBox.contains && tipBox.contains(e.target))) return;
  if (!tipPinned) hideTip();
}, true);
addEventListener("blur", hideTip);

const store = {
  get(k, d) { try { const v = localStorage.getItem("strata." + k); return v === null ? d : JSON.parse(v); } catch (e) { return d; } },
  set(k, v) { try { localStorage.setItem("strata." + k, JSON.stringify(v)); return true; } catch (e) { return false; } },
};

// #10010: the "Experts in VRAM" bar is the share of the model's experts held in VRAM (expert_slots / experts), as `strata monitor`
// draws it; only an engine that does not report its expert count falls back to the cache's share of the card's memory.
function expertsInVramPct(eng, hw) {
  if (eng.expert_slots > 0 && eng.experts > 0) return Math.min(100, (100 * eng.expert_slots) / eng.experts);
  const cacheBytes = (eng.expert_cache_mib || 0) * 1048576;
  return hw.gpu_mem_total ? Math.min(100, (100 * cacheBytes) / hw.gpu_mem_total) : 0;
}

// ------------------------------------------------------------------ toasts
// Inside chat the stack takes its own space between navigation and the transcript.
function placeToasts() {
  const stack = $("toasts"), scroll = $("chat-scroll");
  if (!$("view-chat").hidden) {
    if (stack.nextElementSibling !== scroll) scroll.before(stack);
  } else if (stack.parentElement !== document.body) document.body.append(stack);
}
function toast(kind, title, text = "", ms = 3500, action = null) {
  const names = {info: "info", success: "check", warn: "warning", error: "error"};
  const el = document.createElement("div");
  el.className = `st-toast st-toast--${kind}`;
  el.innerHTML = `${icon(names[kind] || "info")}<div><div class="st-toast__title"></div><div class="t-text"></div></div>`;
  el.querySelector(".st-toast__title").textContent = title;
  el.querySelector(".t-text").textContent = text;
  if (action) {
    const b = document.createElement("button");
    b.className = "st-btn st-btn--secondary";
    b.style.height = "32px";
    b.style.marginInlineStart = "auto";
    b.textContent = action.label;
    b.onclick = () => { action.run(); el.remove(); };
    el.appendChild(b);
  }
  const close = document.createElement("button");
  close.className = "st-btn st-btn--icon";
  close.type = "button";
  close.setAttribute("aria-label", tr("close", "Close"));
  close.innerHTML = icon("x", "st-icon st-icon--sm");
  close.onclick = () => el.remove();
  placeToasts();
  const stack = $("toasts");
  el.append(close);
  for (const prior of stack.children) {
    if (!action && prior.textContent === el.textContent) prior.remove();
  }
  stack.appendChild(el);
  while (stack.childElementCount > 3) stack.firstChild.remove();
  const expire = () => {
    if (el.matches(":focus-within, :hover")) setTimeout(expire, 1000);
    else el.remove();
  };
  setTimeout(expire, ms);
}

async function copyText(text, btn) {
  try {
    await navigator.clipboard.writeText(text);
  } catch (e) {                                   // http on another host: no async clipboard
    const ta = document.createElement("textarea");
    const focus = document.activeElement;
    try {
      ta.value = text; document.body.appendChild(ta); ta.select();
      if (!document.execCommand("copy")) throw new Error();
    } catch { toast("warn", tr("toast.copyFailed", "Couldn't copy. Select the text to copy it manually.")); return; }
    finally { ta.remove(); focus?.focus({preventScroll: true}); }
  }
  if (btn) {
    const use = btn.querySelector("use");
    use.setAttribute("href", `${SPRITE}#i-check`);
    setTimeout(() => use.setAttribute("href", `${SPRITE}#i-copy`), 1500);
  }
  toast("success", tr("toast.copied", "Copied to clipboard"), "", 1800);
}

// ------------------------------------------------------------------ theme and tabs
// Follow the system unless About has an explicit local override.
const systemDark = matchMedia("(prefers-color-scheme: dark)");
let appearance = "system";
try { appearance = localStorage.getItem("strata.theme") || "system"; } catch {}
function setTheme(choice, save = true) {
  appearance = ["light", "dark"].includes(choice) ? choice : "system";
  const t = appearance === "system" ? (systemDark.matches ? "dark" : "light") : appearance;
  if (save) try {
    if (appearance === "system") localStorage.removeItem("strata.theme");
    else localStorage.setItem("strata.theme", t);
  } catch {}
  document.documentElement.dataset.theme = t;
  $("appearance").value = appearance;
  refreshPreviews();
  StrataExperts.redraw?.();
}
window.addEventListener("storage", event => {
  if (event.key === "strata.theme" || event.key === null) setTheme(event.newValue, false);
});
$("appearance").onchange = e => setTheme(e.target.value);
setTheme(appearance, false);
systemDark.addEventListener("change", () => { if (appearance === "system") setTheme(appearance, false); });

let tab = "chat";
let requestedView = location.hash.slice(1), imageMode = false;
let expertReady = false, authBlocked = false, engineName = "", healthEpoch = 0, healthRetry;
function connectExperts() {
  if (tab !== "monitor") return StrataExperts.stop();
  if (!expertReady || authBlocked) return;
  StrataExperts.start($("monitor-experts"), requestedView === "experts");
  requestedView = "monitor";
}
function showTab(name) {
  requestedView = name;
  if (name === "images" && health.image_generation) {
    requestedView = name = "chat";
    if (!$("input").value && !busy && !panel && !pending) setImageMode(true);
  }
  if (name === "experts") name = "monitor";  // Bookmarks from the former tab open the grid in place.
  if (name !== "chat") {
    showDrop(false);
    if (!$("scrim").hidden) openDrawer(false);
  }
  const target = Array.from(document.querySelectorAll(".st-tab")).find(b => b.dataset.tab === name && !b.hidden);
  tab = target ? name : "chat";
  for (const b of document.querySelectorAll(".st-tab")) {
    b.setAttribute("aria-selected", String(b.dataset.tab === tab));
    b.tabIndex = b.dataset.tab === tab ? 0 : -1;
    $(b.getAttribute("aria-controls")).hidden = b.dataset.tab !== tab;
  }
  placeToasts();
  connectExperts();
  if (location.hash.slice(1) !== tab) history.replaceState(null, "", location.pathname + location.search + (tab === "chat" ? "" : `#${tab}`));
  if (tab === "monitor") { loadMcp(); refreshMetrics(); }
  if (tab === "about") loadConfig();
  if (tab === "chat") { autosize(); scrollDown(); }
  else {
    if ($("picture-preview").open) $("picture-preview").close();
    if (!$("chat-shade").hidden) setSidebar(false, false);
  }
  if (lastMetrics) render(lastMetrics);
}
for (const b of document.querySelectorAll(".st-tab")) b.onclick = () => showTab(b.dataset.tab);
document.querySelector(".st-tabs").addEventListener("keydown", e => {
  const tabs = [...document.querySelectorAll(".st-tab:not([hidden])")];
  const step = document.dir === "rtl" ? -1 : 1, i = tabs.indexOf(e.target);
  const next = {Home: 0, End: tabs.length - 1, ArrowLeft: i - step, ArrowRight: i + step}[e.key];
  if (i < 0 || next == null) return;
  e.preventDefault();
  const b = tabs[(next + tabs.length) % tabs.length];
  b.focus(); b.click();
});
window.addEventListener("hashchange", () => showTab(location.hash.slice(1)));

// ------------------------------------------------------------------ server access
function normalizeApiKey(raw) {
  // #10703: strip copy-paste whitespace/newlines, surrounding quotes, and an accidental leading "Bearer " prefix.
  return String(raw || "")
    .replace(/[\r\n\t]+/g, "")
    .trim()
    .replace(/^bearer\s+/i, "")
    .replace(/^["']+|["']+$/g, "")
    .trim();
}
let apiKey = normalizeApiKey(store.get("apikey", ""));
function headers(json = false) {
  const h = {};
  if (apiKey) h.Authorization = "Bearer " + apiKey;
  if (json) h["Content-Type"] = "application/json";
  return h;
}
$("api-key").value = apiKey;
function saveApiKey(notify = false) {
  const previous = apiKey;
  apiKey = normalizeApiKey($("api-key").value);        // usable even when browser storage is blocked or full
  if ($("api-key").value !== apiKey) $("api-key").value = apiKey;
  if (typeof keyWarned !== "undefined") keyWarned = false;
  if (apiKey !== previous) {
    clearProtectedReadings();
    $("monitor-age").classList.add("is-connecting");
    $("monitor-age").textContent = "Checking the connection…";
    $("monitor-age").hidden = false;
  }
  if (notify) refreshMetrics();
  const saved = store.set("apikey", apiKey);
  if (notify) {
    if (saved) toast("success", "API key saved", "Kept in this browser only.");
    else toast("warn", "API key used for this page only", "Browser storage is unavailable. Enter it again after reloading.");
    if (!authBlocked && tab === "about") loadConfig();
  }
}
$("key-form").onsubmit = e => { e.preventDefault(); saveApiKey(true); };
$("api-key").onkeydown = e => {
  if (e.key === "Escape" && !e.isComposing) { e.preventDefault(); $("api-key").value = apiKey; }
};

const unknownModel = {model:"strata", family:null, images:false, image_generation:false, max_context:0};
let health = unknownModel;
// A successful Qwen health response has family:null. Keep the last open drawer's family across reconnects.
let drawerFamily, drawerThinking;
function lockThinking(locked) {
  $("s-thinking").inert = locked;
  $("s-reset").disabled = $("s-apply").disabled = locked;
}
function resetModelInfo() {
  // A queued follow-up was meant for the previous model and credentials.
  if (pending) { if (busy) busy.cutAfterTool = false; pending.mode = "manual"; renderPending(); }
  healthEpoch++;
  mcpVersion++;
  clearTimeout(healthRetry);
  clearTimeout(mcpRetry);
  health = unknownModel;
  lockThinking(true);
  if (!$("scrim").hidden) outputs();
  mcpInfo = {};
  renderMcp();
  renderEmptyChat();
  setImageMode(imageMode);
  for (const b of $("chat").querySelectorAll("[data-ask],[data-reuse]")) b.hidden = true;
  sharedOn = false;
  $("s-share").disabled = true;
  $("s-share").setAttribute("aria-checked", "false");
  drawerVersion++;
}
const FAMILY_THINKING = {
  hy4: ["none", "high", "max"],
  "hy4-flash": ["none", "low", "high", "max"],
  deepseek41: ["none", "low", "medium", "high", "max"],
  qwen4: ["none", "low", "high", "max"],
  nemochonk: ["none", "low", "high", "max"],
  muse: ["low", "medium", "high", "max"],
};
function hy4EffortsFromHealth(family = typeof health !== "undefined" && health ? health.family : null) {
  if (family !== "hy4-flash" && family !== "hy4") return null;
  const raw = typeof health !== "undefined" && health && Array.isArray(health.reasoning_efforts) ? health.reasoning_efforts : null;
  if (!raw || !raw.length) return null;
  return raw.map(e => e === "no_think" ? "none" : e);
}
function savedThinking(value) {
  const v = typeof value === "string" ? value.trim() : "";
  return ["none", "off", "no_think", "low", "medium", "high", "max", "xhigh"].includes(v) ? v : undefined;
}
function thinkingForFamily(v, family = typeof health !== "undefined" && health ? health.family : null) {
  const off = v === "none" || v === "no_think" || v === "off";
  const max = v === "max" || v === "xhigh";
  if (family === "hy4") {
    const allowed = hy4EffortsFromHealth(family);
    if (off) return "none";
    if (allowed) return max && allowed.includes("max") ? "max" : "high";
    return max ? "max" : "high";
  }
  if (family === "hy4-flash") {
    const allowed = hy4EffortsFromHealth(family);
    if (off) return "none";
    if (allowed) {
      if (v === "low" && allowed.includes("low")) return "low";
      if (max && allowed.includes("max")) return "max";
      return "high";
    }
    return v === "low" ? "low" : max ? "max" : "high";
  }
  if (family === "nemochonk") return off ? "none" : v === "low" ? "low" : max ? "max" : "high";
  if (family === "deepseek41") return off ? "none" : max ? "max" : (v === "low" || v === "medium" ? v : "high");
  if (family === "qwen4") return off ? "none" : v === "low" ? "low" : max ? "xhigh" : "high";
  if (family === "muse") return off || v === "low" ? "low" : v === "medium" ? "medium" : max ? "xhigh" : "high";
  if (family === "inkling2") return max ? "high" : (v || "low");     // the model's own levels: none (0), low (0.2), medium (0.7), high (0.9)
  return max ? "high" : (v || "high");
}
function thinkingRadioValue(v, family = typeof health !== "undefined" && health ? health.family : null) {
  const eff = thinkingForFamily(v, family);
  return eff === "xhigh" ? "max" : eff;
}
function effortForFamily(s, shared = false) {
  const family = typeof health !== "undefined" && health ? health.family : null;
  const raw = family === "muse" ? s.museThinking : s.thinking;
  return thinkingForFamily(raw, family);
}
function loadThinking(s) {
  drawerFamily = health === unknownModel ? undefined : health.family ?? null;
  drawerThinking = drawerFamily === "muse" ? s.museThinking : s.thinking;
  const current = thinkingRadioValue(drawerThinking);
  for (const b of $("s-thinking").children) b.setAttribute("aria-checked", String(b.dataset.v === current));
}
function syncThinkingUI() {
  const fam = typeof health !== "undefined" && health ? health.family : null;
  const levels = hy4EffortsFromHealth(fam) || FAMILY_THINKING[fam] || ["none", "low", "medium", "high"];
  if ($("thinking-field")) $("thinking-field").hidden = false;
  if ($("show-thinking-row")) $("show-thinking-row").hidden = false;
  const seg = $("s-thinking");
  if (seg) {
    seg.classList.toggle("seg--2", levels.length === 2);
    seg.classList.toggle("seg--3", levels.length === 3);
    for (const b of seg.children) b.hidden = !levels.includes(b.dataset.v);
  }
}
// the texts that depend on what this server offers: the empty chat's line and the attach button's hint
function renderEmptyChat() {
  $("attach-btn").title = health.images ? tr("composer.attachPictures", "Attach a text file or a picture (or drop it here)")
                                        : tr("composer.attach", "Attach a text file (or drop it here). Pictures are not available with this model.");
  $("drop-types").textContent = health.images ? tr("file.types", "Pictures up to 20 MB · Text files up to 512 KB") : tr("file.textTypes", "Text files up to 512 KB");
  $("chat-empty-sub").textContent = health.model && health.model !== "strata" ? tr("chat.emptyModel", "{model}", {model: health.model}) : "";
}
// Short metadata reads have a deadline. Generation and model loads can take much longer.
function metadata(endpoint) {
  return fetch(endpoint, {headers: headers(), cache:"no-store", signal: AbortSignal.timeout?.(8000)});
}
async function loadHealth() {
  const request = ++healthEpoch;
  clearTimeout(healthRetry);
  try {
    const r = await metadata("health");
    if (!r.ok) throw new Error("Health unavailable");
    const result = await r.json();
    if (request !== healthEpoch || authBlocked) return;
    if (!result || typeof result !== "object" || Array.isArray(result) || result.error) throw new Error("No model information");
    health = {...result, model:result.model || "strata"};
    renderEmptyChat();
    syncThinkingUI();
    lockThinking(false);
    if (!$("scrim").hidden) {
      // Preserve an unsaved edit on reconnect, but never carry a clamped radio into another family.
      if (drawerFamily !== (health.family ?? null)) loadThinking(settings);
      $("esp-row").hidden = !projectionLoaded();
      outputs();
    }
    // A legacy bookmark can preselect the mode, never submit or override a draft typed during startup.
    const linked = requestedView === "images";
    if (linked) requestedView = "chat";
    setImageMode(imageMode || (linked && health.image_generation && !busy && !pending && !panel));
    for (const b of $("chat").querySelectorAll("[data-reuse]")) b.hidden = !health.image_generation;
    for (const b of $("chat").querySelectorAll("[data-ask]")) b.hidden = !health.images;
    fitHeader();
    if (tab === "about" && lastMetrics) renderAbout(lastMetrics.engine, lastMetrics.hardware || {}, lastMetrics.hardware_static || {});
    expertReady = true;
    StrataExperts.init({headers, timeStr, model: engineName || health.model});
    connectExperts();
  } catch {
    if (request === healthEpoch && !authBlocked) healthRetry = setTimeout(loadHealth, 3000);
  }
}

// ------------------------------------------------------------------ Monitor
const METRICS = [
  {key: "model", label: "Model", icon: "info", unit: ""},
  {key: "speed", label: "Speed", icon: "gauge", unit: "t/s", series: "tok_s"},
  // #5484: what the load is (NVML, amdgpu and the Mac report time busy, not compute in use)
  {key: "gpu", label: "GPU load", icon: "gpu", unit: "%", series: "gpu_util", max: 100,
   hint: "Share of the time the GPU had work to do. It does not say how much of its compute is in use."},
  {key: "vram", label: "VRAM", icon: "layers", unit: "GB", series: "gpu_mem_used"},
  {key: "temp", label: "GPU temp", icon: "thermometer", unit: "°C", series: "gpu_temp", tone: "warn"},
  {key: "power", label: "Power", icon: "bolt", unit: "W", series: "gpu_power"},
  {key: "pcie", label: "PCIe", icon: "link", unit: "", series: "gpu_pcie_rx_mb", tone: "info"},
  {key: "cpu", label: "CPU", icon: "cpu", unit: "%", series: "cpu", max: 100},
  {key: "disk", label: "Disk read", icon: "disk", unit: "MB/s", series: "disk_read_mb", tone: "info"},
  {key: "ram", label: "System RAM", icon: "memory", unit: "GB"},
];
function chart(id, tone = "") {
  return `<svg class="st-metric__spark" id="sp-${id}" viewBox="0 0 100 32" preserveAspectRatio="none" data-tone="${tone}" aria-hidden="true">
    <path class="area" fill="currentColor" opacity=".1"/><path class="line" fill="none" stroke="currentColor"
    stroke-width="1.6" stroke-linejoin="round" stroke-linecap="round" vector-effect="non-scaling-stroke"/></svg>`;
}
$("metrics").innerHTML = METRICS.map((m) => `
  <div data-metric="${m.key}" class="st-card metric-card${m.key === "model" ? " model-card" : ""}"><div class="st-metric">
    <span class="st-metric__label" id="ml-${m.key}"${m.hint ? ` title="${esc(m.hint)}"` : ""}>${icon(m.icon, "st-icon st-icon--sm")}${esc(m.label)}</span>
    ${m.key === "speed" ? `<div class="speed-values">
      <div><span class="speed-label" id="ms-speed">Decode</span><span class="st-metric__value" id="mv-speed">–</span><span class="st-metric__sub speed-range" id="sr-speed"></span>${chart("speed")}</div>
      <div class="speed-prefill"><span class="speed-label" id="ms-prefill">Prefill</span><span class="st-metric__value" id="mv-prefill">–</span><span class="st-metric__sub speed-range" id="sr-prefill"></span>${chart("prefill")}</div>
    </div>` : m.key === "model" ? `<span class="st-metric__value model-card__name" id="mv-model">–</span>
    <span class="st-metric__sub" id="ms-model"></span>` : `<span class="st-metric__value" id="mv-${m.key}">–</span>
    <span class="st-metric__sub" id="ms-${m.key}"></span>${m.key === "temp" || m.key === "power" ? `<span class="st-metric__sub speed-range" id="sr-${m.key}"></span>` : ""}`}
    ${m.key === "model" ? `<div class="model-card__facts" id="model-facts"></div>` : m.key === "speed" ? "" :
        chart(m.key, m.tone) + (m.key === "ram" ? '<div class="st-progress" id="ram-meter" hidden><div class="st-progress__bar"></div></div>' : "")}</div></div>`).join("");

function spark(id, values, max) {
  const svg = $(id);
  // Keep the server’s actual sample positions. Missing telemetry is a gap.
  const v = Array.isArray(values) ? values.slice(-120) : [];
  const valid = n => Number.isFinite(n) && n >= 0;
  const top = Math.max(valid(max) ? max : 0, ...v.filter(valid), 1);
  let line = "", area = "", run = "", start = "", end = "";
  for (let i = 0; i <= v.length; ++i) {
    if (valid(v[i])) {
      const x = (100 * i / Math.max(1, v.length - 1)).toFixed(2);
      if (!run) start = x;
      end = x;
      run += `${run ? "L" : "M"}${x},${(30 - v[i] / top * 26).toFixed(2)}`;
    } else if (run) {
      line += run + (start === end ? "h0.01" : "");
      area += `${run}L${end},32L${start},32Z`;
      run = "";
    }
  }
  for (const [selector, d] of [[".line", line], [".area", area]]) {
    const path = svg.querySelector(selector);
    if (path.getAttribute("d") !== d) path.setAttribute("d", d);
  }
}

function setMetric(key, value, unit, sub, why) {
  const val = $(`mv-${key}`), note = $(`ms-${key}`);
  const html = value == null ? "–" : `${esc(value)}${unit ? `<small>${esc(unit)}</small>` : ""}`;
  if (val.innerHTML !== html) val.innerHTML = html;
  if (note.textContent !== (sub || "")) note.textContent = sub || "";
  // why a card has no reading (the server's gpu_note), on its line and as its tooltip (#5457)
  $(`ms-${key}`).title = why || "";
}

let lastMetrics = null, metricsFailures = 0, keyWarned = false, mcpTick = 0;
let metricsEpoch = 0, metricsUpdatedAt = 0;
let pollTimer, pollInFlight = false, pollAgain = false;
function refreshMetrics() {
  clearTimeout(pollTimer);
  if (document.hidden) return;
  if (pollInFlight) { pollAgain = true; return; }
  poll();
}
document.addEventListener("visibilitychange", refreshMetrics);
window.addEventListener("online", refreshMetrics);
// After Load or Unload returns, a poll that started earlier can still say the opposite. Hold the POST's state until a later
// poll agrees, or until the first poll that started after the POST arrives. (PR #3550 by sakuumomo)
let metricsHold = null;
let reqShowAll = false;   // the Monitor's request table: the last 12, or every one the server keeps (issue #35)
function metricsAgree(live, state) {
  const s = (live && live.state) || "";
  if (state === "unloaded") return s === "unloaded";
  return s !== "" && s !== "unloaded";
}
// #7063: the 401 messages say where the key comes from, in one more sentence
const keyFrom = () => tr("toast.keyFrom", "That is the key the server was started with: --api-key, STRATA_API_KEY, the run config's api_key, or the sk-strata- key that strata launch made when sharing beyond this computer.");
function clearProtectedReadings() {
  document.querySelector("dialog.snapshot[open]")?.close();
  if (!authBlocked) clearToolMedia();
  authBlocked = true;
  expertReady = false;
  StrataExperts.reset();
  speedWin = new Map(); speedWinSince = null;
  hwWin = hwKey = hwLast = null;
  lastMetrics = metricsHold = null;
  metricsUpdatedAt = 0;
  $("monitor-share").disabled = true;
  setPill("idle", tr("pill.connecting", "Connecting…"));
  setModelButton("…", tr("model.waiting", "Waiting for the server"), true);
  $("view-monitor").classList.add("metrics-private");
  for (const id of ["facts-engine", "facts-hw", "facts-api"]) facts($(id), []);
  $("cfg-card").hidden = true;
  $("cfg-msg").textContent = "";
  cfgDirty = false;
  configVersion++;
  cfgKeys = [];
  $("cfg-form").replaceChildren();
  $("cfg-file").textContent = "";
  $("cfg-reload").hidden = true;
  engineName = "";
  resetModelInfo();
}
async function poll() {
  if (pollInFlight || document.hidden) return;
  pollInFlight = true;
  const epoch = ++metricsEpoch;
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 6500);
  const credentials = apiKey;
  function stale(message) {
    $("monitor-age").classList.remove("is-connecting");
    $("monitor-age").textContent = message;
    $("monitor-age").hidden = false;
    $("monitor-share").disabled = true;
    modelButton(null);
  }
  try {
    const r = await fetch(reqShowAll && tab === "monitor" ? "metrics?requests=all" : "metrics",
                          {headers: headers(), signal: controller.signal, cache: "no-store"});
    if (credentials !== apiKey) return;
    if (r.status === 401 || r.status === 403) {
      clearProtectedReadings();
      metricsFailures++;
      stale("Enter your API key under About to see current readings.");
      setPill("error", tr("pill.keyNeeded", "API key needed"));
      if (!keyWarned) { keyWarned = true; toast("warn", tr("pill.keyNeeded", "API key needed"), tr("toast.keyAbout", "This server needs a key: add it under About > Settings.") + " " + keyFrom(), 12000); }
    } else if (r.ok) {
      const m = await r.json();
      if (credentials !== apiKey) return;
      const validRows = rows => rows == null || (Array.isArray(rows) && rows.every(r => r && typeof r === "object"));
      if (!m?.live || !m.engine || !validRows(m.requests) || !validRows(m.hardware?.gpus)) throw Error("Incomplete metrics");
      if (metricsHold && epoch <= metricsHold.after && !metricsAgree(m.live, metricsHold.state)) {
        return;
      }
      if (metricsHold && (metricsAgree(m.live, metricsHold.state) || epoch > metricsHold.after)) metricsHold = null;
      const changedModel = !!(engineName && m.engine.model && engineName !== m.engine.model);
      if (m.engine.model) engineName = m.engine.model;
      if (authBlocked || changedModel) {
        const reconnecting = authBlocked;
        authBlocked = expertReady = false;
        if (reconnecting) hydrateToolImages($("chat"));
        StrataExperts.reset();
        if (changedModel) {
          resetModelInfo();
          configVersion++;
          if (cfgDirty) {
            $("cfg-form").inert = false;
            $("cfg-save").disabled = true;
            $("cfg-reload").hidden = false;
            $("cfg-msg").textContent = "The model changed. Your edits are still here. Discard them to load the new settings.";
          } else $("cfg-card").hidden = true;
        }
        loadHealth().then(loadMcp);
        if (!$("scrim").hidden) loadShared();
        if (tab === "about") loadConfig();
      }
      metricsFailures = 0;
      sampleHw(m.hardware || {}, ["reading","generating","queued"].includes(m.live.state) || m.live.queued > 0,
               `${m.totals?.since}|${m.engine.model || ""}`);
      render(m);
      lastMetrics = m;
      keyWarned = false;
      metricsUpdatedAt = Date.now();
      $("monitor-age").hidden = true;
      $("view-monitor").classList.remove("metrics-private");
      $("monitor-share").disabled = false;
      if (tab === "monitor" && ++mcpTick % 10 === 0) loadMcp();
    } else throw new Error(`HTTP ${r.status}`);
  } catch (e) {
    if (credentials !== apiKey) return;
    metricsFailures++;
    stale(metricsUpdatedAt ? `Showing readings from ${timeStr(metricsUpdatedAt)} · Reconnecting…` : "Waiting for telemetry · Reconnecting…");
    setPill("error", tr("pill.unreachable", "Server not reachable"));
  } finally {
    clearTimeout(timeout);
    pollInFlight = false;
    const wait = pollAgain ? 0 : metricsFailures ? Math.min(8000, 1000 * 2 ** (metricsFailures - 1))
                                              : tab === "monitor" || pageBusy() || modelOp ? 1000 : 2500;
    pollAgain = false;
    if (!document.hidden) pollTimer = setTimeout(poll, wait);
  }
}

function setPill(state, text) {
  const pill = $("pill");
  // Labels like "Loading" and "Idle" share a neutral dot but are different announcements.
  if (pill.dataset.state !== state || (state === "idle" && lastPillText !== text)) {
    pill.dataset.state = state;
    $("status-summary").textContent = text;
  }
  if ($("pill-text").textContent !== text) $("pill-text").textContent = text;
  // a poll re-sets the sentence every second; refit only when its text changed
  if (text !== lastPillText) { lastPillText = text; fitHeader(); }
}
let lastPillText = null;
// The pill's sentence is the first thing the header row can spare when it runs out of room.
function fitHeader() {
  const header = document.querySelector(".st-header");
  if (!header) return;
  header.classList.remove("st-header--clip");
  if (header.scrollWidth > header.clientWidth) header.classList.add("st-header--clip");
}
window.addEventListener("resize", fitHeader);

// ------------------------------------------------------------------ Load / Unload (POST /load, /unload from About)
// Metrics stay "unloaded" until the engine is READY, so a turn or an image job on this page has to paint Loading itself.
// modelOp covers the button's own POST, which returns before the next poll can agree.
let modelOp = null;
function pageBusy() { return busy != null; }
// "generating an image" is the job a refresh can see. busy.image is this page's POST before that phase is published. A chat
// phase already on the metrics wins, because Stop still stops that reply.
function imageLive(live) {
  if (live && live.phase === "generating an image") return true;
  const state = live && live.state;
  if (state === "reading" || state === "generating") return false;
  return !!busy?.image;
}
function paintLive() { if (lastMetrics && !metricsFailures) render(lastMetrics); }
function refreshAfterReply() {
  paintLive();
  // Refresh an active sample promptly. Other clients can still be generating on this server.
  if (!metricsFailures && (pollInFlight || ["reading", "generating", "unloaded"].includes(lastMetrics?.live?.state))) refreshMetrics();
}
function turnBlocksUnload(live) {
  const state = (live && live.state) || "";
  return pageBusy() || state === "reading" || state === "generating" || (live && live.queued > 0);
}
function setModelButton(text, description, disabled) {
  const btn = $("unload-btn"), hint = $("model-hint");
  if (btn.textContent !== text) btn.textContent = text;
  if (hint.textContent !== description) hint.textContent = description;
  if (btn.disabled !== disabled) btn.disabled = disabled;
}
function modelButton(live) {
  if (metricsFailures) return setModelButton("…", authBlocked ? tr("pill.keyNeeded", "API key needed") : tr("pill.unreachable", "Server not reachable"), true);
  if (modelOp === "load") return setModelButton(tr("model.loading", "Loading…"), tr("model.loadingTitle", "The model is loading"), true);
  if (modelOp === "unload") return setModelButton(tr("model.unloading", "Unloading…"), tr("model.unloadingTitle", "The model is unloading"), true);
  const state = (live && live.state) || "";
  const metricsBusy = state === "reading" || state === "generating" || (live && live.queued > 0);
  const imageNow = imageLive(live);
  const unload = tr("model.unload", "Unload");
  if (state === "unloaded") {
    if (imageNow) return setModelButton(tr("model.loading", "Loading…"), tr("model.imageLoading", "An image is already loading the model"), true);
    if (pageBusy()) return setModelButton(tr("model.loading", "Loading…"), tr("model.replyLoading", "A reply is already loading the model"), true);
    return setModelButton(tr("model.load", "Load"), tr("model.loadTitle", "Load now or send a message to load automatically."), false);
  }
  if (imageNow) return setModelButton(unload, tr("model.imageBusy", "An image is generating. It finishes on its own."), true);
  if (!state) return setModelButton("…", tr("model.waiting", "Waiting for the server"), true);
  if (metricsBusy || pageBusy()) return setModelButton(unload, tr("model.stopFirst", "Stop the reply, then unload"), true);
  return setModelButton(unload, tr("model.unloadTitle", "Free GPU memory until your next message."), false);
}
$("unload-btn").onclick = async () => {
  if (tab !== "about" || modelOp || metricsFailures || !lastMetrics) return;
  const live = (lastMetrics && lastMetrics.live) || {};
  const loading = live.state === "unloaded";
  const busyCopy = (sample, stillLoading) => stillLoading
    ? (imageLive(sample) ? tr("model.imageLoadingDot", "An image is already loading the model.") : tr("model.replyLoadingDot", "A reply is already loading the model."))
    : (imageLive(sample) ? tr("model.imageBusy", "An image is generating. It finishes on its own.") : tr("model.stopFirstDot", "Stop the reply, then unload."));
  if (loading ? pageBusy() : turnBlocksUnload(live)) {
    toast("warn", tr("model.busy", "Model is busy"), busyCopy(live, loading));
    return;
  }
  if (!loading && !confirm(tr("model.confirmUnload", "Unload the model to free GPU memory? Your next message will load it again."))) return;
  // confirm() blocks the poll. Yield so a sample that arrived during the dialog is applied. A confirmed Unload stays an unload.
  if (!loading) {
    modelOp = "unload";
    modelButton(live);
    await new Promise((resolve) => setTimeout(resolve, 0));
  }
  if (!lastMetrics || metricsFailures || tab !== "about") { modelOp = null; refreshMetrics(); return; }
  const now = lastMetrics.live || {};
  const loadingNow = loading;
  if (loadingNow ? pageBusy() : turnBlocksUnload(now)) {
    modelOp = null;
    if (lastMetrics) render(lastMetrics); else modelButton(now);
    toast("warn", tr("model.busy", "Model is busy"), busyCopy(now, loadingNow));
    return;
  }
  modelOp = loadingNow ? "load" : "unload";
  modelButton(now);
  if (loadingNow) toast("info", tr("model.loadingToast", "Loading the model"), tr("model.fewMinutes", "This can take a few minutes."));
  const remember = (state) => {
    if (!lastMetrics) return;
    lastMetrics.live = Object.assign({}, lastMetrics.live, {state, queued: 0});
    metricsHold = {state, after: metricsEpoch};
  };
  try {
    const r = await fetch(loadingNow ? "load" : "unload", {method: "POST", headers: headers(true), body: "{}"});
    let body = {};
    try { body = await r.json(); } catch (e) { /* the connection dropped */ }
    const status = body.status || "";
    const msg = (body.error && body.error.message) ||
                (r.status === 401 ? tr("toast.keyAbout2", "API key needed: add it under About > Settings.") + " " + keyFrom() : tr("toast.httpAnswer", "The server answered HTTP {code}.", {code: r.status}));
    const failTitle = loadingNow ? tr("model.loadFailed", "Load failed") : tr("model.unloadFailed", "Unload failed");
    if (loadingNow) {
      if (r.ok && status === "loaded") {
        remember("idle");
        toast("success", tr("model.loaded", "Model loaded"), tr("model.gpuInUse", "The GPU is in use."));
      } else {
        toast("error", failTitle, msg);
      }
    } else if (status === "unloaded" || status === "not loaded") {
      remember("unloaded");
      toast(status === "unloaded" ? "success" : "info",
            status === "unloaded" ? tr("model.unloaded", "Model unloaded") : tr("model.alreadyUnloaded", "Already unloaded"),
            tr("model.gpuFree", "Your next message will load the model again."));
    } else if (r.status === 409 || status === "busy") {
      const sample = lastMetrics?.live || {};
      toast("warn", tr("model.busy", "Model is busy"), imageLive(sample)
        ? tr("model.imageBusy", "An image is generating. It finishes on its own.") : tr("model.stopFirstDot", "Stop the reply, then unload."));
    } else if (status === "unsupported") {
      toast("error", tr("model.unsupported", "Unload is not available"), "");
    } else {
      toast("error", failTitle, msg);
    }
  } catch (e) {
    toast("error", loadingNow ? tr("model.loadFailed", "Load failed") : tr("model.unloadFailed", "Unload failed"), tr("model.noAnswer", "The server did not answer."));
  } finally {
    modelOp = null;
    if (lastMetrics) render(lastMetrics); else modelButton({});
    refreshMetrics();
  }
};

function render(m) {
  const live = m.live || {}, hw = m.hardware || {}, st = m.hardware_static || {}, eng = m.engine || {}, h = m.history || {};
  const last = (m.requests || [])[0];
  // the header pill. modelOp and a local load win over "N queued": with parallel requests, queued stays up through
  // ensure_loaded(), and metrics stay "unloaded" until the engine is READY. An image POST in that window is still a load.
  const localLoad = live.state === "unloaded" && pageBusy();
  if (metricsFailures) {
    setPill("error", authBlocked ? tr("pill.keyNeeded", "API key needed") : tr("pill.unreachable", "Server not reachable"));
  } else if (modelOp === "load") {
    setPill("idle", tr("model.loading", "Loading…"));
  } else if (modelOp === "unload") {
    setPill("idle", tr("model.unloading", "Unloading…"));
  } else if (localLoad) {
    setPill("idle", tr("model.loading", "Loading…"));
  } else if (live.queued > 0) {
    setPill("queued", tr("pill.queued", "{n} queued", {n: live.queued}));
  } else if (imageLive(live)) {
    setPill("reading", tr("pill.image", "Generating image…"));
  } else if (live.state === "reading") {
    const pct = percent(live.prompt_read, live.prompt_total);
    setPill("reading", pct != null ? tr("pill.readingPct", "Reading prompt · {pct}%", {pct: Math.round(pct)}) : tr("pill.reading", "Reading prompt"));
  } else if (live.state === "generating") {
    setPill("generating", tr("pill.generating", "Generating · {rate} tok/s", {rate: fmt(live.tok_s, 1)}));
  } else if (live.state === "unloaded") {
    setPill("idle", tr("pill.unloaded", "Unloaded"));
  } else {
    setPill("idle", tr("pill.idle", "Idle"));
  }
  const pillEl = $("pill");
  const hasQueue = !metricsFailures && !modelOp && !localLoad && live.queued > 0;
  const hasActive = !metricsFailures && !modelOp && !localLoad && !hasQueue
    && (live.state === "reading" || live.state === "generating") && Boolean(live.caller);
  const hasLastDone = !metricsFailures && !modelOp && !localLoad && !hasQueue && !hasActive
    && live.state === "idle" && Boolean(last && last.caller);
  setTipCard(
    pillEl,
    hasQueue ? "live:queue" : (hasActive ? "live:active" : (hasLastDone ? "live:last" : "")),
    hasQueue ? renderQueueCardHtml(live) : (hasActive ? renderActiveCardHtml(live) : (hasLastDone ? renderLastDoneCardHtml(last) : ""))
  );
  setMarch(pillEl, hasQueue || hasActive);
  pillEl.classList.toggle("st-solid-hi", hasLastDone);
  modelButton(live);
  if (tab === "monitor") renderMonitor(live, hw, st, eng, h, last, m.requests || [], m.totals, m.requests_kept);
  if (tab === "monitor") renderConvCache(m.conversation_cache);
  if (tab === "monitor") renderKeyLimits(m.api_keys);
  if (tab === "about") renderAbout(eng, hw, st);
  refreshTip();
}

// #596: the conversation cache - the prompt's state the engine keeps between requests (always), and the whole
// conversations it parks in RAM when "--conversation-cache-mib N" is in the run config's args (opt-in)
function since(t) {
  if (!t) return "";
  const s = Math.max(0, Date.now() / 1000 - t);
  return s < 60 ? "just now" : s < 3600 ? `${fmt(s / 60)} min ago` : `${fmt(s / 3600, 1)} h ago`;
}
function renderConvCache(c) {
  $("cc-card").hidden = !c;
  if (!c) return;                                  // an older server
  const pct = (a, b) => `${percent(a,b) ?? 0}%`;
  $("cc-bars").hidden = !c.enabled;
  if (c.enabled) {
    $("cc-slots-text").textContent = `${fmt(c.parked)} / ${fmt(c.slots)}`;
    $("cc-slots-bar").style.width = pct(c.parked, c.slots);
    const budget = c.budget_mib * 1048576;
    $("cc-mem-text").textContent = `${gb(c.bytes)} / ${gb(budget)} GB`;
    $("cc-mem-bar").style.width = pct(c.bytes, budget);
  }
  $("cc-sum").textContent = c.requests ? `${fmt(c.requests_reused)} of ${fmt(c.requests)} requests reused part of their prompt` : "";
  const share = c.prompt_tokens ? ` (${fmt((100 * c.reused_tokens) / c.prompt_tokens)}% of all prompt tokens)` : "";
  const event = c.last_event ? `${c.last_event === "parked" ? "Parked" : "Restored"} ${fmt(c.last_tokens)} tokens, ${since(c.last_at)}` : null;
  facts($("cc-facts"), [
    ["Last request", c.last_prompt != null ? `${fmt(c.last_reused || 0)} of ${fmt(c.last_prompt)} prompt tokens reused` : null],
    ["Reused since start", c.requests ? `${fmt(c.reused_tokens)} tokens${share}` : null],
    ["Parked / restored", c.enabled ? `${fmt(c.parks)} / ${fmt(c.restores)}${c.evictions ? ` · ${fmt(c.evictions)} evicted` : ""}` : null],
    ["Last switch", c.enabled ? event : null],
  ]);
  $("cc-note").textContent = c.enabled
    ? "A request that continues a parked conversation gets its state back instead of reading it again; the oldest goes when the slots or the memory are full."
    : "The engine keeps the last conversation's state, so a follow-up reads only what is new. To keep several conversations (agents taking turns), add \"--conversation-cache-mib\", \"8192\" to the run config's args (docs/DETAILS.md).";
}

function renderKeyLimits(k) {
  $("kl-card").hidden = !k;
  if (!k) return;                                  // no "api_keys" in the config (or an older server)
  const rows = [...k.keys, {name: "(other keys)", inflight: k.unlisted.inflight, max_concurrent: null,
                            reserved_capacity: 0, reach: k.unlisted.max}];
  const reserved = rows.reduce((n, r) => n + r.reserved_capacity, 0);
  $("kl-sum").textContent = `${k.slots} slots on the server, ${rows.reduce((n, r) => n + r.inflight, 0)} held now`;
  facts($("kl-facts"), rows.map((r) => {
    const reach = r.reach != null ? r.reach : Math.max(0, k.slots - (reserved - r.reserved_capacity));
    const ceiling = r.max_concurrent == null ? reach : Math.min(r.max_concurrent, reach);
    const bits = [`${r.inflight} of ${ceiling}`];
    if (r.reserved_capacity) bits.push(`${r.reserved_capacity} reserved`);
    if (r.max_concurrent != null && ceiling < r.max_concurrent) bits.push("capped by the other keys' reservations");
    return [r.name, bits.join(" · ")];
  }));
  $("kl-note").textContent = "A named key may hold at most its ceiling at once; a reserved slot waits empty for " +
    "its key rather than being borrowed. Keys the block does not name share what no key reserves. The limits are " +
    "the \"api_keys\" block in the run config (docs/DETAILS.md).";
}

function renderTotals(t) {
  if (!t || !t.requests) return "";
  const since = new Date(t.since * 1000).toLocaleString([], {weekday: "short", hour: "2-digit", minute: "2-digit"});
  const read = t.prompt_tokens - t.reused;
  const pSpeed = t.prompt_ms > 0 && read > 0 ? ` at ${fmt(read / (t.prompt_ms / 1000))} tok/s` : "";
  const oSpeed = t.decode_ms > 0 && t.output_tokens > 0 ? ` at ${fmt(t.output_tokens / (t.decode_ms / 1000), 1)} tok/s` : "";
  return `Since ${since}: ${fmt(t.requests)} requests · ${fmt(read)} prompt tokens read${pSpeed} (${fmt(t.reused)} reused) · ` +
         `${fmt(t.output_tokens)} written${oSpeed}`;
}
/* The machine's PCIe link for the PCIe card: with several cards the one with the slowest link (gpu_pcie_bottleneck, which the server names
   from ONE card: its generation, width and the generation it can reach), else the top-level fields (one card, or a server from before it).
   gen is the generation the link can reach (NVML reports a lower one while a card is idle), cur the one it runs at now. */
function pcieLink(hw) {
  const b = hw && hw.gpu_pcie_bottleneck;
  if (b && (b.gen || b.gen_max) && b.width) return { gen: b.gen_max || b.gen, cur: b.gen || null, width: b.width, card: b.card };
  if (!hw) return { gen: null, cur: null, width: null, card: null };
  return { gen: hw.gpu_pcie_gen_max || hw.gpu_pcie_gen || null, cur: hw.gpu_pcie_gen || null, width: hw.gpu_pcie_width || null, card: null };
}

// The Speed card's min and max (#4968, from PR #4968 by noahark): the slowest and the fastest of the newest SPEED_KEPT requests, the same
// window the server keeps (GET /metrics?requests=all, newest last in its deque of 500). The page adds every polled request to its own
// map and drops the oldest past SPEED_KEPT, so an extreme the server has let go of is gone here too. A new totals window (a server
// restart) starts the map afresh from one full pull.
const SPEED_KEPT = 500;
let speedWin = new Map(), speedWinSince = null, speedModel = "";
function keepNewest(map, cap) {
  if (map.size <= cap) return map;
  const rows = [...map.values()].sort((a, b) => (a.time || 0) - (b.time || 0));
  return new Map(rows.slice(-cap).map((r) => [r.id, r]));
}
const prefillOf = (r) => (r.prompt_ms > 0 && r.prompt_tokens != null && r.prompt_tokens - (r.reused || 0) > 0
                          ? (r.prompt_tokens - (r.reused || 0)) / (r.prompt_ms / 1000) : null);
function speedRange(rows) {
  const out = {};
  for (const [key, get] of [["decode", (r) => r.output_tokens > 1 ? r.decode_tok_s : null], ["prefill", prefillOf]]) {
    const v = rows.map(get).filter((x) => x != null && x > 0);
    out[key] = v.length ? {min: Math.min(...v), max: Math.max(...v), n: v.length} : null;
  }
  return out;
}
async function pullSpeedWindow() {
  const since = speedWinSince, credentials = apiKey, model = speedModel;
  try {
    const r = await metadata("metrics?requests=all");
    if (!r.ok) return;
    const data = await r.json();
    if (!lastMetrics || authBlocked || credentials !== apiKey || model !== speedModel || since !== speedWinSince ||
        data.totals?.since !== since || (data.engine?.model && data.engine.model !== model)) return;
    for (const q of (data.requests || [])) if (q.id != null && !speedWin.has(q.id)) speedWin.set(q.id, q);
    speedWin = keepNewest(speedWin, SPEED_KEPT);
    fillSpeedRange();
  } catch { /* the window stays as it is; the next polls add to it */ }
}
function fillSpeedRange() {
  const range = speedRange([...speedWin.values()]);
  for (const [id, key, d] of [["sr-speed", "decode", 1], ["sr-prefill", "prefill", 0]]) {
    const r = range[key], el = $(id);
    el.textContent = r ? `min ${fmt(r.min, d)} · max ${fmt(r.max, d)}` : "";
    el.title = r ? `The slowest and the fastest of the last ${fmt(r.n)} requests. The server keeps up to 500.` : "";
  }
}
// Power and temperature averages (#4968): a sample is taken at each poll while the server is working (queued, reading or generating;
// idle time is left out) and weighs the seconds since the poll before it, at most HW_GAP_S, so a page that polled less often (a
// background tab, another tab of this page) neither drops that time nor lets one sample stand for minutes. A new totals window or
// another model starts the averages afresh. They cover what this page has watched, and their tooltip says how long that was.
const HW_GAP_S = 2;
// Only accumulate weighted sums. Rendering the most recent sample again must not add another reading.
let hwWin = null, hwKey = null, hwLast = null;
const spanText = (s) => (s < 90 ? `${fmt(s)} s` : s < 5400 ? `${fmt(s / 60)} min` : `${fmt(s / 3600, 1)} h`);
function sampleHw(hw, working, key, now = performance.now() / 1000) {
  const cards = [...(hw.gpus || [])].sort((a,b) => (a.index || 0) - (b.index || 0));
  if (!cards.length && Number.isFinite(hw.gpu_temp)) cards.push({index:0, temp:hw.gpu_temp});
  const devices = JSON.stringify([key, cards.map(g => [g.index, g.name])]);
  if (hwKey !== devices) {
    hwKey = devices;
    hwLast = null;
    hwWin = {seconds:0, power:0, powerSeconds:0, temps:cards.map(g => ({name:g.name, total:0, seconds:0}))};
  }
  const w = hwLast == null ? 1 : Math.max(0, Math.min(now - hwLast, HW_GAP_S));
  hwLast = now;
  const power = Number.isFinite(hw.gpu_power);
  if (!working || !w || (!power && !cards.some(g => Number.isFinite(g.temp)))) return;
  hwWin.seconds += w;
  if (power) { hwWin.powerSeconds += w; hwWin.power += w * hw.gpu_power; }
  cards.forEach((g, i) => {
    if (!Number.isFinite(g.temp)) return;
    hwWin.temps[i].total += w * g.temp;
    hwWin.temps[i].seconds += w;
  });
}
function renderHwAverages() {
  const avg = {power:hwWin?.powerSeconds ? hwWin.power / hwWin.powerSeconds : null,
    temps:(hwWin?.temps || []).map(x => x.seconds ? x.total / x.seconds : null)};
  const span = spanText(hwWin?.seconds || 0);
  const pe = $("sr-power");
  if (pe) {
    pe.textContent = avg.power != null ? `avg ${fmt(avg.power)} W` : "";
    pe.title = avg.power != null ? `Average power while the server was working, over the ${span} this page has watched. Idle time is left out.` : "";
  }
  const te = $("sr-temp");
  if (te) {
    const any = avg.temps.some((x) => x != null);
    te.textContent = any ? `avg ${avg.temps.map((x) => (x == null ? "–" : fmt(x))).join(" / ")}` : "";
    const names = (hwWin?.temps || []).map(x => x.name);
    const detail = avg.temps.map((x, i) => (x == null || !names[i] ? null : `${names[i]}: ${fmt(x)} °C`)).filter(Boolean).join(" · ");
    te.title = any ? `${detail ? detail + "\n" : ""}Average temperature of each card while the server was working, over the ${span} this page has watched. Idle time is left out.` : "";
  }
}

// The Context fill gauge (#4636, from PR #4636 by thisisspartan): the window split into what the engine already had cached, what is
// being read, the answer so far and what is free. While a request runs it reads the live row (reused is the RESUME prefix; prompt_read
// counts the reused part too); idle, the last request's prompt and answer show as cached, but only while that request's engine
// process is the one running now (after a restart the cache is gone). A request larger than the window scales the parts down and turns
// the percent red; 85 % and above is amber. `on` is the Model-state key: reading and generating light their row, a queued request says so.
function contextParts(live, eng, last, on) {
  const ctx = eng.max_context || 0;
  let cached = 0, read = 0, answer = 0;
  if (live.state === "reading" || live.state === "generating") {
    const p = live.prompt_tokens || 0;
    cached = Math.min(live.reused || 0, p);
    read = live.state === "generating" ? p - cached
         : Math.min(Math.max(0, (live.prompt_read || 0) - cached), p - cached);
    answer = live.state === "generating" ? Math.max(0, live.generated || 0) : 0;
  } else if (live.state === "idle" && last && !(eng.gen != null && last.gen != null && last.gen !== eng.gen)) {
    cached = (last.prompt_tokens || 0) + (last.output_tokens || 0);
  }
  const used = cached + read + answer, scale = ctx > 0 && used > ctx ? ctx / used : 1;
  const pct = ctx ? Math.round(Math.min(1, used / ctx) * 100) : null;
  return {ctx, cached, read, answer, used, free: Math.max(0, ctx - used), scale, pct,
          tone: ctx > 0 && used > ctx ? "danger" : pct != null && pct >= 85 ? "warn" : "",
          now: on === "reading" ? "read" : on === "generating" ? "answer" : null, queued: on === "queued"};
}
function renderContext(live, eng, last, on) {
  const c = contextParts(live, eng, last, on), ARC = 235.6;
  let at = 0;
  for (const k of ["cached", "read", "answer"]) {
    const len = c.ctx ? ARC * c[k] * c.scale / c.ctx : 0, el = $(`ctx-seg-${k}`);
    el.setAttribute("stroke-dasharray", `${len.toFixed(1)} 314.2`);
    el.setAttribute("stroke-dashoffset", `${(-at).toFixed(1)}`);
    el.style.opacity = len >= 1 ? "1" : "0";
    at += len;
  }
  $("ctx-pct").textContent = c.pct == null ? "–" : `${c.pct}%`;
  $("ctx-pct").dataset.tone = c.tone;
  $("ctx-sub").textContent = c.ctx ? `${kfmt(c.used)} / ${kfmt(c.ctx)}` : "–";
  for (const k of ["cached", "read", "answer", "free"]) {
    $(`ctx-leg-${k}`).textContent = c.ctx || k !== "free" ? kfmt(c[k]) : "–";
    $(`ctx-row-${k}`).classList.toggle("is-now", c.now === k);
  }
  $("ctx-note").hidden = !c.queued;
}
// Shared by the dashboard and the frozen export. Never count cached prompt tokens as prefill.
function monitorRates(live, totals, last) {
  const rate = value => Number.isFinite(value) && value >= 0 ? value : null;
  const avg = totals?.decode_ms > 0 && totals.output_tokens > Math.max(1, totals.requests || 0)
    ? rate(totals.output_tokens * 1000 / totals.decode_ms) : null;
  const previous = last?.output_tokens > 1 ? rate(last.decode_tok_s) : null;
  const promptAverage = totals ? rate(prefillOf(totals)) : null;
  const writing = live?.state === "generating" && live.phase !== "generating an image";
  const reading = live?.state === "reading";
  const speed = writing ? rate(live.tok_s) : avg ?? previous;
  const prefill = writing || reading ? rate(live.prefill_tok_s_mean) : promptAverage ?? (last ? rate(prefillOf(last)) : null);
  const speedLabel = writing ? "Decode now" : avg != null ? "Decode · run average" : previous != null ? "Decode last request" : "Decode";
  const prefillLabel = reading ? "Prefill now" : writing ? "Prefill this request" : promptAverage != null ? "Prefill · run average" : prefill != null ? "Prefill last request" : "Prefill";
  return {speed, prefill, speedLabel, prefillLabel};
}

function renderMonitor(live, hw, st, eng, h, last, requests, totals, kept) {
  const lastDecode = last && last.output_tokens > 1 && Number.isFinite(last.decode_tok_s) ? last.decode_tok_s : null;
  // model state
  // A local turn keeps metrics on "unloaded" for the whole engine start.
  const imageNow = imageLive(live);
  const on = !modelOp && live.queued > 0 ? "queued" : live.state;
  const prog = $("state-progress");
  let label = "Waiting for a request", detail = "", pct = 0;
  if (modelOp === "load" || (busy != null && live.state === "unloaded" && !imageNow)) {
    label = "Loading";
    delete prog.dataset.tone;
    detail = "The model is loading.";
  } else if (imageNow && (live.state === "unloaded" || live.state === "reading" || live.state === "generating" || live.state === "idle")) {
    label = live.state === "unloaded" ? "Loading" : "Generating image";
    delete prog.dataset.tone;
    detail = live.state === "unloaded" ? "The model is loading." : "An image is generating. It finishes on its own.";
  } else if (modelOp === "unload") {
    label = "Unloading";
    delete prog.dataset.tone;
    detail = "Freeing the GPU.";
  } else if (live.state === "reading") {
    label = "Reading prompt";
    prog.dataset.tone = "info";
    pct = percent(live.prompt_read, live.prompt_total);
    if (pct != null) {
      detail = `${fmt(Math.max(0, Math.min(live.prompt_total, live.prompt_read)))} / ${fmt(live.prompt_total)} tokens · ${fmt(pct)}%`;
    } else {
      detail = live.prompt_tokens != null || live.prompt_total ? `${fmt(live.prompt_tokens ?? live.prompt_total)} tokens` : "";
    }
  } else if (live.state === "generating") {
    label = live.phase ? live.phase[0].toUpperCase() + live.phase.slice(1) : "Generating";
    delete prog.dataset.tone;
    pct = percent(live.generated, live.max_tokens);
    detail = `${fmt(live.generated)}${live.max_tokens ? ` / ${fmt(live.max_tokens)}` : ""} tokens · ${fmt(live.tok_s, 1)} tok/s`;
  } else if (live.state === "unloaded") {
    label = "Unloaded";
    delete prog.dataset.tone;
    detail = "Send a message or choose Load in About.";
  } else if (last) {
    delete prog.dataset.tone;
    detail = `last: ${fmt(last.output_tokens)} tokens${lastDecode != null ? ` at ${fmt(lastDecode, 1)} tok/s` : ""}`;
  }
  prog.setAttribute("role", "progressbar");
  prog.setAttribute("aria-label", live.state === "generating" ? "Output token limit used" : label);
  prog.setAttribute("aria-valuenow", String(Math.round(Math.min(100, Math.max(0, pct || 0)))));
  $("state-label").textContent = label;
  $("state-detail").textContent = detail;
  $("state-bar").style.width = `${Number.isFinite(pct) ? Math.min(100, Math.max(0, pct)) : 0}%`;
  prog.hidden = !(pct > 0 || (label === "Reading prompt" && pct === 0));
  const qBadge = $("state-badges");
  const qCardHtml = !modelOp && live.queued > 0 ? renderQueueCardHtml(live) : "";
  qBadge.hidden = !live.queued;
  qBadge.textContent = live.queued > 0 ? tr("pill.queued", "{n} queued", {n: live.queued}) : "";
  setTipCard(qBadge, qCardHtml ? "live:queue" : "", qCardHtml);
  setMarch(qBadge, Boolean(qCardHtml));

  const {speed, prefill, speedLabel, prefillLabel} = monitorRates(live, totals, last);
  setMetric("speed", speed == null ? null : fmt(speed, 1), "t/s", speedLabel);
  setMetric("prefill", prefill == null ? null : fmt(prefill), "t/s", prefillLabel);
  spark("sp-speed", h.tok_s);
  spark("sp-prefill", h.prefill_tok_s_mean);
  if (speedWinSince !== totals?.since || speedModel !== eng.model) {
    speedWin = new Map();
    speedWinSince = totals?.since;
    speedModel = eng.model;
    if (totals?.since != null && (kept == null || kept > requests.length)) pullSpeedWindow();
  }
  for (const r of requests) if (r.id != null) speedWin.set(r.id, r);
  speedWin = keepNewest(speedWin, SPEED_KEPT);
  fillSpeedRange();
  // a model split across several cards (issue #112): the cards show their total / mean / hottest, and each card's own
  const per = (f) => (hw.gpus || []).map((g) => `GPU ${g.index} ${f(g)}`).join(" · ");
  const multi = (hw.gpus || []).length > 1;
  setMetric("gpu", hw.gpu_util == null ? null : fmt(hw.gpu_util), "%",
            multi ? per((g) => (g.util == null ? "–" : `${fmt(g.util)}%`)) : st.gpu_name || (st.gpu_note ? "not available" : ""));
  spark("sp-gpu", h.gpu_util, 100);
  setMetric("vram", hw.gpu_mem_used == null ? null : gb(hw.gpu_mem_used), hw.gpu_mem_total ? `/ ${gb(hw.gpu_mem_total, 0)} GB` : "GB",
            multi ? per((g) => (g.mem_used == null ? "–" : `${gb(g.mem_used)} GB`))
                  : eng.expert_slots ? `${fmt(eng.expert_slots)} experts cached` : (st.gpu_note ? "not available" : ""));
  spark("sp-vram", h.gpu_mem_used, hw.gpu_mem_total);
  // #5457: a card the server cannot read (a Mac has no temperature or power without root and no PCIe link; a Windows AMD card)
  // says so, with the server's own reason, whether or not the GPU has a name
  const unread = (v) => v == null && !multi && !!st.gpu_note;
  setMetric("temp", hw.gpu_temp == null ? null : fmt(hw.gpu_temp), "°C",
            multi ? per((g) => (g.temp == null ? "–" : `${fmt(g.temp)}°`)) : unread(hw.gpu_temp) ? "not available" : "",
            unread(hw.gpu_temp) ? st.gpu_note : "");
  spark("sp-temp", h.gpu_temp, 90);
  setMetric("power", hw.gpu_power == null ? null : fmt(hw.gpu_power), "W",
            multi ? per((g) => (g.power == null ? "–" : `${fmt(g.power)} W` +
                                             (g.power_limit ? ` of ${fmt(g.power_limit)} W limit` : "")))
                  : hw.gpu_power_limit ? `of ${fmt(hw.gpu_power_limit)} W limit` : unread(hw.gpu_power) ? "not available" : "",
            unread(hw.gpu_power) ? st.gpu_note : "");
  spark("sp-power", h.gpu_power, hw.gpu_power_limit);
  // each card trains its own link: with several cards the big number is the weakest card's and the line under it
  // names every card, because one card's "Gen5 x8" said nothing about a second card trained down to x4
  // (the per-card words follow the big number's rule: the link the card trained, not the lower one it idles at)
  // a card that runs narrower than it could - capped to x8 in a x16 slot, or trained down by the board - says both,
  // because the narrow number alone reads as a link someone chose
  const link = (g) => { const v = g.pcie_gen_max || g.pcie_gen;
                        return v ? `Gen${v}${g.pcie_width ? ` x${g.pcie_width}` +
                               (g.pcie_width_max > g.pcie_width ? ` of x${g.pcie_width_max}` : "") : ""}` : "–"; };
  // the big number with several cards: the one card whose link carries the least (gpu_pcie_bottleneck); the top-level fields are card 0's
  const slow = multi && hw.gpu_pcie_bottleneck ? hw.gpu_pcie_bottleneck : null;
  const one = slow ? { gen: slow.gen, gen_max: slow.gen_max, width: slow.width, width_max: slow.width_max }
                   : { gen: hw.gpu_pcie_gen, gen_max: hw.gpu_pcie_gen_max, width: hw.gpu_pcie_width, width_max: hw.gpu_pcie_width_max };
  const gen = one.gen_max || one.gen;
  const width = one.width ? `x${one.width}` + (one.width_max > one.width ? ` of x${one.width_max}` : "") : "";
  const rx = hw.gpu_pcie_rx_mb == null ? ""
           : `${fmt(hw.gpu_pcie_rx_mb, hw.gpu_pcie_rx_mb < 10 ? 1 : 0)} MB/s`;
  setMetric("pcie", gen ? `Gen${gen}` : null, width,
            multi ? `${per(link)}${rx ? ` · ${rx} total` : ""}`
                  : rx === "" ? (unread(gen || null) ? "not available" : "") : `to GPU ${rx}` +
                  (hw.gpu_pcie_gen && gen && hw.gpu_pcie_gen < gen ? ` · idle Gen${hw.gpu_pcie_gen}` : ""),
            unread(gen || null) ? st.gpu_note : "");
  spark("sp-pcie", h.gpu_pcie_rx_mb);
  setMetric("cpu", hw.cpu == null ? null : fmt(hw.cpu), "%", st.threads ? `${st.cores ? `${st.cores} cores · ` : ""}${st.threads} threads` : "");
  spark("sp-cpu", h.cpu, 100);
  if (hw.disk_read_mb == null) {
    setMetric("disk", null, "", st.psutil ? "" : "needs psutil (setup installs it)");
  } else {
    const big = hw.disk_read_mb >= 1000;
    setMetric("disk", big ? fmt(hw.disk_read_mb / 1024, 2) : fmt(hw.disk_read_mb, hw.disk_read_mb < 10 ? 1 : 0), big ? "GB/s" : "MB/s",
              hw.disk_write_mb == null ? "" : `write ${fmt(hw.disk_write_mb, 1)} MB/s`);
  }
  spark("sp-disk", h.disk_read_mb);
  setMetric("ram", hw.ram_used == null ? null : gb(hw.ram_used), hw.ram_total ? `/ ${gb(hw.ram_total, 0)} GB` : "GB",
            hw.ram_total && hw.ram_used != null ? `${fmt(100 * hw.ram_used / hw.ram_total)}% used` : "");
  spark("sp-ram", h.ram_used, hw.ram_total);
  const ratio = hw.ram_total > 0 && Number.isFinite(hw.ram_used) ? hw.ram_used / hw.ram_total : null;
  const meter = $("ram-meter");
  meter.hidden = ratio == null || !!$("sp-ram").querySelector(".line").getAttribute("d");
  $("sp-ram").style.display = meter.hidden ? "" : "none";
  if (!meter.hidden) meter.firstElementChild.style.width = `${Math.max(0, Math.min(100, 100 * ratio))}%`;
  // power and temperature averages (#4968); after the cards block above so that block stays self-contained
  renderHwAverages();

  // the model card (#4968, from PR #4968 by noahark): which model this is (the name appears nowhere else on this tab) and the averages of
  // the server's own totals since it started. Tooltips are plain title= text, like the rest of this tab.
  $("ml-model").title = "Which model this server runs. Apps ask for it by this exact name.";
  $("mv-model").textContent = eng.model || "–";
  $("mv-model").title = eng.model || "";
  $("ms-model").textContent = [eng.max_context ? `${ctxfmt(eng.max_context)} context` : null,
                               eng.version ? `engine v${eng.version}` : null].filter(Boolean).join(" · ");
  $("ms-model").title = "The context window this model runs with, and the engine's version.";
  const avg = [];
  if (totals && totals.requests) {
    const read = totals.prompt_tokens - (totals.reused || 0);
    avg.push(["Decode avg", totals.decode_ms > 0 && totals.output_tokens > Math.max(1, totals.requests || 0) ? `${fmt(totals.output_tokens / (totals.decode_ms / 1000), 1)} t/s` : "–",
              "Average answer speed since the server started: answer tokens divided by the time spent writing them. Waiting in the queue and reading the prompt are not counted."]);
    avg.push(["Prefill avg", totals.prompt_ms > 0 && read > 0 ? `${fmt(read / (totals.prompt_ms / 1000))} t/s` : "–",
              "Average prompt speed since the server started, counting only the tokens that were really read. What came from the cache is left out."]);
    avg.push(["Per request", `${fmt(totals.prompt_tokens / totals.requests)} in · ${fmt(totals.output_tokens / totals.requests, 1)} out`,
              "The average prompt and answer length of one request."]);
    avg.push(["Prompt reused", totals.prompt_tokens ? `${fmt((100 * totals.reused) / totals.prompt_tokens)}%` : "–",
              "How much of each prompt came from the engine's cache instead of being read again. High means follow-ups are fast."]);
    const t0 = totals.since ? timeStr(totals.since * 1000) : "–";
    avg.push(["Since", `${t0} · ${fmt(totals.requests)} requests`,
              "When this server began counting, and how many requests it has served. Loading or unloading the model does not reset it."]);
  }
  const modelFacts = avg.length
    ? avg.map(([k, v, tip]) => `<span class="mf-k" title="${esc(tip)}">${esc(k)}</span><span class="mf-v">${esc(v)}</span>`).join("")
    : `<span class="mf-k mf-k--wide">Averages start with the first request.</span>`;

  if ($("model-facts")._html !== modelFacts) { $("model-facts").innerHTML = modelFacts; $("model-facts")._html = modelFacts; }

  // context fill (#4636): the running request in its parts, else the last one
  renderContext(live, eng, last, on);
  const cacheBytes = (eng.expert_cache_mib || 0) * 1048576;
  $("slots-text").textContent = eng.expert_slots ? `${fmt(eng.expert_slots)} · ${gb(cacheBytes)} GB` : "–";
  $("slots-bar").style.width = `${expertsInVramPct(eng, hw)}%`;
  $("ram-text").textContent = hw.ram_total ? `${gb(hw.ram_used)} / ${gb(hw.ram_total, 0)} GB` : "–";
  const ramPct = percent(hw.ram_used, hw.ram_total) ?? 0;
  $("ram-bar").style.width = `${ramPct}%`;
  if (ramPct > 92) $("ram-progress").dataset.tone = "danger"; else delete $("ram-progress").dataset.tone;
  $("temp-text").textContent = hw.gpu_temp == null ? "–" : `${fmt(hw.gpu_temp)} °C`;
  $("temp-bar").style.width = hw.gpu_temp == null ? "0%" : `${Math.min(100, hw.gpu_temp)}%`;

  // recent requests
  const body = $("req-body");
  const filterEl = $("req-filter");
  const activeFilter = typeof callerFilter !== "undefined" ? callerFilter : null;
  if (filterEl) {
    if (activeFilter) {
      filterEl.hidden = false;
      const filterText = tr("caller.filtered", "Filtered: {label}", {label: activeFilter.label});
      const clearLabel = tr("caller.clearFilter", "Clear caller filter");
      const filterSig = `${filterText}\0${clearLabel}`;
      if (filterEl.dataset && filterEl.dataset.sig !== filterSig) {
        filterEl.dataset.sig = filterSig;
        filterEl.innerHTML = `${esc(filterText)} <button type="button" id="req-filter-clear" aria-label="${esc(clearLabel)}">&times;</button>`;
      }
    } else if (!filterEl.hidden) {
      filterEl.hidden = true;
      if (filterEl.dataset) delete filterEl.dataset.sig;
      filterEl.textContent = "";
    }
  }
  // #5484: the VRAM hit rate column only when a request has one (a Mac and a model wholly in VRAM have no expert cache to hit)
  const visible = reqShowAll ? requests : requests.slice(0, 12);
  const anyHit = visible.some((r) => r.hit_rate != null);
  $("req-hit").hidden = !anyHit;
  // Retain focus, selections and scroll positions when a poll repeats the same rows.
  const tableKey = JSON.stringify([visible, anyHit, activeFilter ? activeFilter.key : "", typeof StrataI18n !== "undefined" ? StrataI18n.lang : "en"]);
  if (body._snapshot !== tableKey) {
    body._snapshot = tableKey;
    if (typeof reqCallers !== "undefined") reqCallers.clear();
    if (!requests.length) {
      body.innerHTML = `<tr><td colspan="${anyHit ? 10 : 9}" class="muted">No requests yet</td></tr>`;
    } else {
      const badge = {stop: ["", "Done"], length: ["", "Max tokens"], cancel: ["st-badge--queued", "Stopped"],
                     disconnect: ["st-badge--queued", "Closed"], error: ["st-badge--error", "Error"],
                     timeout: ["st-badge--queued", "Timeout"]};
      body.innerHTML = visible.map((r) => {
        const [cls, text] = badge[r.finish] || ["", r.finish || "–"];
        const t = Number.isFinite(new Date(r.time * 1000).getTime()) ? requestTime.format(r.time * 1000) : "–";
        const proj = r.projection == null ? "" : ` <span class="st-badge${r.projection ? " st-badge--reading" : ""}" title="experimental speed projection ${r.projection ? "on" : "off"}">${r.projection ? "ESP" : "stock"}</span>`;
        // #588: the VRAM share; the PCIe share (--pcie-frac) beside it when there is one
        const hit = r.hit_rate == null ? "–" : `${(r.hit_rate * 100).toFixed(1)}%` +
          (r.pcie_share ? ` <span class="muted" title="routed experts the GPU read over PCIe (--pcie-frac) or another GPU computed">+${(r.pcie_share * 100).toFixed(1)}% PCIe</span>` : "");
        // Reused tokens are not prefetched again. Match the Monitor's existing Prefill metric.
        const fresh = r.prompt_tokens == null ? null : Math.max(0, r.prompt_tokens - (r.reused || 0));
        const prefillRate = fresh > 0 && r.prompt_ms > 0 ? fresh / (r.prompt_ms / 1000) : null;
        const cKey = typeof callerKeyOf === "function" ? callerKeyOf(r.caller) : "";
        const rowCls = activeFilter ? (cKey === activeFilter.key ? "row-hi" : "row-dim") : "";
        const callerHtml = typeof renderCallerCell === "function" ? renderCallerCell(r.caller, r.id) : `<span class="muted">–</span>`;
        return `<tr${rowCls ? ` class="${rowCls}"` : ""}><td>${esc(t)}</td><td>${callerHtml}</td><td><span class="st-badge ${cls}">${esc(text)}</span>${proj}</td><td class="num">${fmt(r.prompt_tokens)}</td>
          <td class="num">${fmt(r.reused)}</td><td class="num">${fmt(r.output_tokens)}</td><td class="num">${fmt(prefillRate)}</td><td class="num">${fmt(r.output_tokens > 1 ? r.decode_tok_s : null, 1)}</td>
          ${anyHit ? `<td class="num">${hit}</td>` : ""}<td class="num">${fmt(r.duration_s, 1)} s</td></tr>`;
      }).join("");
    }
  }
  const all = $("req-all");
  kept = kept == null ? requests.length : kept;
  all.hidden = kept <= 12;
  all.textContent = reqShowAll ? "Show fewer" : `Show all (${kept})`;
  $("req-wrap").classList.toggle("all", reqShowAll);
  $("req-totals").textContent = renderTotals(totals);
}

// Distinct thread-dot colors intentionally excluding error red / warning amber.
const CALLER_PALETTE = ["#10b981", "#3b82f6", "#8b5cf6", "#06b6d4", "#6366f1", "#14b8a6", "#0ea5e9", "#84cc16"];
// Shorten verbose third-party X-Title / X-Client-Name header values to fit the compact pill.
const CALLER_SHORT_NAMES = {
  "DeepSeek Harness": "DSH",
  "Claude Code": "Claude",
  "Codex CLI": "Codex",
  "Kimi Code": "Kimi",
  "Cherry Studio": "Cherry",
};
let callerFilter = null;
function callerDisplayName(c) {
  if (!c || !c.client) return "";
  return CALLER_SHORT_NAMES[c.client] || c.client;
}
function callerKeyOf(c) {
  const name = callerDisplayName(c);
  return name ? `${name}|${c.thread || ""}` : "";
}
function callerColor(key) {
  let h = 2166136261;
  for (let i = 0; i < key.length; i++) h = Math.imul(h ^ key.charCodeAt(i), 16777619);
  return CALLER_PALETTE[(h >>> 0) % CALLER_PALETTE.length];
}
function setMarch(el, on) {
  if (!el) return;
  const wasOn = el.classList.contains("st-march");
  el.classList.toggle("st-march", Boolean(on));
  if (!on) { delete el.dataset.marchKey; return; }
  let svg = el.querySelector(":scope > .st-march-svg");
  let created = false;
  if (!svg) {
    const ns = "http://www.w3.org/2000/svg";
    svg = document.createElementNS(ns, "svg");
    svg.setAttribute("class", "st-march-svg");
    svg.setAttribute("aria-hidden", "true");
    const rect = document.createElementNS(ns, "rect");
    rect.setAttribute("class", "st-march-rect");
    rect.setAttribute("x", "1");
    rect.setAttribute("y", "1");
    svg.append(rect);
    el.append(svg);
    created = true;
  }
  const key = el.textContent || "";
  if (!created && wasOn && el.dataset.marchKey === key) return;
  el.dataset.marchKey = key;
  const rect = svg.firstChild;
  const w = Math.max(4, Math.round(el.offsetWidth));
  const h = Math.max(4, Math.round(el.offsetHeight));
  if (w > 4 && h > 4) {
    rect.setAttribute("width", String(w));
    rect.setAttribute("height", String(h));
    const r = String(Math.round(h / 2));
    rect.setAttribute("rx", r);
    rect.setAttribute("ry", r);
  }
}
addEventListener("resize", () => {
  for (const el of document.querySelectorAll(".st-march")) {
    delete el.dataset.marchKey;
    setMarch(el, true);
  }
}, {passive: true});
function setTipCard(el, key, html) {
  if (!el) return;
  const prevKey = el.dataset.callerCard;
  if (!("origRole" in el.dataset)) el.dataset.origRole = el.getAttribute("role") || "";
  if (key && html) {
    if (prevKey && prevKey !== key) tipCards.delete(prevKey);
    tipCards.set(key, html);
    el.dataset.callerCard = key;
    if (el.dataset.origRole !== "status") el.setAttribute("role", "button");
    el.setAttribute("tabindex", "0");
    el.setAttribute("aria-haspopup", "true");
  } else {
    if (prevKey) tipCards.delete(prevKey);
    if (key) tipCards.delete(key);
    delete el.dataset.callerCard;
    if (el.dataset.origRole) el.setAttribute("role", el.dataset.origRole);
    else el.removeAttribute("role");
    el.removeAttribute("tabindex");
    el.removeAttribute("aria-haspopup");
  }
}
function renderTaskRowHtml(c, opts = {}) {
  const name = callerDisplayName(c) || tr("caller.unknown", "Unknown");
  const key = callerKeyOf(c) || name;
  const color = callerColor(key);
  const cwd = c && c.cwd ? `<span class="tip-row__cwd">${esc(c.cwd)}</span>` : "";
  const rawMsg = c ? (c.hint || c.topic || c.label || "") : "";
  const msgText = rawMsg.trim() || (c && c.transport === "lan" && c.ip ? `${tr("caller.lan", "LAN")} ${c.ip}` : (c && c.pid ? `PID ${c.pid}` : ""));
  const idxHtml = opts.idx != null ? `<span class="tip-row__idx">#${opts.idx}</span>` : "";
  const waitHtml = opts.waitS != null ? `<span class="tip-row__wait">${esc(fmt(opts.waitS, 1))}s</span>` : "";
  const ek = opts.expandKey && c ? opts.expandKey : "";
  const isOpen = Boolean(ek && expandedTaskKey === ek);
  const chevHtml = ek ? `<span class="tip-row__chev" aria-hidden="true">&#9656;</span>` : "";
  const clickAttrs = ek ? ` data-expand-key="${esc(ek)}" role="button" tabindex="0" aria-expanded="${isOpen}"` : "";
  const detailHtml = isOpen ? `<div class="tip-row__detail">${renderCallerCardHtml(c)}</div>` : "";
  return `<div class="tip-item${opts.live ? " tip-item--live" : ""}${isOpen ? " is-open" : ""}"><div class="tip-row${ek ? " tip-row--clickable" : ""}"${clickAttrs}>${idxHtml}<span class="tip-row__src"><span class="caller-dot" style="background:${color}"></span>${esc(name)}</span>${cwd}<span class="tip-row__msg">${esc(msgText || "–")}</span>${waitHtml}${chevHtml}</div>${detailHtml}</div>`;
}
function renderQueueCardHtml(live) {
  if (!live || !(live.queued > 0)) return "";
  const sections = [];
  if (live.caller) {
    const stateLabel = live.state === "reading"
      ? tr("caller.reading", "Reading")
      : tr("caller.generating", "Generating");
    const elapsed = live.elapsed_s != null ? ` · ${fmt(live.elapsed_s, 1)}s` : "";
    const runningLabel = tr("caller.running", "Running");
    sections.push(`<div class="tip-sec"><div class="tip-sec__head"><span class="tip-sec__title"><span class="caller-dot" style="background:var(--st-accent)"></span>${esc(runningLabel)}</span><span class="tip-sec__meta">${esc(stateLabel + elapsed)}</span></div>${renderTaskRowHtml(live.caller, {live: true, expandKey: "live:run"})}</div>`);
  }
  const items = Array.isArray(live.queue) ? live.queue : [];
  const count = live.queued || items.length;
  const rowsHtml = items.length
    ? items.map((q, idx) => renderTaskRowHtml(q.caller, {idx: idx + 1, waitS: q.wait_s, expandKey: `live:q:${q.id || idx}`})).join("")
    : `<div class="tip-item"><div class="tip-row"><span class="tip-row__msg">${esc(tr("caller.waitingSlot", "Waiting for slot…"))}</span></div></div>`;
  sections.push(`<div class="tip-sec"><div class="tip-sec__head"><span class="tip-sec__title">${esc(tr("caller.queue", "Queue"))}</span><span class="tip-sec__count">${esc(count)}</span></div>${rowsHtml}</div>`);
  return sections.join("");
}
function renderActiveCardHtml(live) {
  if (!live || !live.caller) return "";
  const title = live.state === "reading"
    ? tr("caller.reading", "Reading")
    : tr("caller.generating", "Generating");
  const elapsed = live.elapsed_s != null ? `${fmt(live.elapsed_s, 1)}s` : "";
  return `<div class="tip-sec"><div class="tip-sec__head"><span class="tip-sec__title"><span class="caller-dot" style="background:var(--st-accent)"></span>${esc(title)}</span>${elapsed ? `<span class="tip-sec__meta">${esc(elapsed)}</span>` : ""}</div>${renderTaskRowHtml(live.caller, {live: true, expandKey: "live:run"})}</div>`;
}
function renderLastDoneCardHtml(last) {
  if (!last || !last.caller) return "";
  const meta = [last.output_tokens != null ? `${fmt(last.output_tokens)} tok` : "", last.duration_s != null ? `${fmt(last.duration_s, 1)}s` : ""].filter(Boolean).join(" · ");
  return `<div class="tip-sec"><div class="tip-sec__head"><span class="tip-sec__title">${esc(tr("caller.lastCompleted", "Last completed"))}</span>${meta ? `<span class="tip-sec__meta">${esc(meta)}</span>` : ""}</div>${renderTaskRowHtml(last.caller, {expandKey: "live:last"})}</div>`;
}
function callerSub(c) {
  if (!c) return "";
  const title = c.label || c.topic || c.hint || "";
  if (c.cwd && title) return `${c.cwd} · ${title}`;
  if (title) return title;
  if (c.cwd) return c.cwd;
  if (c.transport === "lan" && c.ip) return c.ip;
  if (c.transport === "strata-web") return tr("caller.sameOrigin", "same-origin");
  if (c.pid) return `PID ${c.pid}`;
  return "";
}
function renderCallerCardHtml(c) {
  if (!c) return "";
  const name = callerDisplayName(c) || tr("caller.unknown", "Unknown");
  const key = callerKeyOf(c) || name;
  const localLabel = tr("caller.local", "local");
  const lanLabel = tr("caller.lan", "LAN");
  const rows = [];
  if (c.cwd) rows.push([tr("caller.cwd", "Workspace"), c.cwd, true]);
  if (c.topic) rows.push([tr("caller.topic", "Topic"), `"${c.topic}"`, false]);
  if (c.hint && c.hint !== c.topic) rows.push([tr("caller.latest", "Latest"), `"${c.hint}"`, false]);
  if (c.thread) rows.push([tr("caller.thread", "Thread"), `${c.thread}${c.thread_source ? ` (${c.thread_source})` : ""}`, true]);
  if (c.transport === "lan") rows.push([tr("caller.source", "Source"), `${lanLabel} ${c.ip || ""}`.trim(), true]);
  else if (c.transport === "strata-web") rows.push([tr("caller.source", "Source"), tr("caller.webUi", "Strata Web UI (same-origin)"), false]);
  else if (c.pid) rows.push([tr("caller.source", "Source"), `${localLabel} ${c.ip || "127.0.0.1"} · ${c.proc || "process"} (PID ${c.pid})`, true]);
  else if (c.ip) rows.push([tr("caller.source", "Source"), `${c.transport || localLabel} ${c.ip}`, true]);
  if (c.parent) rows.push([tr("caller.parent", "Parent"), c.parent, true]);
  if (c.dialect) rows.push([tr("caller.endpoint", "Endpoint"), `POST ${c.dialect}`, true]);
  if (c.shape) rows.push([tr("caller.shape", "Shape"), c.shape, true]);
  if (c.ua) rows.push([tr("caller.ua", "User-Agent"), c.ua, true]);
  const head = `<div class="tip-head"><span class="caller-dot" style="background:${callerColor(key)}"></span><span>${esc(name)}</span>${c.thread ? `<span class="caller-thread">${esc(c.thread)}</span>` : ""}</div>`;
  const grid = `<div class="tip-kv">${rows.map(([k, v, mono]) => `<span class="tip-kv__k">${esc(k)}</span><span class="tip-kv__v${mono ? " tip-kv__v--mono" : ""}">${esc(v)}</span>`).join("")}</div>`;
  return head + grid;
}
function renderCallerCell(c, reqId) {
  if (!c || !c.client) return `<span class="muted">–</span>`;
  const name = callerDisplayName(c);
  const key = callerKeyOf(c);
  const label = c.thread ? `${name} ${c.thread}` : name;
  const active = callerFilter && callerFilter.key === key ? " caller-pill--active" : "";
  const sub = callerSub(c);
  const cardKey = `req:${reqId || key}`;
  reqCallers.set(cardKey, c);
  return `<div class="caller-cell"><button type="button" class="caller-pill${active}" data-caller-key="${esc(key)}" data-caller-label="${esc(label)}" data-caller-card="${esc(cardKey)}"><span class="caller-dot" style="background:${callerColor(key)}"></span><span>${esc(name)}</span>${c.thread ? `<span class="caller-thread">${esc(c.thread)}</span>` : ""}</button>${sub ? `<span class="caller-cell__sub" data-caller-card="${esc(cardKey)}">${esc(sub)}</span>` : ""}</div>`;
}
$("req-body").addEventListener("click", (e) => {
  const btn = e.target.closest && e.target.closest("[data-caller-key]");
  if (!btn) return;
  const key = btn.dataset.callerKey;
  callerFilter = (callerFilter && callerFilter.key === key) ? null : {key, label: btn.dataset.callerLabel || key};
  if (lastMetrics) render(lastMetrics);
});
$("req-body").addEventListener("focusin", (e) => {
  if (tipPinned) return;
  const el = e.target.closest && e.target.closest("[data-caller-card]");
  if (tipHasContent(el)) showTip(el, false);
});
$("req-body").addEventListener("focusout", (e) => {
  if (tipPinned) return;
  if (e.relatedTarget && (e.relatedTarget === tipBox || tipBox.contains(e.relatedTarget))) return;
  scheduleHideTip(120);
});
$("req-filter").addEventListener("click", (e) => {
  if (e.target.closest && e.target.closest("#req-filter-clear")) {
    callerFilter = null;
    if (lastMetrics) render(lastMetrics);
  }
});

function facts(el, rows) {
  const key = JSON.stringify(rows);
  if (key === el._facts) return;
  el._facts = key;
  el.innerHTML = rows.filter((r) => r[1] != null && r[1] !== "").map(([k, v, copy]) =>
    `<dt>${esc(k)}</dt><dd>${copy ? `<code>${esc(v)}</code><button class="st-btn st-btn--icon" data-copy="${esc(v)}" aria-label="Copy ${esc(k)}" title="Copy ${esc(k)}">${icon("copy")}</button>` : esc(v)}</dd>`).join("");
}
// INFO cvec=project:4-44[:singleL] | add:A-B | 0
function projectionText(c) {
  if (!c || c === "0" || c === 0) return null;
  const [mode, range, single] = String(c).split(":");
  const [a, b] = (range || "").split("-");
  return `${mode === "project" ? "Projection" : "Additive"} control vector on layers ${a}–${b}` +
         `${single ? ` (layer ${single.replace("single", "")}'s direction)` : ""}. Per chat in Sampling. Its package ` +
         "describes the vector as a refusal-direction projection; measure the speed yourself";
}
function renderAbout(eng, hw, st) {
  const kv = {int8: "8-bit", q4_0: "4-bit (Hadamard-rotated)", fp16: "16-bit"}[eng.kv] || eng.kv;
  facts($("facts-engine"), [
    ["Model", eng.model],
    ["Engine", eng.version ? `v${eng.version}` : "built from source"],
    ["Context", eng.max_context ? `${fmt(eng.max_context)} tokens` : null],
    ["KV cache", kv ? `${kv}${eng.kv_resident ? `, streamed: ${fmt(eng.kv_resident)} positions per layer in VRAM, the rest in RAM` : ", all in VRAM"}` : null],
    ["Experts in VRAM", eng.expert_slots ? `${fmt(eng.expert_slots)} (${gb((eng.expert_cache_mib || 0) * 1048576)} GB)` : null],
    // #5080: the MTP line only when the MTP is the drafter (eng.drafting, strata_control/drafting.py engine_info; an engine too old to say had only the MTP)
    // #8052: strata-q4-lite's INFO says spec=mtp|off (a word, no mtp_max): the row then names the layer without a count, never "NaN tokens"
    ["Speculation", eng.spec && eng.spec !== "off" && (eng.drafting == null || eng.drafting === "mtp") ? `${Number.isFinite(Number(eng.mtp_max || eng.spec)) ? `MTP drafts up to ${Math.max(0, (eng.mtp_max || eng.spec) - 1)} tokens` : "MTP draft layer on"}${eng.lookup ? ", prompt lookup on" : ""}` : null],
    ["Images", [health.images && "Chat attachments", health.image_generation && "Image generation"].filter(Boolean).join(" · ") || "off"],
    ["Experimental speed projection", projectionText(eng.cvec)],
  ]);
  facts($("facts-hw"), [
    // #5457: the server's reason for the readings it lacks is shown beside a named GPU too (a Mac always has a name)
    ["GPU", st.gpu_name ? `${st.gpu_name}${hw.gpu_mem_total ? `, ${gb(hw.gpu_mem_total, 0)} GB` : ""}${st.gpu_note ? ` · ${st.gpu_note}` : ""}` : (st.gpu_note || "not readable (NVML)")],
    ["CPU", st.cpu_name ? `${st.cpu_name}${st.threads ? `, ${st.threads} threads` : ""}` : null],
    ["RAM", hw.ram_total ? `${gb(hw.ram_total, 0)} GB` : null],
  ]);
  const base = location.origin;
  facts($("facts-api"), [
    ["OpenAI base URL", `${base}/v1`, true],
    ["Anthropic base URL", base, true],
    ["Model name", eng.model, true],
  ]);
}
document.addEventListener("click", (e) => {
  const b = e.target.closest("[data-copy]");
  if (b) copyText(b.dataset.copy, b);
});
$("req-all").addEventListener("click", () => { reqShowAll = !reqShowAll; if (lastMetrics) render(lastMetrics); refreshMetrics(); });

// ------------------------------------------------------------------ MCP servers (GET /mcp)
// Tools from the MCP servers in the run config: the chat offers them to the model (opt-in per request,
// "strata_mcp": true, which only this page sends); the Monitor lists the servers and what they offer.
let mcpInfo = {servers: [], tools: 0}, mcpRetry = null, mcpVersion = 0;
async function loadMcp() {
  if (authBlocked) return;
  const version = ++mcpVersion;
  clearTimeout(mcpRetry);
  const credentials = apiKey;
  try {
    const r = await metadata("mcp");
    if (!r.ok) return;
    const info = await r.json();
    if (version !== mcpVersion || credentials !== apiKey || authBlocked || !info || (info.servers && !Array.isArray(info.servers))) return;
    mcpInfo = {...info, servers:(info.servers || []).filter(Boolean).map(s =>
      ({...s, tools:Array.isArray(s.tools) ? s.tools.filter(Boolean) : []}))};
  } catch (e) { return; /* an older server: no MCP */ }
  renderMcp();
  clearTimeout(mcpRetry);                          // right after the start, servers may still be starting (npx downloads)
  if ((mcpInfo.servers || []).some((s) => s.status === "starting")) mcpRetry = setTimeout(loadMcp, 3000);
}
const MCP_STATE = {ready: ["st-badge--generating", "Connected"], starting: ["st-badge--reading", "Starting"],
                   failed: ["st-badge--error", "Failed"], stopped: ["st-badge--queued", "Stopped"], idle: ["", "Waiting"]};
function renderMcp() {
  const servers = mcpInfo.servers || [];
  $("mcp-card").hidden = !servers.length;
  $("mcp-row").hidden = !servers.length;
  const ready = servers.filter((s) => s.status === "ready");
  $("mcp-sum").textContent = servers.length ? `${fmt(mcpInfo.tools)} tools · ${ready.length} of ${servers.length} servers connected` : "";
  $("mcp-row-sub").textContent = mcpInfo.tools ? `${fmt(mcpInfo.tools)} tools from ${ready.map((s) => s.name).join(", ")}; the model calls them when it decides to`
                                               : "no server is connected yet (see the Monitor)";
  $("mcp-list").innerHTML = servers.map((s) => {
    const [cls, text] = MCP_STATE[s.status] || ["", s.status];
    const info = s.info && s.info.name ? ` · ${s.info.name}${s.info.version ? ` ${s.info.version}` : ""}` : "";
    return `<div class="mcp-server"><div class="mcp-server__head"><span class="st-badge ${cls}">${esc(text)}</span>` +
      `<strong>${esc(s.name)}</strong><span class="muted small">${esc(s.transport)} · ${fmt(s.tools.length)} tools${esc(info)}</span></div>` +
      (s.error ? `<div class="msg-error">${esc(s.error)}</div>` : "") +
      (s.tools.length ? `<div class="mcp-server__tools">${s.tools.map((t) => `<span class="chip" title="${esc(t.description || "")}">${esc(t.tool)}</span>`).join("")}</div>` : "") +
      `</div>`;
  }).join("");
}

// ------------------------------------------------------------------ Model settings (GET / POST /config, #564)
// A few documented keys of the run config (strata-<model>.json), for every client, from the next start on.  The
// server lists them, checks every value and keeps every other key of the file as it is.
let cfgKeys = [], configVersion = 0, cfgDirty = false;
$("cfg-form").addEventListener("input", () => { cfgDirty = true; $("cfg-msg").textContent = ""; });
$("cfg-form").onsubmit = e => { e.preventDefault(); $("cfg-save").click(); };
$("cfg-reload").onclick = () => {
  cfgDirty = false;
  $("cfg-reload").hidden = true;
  $("cfg-card").hidden = true;
  $("cfg-msg").textContent = "";
  loadConfig();
};
async function loadConfig() {
  if (cfgDirty || authBlocked) return;
  const version = ++configVersion;
  let c;
  try {
    const r = await metadata("config");
    c = r.ok ? await r.json() : null;
  } catch { c = null; }
  if (version !== configVersion || cfgDirty || authBlocked) return;
  if (!Array.isArray(c?.keys) || !c.keys.length || !c.keys.every(k => k && k.key && (k.kind !== "enum" || Array.isArray(k.choices)))) {
    $("cfg-card").hidden = true;
    return;
  }
  $("cfg-save").disabled = $("cfg-form").inert = false;
  cfgKeys = c.keys;
  $("cfg-file").textContent = c.file || "";
  $("cfg-form").innerHTML = cfgKeys.map((k, i) => {
    const id = `cfg-${i}`, v = k.value;
    let input;
    if (k.kind === "bool" || k.kind === "enum") {
      const opts = k.kind === "bool" ? [["true", "on"], ["false", "off"]] : k.choices.map((x) => [x, x]);
      const cur = v == null ? "" : String(v);
      input = `<select class="st-input" id="${id}"><option value=""${cur === "" ? " selected" : ""}>default</option>` +
        opts.map(([val, text]) => `<option value="${esc(val)}"${cur === val ? " selected" : ""}>${esc(text)}</option>`).join("") + `</select>`;
    } else {
      const text = v == null ? "" : Array.isArray(v) ? v.join(", ") : String(v);
      input = `<input class="st-input" id="${id}" ${k.kind === "number" ? 'type="number" step="any" min="0"' : 'type="text"'} ` +
        `value="${esc(text)}" placeholder="default" autocomplete="off">`;
    }
    return `<label for="${id}" title="${esc(k.help)}">${esc(k.help)}<code>${esc(k.key)}</code></label>${input}`;
  }).join("");
  $("cfg-card").hidden = false;
}
function configValue(k, el) {
  const s = el.value.trim();
  if (s === "") return null;
  if (k.kind === "bool") return s === "true";
  if (k.kind === "number") return Number(s);
  return s;                                         // enum, or names (the server splits them at commas)
}
$("cfg-save").addEventListener("click", async () => {
  if (authBlocked || !$("cfg-reload").hidden || $("cfg-save").disabled || !$("cfg-form").reportValidity()) return;
  const set = {};
  cfgKeys.forEach((k, i) => {
    const v = configValue(k, $(`cfg-${i}`));
    const old = Array.isArray(k.value) ? k.value.join(", ") : k.value;
    if (JSON.stringify(v) !== JSON.stringify(old ?? null)) set[k.key] = v;
  });
  if (!Object.keys(set).length) { $("cfg-msg").textContent = "Nothing changed."; return; }
  const version = ++configVersion;
  $("cfg-save").disabled = true;
  $("cfg-form").inert = true;
  $("cfg-msg").textContent = "Saving…";
  try {
    const r = await fetch("config", {method: "POST", headers: headers(true), body: JSON.stringify({set})});
    const b = await r.json();
    if (version !== configVersion) return;
    if (!r.ok || !Array.isArray(b?.changed)) throw new Error(b?.error?.message || `HTTP ${r.status}`);
    cfgDirty = false;
    $("cfg-msg").textContent = b.changed.length
      ? `Saved ${b.changed.join(", ")}. Restart the model to apply the changes.${b.file ? ` Backup saved to ${b.file}.bak.` : ""}` : "Nothing changed.";
    $("cfg-form").inert = false;
    await loadConfig();
  } catch (e) {
    if (version !== configVersion) return;
    $("cfg-msg").textContent = "Couldn’t save. Your edits are still here.";
    toast("error", "Not saved", String(e.message || e), 6000);
  } finally {
    if (version !== configVersion) return;
    $("cfg-form").inert = false;
    $("cfg-save").disabled = !$("cfg-reload").hidden;
  }
});

// ------------------------------------------------------------------ Markdown (escaped first, then formatted)
// Treat code, escapes and HTTP(S) links as opaque while formatting text and splitting table cells.
// Slot delimiters cannot come from the answer, and no slot can become part of a URL.
function referenceKey(label) { return label.trim().replace(/\s+/g, " ").toLowerCase(); }
function inline(s, row = false, refs) {
  if (!row && !/[`*_\[~\\\0]/.test(s)) return esc(s);
  const slots = [];
  const keep = html => "\0" + (slots.push(html) - 1) + "\0";
  const link = (url, label) => keep('<a href="' + esc(url) + '" target="_blank" rel="noopener noreferrer">' + inline(label) + '</a>');
  s = s.replace(/\0/g, "\uFFFD").replace(
    /\\([`*_~|\\[\]])|``((?:[^`]|`(?!`))+)``|`([^`]+)`|\[([^\[\]]+)\]\((https?:\/\/(?:[^\s"'<>`\\()]|\([^\s"'<>`\\()]*\))+)\)/g,
    (raw, escaped, wide, code, label, url) => {
      if (escaped) return keep(esc(escaped));
      if (!url) return keep('<code class="inline">' + esc(wide || code) + '</code>');
      return url.includes("STRATAMATHPLACEHOLDER") ? raw : link(url, label);
    });
  if (refs?.size) s = s.replace(/\[([^\[\]\0]+)\](?!\()(?:\[([^\[\]\0]*)\])?/g, (raw, title, id) => {
    const ref = refs.get(referenceKey(id || title));
    if (!ref) return raw;
    if (ref.url) {
      ref.used = true;
      return link(ref.url, id === undefined ? raw : title);
    }
    if (id !== undefined) return raw;
    const name = esc(tr("note.visit", "Footnote {n}", {n: ref.label}));
    return keep(`<sup><a data-note-link id="${ref.note}-ref-${++ref.count}" href="#${ref.note}" aria-label="${name}">${esc(ref.label)}</a></sup>`);
  });
  const format = part => {
    let html = esc(part);
    if (/[*_~]/.test(html)) html = html
      .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
      .replace(/(^|[^\w_])__([^_]+)__(?!\w)/g, "$1<strong>$2</strong>")
      .replace(/(^|[^*\w])\*([^*\s](?:[^*]*[^*\s])?)\*(?![*\w])/g, "$1<em>$2</em>")
      .replace(/(^|[^\w_])_([^_\s](?:[^_]*[^_\s])?)_(?!\w)/g, "$1<em>$2</em>")
      .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>") // An inner italic span can now be wrapped in strong emphasis.
      .replace(/~~([^~]+)~~/g, "<del>$1</del>");
    return slots.length ? html.replace(/\0(\d+)\0/g, (_, i) => slots[i]) : html;
  };
  if (!row) return format(s);
  return s.trim().replace(/^\||\|$/g, "").split("|").map(cell => format(cell.trim()));
}
// An ```svg or ```html block that is complete gets a Preview button (serve/web/preview.js): the block's own code in a sandboxed
// frame, built when it is first opened and again when the theme changes. The state lives on the box (data-preview), so it
// resets if the answer is rebuilt. A page (html) can also be run WITH scripts, after a warning, one block at a time.
function pageTheme() {
  const root = document.documentElement;
  return {dark: root.dataset.theme === "dark", ink: getComputedStyle(root).getPropertyValue("--st-ink").trim()};
}
function fillPreview(fr, scripts, blank) {
  const box = fr.closest(".st-code");
  const doc = blank ? null : StrataPreview.previewDoc(fr.dataset.lang, box.querySelector("pre").textContent, scripts, pageTheme(), window);
  const nf = StrataPreview.makeFrame(doc, {scripts, title: fr.title, lang: fr.dataset.lang});
  fr.replaceWith(nf);
  box.classList.toggle("st-code--run", !!(doc && scripts));
  const rb = box.querySelector("[data-preview-scripts]");
  if (rb) {
    rb.setAttribute("aria-pressed", String(!!(doc && scripts)));
    rb.setAttribute("aria-label", doc && scripts ? tr("preview.stopScripts", "Stop scripts") : tr("preview.runScripts", "Run scripts"));
  }
}
function refreshPreviews() { for (const fr of document.querySelectorAll("iframe[data-opened]")) fillPreview(fr, fr.dataset.scripts === "1"); }
function codeBlock(lang, code, complete, streaming) {
  const ok = complete && StrataPreview.canPreview(lang || "", code);
  const kind = ok ? StrataPreview.kindOf(lang) : null;
  const label = kind === "svg" ? tr("preview.showSvg", "Preview the picture") : tr("preview.showPage", "Preview the page");
  const copy = complete ? tr("code.copy", "Copy code") : streaming ? tr("code.copySoFar", "Copy code so far") : tr("code.copyPartial", "Copy partial code");
  const status = complete ? "" : streaming ? tr("code.writing", "Writing…") : tr("code.partial", "Partial");
  const head = `<div class="st-code__head"><span>${esc(lang || tr("code.label", "code"))}</span>` +
    (status ? `<span class="st-code__status">${esc(status)}</span>` : "") + '<span class="st-code__btns">' +
    (kind === "page" ? `<button class="st-btn st-btn--icon" data-preview-scripts aria-label="${esc(tr("preview.runScripts", "Run scripts"))}" aria-pressed="false" title="${esc(tr("preview.runScripts", "Run scripts"))}">${icon("warning")}</button>` : "") +
    (ok ? `<button class="st-btn st-btn--icon" data-preview-toggle data-preview-label="${esc(label)}" aria-label="${esc(label)}" title="${esc(label)}" aria-pressed="false">${icon("image")}</button>` : "") +
    `<button class="st-btn st-btn--icon" data-code-copy aria-label="${esc(copy)}" title="${esc(copy)}">${icon("copy")}</button></span></div>`;
  const prev = ok ? `<div class="st-code__preview"><iframe sandbox="" title="${esc(kind === "svg" ? tr("preview.titleSvg", "Picture preview") : tr("preview.titlePage", "Page preview"))}" data-lang="${esc(lang)}"></iframe></div>` : "";
  return `<div class="st-code">${head}<pre tabindex="0"><code>${esc(code)}</code></pre>${prev}</div>`;
}
// Index only explicit top-level definitions. Use the same block boundaries for the
// index and the output so that a snippet cannot define a link for the prose.
function definition(line) {
  const match = line.match(/^ {0,3}\[([^\[\]]{1,999})\]:[ \t]+(\S.*)$/);
  if (!match || !match[1].trim() || match[1].includes("STRATAMATHPLACEHOLDER")) return;
  const label = match[1], body = match[2].trimEnd();
  if (label.startsWith("^") && label.length > 1) return {label: label.slice(1), body};
  if (!/^https?:\/\/[^\s"'<>`\\\x00-\x1f]+$/i.test(body) || body.includes("STRATAMATHPLACEHOLDER")) return;
  try { new URL(body); } catch { return; }
  return {label, url: body};
}
function blocks(text, ctx, depth = 0) {
  const format = (s, row) => ctx.collect ? (row ? inline(s, true) : "") : inline(s, row, ctx.refs);
  const out = [], lines = text.split("\n");
  let para = [], ones = 0;  // ones: the number shown for the last list item, when every item so far says "1." with a blank line between
  function flush() {
    if (para.length) out.push("<p>" + para.join("<br>") + "</p>");
    para = [];
  }
  // Limit nesting work even on an unfinished or unusually deeply indented reply.
  const nested = body => ctx.collect ? "" : depth < 8 ? blocks(body.join("\n"), ctx, depth + 1) : body.map(line => format(line)).join("<br>");
  const rule = /^ {0,3}([*_-])(?:[ \t]*\1){2,}[ \t]*$/;
  const item = /^([ \t]*)(?:[-*+]|(\d{1,9})[.)])[ \t]+(.*)$/;
  const quote = /^ {0,3}> ?/;
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    let m;
    if (!line.trim()) { flush(); continue; }
    const previous = ones;
    ones = 0;

    // Only the same marker, at least as wide as the opener, can finish a code block.
    if ((m = line.match(/^( {0,3})(`{3,}|~{3,})(.*)$/)) && i + 1 < lines.length &&
        (m[2][0] === "~" || !m[3].includes("`"))) {
      flush();
      const code = [], marker = m[2], indent = m[1].length;
      while (++i < lines.length) {
        const part = lines[i], close = part.match(/^ {0,3}(`{3,}|~{3,})[ \t]*$/);
        if (close && close[1][0] === marker[0] && close[1].length >= marker.length) break;
        code.push(indent ? part.slice(Math.min(indent, part.match(/^ */)[0].length)) : part);
      }
      if (!ctx.collect) out.push(codeBlock(m[3].trim(), code.join("\n"), i < lines.length, ctx.streaming));
      continue;
    }
    if (!depth && ctx.refs && line.includes("]:") && (m = definition(line))) {
      flush();
      const key = referenceKey(m.body ? "^" + m.label : m.label);
      if (ctx.collect && !ctx.refs.has(key)) {
        if (m.body) { m.note = `answer-${ctx.index}-note-${ctx.refs.size}`; m.count = 0; }
        ctx.refs.set(key, m);
      }
      continue;
    }
    if ((m = line.match(/^ {0,3}(#{1,6})[ \t]+(.*)$/))) {
      flush();
      const tag = m[1].length <= 2 ? "h3" : "h4";
      out.push("<" + tag + ">" + format(m[2].replace(/[ \t]+#+[ \t]*$/, "")) + "</" + tag + ">");
      continue;
    }
    if (rule.test(line)) {
      flush(); out.push("<hr>"); continue;
    }
    if (quote.test(line)) {
      flush();
      const body = [line.replace(quote, "")];
      while (i + 1 < lines.length && quote.test(lines[i + 1])) body.push(lines[++i].replace(quote, ""));
      out.push("<blockquote>" + nested(body) + "</blockquote>");
      continue;
    }
    if (line.includes("|") && i + 1 < lines.length && /^[ \t|:-]+$/.test(lines[i + 1]) && lines[i + 1].includes("|")) {
      const separators = lines[i + 1].trim().replace(/^\||\|$/g, "").split("|").map(c => c.trim());
      const head = inline(line, true);
      if (head.length === separators.length && separators.every(c => /^:?-+:?$/.test(c))) {
        flush();
        const align = separators.map(c => c.endsWith(":") ? c.startsWith(":") ? "center" : "right" : c.startsWith(":") ? "left" : "");
        const tableRow = (cells, tag) => "<tr>" + cells.map((cell, j) =>
          "<" + tag + (tag === "th" ? ' scope="col"' : "") + (align[j] ? ' style="text-align:' + align[j] + '"' : "") +
          ">" + cell + "</" + tag + ">").join("") + "</tr>";
        out.push('<table tabindex="0"><thead>', tableRow(ctx.refs?.size ? format(line, true) : head, "th"), "</thead><tbody>");
        i++;
        while (i + 1 < lines.length && lines[i + 1].includes("|")) out.push(tableRow(format(lines[++i], true), "td"));
        out.push("</tbody></table>");
        continue;
      }
    }
    if ((m = line.match(item))) {
      flush();
      const indent = m[1].length, one = /^[ \t]*1\./.test(line), start = m[2] == null ? null : one ? previous + 1 : Number(m[2]);
      const tag = start == null ? "ul" : "ol";
      out.push("<" + tag + (start != null && start !== 1 ? ' start="' + start + '"' : "") + ">");
      for (let first = true; ; first = false) {
        const leadingTilde = /^~{3,}.*$/.test(m[3]);
        // A blank line inside an indented snippet belongs to the item when its next line does.
        const body = leadingTilde ? [m[3]] : [], padding = m[0].length - m[3].length;
        for (let next = i + 1; next < lines.length; next++) {
          const offset = lines[next].search(/\S/);
          if (offset < 0) continue;
          if (offset <= indent) break;
          while (i + 1 < next) body.push(lines[++i].slice(padding));
          body.push(lines[++i].slice(Math.min(offset, padding)));
        }
        // Preserve the last newline of a still-streaming indented snippet.
        if (body.length && i + 1 < lines.length && !lines[i + 1].trim()) {
          let end = i + 1;
          while (end < lines.length && !lines[end].trim()) end++;
          if (end === lines.length) while (i + 1 < end) body.push(lines[++i].slice(padding));
        }
        // "1. Install: ```bash": a code block that starts on the item's own line and is closed inside the item (#11203).
        const fence = !leadingTilde && m[3].match(/^(|.*[:：][*_]*[ \t]*)(```[^`\s]*)[ \t]*$/);
        const close = fence && body.find(part => /^ {0,3}```/.test(part));
        const boxed = Boolean(close && close.trim() === "```");
        const streamingLeadingFence = Boolean(!boxed && !leadingTilde && ctx.streaming && /^`{3,}[^`]*$/.test(m[3]) && body.length);
        if (boxed) body.unshift(" ".repeat(close.indexOf("`")) + fence[2]);
        else if (streamingLeadingFence) body.unshift(m[3]);
        out.push("<li>");
        if (!leadingTilde && !streamingLeadingFence) out.push(format(boxed ? fence[1] : m[3]));
        if (body.length) out.push(nested(body));
        out.push("</li>");
        ones = one && first ? start : 0;
        m = i + 1 < lines.length && lines[i + 1].match(item);
        if (!m || rule.test(lines[i + 1]) || m[1].length !== indent || (m[2] == null) !== (start == null)) break;
        i++;
      }
      out.push("</" + tag + ">");
      continue;
    }
    para.push(format(line));
  }
  flush();
  return out.join("");
}
function renderMarkdown(source, render, streaming = false, index = 0) {
  const ctx = {streaming, index};
  if (/^ {0,3}\[[^\[\]\n]+\]:[ \t]/m.test(source)) {
    ctx.refs = new Map();
    ctx.collect = true;
    render(ctx);
    ctx.collect = false;
  }
  let html = render(ctx);
  if (ctx.refs) for (const ref of ctx.refs.values()) {
    if (ref.url) {
      // Keep standalone source lists readable even if no inline citation used them.
      if (!ref.used) html += `<p>[${esc(ref.label)}]: <a href="${esc(ref.url)}" target="_blank" rel="noopener noreferrer">${esc(ref.url)}</a></p>`;
      continue;
    }
    const back = esc(tr("note.return", "Back to reference {n}", {n: ref.label}));
    const link = ref.count ? ` <a data-note-link href="#${ref.note}-ref-1" aria-label="${back}">↩</a>` : "";
    html += `<p class="answer-note" tabindex="-1" id="${ref.note}">${esc(ref.label)}. ${inline(ref.body)}${link}</p>`;
  }
  return html;
}
function markdown(text, ctx) {
  const normalized = text.replace(/\r\n?/g, "\n");
  return ctx ? blocks(normalized, ctx) : renderMarkdown(normalized, options => blocks(normalized, options));
}

// ------------------------------------------------------------------ Chat
// The sampling shown until the user changes it is the model card's thinking set. Untouched, the page sends NO sampling
// fields: the server picks the card's set for the request's thinking state (thinking 1.0 / 0.95 / 20, not thinking
// 0.7 / 0.8 / 20 with a presence penalty). Before 0.1.45 the page sent 0.6 itself; a stored 0.6 with the other two
// values untouched counts as "not set" too.
const DEFAULTS = {thinking: "high", temperature: 1.0, top_p: 0.95, top_k: 20, max: "", seed: "", show: true, esp: true, mcp: true, math: false,
                  chatList: false, chatEdit: false, whileBusy: "wait"};
const OLD_DEFAULT_TEMPERATURE = 0.6;
function samplingUntouched(s) {
  const t = +s.temperature;
  return t === DEFAULTS.temperature && +s.top_p === DEFAULTS.top_p && +s.top_k === DEFAULTS.top_k;
}
const rawSampling = store.get("sampling", {});
const savedSampling = rawSampling && typeof rawSampling === "object" && !Array.isArray(rawSampling) ? rawSampling : {};
const legacyThinking = savedThinking(savedSampling.thinking);
let settings = {
  ...DEFAULTS, ...savedSampling,
  // An absent value stays absent on Muse Apply. Inkling defaults to low and Qwen to high, even in the same tab.
  thinking: legacyThinking,
  museThinking: thinkingRadioValue(savedThinking(savedSampling.museThinking) || legacyThinking, "muse"),
};
// Only unversioned settings can contain the old automatic 0.6 default.
if (!settings.samplingVersion && +settings.temperature === OLD_DEFAULT_TEMPERATURE &&
    samplingUntouched({...settings, temperature:DEFAULTS.temperature})) settings.temperature = DEFAULTS.temperature;
let messages = store.get("chat", []);   // the open chat's messages (chats-ui.js: with the saved-chats list on, also that chat's own)
let attachments = [];                 // {name, url}
let busy = null;                      // {controller, msg, cut, cutAfterTool}
let pending = null;                   // a message parked while an answer is written: {text, images, files, mode}
function timeStr(t) { return Number.isFinite(new Date(t).getTime()) ? clockTime.format(new Date(t)) : "–"; }

function msgEl(m, i) {
  const el = document.createElement("div");
  el.className = `st-msg st-msg--${m.role}`;
  el.dataset.i = i;
  if (m.role === "user") {
    if (m.files && m.files.length) {
      const wrap = document.createElement("div");
      wrap.className = "msg-images";
      for (const f of m.files) {
        const c = document.createElement("span");
        c.className = "chip";
        c.innerHTML = icon("attach", "st-icon st-icon--sm");
        c.append(node("bdi", "chip-name", f.name));
        if (typeof f.text !== "string") c.append(node("small", "name-only", tr("file.nameOnly", "Name only")));
        c.title = f.name;
        wrap.appendChild(c);
      }
      el.appendChild(wrap);
    }
    if (m.images && m.images.length) {
      const wrap = document.createElement("div");
      wrap.className = "msg-images";
      for (const im of m.images) {
        const shownSrc = im.url || (StrataHistory.validThumb(im.thumb) ? im.thumb : "");   // a stored preview only when it is one this page makes
        if (shownSrc) wrap.appendChild(pictureButton(im, false));
        else { const c = document.createElement("span"); c.className = "chip"; c.innerHTML = icon("image", "st-icon st-icon--sm"); c.append(im.name || tr("chat.image", "image")); wrap.appendChild(c); }
      }
      el.appendChild(wrap);
    }
    const b = document.createElement("div");
    b.className = "st-bubble";
    b.textContent = m.text;
    el.appendChild(b);
    const meta = document.createElement("div");
    meta.className = "st-msg__meta";
    meta.textContent = `${m.imageTask ? tr("image.create", "Create image") : tr("chat.you", "You")} · ${timeStr(m.time)}`;
    if (m.unconfirmed) meta.textContent += " · " + tr("chat.unconfirmed", "Interrupted · delivery unknown");
    el.appendChild(meta);
  } else if (m.imageTask) {
    renderImageResult(el, m, messages[i-1]?.text || "");
  } else {
    el.innerHTML = `<details class="st-collapse think" hidden><summary>${icon("thinking", "st-icon st-icon--sm")}<span class="think-title"></span>` +
      `${icon("chevron", "st-icon st-icon--sm st-chev")}</summary><div class="st-collapse__body thinking"></div></details>` +
      `<div class="st-bubble"></div><div class="st-msg__meta"><span class="meta-text"></span>` +
      `<button class="st-btn st-btn--secondary msg-finish" type="button" data-msg-finish hidden ` +
      `title="${esc(tr("chat.finishFromThinkingTitle", "Write an answer from what the model worked out before you stopped it. It doesn't think any further."))}">` +
      `${esc(tr("chat.finishFromThinking", "Answer from this thinking"))}</button>` +
      `<button class="st-btn st-btn--icon" data-msg-copy aria-label="${esc(tr("chat.copyAnswer", "Copy the answer"))}" title="${esc(tr("chat.copy", "Copy"))}">${icon("copy")}</button></div>`;
    updateAssistant(el, m, false);
  }
  const actions = msgActions(m, i);                 // edit / regenerate / rewind (chats-ui.js), when switched on
  if (actions) el.appendChild(actions);
  return el;
}
// One MCP tool call in the answer: a compact block (name, state, a one-line preview) that opens to the arguments and
// the result as the model read it.  Its body is built only while open: a result can be 20,000 characters.
const TOOL_STATE = {writing: ["st-badge--reading", () => tr("tool.writing", "Writing")], running: ["st-badge--generating", () => tr("tool.running", "Running")],
                    done: ["", () => tr("tool.done", "Done")], error: ["st-badge--error", () => tr("tool.error", "Error")],
                    unknown: ["st-badge--queued", () => tr("tool.unknown", "Outcome unknown")],
                    skipped: ["st-badge--queued", () => tr("tool.skipped", "Not run")]};
function toolHtml(t, k) {
  const [cls, labelOf] = TOOL_STATE[t.state] || ["", () => t.state];
  const label = labelOf();
  const args = t.arguments == null || (!t.open && t.result != null) ? "" : JSON.stringify(t.arguments, null, 2);
  const preview = t.result != null ? String(t.result) : args.replace(/\s+/g, " ");
  let body = "";
  if (t.open) {
    body = `<div class="tool-call__label">${esc(tr("tool.arguments", "Arguments"))}</div><pre class="tool-call__pre">${esc(args || tr("tool.beingWritten", "(being written)"))}</pre>`;
    if (t.result != null) {
      body += `<div class="tool-call__label">${esc(t.ok ? tr("tool.result", "Result") : tr("tool.error", "Error"))}${t.chars ? ` · ${esc(tr("tool.chars", "{n} characters", {n: fmt(t.chars)}))}` : ""}` +
              `${t.truncated ? esc(tr("tool.cut", ", cut for the model")) : ""}</div><pre class="tool-call__pre">${esc(t.result)}</pre>`;
    }
  }
  return `<details class="st-collapse tool-call" data-tool="${k}" data-state="${esc(t.state)}"${t.open ? " open" : ""}>` +
    `<summary>${icon("tool", "st-icon st-icon--sm")}<span class="tool-call__name" title="${esc(t.name || "")}">${esc(t.tool || t.name || "tool")}</span>` +
    (t.server ? `<span class="muted small">${esc(t.server)}</span>` : "") +
    `<span class="tool-call__preview muted">${esc(preview.slice(0, 200))}</span>` +
    `<span class="st-badge ${cls}">${esc(label)}</span>${t.ms != null && t.state !== "skipped" ? `<span class="muted small">${fmt(t.ms / 1000, 1)} s</span>` : ""}` +
    `${icon("chevron", "st-icon st-icon--sm st-chev")}</summary><div class="st-collapse__body">${body}</div></details>`;
}
// Raster tool results are same-origin cached files; credentials stay in request headers.
const mediaBlobs = new Map();
let mediaEpoch = 0;
function clearToolMedia() {
  mediaEpoch++;
  for (const img of document.querySelectorAll("[data-tool-image][src]")) img.removeAttribute("src");
  for (const a of document.querySelectorAll("[data-tool-download][href]")) a.removeAttribute("href");
  for (const pending of mediaBlobs.values()) pending.then((url) => URL.revokeObjectURL(url), () => {});
  mediaBlobs.clear();
}
window.addEventListener("pagehide", clearToolMedia);
window.addEventListener("pageshow", (event) => { if (event.persisted) hydrateToolImages(document); });
function safeToolMedia(url) { return typeof url === "string" && /^tool-media\/[0-9a-f]{64}\.(png|jpg|webp)$/.test(url); }
function toolImages(t) {
  return (t.images || []).filter((im) => safeToolMedia(im.url)).map((im) =>
    `<figure class="tool-image"><img data-tool-image="${esc(im.url)}" alt="Tool image" loading="lazy">` +
    `<figcaption><a class="st-btn" data-tool-download="${esc(im.url)}" download="${esc(im.name || "generated-image.png")}">Download image</a></figcaption></figure>`).join("");
}
function hydrateToolImages(root) {
  if (authBlocked) return;
  root.querySelectorAll("[data-tool-image]").forEach((img) => {
    const url = img.dataset.toolImage, epoch = mediaEpoch;
    if (!safeToolMedia(url) || img.getAttribute("src")) return;
    if (!mediaBlobs.has(url)) mediaBlobs.set(url, fetch(url, {headers: headers()}).then((r) => {
      if (!r.ok) throw new Error("Image unavailable");
      return r.blob();
    }).then((b) => URL.createObjectURL(b)).catch((e) => {if (epoch === mediaEpoch) mediaBlobs.delete(url); throw e;}));
    mediaBlobs.get(url).then((blob) => {
      if (epoch !== mediaEpoch || !img.isConnected) return;
      img.src = blob;
      const a = img.closest("figure").querySelector("[data-tool-download]");
      a.href = blob;
    }).catch(() => { if (epoch === mediaEpoch) img.alt = "Image unavailable. Try refreshing."; });
  });
}
// the answer's text with the tool blocks where the model called them
// math (opt-in, serve/web/math.js): formulas become placeholders before the Markdown runs and are drawn after it
function answerHtml(m, streaming = false, index = 0) {
  const text = m.text || "";
  return renderMarkdown(text, ctx => {
    const format = part => markdown(part, ctx);
    const answerMarkdown = part => settings.math && !ctx.collect ? StrataMath.markdown(part, format) : format(part);
    let html = "", pos = 0;
    m.tools?.forEach((t, k) => {
      const at = Math.min(Math.max(t.at || 0, pos), text.length);
      if (at > pos) html += answerMarkdown(text.slice(pos, at));
      pos = at;
      if (!ctx.collect) html += toolHtml(t, k) + toolImages(t);
    });
    return html + answerMarkdown(text.slice(pos));
  }, streaming, index);
}
// a tool event from the stream (the `strata_mcp` field of a chunk)
function onTool(m, x) {
  if (x.event === "limit") { m.limit = x.max_rounds; return; }
  m.tools = m.tools || [];
  let t = m.tools.find((y) => y.id === x.id);
  if (!t) { t = {id: x.id, name: x.name, at: m.text.length, rat: m.reasoning.length, state: "writing"}; m.tools.push(t); }
  if (x.event === "call") {
    Object.assign(t, {name: x.name, server: x.server, tool: x.tool, arguments: x.arguments, round: x.round, state: "running"});
  } else if (x.event === "result") {
    Object.assign(t, {result: x.text, ok: x.ok, chars: x.chars, truncated: x.truncated, ms: x.ms, images: x.images || [], vision: x.vision === true,
                      state: x.skipped ? "skipped" : x.ok ? "done" : "error"});
  }
}
// Keep a completed block in the document while a later block streams. Replacing an iframe
// would stop its preview and lose keyboard focus, scroll offsets or an active text selection.
function paintAnswer(bubble, html) {
  if (!bubble.childNodes.length) { bubble.innerHTML = html; return; }
  const template = document.createElement("template");
  template.innerHTML = html;
  patchAnswerChildren(bubble, template.content);
}
function patchAnswerChildren(bubble, content) {
  let previous = bubble.firstChild;
  for (const next of Array.from(content.childNodes)) {
    if (!previous) { bubble.append(next); continue; }
    const current = previous;
    previous = current.nextSibling;
    if (current.isEqualNode(next)) continue;
    // Keep the return destination selected by the reader across later chunks.
    if (current.matches?.(".answer-note a[data-note-link]") && next.matches?.(".answer-note a[data-note-link]") &&
        current.getAttribute("aria-label") === next.getAttribute("aria-label")) continue;
    if (current.classList?.contains("tool-image") && next.classList?.contains("tool-image") &&
        current.querySelector("img")?.dataset.toolImage === next.querySelector("img")?.dataset.toolImage) continue;
    if (current.tagName === next.tagName && current.matches?.("ol, ul, li, blockquote, p, h3, h4") &&
        current.id === next.id && current.className === next.className && current.start === next.start &&
        (current.childElementCount || next.childElementCount)) {
      patchAnswerChildren(current, next);
      continue;
    }
    if (current.classList?.contains("st-code") && next.classList?.contains("st-code")) {
      const copy = current.querySelector("[data-code-copy]");
      if (current.querySelector("iframe")?.dataset.lang === next.querySelector("iframe")?.dataset.lang &&
          current.querySelector(".st-code__head span").textContent === next.querySelector(".st-code__head span").textContent &&
          copy.getAttribute("aria-label") === next.querySelector("[data-code-copy]").getAttribute("aria-label")) {
        const code = current.querySelector("pre code"), source = next.querySelector("pre code").textContent;
        if (code.textContent === source) continue;
        if (current.querySelector(".st-code__status")) {
          code.textContent = source;
          continue;
        }
      }
      const focused = document.activeElement === copy;
      current.replaceWith(next);
      if (focused) next.querySelector("[data-code-copy]").focus({preventScroll: true});
      continue;
    }
    if (current.tagName === next.tagName && current.childNodes.length === 1 && next.childNodes.length === 1 &&
        current.firstChild.nodeType === 3 && next.firstChild.nodeType === 3 &&
        current.attributes.length === 0 && next.attributes.length === 0 &&
        next.textContent.startsWith(current.textContent)) {
      current.firstChild.appendData(next.textContent.slice(current.textContent.length));
    } else current.replaceWith(next);
  }
  while (previous) { const extra = previous; previous = extra.nextSibling; extra.remove(); }
}
function updateAssistant(el, m, streaming) {
  if (m.imageTask) return;
  const det = el.querySelector("details.think");
  if (m.reasoning) {
    det.hidden = false;
    const thinkingNow = streaming && busy?.msg === m && busy.thinking && !m.fromThinking;   // finishing a stopped reply thinks no further (#5508)
    el.querySelector(".think-title").textContent = thinkingNow ? tr("think.now", "Thinking…") :
      m.thinkSecs != null ? tr("think.for", "Thought for {s} s", {s: fmt(m.thinkSecs, 1)}) : tr("think.done", "Thoughts");
    // open while it streams (if wanted), closed once the answer starts - unless the user toggled it themselves
    if (thinkingNow && settings.show && !det.dataset.touched && !det.open) { det._auto = true; det.open = true; }
    if (!thinkingNow && det.open && !det.dataset.touched) { det._auto = true; det.open = false; }
    const body = el.querySelector(".thinking");
    if (det.open) {
      const follow = body.scrollHeight - body.scrollTop - body.clientHeight < 24;
      if (body.textContent !== m.reasoning) body.textContent = m.reasoning;
      delete body.dataset.pending;
      if (follow && thinkingNow) body.scrollTop = body.scrollHeight;
    } else body.dataset.pending = "1";
  }
  const bubble = el.querySelector(".st-bubble");
  if (!m.text && streaming && !m.tools?.length) {
    if (m.reasoning) { if (bubble.firstChild) bubble.replaceChildren(); }
    else if (!bubble.firstChild) {
      const status = node("span", "reply-wait", tr("chat.waiting", "Preparing reply…"));
      status.setAttribute("role", "status");
      bubble.append(status);
    }
  } else {
    paintAnswer(bubble, answerHtml(m, streaming, +el.dataset.i));
    if (m.error) {
      const error = node("div", "msg-error", m.error);
      error.setAttribute("role", "alert");
      bubble.append(error);
    }
    hydrateToolImages(bubble);
    if (!streaming && settings.math) StrataMath.hydrate(bubble);
  }
  bubble.classList.toggle("cursor", streaming && !!m.text && !busy?.thinking);
  el.querySelector(".meta-text").textContent = m.meta || (streaming ? "" : m.stopped ? tr("chat.stopped", "Stopped") : "");
  el.querySelector("[data-msg-copy]").hidden = streaming || !m.text;
  const finish = el.querySelector("[data-msg-finish]");
  if (finish) {
    finish.hidden = streaming || !canFinishFromThinking(m);
    finish.disabled = !!panel || !!pending || chatsLoading || !!busy;
  }
}
function renderChat() {
  const chat = $("chat");
  chat.querySelectorAll(".st-msg").forEach((e) => e.remove());
  $("chat-empty").hidden = messages.length > 0;
  document.querySelector(".chat-main").classList.toggle("empty", !messages.length);
  syncSend();
  messages.forEach((m, i) => chat.appendChild(msgEl(m, i)));
  renderSidebar();
  renderParent();
  renderUndoBar();
  renderFileNotice();
  scrollDown(true);
}
// Follow the answer while the reader has not left (#4014). Asking "am I within 120 px of the bottom?" on every frame pulled
// the view back after every wheel notch (a notch is about 100 px), so scrolling up during a long answer only worked by
// dragging the scrollbar. Now the reader's own input lets go (wheel up, a finger or a key moving up, the scrollbar), and a
// scroll back to the bottom follows again.
let stickToBottom = true, lastReaderInput = 0;
const FOLLOW_SLACK = 24, FAR_AWAY = 400, INPUT_WINDOW_MS = 400;
function followAfterScroll(distance, wasFollowing, msSinceInput) {
  if (distance <= FOLLOW_SLACK) return true;
  if (msSinceInput <= INPUT_WINDOW_MS || distance > FAR_AWAY) return false;
  return wasFollowing;
}
function scrollDown(force) {
  const s = $("chat-scroll");
  if (force) stickToBottom = true;
  $("jump-latest").hidden = stickToBottom || !messages.length;
  if (stickToBottom && tab === "chat") s.scrollTop = s.scrollHeight;
}
$("jump-latest").onclick = () => { scrollDown(true); $("chat-scroll").focus({preventScroll: true}); };
(function watchReader() {
  const s = $("chat-scroll");
  const touch = () => { lastReaderInput = Date.now(); };
  s.addEventListener("wheel", (e) => { touch(); if (e.deltaY < 0 && s.scrollTop > 0) stickToBottom = false; }, {passive: true});
  s.addEventListener("touchmove", touch, {passive: true});
  s.addEventListener("pointerdown", touch, {passive: true});
  s.addEventListener("keydown", (e) => {
    touch();
    if (["PageUp", "ArrowUp", "Home"].includes(e.key) && e.target === s && s.scrollTop > 0) stickToBottom = false;
  });
  s.addEventListener("scroll", () => {
    stickToBottom = followAfterScroll(s.scrollHeight - s.scrollTop - s.clientHeight, stickToBottom, Date.now() - lastReaderInput);
    $("jump-latest").hidden = stickToBottom || !messages.length;
  }, {passive: true});
})();

$("chat").addEventListener("click", (e) => {
  const note = e.target.closest("[data-note-link]");
  if (note) {
    e.preventDefault();
    const target = document.getElementById(note.hash.slice(1));
    if (!target || !note.closest(".st-bubble").contains(target)) return;
    if (note.id) target.querySelector("[data-note-link]").setAttribute("href", "#" + note.id);
    stickToBottom = false;
    lastReaderInput = Date.now();
    target.focus({preventScroll: true});
    target.scrollIntoView({block: "nearest"});
    return;
  }
  const cc = e.target.closest("[data-code-copy]");
  if (cc) { copyText(cc.closest(".st-code").querySelector("pre").textContent, cc); return; }
  // an svg/html block: flip between its code and its sandboxed preview. Closing the preview also turns scripts off.
  const pv = e.target.closest("[data-preview-toggle]");
  if (pv) {
    const box = pv.closest(".st-code");
    const on = box.dataset.preview === "true";
    if (on) delete box.dataset.preview; else box.dataset.preview = "true";
    pv.setAttribute("aria-pressed", String(!on));
    pv.setAttribute("aria-label", on ? pv.dataset.previewLabel : tr("preview.showCode", "Show the code"));
    const fr = box.querySelector("iframe");
    if (on) fillPreview(fr, false, true);
    else if (!fr.dataset.opened) fillPreview(fr, false);
    return;
  }
  const rs = e.target.closest("[data-preview-scripts]");
  if (rs) {
    const fr = rs.closest(".st-code").querySelector("iframe");
    const run = fr.dataset.scripts !== "1";
    if (run && !confirm(tr("preview.confirm", "Run this code with scripts?\n\nIt runs in your browser, cut off from this chat and from the network, but it can still freeze the tab, and it is code the model wrote.\n\nOnly this block, and only until you close the preview."))) return;
    fillPreview(fr, run);
    return;
  }
  const mc = e.target.closest("[data-msg-copy]");
  if (mc) { const i = +mc.closest(".st-msg").dataset.i; copyText(messages[i].text, mc); return; }
  const mf = e.target.closest("[data-msg-finish]");
  if (mf) { const m = messages[+mf.closest(".st-msg").dataset.i]; if (m) finishFromThinking(m); return; }
  // a tool block: its open state lives in the message (the answer is rebuilt while it streams), so the click sets it
  const sum = e.target.closest(".tool-call > summary");
  if (sum) {
    e.preventDefault();
    const el = sum.closest(".st-msg"), m = messages[+el.dataset.i], t = m && m.tools && m.tools[+sum.parentElement.dataset.tool];
    if (!t) return;
    t.open = !t.open;
    updateAssistant(el, m, !!busy && busy.msg === m);
  }
});
$("chat").addEventListener("toggle", (e) => {
  const d = e.target;
  if (d.tagName !== "DETAILS" || !d.classList.contains("think")) return;
  if (d._auto) { d._auto = false; return; }          // our own open/close, not the user's
  d.dataset.touched = "1";
  const body = d.querySelector(".thinking");
  if (d.open && body.dataset.pending) { body.textContent = messages[+d.closest(".st-msg").dataset.i].reasoning; delete body.dataset.pending; }
}, true);

// Qwen4 puts completed reasoning inside the assistant turn. Omitting it makes the next
// prompt diverge from the single resident cache. Replay only completed, unchanged,
// tool-free replies from this in-memory session to the same model and effort.
const qwen4CacheReplies = new WeakMap();
function qwen4CacheKey(family, model, effort) {
  const norm = effort === "medium" ? "high" : effort === "max" ? "xhigh" : effort;
  return family === "qwen4" && model && ["low", "high", "xhigh"].includes(norm) ? JSON.stringify([model, norm]) : "";
}
function canReplayQwen4Reply(m) {
  const prev = qwen4CacheReplies.get(m);
  const key = qwen4CacheKey(health && health.family, health && health.model, effortForFamily(settings));
  return !!prev && !!key && prev.key === key && prev.text === m.text && prev.reasoning === m.reasoning &&
         !m.stopped && !m.interrupted && !m.error && !m.fromThinking && !(m.tools || []).length;
}
function apiMessages() {
  const out = [];
  for (const m of messages) {
    if (m.imageTask) continue;  // Generation is a separate, prompt-only API. Never replay it as chat context.
    if (m.role === "user") {
      const imgs = health.images ? (m.images || []).filter((i) => i.url) : [];
      const text = userText(m);
      out.push({role: "user", content: imgs.length ? [{type: "text", text},
        ...imgs.map((i) => ({type: "image_url", image_url: {url: i.url}}))] : text});
    } else if (!(busy && busy.msg === m)) {            // the answer being asked for now is not history yet
      out.push(...assistantMessages(m));
    }
  }
  return out;
}
// An answer that used MCP tools goes back as the model wrote it: per round the text before the calls, the calls and
// their results (as the model read them), then the rest - so the next question can build on what the tools found.
function assistantMessages(m) {
  const ran = (m.tools || []).filter((t) => t.round != null && t.result != null && t.state !== "skipped");
  // #1392: a turn with no answer text (only reasoning, a stop before the first content token, or an error) still goes
  // back as an assistant turn, so the history keeps alternating and a reasoning model sees that it already answered.
  // The server leaves such a turn out of the prompt itself (serve/frontend.py, #843); reasoning_content rides along.
  if (!ran.length) {
    const msg = {role: "assistant", content: m.text || ""};
    if (m.reasoning && (!m.text || canReplayQwen4Reply(m))) msg.reasoning_content = m.reasoning;
    return [msg];
  }
  const out = [];
  let pos = 0;
  for (const r of [...new Set(ran.map((t) => t.round))]) {
    const calls = ran.filter((t) => t.round === r);
    const at = Math.min(Math.max(pos, calls[0].at || 0), m.text.length);
    out.push({role: "assistant", content: m.text.slice(pos, at).trim(),
              tool_calls: calls.map((t) => ({id: t.id, type: "function", function: {name: t.name, arguments: JSON.stringify(t.arguments || {})}}))});
    for (const t of calls) {
      const pictures = t.vision ? (t.images || []).filter((im) => safeToolMedia(im.url)) : [];
      const content = pictures.length ? [{type: "text", text: t.result}, ...pictures.map((im) =>
        ({type: "image_url", image_url: {url: "strata-tool-media:" + im.url.split("/").pop()}}))] : t.result;
      out.push({role: "tool", tool_call_id: t.id, content});
    }
    pos = at;
  }
  const rest = m.text.slice(pos).trim();
  if (rest) out.push({role: "assistant", content: rest});
  return out;
}

function busyHint() {
  if (busy?.image) return "";
  const mode = settings.whileBusy;
  return mode === "queue" ? tr("composer.hintQueue", "Enter sends when the answer is done")
       : mode === "interject" ? tr("composer.hintInterject", "Enter stops the answer here and sends now") : "";
}
// While an answer is written, Send is off ("wait", as always) or parks the message ("queue", "interject": Chat settings)
const parksWhileBusy = () => settings.whileBusy === "queue" || settings.whileBusy === "interject";
function setBusy(on) {
  $("stop-btn").hidden = !on;
  $("stop-btn").querySelector("span").textContent = busy?.image ? tr("image.stop", "Stop waiting") : tr("composer.stop", "Stop");
  syncSend();
  $("input").disabled = chatsLoading || !!panel;
  $("attach-btn").disabled = chatsLoading || !!panel || imageMode;
  $("composer-hint").textContent = panel ? tr("composer.finishOpen", "Save or cancel what is open above to continue")
                                         : on ? busyHint() : tr("composer.newline", "Shift+Enter: new line");
  for (const b of $("chat").querySelectorAll("[data-msg-finish]:not([hidden])")) {
    b.disabled = !!panel || !!pending || chatsLoading || !!on;
  }
  for (const b of $("chat").querySelectorAll("[data-reuse],[data-ask]")) b.disabled = !!panel || !!pending || !!on;
  if (settings.chatEdit) syncActions();                 // the buttons follow the state: none under the answer being written
  $("s-list").disabled = $("s-edit").disabled = !!busy || !!panel;      // they change the messages on the screen
  renderUndoBar();
  renderPending();
}

// A message sent while an answer is being written (#4004). "queue": it waits and goes when the answer is done. "interject": the
// answer stops where it is (what is written stays, marked interrupted) and the message goes at once; if a tool is running, the
// tool finishes first. Only one message waits. Off by default: with "wait" the page does nothing, as before.
function park(p, own) {
  if (!parksWhileBusy()) return;
  if (pending) { toast("warn", tr("pending.one", "A message is already waiting"), tr("pending.oneText", "Take it back or wait until it is sent.")); return; }
  pending = {...p, mode: settings.whileBusy};
  if (own) { attachments = []; renderAttachments(); $("input").value = ""; autosize(); }
  saveDraft();
  if (pending.mode === "interject") requestCut();
  setBusy(!!busy);
}
function requestCut() {
  if (!busy || busy.cut) return;
  if ((busy.msg.tools || []).some((t) => t.state === "running")) { busy.cutAfterTool = true; return; }   // let the tool finish
  busy.cut = true;
  busy.controller.abort();
}
function renderPending() {
  let el = $("pending");
  if (!pending) { if (el) el.remove(); return; }
  if (!el) {
    el = node("div", "pending");
    el.id = "pending";
    el.setAttribute("role", "status");
    el.innerHTML = "<span class=\"pending__text\"></span><span class=\"pending__actions\"><button type=\"button\" class=\"st-btn st-btn--secondary\" data-pending-now></button>" +
      "<button type=\"button\" class=\"st-btn st-btn--secondary\" data-pending-back></button></span>";
    el.querySelector("[data-pending-now]").onclick = pendingNow;
    el.querySelector("[data-pending-back]").onclick = releasePending;
    $("composer-notices").prepend(el);
  }
  const file = (pending.files[0] || pending.images[0])?.name;
  const quote = (pending.text || file || "").replace(/\s+/g, " ").slice(0, 70);
  const text = !busy || pending.mode === "manual" ? tr("pending.ready", "Not sent yet: “{text}”", {text: quote})
    : pending.mode === "queue" ? tr("pending.queued", "Sends when this answer is done: “{text}”", {text: quote})
    : busy.cutAfterTool ? tr("pending.afterTool", "Waiting for the tool to finish, then sending: “{text}”", {text: quote})
    : tr("pending.cutting", "Stopping the answer, then sending: “{text}”", {text: quote});
  // Previously rejected uploads can sit in front of an independent waiting draft.
  let extra = 0;
  for (let next = pending.next; next; next = next.next) extra++;
  const summary = pending.text && file ? text + " · " + file : text;
  el.querySelector(".pending__text").textContent = extra ? summary + " · +" + extra : summary;
  const now = el.querySelector("[data-pending-now]");
  now.textContent = busy ? tr("pending.sendNow", "Send now") : tr("pending.send", "Send");
  now.hidden = !!busy && pending.mode === "interject";            // already on its way
  updatePendingAction();
}
function updatePendingAction() {
  const back = $("pending")?.querySelector("[data-pending-back]");
  if (!back) return;
  const label = $("input").value || attachments.length ? tr("pending.swap", "Swap") : tr("pending.takeBack", "Take back");
  if (back.textContent !== label) back.textContent = label;
  back.disabled = readingFiles() || hasFileIssue() || chatsLoading;
}
function pendingNow() {
  if (!pending || chatsLoading || busy?.settling) return;
  if (busy) { pending.mode = "interject"; requestCut(); setBusy(true); return; }
  // Keep the draft until send accepts it. A rejected follow-up must never ride on a later reply.
  pending.mode = "manual";
  send(pending);
}
// A switch or a settings change cancels automatic delivery. Restored work stays separate until the user chooses what to do.
function suspendPending() {
  if (!pending) return;
  if (!pending.restored && !$("input").value && !attachments.length && !imageMode && !hasFileIssue()) return releasePending();
  if (busy) busy.cutAfterTool = false;
  pending.mode = "manual";
  renderPending();
}
function releasePending() {
  if (!pending || readingFiles() || hasFileIssue()) return;
  if (busy) busy.cutAfterTool = false;
  const p = pending;
  // Exchange two independent payloads. Taking one back must never append a
  // private file or a second prompt to the message already in the editor.
  pending = $("input").value || attachments.length
    ? {...composerPayload(), text:$("input").value, mode:"manual", restored:true, next:p.next}
    : p.next ?? null;
  returnToComposer(p);
  saveDraft();
  setBusy(!!busy);
}
function composerPayload() {
  return {text:$("input").value.trim(), images:attachments.filter(a => a.kind !== "file"),
    files:attachments.filter(a => a.kind === "file")};
}
function returnToComposer(p) {
  $("input").value = p.text;
  attachments = [...p.images, ...p.files];
  renderAttachments(); autosize();
}
// after an answer: an interrupted one sends an interjection, a finished one sends a queued message
function settlePending(cut, finished) {
  if (!pending) return;
  if ((pending.mode === "interject" && cut) || (pending.mode === "queue" && finished)) {
    pendingNow();
  } else {
    // A stopped or interrupted turn must never release its queue after an unrelated future reply.
    pending.mode = "manual";
    renderPending();
  }
}

// the message box (or a parked message, `payload`) becomes a user turn and a reply is asked for
const readingFiles = () => attachments.some(a => a.reading);
function syncSend() {
  const reading = readingFiles();
  if (pending) updatePendingAction();
  $("composer").setAttribute("aria-busy", String(reading));
  $("image-mode").disabled = chatsLoading || hasFileIssue() || !!panel || !!pending || !!busy || !!attachments.length;
  $("send-btn").disabled = health === unknownModel || chatsLoading || !!busy?.settling || hasFileIssue() || (imageMode && !health.image_generation) || reading || !!panel || (!!busy && (busy.image || !!pending || !parksWhileBusy())) ||
    (!$("input").value.trim() && !attachments.length);
  syncFileAction();
}
async function send(payload) {
  if (health === unknownModel) {
    if (payload) returnToComposer(payload);
    return;
  }
  if (chatsLoading || busy?.image || (!payload && (readingFiles() || hasFileIssue())) || busy?.settling) return;
  if (!payload && imageMode) return generateImage();
  const own = !payload;
  const p = payload || composerPayload();
  if (!p.text && !p.images.length && !p.files.length) return;
  if (p.images.length && !health.images) {
    if (!own) suspendPending();
    toast("warn", tr("file.picturesOff", "Pictures are off"), tr("file.picturesOffText", "This model can't read pictures. You can still attach text files."));
    return;
  }
  if (panel) return;                                  // something is open above (an edit): finish it first
  if (busy) { park(p, own); return; }
  clearUndo();
  const user = {role: "user", text: p.text, images: p.images, files: p.files, time: Date.now(), turnId:H.newChat().id};
  messages.push(user);
  if (p === pending) pending = p.next ?? null;
  submitting = {...p, token:user.turnId};
  if (own) {
    attachments = [];
    renderAttachments();
    $("input").value = "";
    autosize();
  }
  return generateReply({user, own});
}
// #5508: Stop stays a plain stop. When it left thinking but no answer, the reply offers "Answer from this thinking": one new request,
// with thinking off, that hands the model what it worked out and asks for the answer only (history.js finishTurn).
const canFinishFromThinking = (m) => StrataHistory.canFinishFromThinking(messages, m, !!busy);
const finishMessages = (m) => [...apiMessages(), StrataHistory.finishTurn(m.reasoning)];
function finishFromThinking(m) {
  if (health === unknownModel || panel || pending || chatsLoading || !canFinishFromThinking(m)) return;
  clearUndo();
  return generateReply({into: m});
}
function appendReply(user, m) {
  const thread = $("chat");
  if (user && thread.childElementCount === messages.length - 1) {
    $("chat-empty").hidden = true;
    document.querySelector(".chat-main").classList.remove("empty");
    const question = msgEl(user, messages.length - 2), answer = msgEl(m, messages.length - 1);
    question.classList.add("fresh");
    answer.classList.add("fresh");
    thread.append(question, answer);
    scrollDown(true);
  } else renderChat();
  return thread.lastElementChild;
}
// an answer for the messages as they are: the last one is a user turn (opts.into: the stopped reply to finish, see finishFromThinking)
// Per open conversation, scoped to this tab. Never transmit the saved chat ID.
const reasoningScopes = new WeakMap();
function reasoningScope(turns) {
  if (!reasoningScopes.has(turns)) {
    const bytes = crypto.getRandomValues(new Uint8Array(16));
    reasoningScopes.set(turns, Array.from(bytes, b => b.toString(16).padStart(2, "0")).join(""));
  }
  return reasoningScopes.get(turns);
}
function copyReasoningScope(fromTurns, toTurns) {
  if (!fromTurns || !toTurns || fromTurns === toTurns) return;
  const id = reasoningScopes.get(fromTurns);
  if (id) reasoningScopes.set(toTurns, id);
}

async function generateReply(opts = {}) {
  const finishing = !!opts.into;
  const m = opts.into || {role: "assistant", text: "", reasoning: "", time: Date.now()};
  if (finishing) { delete m.stopped; delete m.meta; m.fromThinking = true; }
  else messages.push(m);
  const el = appendReply(opts.user, m);
  const controller = new AbortController();
  busy = {controller, msg: m, cut: false, cutAfterTool: false};
  setBusy(true);
  paintLive();

  // Keep the exact outgoing payload in the tab's journal until the
  // conditional history write commits. No completion starts speculatively.
  const staged = submitting;
  let admitted = false;
  try {
    if (!staged || !journalEnabled || await saveDraft(undefined, true)) {
      admitted = await saveChat({interrupted:true, reserve:true});
    }
  } catch { warnStorage("failed", listOn ? chatId : ""); }
  submitting = null;
  if (!admitted) {
    busy.release?.();
    if (opts.user) {
      messages.splice(-2);
      if (opts.own && !$("input").value && !attachments.length && !imageMode) returnToComposer(staged);
      else pending = {...staged, token:undefined, mode:"manual", restored:true, next:pending};
      if (pending) pending.mode = "manual";
      saveDraft();
    } else if (finishing) { m.stopped = true; delete m.fromThinking; }
    else if (undoState) { setMessages(undoState.messages); clearUndo(); }
    else messages.pop();
    if (listOn && failures.get(chatId) === "conflict") await protectDeletedDraft();
    busy = null;
    setBusy(false); renderChat(); storageWarning();
    return;
  }
  if (staged) saveDraft();

  const body = {model: health.model, messages: finishing ? finishMessages(m) : apiMessages(), stream: true,
                reasoning_effort: finishing ? "none" : effortForFamily(settings)};
  body.strata_conversation_id = reasoningScope(messages);
  if (!(settings.temperature > 0)) {
    body.temperature = 0;
  } else if (!samplingUntouched(settings)) {
    Object.assign(body, {temperature: +settings.temperature, top_p: +settings.top_p, top_k: +settings.top_k});
  }
  if (settings.seed) body.seed = +settings.seed;
  if (settings.max) body.max_tokens = +settings.max;
  if (finishing) {                                     // low and fixed: the answer is read off what was worked out (#5508)
    body.temperature = 0.2;
    delete body.top_p; delete body.top_k;
  }
  if (projectionLoaded()) body.experimental_speed_projection = !!settings.esp;
  if (settings.mcp !== false && mcpInfo.tools > 0) body.strata_mcp = true;   // this server may run MCP tools for it

  const cacheKey = qwen4CacheKey(health.family, body.model, body.reasoning_effort);
  let finishReason = null, streamDone = false;
  let firstAt = null, thinkStart = null, usage = null, frame = 0;
  const endThinking = () => {
    if (thinkStart !== null) m.thinkSecs = (m.thinkSecs || 0) + (performance.now() - thinkStart) / 1000;
    thinkStart = null;
    busy.thinking = false;
  };
  let previousPaint = 0, checkpointTimer, checkpointed = 0, changed = false;
  const paint = now => {
    if (now - previousPaint < (m.text.length > 8192 ? 80 : 34)) { frame = requestAnimationFrame(paint); return; }
    previousPaint = now;
    frame = 0;
    updateAssistant(el, m, true);
    scrollDown();
  };
  const checkpoint = () => {
    if (!changed || busy?.msg !== m) return;
    clearTimeout(checkpointTimer); checkpointTimer = null;
    changed = false;
    checkpointed++;
    saveChat({interrupted:true});
  };
  const onHidden = () => { if (document.hidden) checkpoint(); };
  window.addEventListener("beforeunload", checkpoint);   // pagehide is too late for the chat list: it reads before it writes
  window.addEventListener("pagehide", checkpoint);
  document.addEventListener("visibilitychange", onHidden);
  updateAssistant(el, m, true);
  try {
    const r = await fetch("v1/chat/completions", {method: "POST", headers: headers(true), body: JSON.stringify(body),
                                                   signal: controller.signal});
    if (!r.ok) {
      let msg = `HTTP ${r.status}`;
      try {
        const body = await r.json();
        const detail = body?.error?.message ?? body?.error ?? body?.detail;
        if (typeof detail === "string" && detail) msg = detail;
      } catch (e) { /* A proxy can return a plain 413 without JSON. */ }
      const user = opts.user;
      const tooLarge = r.status === 413 && (user?.images.length || user?.files.length);
      const badPicture = user?.images.length && [400, 415, 422].includes(r.status) && /image|picture|vision/i.test(msg);
      if ((tooLarge || badPicture) && messages.at(-2) === user) {
        // An attachment rejected by the server would block every subsequent request if left in history.
        messages.splice(-2);
        const turn = busy;
        busy = null;
        // Never attach rejected files to a newer draft. Any message parked
        // while the request was in flight also needs a deliberate send.
        if (pending) pending.mode = "manual";
        if ($("input").value || attachments.length) {
          pending = {...user, mode: "manual", next: pending};
        } else returnToComposer(user);
        saveDraft();
        setBusy(false);
        renderChat();
        paintLive();
        await saveChat();
        turn.release?.();
        toast("error", tr("toast.requestFailed", "The request failed"),
              r.status === 413 ? tr("file.payload", "This request is too large. Remove a file or try a smaller picture.") :
              tr("toast.pictureDraft", "Remove the unreadable picture from the message box, then send again."), 6000);
        return;
      }
      if (r.status === 401) msg = tr("toast.keyNeeded", "This server needs an API key: add it under About > Settings.") + " " + keyFrom();
      throw new Error(msg);
    }
    const reader = r.body.getReader(), dec = new TextDecoder();
    let buf = "";
    while (!streamDone) {
      const {value, done} = await reader.read();
      buf += done ? dec.decode() + "\n" : dec.decode(value, {stream: true});
      let nl;
      while ((nl = buf.indexOf("\n")) >= 0) {
        const line = buf.slice(0, nl).trim();
        buf = buf.slice(nl + 1);
        if (!line.startsWith("data:")) continue;              // ": keep-alive" comments while a long prompt is read
        const data = line.slice(5).trim();
        if (data === "[DONE]") { streamDone = true; break; }
        let j;
        try { j = JSON.parse(data); } catch { throw new Error(tr("chat.interrupted", "Interrupted")); }
        if (j.error) throw new Error(j.error.message || tr("toast.engineError", "the engine reported an error"));
        if (j.usage) usage = j.usage;
        if (j.strata_mcp) {
          endThinking();
          onTool(m, j.strata_mcp);
          // an interjection waited for a running tool: it has its result now, so the answer can stop
          if (busy.cutAfterTool && !busy.cut && !(m.tools || []).some((t) => t.state === "running")) { busy.cut = true; controller.abort(); }
        }
        const choice = j.choices && j.choices[0];
        if (choice && choice.finish_reason) finishReason = choice.finish_reason;
        const d = choice?.delta ?? {};
        if ((d.content != null && typeof d.content !== "string") ||
            (d.reasoning_content != null && typeof d.reasoning_content !== "string") ||
            typeof d !== "object" || Array.isArray(d)) throw new Error(tr("chat.interrupted", "Interrupted"));
        const lastTool = m.tools && m.tools.length ? m.tools[m.tools.length - 1] : null;   // a new round after a tool
        if (d.reasoning_content) {
          if (!firstAt) firstAt = performance.now();
          if (thinkStart === null) thinkStart = performance.now();
          busy.thinking = true;
          if (lastTool && m.reasoning && lastTool.rat === m.reasoning.length) m.reasoning += "\n\n";
          m.reasoning += d.reasoning_content;
        }
        if (d.content) {
          if (!firstAt) firstAt = performance.now();
          endThinking();
          if (lastTool && m.text && lastTool.at === m.text.length) m.text += "\n\n";
          m.text += d.content;
        }
        if (d.content || d.reasoning_content || j.strata_mcp) {
          changed = true;
          if (!checkpointed || ["call","result"].includes(j.strata_mcp?.event)) checkpoint();
          else if (!checkpointTimer) checkpointTimer = setTimeout(checkpoint, checkpointed === 1 ? 180 : 2500);
        }
        if (!frame) frame = requestAnimationFrame(paint);
      }
      if (done) break;
    }
    // A terminal marker ends the transport. Verify the result before
    // treating it as complete or allowing an automatic follow-up.
    const hasResult = m.tools?.some(t => t.state === "done");
    const incomplete = m.tools?.some(t => t.state === "running" || t.state === "writing");
    if (finishReason === "length") throw new Error(tr("chat.replyLimit", "Reply limit reached. The answer may be incomplete."));
    if (!streamDone || incomplete || (finishReason !== "stop" && !(finishReason === "tool_calls" && hasResult))) {
      throw new Error(tr("chat.interrupted", "Interrupted"));
    }
    if (!m.text?.trim() && !hasResult) throw new Error(tr("chat.noAnswer", "The model returned an empty reply. Try sending your message again."));
    reader.cancel().catch(() => {});
  } catch (e) {
    if (controller.signal.aborted) m.stopped = true;
    else {
      controller.abort();
      m.error = e.message || String(e);
      if (firstAt || m.tools?.length) m.interrupted = m.stopped = true;
      toast("error", tr("toast.requestFailed", "The request failed"), m.error, 6000);
    }
  } finally {
    clearTimeout(checkpointTimer);
    window.removeEventListener("beforeunload", checkpoint);
    window.removeEventListener("pagehide", checkpoint);
    document.removeEventListener("visibilitychange", onHidden);
  }
  const cut = busy.cut;                                      // an interjection ended it: kept as written, marked interrupted
  if (cut) m.interrupted = true;
  if (cacheKey && !finishing && streamDone && finishReason === "stop" && !m.stopped && !m.interrupted &&
      !m.error && m.text && m.reasoning && !(m.tools || []).length) {
    qwen4CacheReplies.set(m, {key: cacheKey, text: m.text, reasoning: m.reasoning});
  }
  endThinking();
  const n = usage ? usage.completion_tokens : null;
  const ended = m.interrupted ? tr("chat.interruptedLower", "interrupted") : tr("chat.stoppedLower", "stopped");
  if (n && firstAt) {
    const secs = (performance.now() - firstAt) / 1000;
    m.meta = tr("chat.tokens", {one: "{n} token", other: "{n} tokens"}, {n: fmt(n), count: n}) + (secs > 0.25 ? ` · ${fmt(n / secs, 1)} tok/s` : "") + (m.stopped ? ` · ${ended}` : "") +
             (projectionLoaded() ? (settings.esp ? ` · ${tr("chat.projectionOn", "projection on")}` : ` · ${tr("chat.projectionOff", "projection off")}`) : "");
  } else if (m.stopped) {
    m.meta = m.interrupted ? tr("chat.interrupted", "Interrupted") : tr("chat.stopped", "Stopped");
  }
  for (const t of m.tools || []) if (t.state === "writing" || t.state === "running") { t.state = t.state === "running" ? "unknown" : "skipped"; t.ms = null; }
  const ran = (m.tools || []).filter((t) => t.state === "done" || t.state === "error").length;
  if (ran) m.meta = `${m.meta ? `${m.meta} · ` : ""}${tr("chat.toolCalls", {one: "{n} tool call", other: "{n} tool calls"}, {n: ran})}`;
  if (m.limit) m.meta = `${m.meta || ""} · ${tr("chat.toolLimit", "stopped at the limit of {n} tool rounds (mcp.max_rounds)", {n: m.limit})}`;
  if (m.fromThinking) m.meta = `${m.meta ? `${m.meta} · ` : ""}${tr("chat.fromStoppedThinking", "answer from the stopped thinking")}`;
  if (frame) cancelAnimationFrame(frame);
  busy.settling = true;
  updateAssistant(el, m, false);
  const committed = (!finishing || !m.error || m.text.trim() || m.tools?.length) ? await saveChat() : true;
  busy.release?.();
  if (!committed && listOn && failures.get(chatId) === "conflict") await preserveConflict(true);
  busy = null;
  setBusy(false);
  refreshAfterReply();
  scrollDown();
  const deliver = streamDone && !m.stopped && !m.interrupted && !m.error && !m.limit &&
    (m.tools || []).every(t => t.state === "done");
  if (!committed) storageWarning();
  settlePending(committed && cut, committed && deliver);
}

$("composer").onsubmit = (e) => { e.preventDefault(); send(); };
$("stop-btn").onclick = () => { if (busy) { busy.cut = busy.cutAfterTool = false; busy.controller.abort(); } };
const composerIme = StrataIme.watch($("input"));    // the Enter that commits an IME conversion does not send (#5071; Safari)
$("input").addEventListener("keydown", (e) => {
  if (composerIme(e)) return;
  if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send(); }
});
function autosize() {
  const t = $("input");
  syncSend();
  if (tab !== "chat") return;
  t.style.height = "auto";
  t.style.height = `${Math.min(t.scrollHeight, Math.max(42, (window.visualViewport?.height || innerHeight) * 0.32))}px`;
}
$("input").addEventListener("input", () => {
  if (requestedView === "images") requestedView = "chat";  // do not reinterpret typing when a slow capability check finishes
  editDraft();
  autosize();
});
$("input").addEventListener("blur", flushDraft);
$("img-size").addEventListener("change", () => saveDraft());
$("img-seed").addEventListener("input", editDraft);
function resizePage() {
  const height = Math.round(window.visualViewport?.height || innerHeight);
  document.documentElement.style.setProperty("--viewport", `${height}px`);
  document.documentElement.classList.toggle("short", height < 510);
  document.documentElement.classList.toggle("compact", height < 400);
  autosize();
  scrollDown();
}
(window.visualViewport || window).addEventListener("resize", resizePage);
resizePage();

// one chat, as before: New chat clears it, with an Undo (with the saved-chats list on, its own New chat button does this job)
$("new-btn").onclick = () => {
  if (chatsLoading) return;
  if (listOn) return startChat();
  if (busy) { stillWriting(); return; }
  if (panel) {
    toast("warn", tr("hist.finishFirst", "Finish what is open first"), tr("hist.finishFirstText", "Save it or press Cancel."));
    return;
  }
  clearUndo();
  suspendPending();
  const oldOwner = draftOwner();
  const backup = messages, draft = composerDraft();
  pending = null;
  renderPending();
  resetImageDraft();
  if (!messages.length && !hasDraftWork(draft)) return;
  attachments = [];
  $("input").value = "";
  renderAttachments(); autosize();
  clearToolMedia();
  messages = [];
  saveChat();
  newSingleOwner();
  store.set("freshOwner",singleOwner);
  saveDraft(oldOwner);
  renderChat();
  toast("info", tr("chat.newToast", "New chat"), store.get("chatId","") ? tr("chat.emptyFresh","Started fresh. Saved chats stay in this browser.") : tr("chat.clearedToast", "The last one was cleared."), 6000, {label: tr("undo", "Undo"), run: () => {
    if (busy || messages.length || listOn || chatsLoading || panel) return;
    if (hasDraftWork(composerDraft())) keepAside(composerDraft());
    store.set("freshOwner","");
    attachments = draft.attachments; $("input").value = draft.text;
    pending = draft.pending;
    renderPending();
    resetImageDraft(draft.image);
    messages = backup; renderAttachments(); autosize(); saveChat(); saveDraft(); renderChat();
  }});
};
// Use the native focus trap and Escape behavior, including over the mobile sidebar.
function markdownDialog(title, content, action, opener) {
  const dialog = node("dialog", "snapshot snapshot-text");
  dialog.setAttribute("aria-label", title);
  dialog.onkeydown = (e) => e.stopPropagation();
  const head = node("div", "snapshot-head");
  head.append(node("h2", "", title));
  const buttons = node("div", "snapshot-actions");
  const cancel = node("button", "st-btn st-btn--secondary", tr("cancel", "Cancel"));
  const accept = node("button", "st-btn snapshot-primary", action);
  cancel.onclick = () => dialog.close();
  accept.onclick = () => dialog.close("accept");
  buttons.append(cancel, accept);
  dialog.append(head, content, buttons);
  document.body.append(dialog);
  return new Promise((resolve) => {
    dialog.onclose = () => {
      dialog.remove();
      opener.focus({preventScroll: true});
      resolve(dialog.returnValue === "accept");
    };
    dialog.showModal();
  });
}

async function reviewLegacyChat(c) {
  const content = node("div");
  content.append(node("p", "", c.title), node("p", "", tr("import.check",
    "Older files use headings for speakers and sections. Check each heading before importing.")));
  const choices = [
    ["user", tr("chat.you", "You")],
    ["assistant", tr("import.assistant", "Assistant")],
    ["section", tr("import.section", "Keep in previous message")]
  ];
  for (const [i, section] of c.review.entries()) {
    const label = node("label");
    label.style.display = "block";
    const role = node("select", "st-input");
    role.style.width = "100%";
    for (const [value, text] of choices) {
      if (i || value !== "section") role.add(new Option(text, value));
    }
    role.value = section.role;
    role.onchange = () => { section.role = role.value; };
    const heading = node("p", "", section.heading);
    heading.dir = "auto";
    label.append(heading, role);
    const body = node("p", "", section.body.trim());
    body.dir = "auto";
    body.style.whiteSpace = "pre-wrap";
    content.append(label, body);
  }
  if (!await markdownDialog(tr("import.review", "Review speakers"), content,
      tr("import.confirm", "Import chat"), $("sidebar-import"))) return false;
  c.messages = H.legacyMessages(c.review, c.time);
  delete c.review;
  return true;
}

$("export-btn").onclick = async () => {
  if (!messages.length) { toast("info", tr("export.nothing", "Nothing to save yet")); return; }
  // Freeze scope at the click even if a reply is still arriving during the choice.
  const snapshot = messages.map((m) => m === busy?.msg
    ? {...m, stopped: true, interrupted: true, tools: m.tools?.map((t) => ({...t}))} : m);
  const model = health.model;
  let includeDetails = false;
  if (snapshot.some((m) => m.reasoning || m.tools?.length)) {
    const content = node("div");
    for (const [details, text] of [[false, tr("export.messages", "Messages only")],
        [true, tr("export.details", "Include thinking and tool inputs and results")]]) {
      const label = node("label");
      const radio = node("input");
      radio.type = "radio";
      radio.name = "export-scope";
      radio.checked = !details;
      radio.onchange = () => { includeDetails = details; };
      label.append(radio, text);
      content.append(label);
    }
    content.append(node("p", "", tr("export.privacy",
      "These details may contain private data. Import restores messages only. The download excludes attachments.")));
    if (!await markdownDialog(tr("composer.saveLabel", "Save this chat"), content,
        tr("export.download", "Download Markdown"), $("export-btn"))) return;
  }
  const md = H.chatMarkdown(snapshot, model, includeDetails);
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([md], {type: "text/markdown"}));
  a.download = `strata-chat-${new Date().toISOString().slice(0, 16).replace(/[:T]/g, "-")}.md`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 5000);
};

// pictures and text files: the attach button, dropping them on the chat, or pasting a picture (issue #30)
const TEXT_EXT = /\.(txt|md|markdown|rst|tex|py|pyi|ipynb|js|mjs|cjs|ts|tsx|jsx|vue|svelte|json|jsonl|csv|tsv|log|ya?ml|toml|ini|cfg|conf|env|xml|html?|css|scss|less|c|cc|cpp|cxx|h|hh|hpp|cu|cuh|mq4|mq5|mqh|rs|go|java|kt|kts|swift|rb|php|pl|lua|r|jl|scala|sql|sh|bash|zsh|fish|ps1|psm1|bat|cmd|diff|patch|gradle|cmake|mk|dockerfile|gitignore|proto|graphql)$/i;
const MAX_TEXT_FILE = 512 * 1024;
function isTextFile(f) {
  return f.type.startsWith("text/") || /json|xml|javascript|yaml|toml|x-sh|x-python/.test(f.type) ||
         TEXT_EXT.test(f.name) || /(^|[\\/])(makefile|dockerfile|readme|license)$/i.test(f.name);
}
// Rejections belong to this draft, never to the page or a request. Only names and reasons are journaled.
const fileIssues = new WeakMap();
function hasFileIssue() { return !!fileIssues.get(attachments)?.length; }
function rejectFile(target, name, reason) {
  const others = (fileIssues.get(target) || []).filter(issue => issue.name !== name);
  fileIssues.set(target, [...others, {name, reason}]);
}
function markMissingFiles(source) {
  for (const f of source.files || []) if (typeof f.text !== "string") rejectFile(attachments, f.name, "missing");
  for (const im of source.images || []) if (!im.url) rejectFile(attachments, im.name, "missing");
}
function issueText({name, reason}) {
  const data = {name:"\u2068" + name + "\u2069"};
  switch (reason) {
    case "missing": return tr("file.missing", "Add {name} again to include it.", data);
    case "encoding": return tr("file.encoding", "Save {name} as UTF-8 and attach it again.", data);
    case "binary": return tr("file.binaryText", "{name} looks like a binary file.", data);
    case "pictureBig": return tr("file.pictureBigText", "{name} is over 20 MB.", data);
    case "big": return tr("file.bigText", "{name} is over 512 KB.", data);
    case "off": return data.name + " · " + tr("file.picturesOffText", "This model can't read pictures. You can still attach text files.");
    case "type": return health.images ? tr("file.unsupported", "Couldn't attach {name}. Paste the text or attach a screenshot.", data)
      : tr("file.unsupportedText", "Couldn't attach {name}. Paste the text or attach a text file.", data);
    default: return tr("file.failed", "Couldn't read {name}", data);
  }
}
function syncFileAction() {
  const action = $("send-without-file");
  if (action) action.disabled = !!busy || !!panel || chatsLoading || readingFiles() ||
    (!$("input").value.trim() && !attachments.length);
}
function renderFileNotice() {
  const issues = fileIssues.get(attachments) || [];
  const previous = $("file-notice");
  // A restored name is informational. Only an attempted attachment or an edited turn blocks Send.
  const earlier = !imageMode && !issues.length && messages.some(m => m.role === "user" &&
    m.files?.some(f => typeof f.text !== "string" && !attachments.some(a => a.name === f.name)));
  if (!issues.length && !earlier) { previous?.remove(); return; }
  const notice = node("div", "history-undo file-notice" + (issues.length ? " st-toast--warn" : ""));
  notice.id = "file-notice";
  notice.setAttribute("role", "status");
  const description = node("span", "file-description", issues.length ? issues.map(issueText).join(" ")
    : tr("file.earlier", "Earlier files are unavailable. Attach them again to ask about their contents."));
  const picker = node("button", "st-btn st-btn--secondary", tr("file.replace", "Attach again"));
  picker.type = "button";
  picker.onclick = () => $("file").click();
  notice.append(description, picker);
  if (issues.length) {
    const sendAnyway = node("button", "st-btn st-btn--secondary", issues.length === 1 ?
      tr("file.without", "Send without file") : tr("file.withoutMany", "Send without these files"));
    sendAnyway.type = "button";
    sendAnyway.id = "send-without-file";
    const clear = node("button", "st-btn st-btn--icon");
    clear.type = "button";
    clear.innerHTML = icon("x");
    clear.setAttribute("aria-label", tr("file.remove", "Remove") + " · " + issues.map(i => i.name).join(", "));
    clear.onclick = () => {
      fileIssues.delete(attachments);
      renderAttachments();
      saveDraft();
      $("input").focus({preventScroll:true});
    };
    sendAnyway.onclick = () => { clear.click(); $("composer").requestSubmit(); };
    notice.append(sendAnyway, clear);
  }
  if (previous) previous.replaceWith(notice);
  else $("composer-notices").append(notice);
  syncFileAction();
}
// Reserve the draft slot immediately. Asynchronous reads fill that same slot even after a chat switch.
// Two workers bound simultaneous image decodes when dropping multiple files.
const fileJobs = [];
let readers = 0;
function runFileJobs() {
  while (readers < 2 && fileJobs.length) {
    const {file, target, entry, replacement} = fileJobs.shift();
    if (!target.includes(entry)) continue;
    readers++;
    readAttachment(file, entry).then(() => {
      if (!target.includes(entry)) return;
      const issues = fileIssues.get(target);
      if (issues) fileIssues.set(target, issues.filter(issue => issue !== replacement));
    }).catch(error => {
      const index = target.indexOf(entry);
      if (index < 0) return;
      target.splice(index, 1);
      rejectFile(target, entry.name, error?.message === "binary" || error?.message === "encoding" ? error.message : "read");
    }).finally(() => {
      delete entry.reading;
      readers--;
      if (target === attachments) {
        renderAttachments();
        if (!readingFiles()) saveDraft();
      }
      runFileJobs();
    });
  }
}
async function readAttachment(file, entry) {
  const data = await new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onerror = reader.onabort = reject;
    reader.onload = () => resolve(reader.result);
    if (entry.kind === "image") reader.readAsDataURL(file);
    else reader.readAsArrayBuffer(file);
  });
  if (entry.kind === "file") {
    // Match FileReader's BOM handling but reject malformed input instead of inserting replacement characters.
    const bytes = new Uint8Array(data);
    const encoding = bytes[0] === 255 && bytes[1] === 254 ? "utf-16le"
      : bytes[0] === 254 && bytes[1] === 255 ? "utf-16be" : "utf-8";
    let text;
    try { text = new TextDecoder(encoding, {fatal:true}).decode(bytes); }
    catch { throw new Error("encoding"); }
    if (text.includes("\u0000")) throw new Error("binary");
    if (!text) throw new Error("empty");
    entry.text = text;
    return;
  }
  let invalid = false;
  const thumb = await StrataHistory.makeThumb(data, {
    makeImage: () => new Image(), makeCanvas: () => document.createElement("canvas"),
    onDecodeError: () => { invalid = true; },
  });
  // Some browser decoders lack HEIC or TIFF even when the server supports them.
  if (invalid && /^image\/(png|jpe?g|gif|webp|bmp)$/i.test(file.type)) throw new Error("decode");
  entry.url = data;
  if (thumb) entry.thumb = thumb;
}
function addFiles(files) {
  if (chatsLoading || panel) return;
  if (imageMode) return toast("warn", tr("image.files", "Switch back to a message to attach files."));
  if (requestedView === "images") requestedView = "chat";
  const previous = fileIssues.get(attachments) || [];
  for (const f of files) {
    // Files dragged from a phone or a network volume can lack a MIME type.
    const ext = /\.(png|jpe?g|gif|webp|bmp|avif|heic|tiff?)$/i.exec(f.name)?.[1].toLowerCase();
    const inferred = (!f.type || f.type === "application/octet-stream") && ext;
    const picture = f.type.startsWith("image/") || !!inferred;
    const name = f.name || tr("file.pasted", "pasted image");
    if (picture) {
      if (!health.images) { rejectFile(attachments, name, "off"); continue; }
      if (f.size > 20e6) { rejectFile(attachments, name, "pictureBig"); continue; }
    } else {
      if (!isTextFile(f)) { rejectFile(attachments, name, "type"); continue; }
      if (f.size > MAX_TEXT_FILE) { rejectFile(attachments, name, "big"); continue; }
    }
    if (!f.size) { rejectFile(attachments, name, "read"); continue; }
    const entry = {kind:picture ? "image" : "file", name, size:f.size, reading:true};
    attachments.push(entry);
    const type = ext === "jpg" ? "jpeg" : ext === "tif" ? "tiff" : ext;
    const file = inferred ? f.slice(0, f.size, `image/${type}`) : f;
    StrataDrafts.sources.set(entry, file);
    const replacement = previous.find(issue => issue.name === name);
    fileJobs.push({file, target:attachments, entry, replacement});
  }
  renderAttachments();
  $("attachments").scrollTop = $("attachments").scrollHeight;
  saveDraft();
  runFileJobs();
}
// a file's text in the message, fenced with more backticks than it contains itself
function fileBlock(f) {
  const longest = (f.text.match(/`+/g) || []).reduce((n, run) => Math.max(n, run.length), 2);
  const fence = "`".repeat(longest + 1);
  return `File: ${f.name}\n${fence}\n${f.text}\n${fence}`;
}
function userText(m) {
  const files = (m.files || []).filter((f) => f.text != null);
  return [m.text, ...files.map(fileBlock)].filter((s) => s).join("\n\n");
}
function fileSize(bytes) {
  if (bytes == null) return "";
  return bytes >= 1000000 ? `${fmt(bytes/1000000,1)} MB` : bytes >= 1000 ? `${fmt(bytes/1000)} KB` : `${bytes} B`;
}
const picture = $("picture-preview");
let pictureOrigin = null;
function pictureButton(a, draft, generated = false) {
  const name = a.name || tr("chat.image", "image");
  const button = node("button", "attachment-preview");
  button.type = "button";
  button.title = name;
  button.setAttribute("aria-haspopup", "dialog");
  button.setAttribute("aria-label", `${tr("preview.titleSvg", "Picture preview")} · ${name}`);
  const img = node("img");
  img.alt = name;
  img.decoding = "async";
  const thumb = StrataHistory.validThumb(a.thumb) ? a.thumb : "";
  img.src = generated && a.url ? a.url : thumb || a.url;
  img.draggable = false;
  img.onerror = () => { button.replaceChildren(node("span", "chip-name", name)); button.disabled = true; };
  if (!draft) {
    img.loading = "lazy";
    img.onload = () => { if (img.isConnected && stickToBottom) scrollDown(); };
  }
  button.append(img);
  button.onclick = () => {
    const source = a.url || thumb;
    if (!source || picture.open) return;
    pictureOrigin = button;
    $("picture-name").textContent = name;
    $("picture-info").textContent = a.url ? fileSize(a.size) : generated ? tr("image.preview", "Saved preview") : tr("file.savedPreview", "Saved preview · Reattach the original to use it again");
    $("picture-image").alt = name;
    $("picture-image").src = source;
    picture.showModal();
  };
  return button;
}
$("picture-close").onclick = () => picture.close();
picture.onclick = e => {
  if (e.target !== picture) return;
  const r = picture.getBoundingClientRect();
  if (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom) picture.close();
};
picture.onclose = () => {
  $("picture-image").removeAttribute("src");
  if (tab === "chat") (pictureOrigin?.isConnected ? pictureOrigin : $("attach-btn")).focus({preventScroll:true});
  pictureOrigin = null;
};
function renderAttachments() {
  renderFileNotice();
  syncSend();
  const box = $("attachments");
  const focus = box.contains(document.activeElement) ? document.activeElement : null;
  const old = new Map(Array.from(box.children, c => [c.entry, c]));
  box.hidden = !attachments.length;
  for (const [i, a] of attachments.entries()) {
    let c = old.get(a);
    old.delete(a);
    if (!c) {
      c = node("div", "chip");
      c.entry = a;
      const x = node("button", "st-btn st-btn--icon");
      x.type = "button";
      x.innerHTML = icon("x");
      x.onclick = () => {
        const i = attachments.indexOf(a);
        if (i < 0) return;
        const next = c.nextElementSibling || c.previousElementSibling;
        attachments.splice(i, 1);
        saveDraft();
        renderAttachments();
        (next?.querySelector(".st-btn") || $("attach-btn")).focus({preventScroll:true});
      };
      c.append(node("span", "file-symbol"), node("span", "file-caption"), x);
    }
    const ready = !a.reading;
    if (c.ready !== ready || c.langCode !== StrataI18n.lang) {
      c.langCode = StrataI18n.lang;
      c.lastElementChild.setAttribute("aria-label", `${tr("file.remove", "Remove")} · ${a.name}`);
      c.ready = ready;
      c.classList.toggle("is-reading", !ready);
      const lead = c.firstElementChild, caption = c.children[1];
      if (ready && a.url) lead.replaceChildren(pictureButton(a, true));
      else lead.innerHTML = icon(a.kind === "file" ? "attach" : "image");
      caption.title = a.name;
      caption.replaceChildren(node("span", "chip-name", a.name),
        node("small", "muted", ready ? fileSize(a.size) : tr("file.reading", "Reading…")));
    }
    if (box.children[i] !== c) box.insertBefore(c, box.children[i] || null);
  }
  for (const chip of old.values()) chip.remove();
  if (focus?.isConnected && focus !== document.activeElement) focus.focus({preventScroll:true});
  scrollDown();
}
$("attach-btn").onclick = () => $("file").click();
$("file").onchange = () => { addFiles($("file").files); $("file").value = ""; };
function canAttach() {
  return tab === "chat" && !chatsLoading && !panel && $("scrim").hidden &&
    !picture.open && $("chat-shade").hidden;
}
function showDrop(active) {
  const hint = document.querySelector(".drop-hint");
  if (hint.hidden === !active) return;
  hint.hidden = !active;
  mainChat.classList.toggle("dragging", active);
}
function dragFiles(e) {
  return Array.from(e.dataTransfer?.types || []).includes("Files") || e.dataTransfer?.files?.length;
}
// A stray drop must never replace a running conversation with a local file.
document.addEventListener("dragover", e => {
  if (!dragFiles(e)) return;
  e.preventDefault();
  const accept = !imageMode && canAttach() && mainChat.contains(e.target);
  e.dataTransfer.dropEffect = accept ? "copy" : "none";
  showDrop(accept);
});
document.addEventListener("dragleave", e => {
  if (!mainChat.contains(e.relatedTarget)) showDrop(false);
});
document.addEventListener("dragend", () => showDrop(false));
window.addEventListener("blur", () => showDrop(false));
document.addEventListener("drop", e => {
  showDrop(false);
  if (!dragFiles(e)) return;
  e.preventDefault();
  if (!canAttach() || !mainChat.contains(e.target)) return;
  addFiles(e.dataTransfer.files);
  $("input").focus({preventScroll:true});
});
document.addEventListener("paste", e => {
  if (e.defaultPrevented || !canAttach() || (e.target !== $("input") &&
      (e.target.matches?.("input,textarea,select") || e.target.isContentEditable))) return;
  const files = Array.from(e.clipboardData?.files || []);
  if (!files.length) return;
  e.preventDefault();
  addFiles(files);
  const text = e.clipboardData.getData("text/plain");
  if (text && e.target === $("input")) {
    const box = $("input");
    box.setRangeText(text, box.selectionStart, box.selectionEnd, "end");
    autosize();
  }
});

// ------------------------------------------------------------------ the chat settings drawer
const compactHistory = matchMedia("(max-width: 760px)");
const mainChat = document.querySelector(".chat-main");
function syncSidebar() {
  const overlay = listOn && sidebarOpen && compactHistory.matches;
  $("chat-shade").hidden = !overlay;
  mainChat.inert = overlay;
  const header = document.querySelector(".st-header");
  header.inert = overlay || !$("scrim").hidden;
  if (overlay) {
    $("sidebar").setAttribute("role","dialog");
    $("sidebar").setAttribute("aria-modal","true");
  } else {
    $("sidebar").removeAttribute("role");
    $("sidebar").removeAttribute("aria-modal");
  }
  document.querySelector(".chat-top").hidden = !listOn || sidebarOpen;
  $("open-list").setAttribute("aria-expanded", String(sidebarOpen));
  if (overlay) $("sidebar-toggle").focus({preventScroll: true});
  requestAnimationFrame(() => { if (tab === "chat") { autosize(); scrollDown(); } });
}
function hideHistory() {
  setSidebar(false, false);
  syncSidebar();
  $("open-list").focus({preventScroll: true});
}
$("chat-shade").onclick = hideHistory;
$("open-list").onclick = () => {
  setSidebar(true, !compactHistory.matches);
  $("sidebar-toggle").focus({preventScroll: true});
};
$("quick-new").onclick = startChat;
new MutationObserver(syncSidebar).observe($("sidebar"), {attributes: true, attributeFilter: ["hidden", "data-open"]});
$("sidebar-toggle").addEventListener("click", () => requestAnimationFrame(() => {
  if (!sidebarOpen) $("open-list").focus({preventScroll: true});
}));
compactHistory.addEventListener("change", e => setSidebar(!e.matches && store.get("sidebar", true), false));
document.addEventListener("strata-chat-change", () => {
  if (compactHistory.matches && sidebarOpen) hideHistory();
});
let drawerVersion = 0;
function openDrawer(open) {
  drawerVersion++;
  const drawer = $("drawer");
  $("sampling-btn").setAttribute("aria-expanded", String(open));
  $("scrim").hidden = !open;
  drawer.dataset.open = String(open);
  document.querySelector("body > main").inert = open;
  document.querySelector(".st-header").inert = open || !$("chat-shade").hidden;
  if (!open) $("sampling-btn").focus({preventScroll: true});
  drawer.inert = !open;
  drawer.setAttribute("aria-hidden", String(!open));
  if (open) {
    loadDrawer(); loadShared(); loadMcp();
    drawer.querySelector(".st-drawer__body").scrollTop = 0;
    $("drawer-close").focus({preventScroll: true});
  }
}
function cycleFocus(e, root) {
  const controls = [...root.querySelectorAll("button:not(:disabled), input:not(:disabled), select, textarea")]
    .filter(b => b.tabIndex >= 0 && b.getClientRects().length);
  const first = controls[0], last = controls.at(-1);
  if (!first || (e.shiftKey ? document.activeElement !== first : document.activeElement !== last)) return;
  e.preventDefault();
  (e.shiftKey ? last : first).focus();
}
document.addEventListener("keydown", e => {
  if (e.defaultPrevented || e.isComposing) return;
  const drawer = !$("scrim").hidden;
  if (!drawer && ($("chat-shade").hidden || tab !== "chat")) return;
  if (e.key === "Escape") drawer ? openDrawer(false) : hideHistory();
  if (e.key === "Tab") cycleFocus(e, drawer ? $("drawer") : $("sidebar"));
});
const checked = (id) => $(id).getAttribute("aria-checked") === "true";
const segValue = (id) => { const b = [...$(id).children].find((x) => x.getAttribute("aria-checked") === "true"); return b ? b.dataset.v : null; };
function loadDrawer(s = settings) {
  syncThinkingUI();
  lockThinking(health === unknownModel);
  loadThinking(s);
  $("s-temp").value = s.temperature; $("s-topp").value = s.top_p; $("s-topk").value = s.top_k;
  $("s-max").value = s.max; $("s-seed").value = s.seed;
  $("s-math").setAttribute("aria-checked", String(!!s.math));
  $("s-show").setAttribute("aria-checked", String(!!s.show));
  $("s-esp").setAttribute("aria-checked", String(s.esp !== false));
  $("esp-row").hidden = !projectionLoaded();
  $("s-mcp").setAttribute("aria-checked", String(s.mcp !== false));
  $("s-share").setAttribute("aria-checked", String(sharedOn));
  $("s-list").setAttribute("aria-checked", String(!!s.chatList));
  $("s-edit").setAttribute("aria-checked", String(!!s.chatEdit));
  for (const b of $("s-busy").children) b.setAttribute("aria-checked", String(b.dataset.v === (s.whileBusy || "wait")));
  outputs();
}
// "Use for other apps too": the server keeps these settings as every client's defaults (GET/POST /settings)
let sharedOn = false, savingShared = false;
async function loadShared() {
  const version = drawerVersion;
  $("s-share").disabled = true;
  try {
    if (authBlocked) return;
    const r = await metadata("settings");
    const result = r.ok ? await r.json() : null;
    if (typeof result?.shared !== "boolean" || authBlocked || version !== drawerVersion || savingShared) return;
    sharedOn = !!result.shared;
    $("s-share").setAttribute("aria-checked", String(sharedOn));
    $("s-share").disabled = false;
  } catch { /* Older servers may not support shared defaults. */ }
}
function sharedDefaults(s) {
  const fam = typeof health !== "undefined" && health ? health.family : null;
  const eff = typeof effortForFamily === "function" ? effortForFamily(s, true)
    : typeof thinkingForFamily === "function" ? thinkingForFamily(fam === "muse" ? s.museThinking ?? s.thinking : s.thinking, fam)
    : (s.thinking === "max" ? "high" : (s.thinking || "high"));
  const d = {reasoning_effort: eff};
  if (!(+s.temperature > 0)) d.temperature = 0;
  else if (!samplingUntouched(s)) Object.assign(d, {temperature: +s.temperature, top_p: +s.top_p, top_k: +s.top_k});
  if (s.seed) d.seed = +s.seed;
  if (s.max) d.max_tokens = +s.max;
  if (projectionLoaded()) d.experimental_speed_projection = s.esp !== false;
  return d;
}
async function saveShared(on, s) {
  const r = await fetch("settings", {method: "POST", headers: headers(true),
                                      body: JSON.stringify({defaults: on ? sharedDefaults(s) : null})});
  if (!r.ok) {
    let msg = `HTTP ${r.status}`;
    try { msg = (await r.json()).error.message || msg; } catch (e) { /* not json */ }
    throw new Error(msg);
  }
  const result = await r.json();
  if (result?.shared !== on) throw new Error("The server did not confirm the change.");
  return result.shared;
}
// the engine was started with the experimental-speed-projection control vector (INFO cvec=...)
function projectionLoaded() {
  const c = lastMetrics && lastMetrics.engine ? lastMetrics.engine.cvec : 0;
  return !!c && c !== "0";
}
function outputs() {
  for (const b of document.querySelectorAll(".seg button")) b.tabIndex = b.getAttribute("aria-checked") === "true" ? 0 : -1;
  const t = +$("s-temp").value;
  $("o-temp").textContent = t === 0 ? tr("drawer.greedy", "0 · greedy") : t.toFixed(2);
  $("o-topp").textContent = (+$("s-topp").value).toFixed(2);
  $("o-topk").textContent = $("s-topk").value;
  const sel = segValue("s-thinking");
  $("o-thinking").textContent = health === unknownModel ? tr("model.waiting", "Waiting for the server") : sel ? {none: tr("drawer.thinkNone", "answers right away"), low: tr("drawer.thinkLow", "short"),
    medium: tr("drawer.thinkMedium", "medium"),
    high: health.family === "inkling2" ? tr("drawer.high", "High") : tr("drawer.thinkHigh", "thorough (default)"),
    max: tr("drawer.thinkMax", "maximum")}[sel] : "";
  const busyMode = segValue("s-busy");
  $("o-busy").textContent = {wait: tr("drawer.busyWaitNote", "Send is off until the answer is done, as before."),
    queue: tr("drawer.busyQueueNote", "Your message waits and goes as soon as the answer is done."),
    interject: tr("drawer.busyInterjectNote", "The answer stops where it is (what is written stays) and your message goes at once. A tool that is running finishes first.")}[busyMode] || "";
  for (const id of ["s-topp", "s-topk"]) $(id).disabled = t === 0;
  for (const el of document.querySelectorAll("#drawer input[type=range]")) {
    el.style.setProperty("--filled", `${percent(el.valueAsNumber - +el.min, +el.max - +el.min)}%`);
  }
}
for (const group of [$("s-thinking"), $("s-busy")]) {
  group.onclick = e => {
    if (e.target.getAttribute("role") !== "radio") return;
    if (group === $("s-thinking")) drawerThinking = e.target.dataset.v;
    for (const x of group.children) x.setAttribute("aria-checked", String(x === e.target));
    outputs();
  };
  group.onkeydown = e => {
    const items = [...group.children].filter(b => !b.hidden && !b.disabled);
    const dir = document.dir === "rtl" ? -1 : 1;
    if (items.length && (e.key === "Home" || e.key === "End")) {
      e.preventDefault();
      const next = e.key === "Home" ? items[0] : items.at(-1);
      next.click(); next.focus(); return;
    }
    const step = {ArrowUp: -1, ArrowDown: 1, ArrowLeft: -dir, ArrowRight: dir}[e.key];
    if (!step || !items.length) return;
    e.preventDefault();
    const next = items[(items.indexOf(e.target) + step + items.length) % items.length];
    next.click(); next.focus();
  };
}
for (const id of ["s-temp", "s-topp", "s-topk"]) $(id).oninput = outputs;
for (const id of ["s-math", "s-show", "s-esp", "s-mcp", "s-share", "s-list", "s-edit"]) {
  $(id).onclick = () => $(id).setAttribute("aria-checked", String($(id).getAttribute("aria-checked") !== "true"));
}
$("s-reset").onclick = () => {
  // Clearing the shared override restores each family's own default on subsequent switches.
  if (health !== unknownModel) loadDrawer({...DEFAULTS, thinking: undefined, museThinking: DEFAULTS.thinking});
};
$("s-apply").onclick = async () => {
  if (health === unknownModel || chatsLoading || !$("s-max").reportValidity() || !$("s-seed").reportValidity()) return;
  const prev = settings;
  // the list and the edit controls change the messages on the screen: not while an answer is written or something is open
  const locked = !!busy || !!panel;
  const generation = healthEpoch;
  const muse = health.family === "muse";
  // Keep an unedited legacy effort even if this family's radio group can only display a lower level.
  settings = {thinking: muse ? prev.thinking : drawerThinking, museThinking: muse ? drawerThinking : prev.museThinking,
              temperature: +$("s-temp").value, top_p: +$("s-topp").value,
              top_k: +$("s-topk").value, max: $("s-max").value.trim(), seed: $("s-seed").value.trim(),
              math: checked("s-math"), show: checked("s-show"), esp: checked("s-esp"), mcp: checked("s-mcp"),
              chatList: locked ? !!prev.chatList : checked("s-list"), chatEdit: locked ? !!prev.chatEdit : checked("s-edit"),
              whileBusy: segValue("s-busy") || "wait"};
  if (settings.chatList !== !!prev.chatList && await setChatList(settings.chatList,true) === false) {
    settings = prev;
    loadDrawer(prev);
    return;
  }
  const saved = store.set("sampling", {...settings, samplingVersion:1});
  const feedback = saved ? tr("drawer.saved", "Chat settings saved") :
    tr("drawer.temporary", "This browser couldn't save your settings. Changes apply in this tab until reload.");
  const mathChanged = settings.math !== prev.math;
  if (mathChanged) StrataMath.reset();

  if (settings.chatEdit !== !!prev.chatEdit) { clearUndo(); syncActions(); }
  if (settings.whileBusy === "wait") suspendPending();
  setBusy(!!busy);
  // Slider and preference edits should not parse a long conversation again.
  if (mathChanged && settings.chatList === !!prev.chatList) {
    for (const el of $("chat").querySelectorAll(".st-msg--assistant")) {
      const m = messages[+el.dataset.i];
      updateAssistant(el, m, busy?.msg === m);
    }
    scrollDown();
  } else if (busy && !busy.image && settings.show !== prev.show) {
    updateAssistant($("chat").lastElementChild, busy.msg, true);
  }
  const share = checked("s-share");
  openDrawer(false);
  if (generation === healthEpoch && !$("s-share").disabled && (share || sharedOn)) {
    savingShared = true;
    try {
      const current = await saveShared(share, settings);
      if (authBlocked || generation !== healthEpoch) return;
      sharedOn = current;
      toast(saved ? "success" : "warn", feedback, share ? tr("drawer.savedShared", "Other apps (omp, API clients) use these settings from their next request.")
                                                                         : tr("drawer.savedOwn", "Other apps use their own settings again."));
    } catch (e) {
      if (authBlocked || generation !== healthEpoch) return;
      toast("error", saved ? tr("drawer.savedHere", "Saved here, but not for other apps") : feedback, e.message, 6000);
    } finally {
      savingShared = false;
      if (!$("scrim").hidden) loadShared();
    }
    return;
  }
  toast(saved ? "success" : "warn", feedback, settings.temperature === 0 ? tr("drawer.savedGreedy", "Greedy: the same question gives the same answer.") : "");
};
$("sampling-btn").onclick = () => openDrawer(true);
$("drawer-close").onclick = () => openDrawer(false);
$("scrim").onclick = () => openDrawer(false);


// ------------------------------------------------------------------ language (serve/web/i18n.js)
// The user's own choice, kept in this browser: English until they pick another. /?lang=de shows one for this visit only.
const urlLang = new URLSearchParams(location.search).get("lang");
$("lang").innerHTML = StrataI18n.LANGUAGES.map(([code, name]) => `<option value="${esc(code)}">${esc(name)}</option>`).join("");
function showLanguage() {
  $("lang").value = StrataI18n.lang;
  lastTipContent = null;
  renderEmptyChat();
  setImageMode(imageMode);
  setSidebar(sidebarOpen, false);
  renderAttachments();
  outputs();
  if (!busy && !panel) renderChat();
  setBusy(!!busy);
  if (lastMetrics) render(lastMetrics);
}
$("lang").onchange = async () => {
  store.set("lang", $("lang").value);
  await StrataI18n.setLanguage($("lang").value);
  showLanguage();
};

// ------------------------------------------------------------------ start
async function start() {
  await StrataI18n.setLanguage(urlLang || store.get("lang", "en"));
  $("lang").value = StrataI18n.lang;
  renderEmptyChat();
  await startDrafts();
  initChats();
  if (settings.chatList) await setChatList(true, false);       // the saved-chats list is read before the first draw
  await restoreDraft();
  draftReady = true;
  resumePurges(); reviewDrafts();
  setBusy(false);
  renderChat();
  // /?q=... fills the question in and focuses the box; it is never sent from the address (#4221): any page can link here,
  // and a send would go out with the API key and the MCP tools saved in this browser. The person presses Send.
  const startQuestion = new URLSearchParams(location.search).get("q");
  if (startQuestion) {
    history.replaceState(null, "", location.pathname + location.hash);
    if (!$("input").value && !attachments.length && !pending && !imageMode) {
      $("input").value = startQuestion;
      autosize();
    }
  }
  loadHealth().then(loadMcp);
  showTab(location.hash === "#images" && StrataDrafts.has(draftOwner()) ? "chat" : location.hash.slice(1) || "chat");
  if (startQuestion && tab === "chat" && !matchMedia("(pointer: coarse)").matches) $("input").focus();
  poll();
  requestAnimationFrame(fitHeader);
}
// Image generation is an explicit, one-shot composer action, independent of vision uploads.
function imageDraft() {
  return imageMode ? {size:$("img-size").value, seed:$("img-seed").value} : null;
}
function resetImageDraft(draft) {
  $("img-size").value = draft?.size || "1024x1024";
  $("img-seed").value = draft?.seed ?? "";
  setImageMode(!!draft);
}
function setImageMode(on) {
  const button = $("image-mode"), input = $("input");
  imageMode = !!on && !attachments.length && !hasFileIssue();
  renderFileNotice();
  button.hidden = !health.image_generation && !imageMode;
  $("image-unavailable").hidden = !imageMode || !!health.image_generation;
  button.setAttribute("aria-pressed", String(imageMode));
  button.title = imageMode ? tr("image.cancel", "Back to message") : tr("image.create", "Create image");
  button.setAttribute("aria-label", button.title);
  $("composer").classList.toggle("image-mode", imageMode);
  $("image-options").hidden = $("img-seed").disabled = $("img-size").disabled = !imageMode;
  $("attach-btn").disabled = imageMode || !!panel;
  input.placeholder = imageMode ? tr("image.prompt", "Describe the image…") : tr("composer.placeholder", "Ask anything…");
  input.setAttribute("aria-label", imageMode ? input.placeholder : tr("composer.message", "Message"));
  $("send-btn").setAttribute("aria-label", imageMode ? tr("image.generate", "Generate") : tr("composer.send", "Send"));
  document.querySelector(".chat-empty__title").textContent = imageMode ? tr("image.create", "Create image") : tr("chat.empty", "What are we working on?");
  autosize();
  scrollDown();
}
$("image-mode").onclick = () => {
  setImageMode(!imageMode);
  saveDraft();
  $("input").focus({preventScroll:true});
};
$("composer").addEventListener("keydown", e => {
  if (e.key !== "Escape" || !imageMode || e.isComposing || e.defaultPrevented) return;
  e.preventDefault();
  setImageMode(false);
  saveDraft();
  $("input").focus({preventScroll:true});
});
function renderImageResult(el, m, prompt) {
  const result = node("div", "generated-result");
  el.replaceChildren(result);
  if (busy?.msg === m) {
    const status = node("span", "reply-wait", tr("image.working", "Creating image…"));
    status.setAttribute("role", "status");
    const spec = node("span", "result-spec", m.imageTask.size.replace("x"," × "));
    const elapsed = node("span", "image-elapsed");
    elapsed.setAttribute("aria-hidden", "true");
    result.append(status, spec, elapsed);
    result.classList.add("image-working");
    return;
  }
  const task = m.imageTask, images = m.images || [];
  const controls = node("div", "result-actions");
  if (images.length) {
    for (const im of images) {
      if (!im.url && !StrataHistory.validThumb(im.thumb)) continue;
      result.append(pictureButton({...im, name:prompt}, false, true));
      if (!im.url) continue;
      const link = node("a", "st-btn st-btn--secondary");
      link.innerHTML = icon("download", "st-icon st-icon--sm");
      link.append(tr("image.save", "Save PNG"));
      link.href = im.url;
      link.download = im.name;
      controls.append(link);
    }
    if (images.length === 1 && images[0].url && images[0].size <= 20e6) {
      const ask = node("button", "st-btn");
      ask.type = "button";
      ask.dataset.ask = "";
      ask.hidden = !health.images;
      ask.innerHTML = icon("chat", "st-icon st-icon--sm");
      ask.append(tr("image.ask", "Ask about it"));
      ask.onclick = () => {
        if (busy || pending || panel || chatsLoading || !health.images) return;
        if (imageMode) return toast("info", tr("image.files", "Switch back to a message to attach files."));
        if (!attachments.some(a => a.url === images[0].url)) attachments.push({kind:"image", ...images[0]});
        renderAttachments();
        saveDraft();
        $("attachments").scrollTop = $("attachments").scrollHeight;
        $("input").focus({preventScroll:true});
      };
      controls.append(ask);
    }
    const spec = node("span", "result-spec", m.text);
    spec.setAttribute("role", "status");
    result.append(spec);
  } else {
    const status = node("div", m.error ? "msg-error" : "muted", m.error || m.text);
    status.setAttribute("role", m.error ? "alert" : "status");
    result.append(status);
  }
  const reuse = node("button", "st-btn");
  reuse.type = "button";
  reuse.dataset.reuse = "";
  reuse.hidden = !health.image_generation || !prompt;
  reuse.innerHTML = icon("edit", "st-icon st-icon--sm");
  reuse.append(tr("image.reuse", "Use prompt"));
  reuse.onclick = () => {
    if (busy || pending || panel || chatsLoading || !health.image_generation) return;
    if ($("input").value || attachments.length) return toast("info", tr("image.draft", "Finish your draft before reusing a prompt."));
    $("input").value = prompt;
    resetImageDraft(task);
    saveDraft();
    $("input").focus({preventScroll:true});
  };
  controls.append(reuse);
  result.append(controls);
  if (images.length) {
    const hasPreview = StrataHistory.validThumb(images[0].thumb);
    const hint = images[0].url
      ? (hasPreview ? tr("image.original", "Save the PNG before reloading. Only a preview stays in this chat.") : tr("image.noPreview", "Preview unavailable"))
      : (hasPreview ? tr("image.preview", "Saved preview") : tr("image.noPreview", "Preview unavailable"));
    result.append(node("small", "muted", hint));
  }
}
async function generateImage() {
  const prompt = $("input").value.trim();
  if (!prompt || !health.image_generation || busy || panel || pending || attachments.length || !$("composer").reportValidity()) return;
  const task = imageDraft();
  const body = {prompt, size:task.size, response_format:"b64_json"};
  if (task.seed !== "") body.seed = Number(task.seed);
  const user = {role:"user", text:prompt, time:Date.now(), imageTask:true};
  const m = {role:"assistant", time:user.time, imageTask:task, text:tr("chat.interrupted", "Interrupted")};
  const controller = new AbortController(), signal = controller.signal;
  clearUndo();
  messages.push(user, m);
  busy = {controller, msg:m, image:true};
  setBusy(true);
  if (!await saveChat({reserve:true}).catch(() => false)) {
    messages.splice(-2); busy.release?.();
    if (listOn && failures.get(chatId) === "conflict") await protectDeletedDraft();
    busy = null; setBusy(false); renderChat(); saveDraft(); storageWarning(); return;
  }
  $("input").value = "";
  resetImageDraft();
  saveDraft();
  setBusy(true);
  paintLive();
  const el = appendReply(user, m);
  const started = performance.now(), elapsed = el.querySelector(".image-elapsed");
  const tick = () => {
    if (document.hidden || tab !== "chat" || !elapsed) return;
    const seconds = Math.floor((performance.now() - started) / 1000);
    elapsed.textContent = `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, "0")}`;
  };
  tick();
  const clock = setInterval(tick, 1000);
  const failed = tr("image.failed", "Couldn’t create image");
  try {
    const r = await fetch("v1/images/generations", {method:"POST", headers:headers(true), body:JSON.stringify(body), signal});
    const json = await r.json().catch(() => null);
    if (!r.ok || !Array.isArray(json?.data) || !json.data.length) {
      throw new Error(json?.error?.message || (!r.ok ? `HTTP ${r.status}` : ""));
    }
    const images = [];
    for (const d of json.data) {
      if (signal.aborted || typeof d?.b64_json !== "string" || !d.b64_json.startsWith("iVBOR")) throw new Error();
      const url = "data:image/png;base64," + d.b64_json;
      let invalid = false;
      const thumb = await StrataHistory.makeThumb(url, {
        makeImage:() => new Image(), makeCanvas:() => document.createElement("canvas"), onDecodeError:() => { invalid = true; }
      });
      if (invalid || signal.aborted) throw new Error();
      images.push({name:`strata-${m.time}-${images.length+1}.png`, size:Math.floor(d.b64_json.replace(/=+$/, "").length*.75), url, thumb});
    }
    const seed = json.data[0].seed ?? body.seed;
    const size = /^\d{1,5}x\d{1,5}$/.test(json.size) ? json.size : body.size;
    m.text = size.replace("x"," × ") + (seed == null ? "" : ` · ${tr("image.seed", "Seed")} ${seed}`);
    m.images = images;
  } catch (e) {
    if (signal.aborted) m.text = tr("image.stopped", "Stopped waiting. The server may still finish the image.");
    else m.text = m.error = e.message ? `${failed} · ${e.message}` : failed;
  } finally {
    clearInterval(clock);
    busy.settling = true;
    const saved = await saveChat();
    busy.release?.();
    if (!saved && listOn && failures.get(chatId) === "conflict") await preserveConflict(true);
    busy = null;
    renderImageResult(el, m, prompt);
    setBusy(false);
    refreshAfterReply();
    if (!saved) storageWarning();
    scrollDown();
  }
}
start();

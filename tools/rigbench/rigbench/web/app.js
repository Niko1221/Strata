"use strict";
// RigBench app. Plain JavaScript, no build step.
const $ = (id) => document.getElementById(id);
const h = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const gib = (b) => (b == null ? "–" : b >= 2 ** 30 ? (b / 2 ** 30).toFixed(1) + " GB" : (b / 2 ** 20).toFixed(0) + " MB");
const num = (v, d = 1) => (v == null ? "–" : Number(v).toLocaleString(undefined, { maximumFractionDigits: d }));

const SUITES = {
  speed: ["Speed by prompt length", "First-token time, prompt speed and generation speed from short to 32K-token prompts."],
  concurrency: ["Parallel requests", "Total and per-request speed with 1, 2, 4 and 8 requests at once."],
  needle: ["Long-context recall", "Finds a code hidden early, midway and late in long prompts."],
  capability: ["Capability", "21 tasks graded by rule: math, reasoning, instructions, JSON, tool calls, code."],
  standard: ["Strata standard", "Strata's own benchmark, comparable with other Strata reports. Needs Strata on the server."],
};
const PHASE_NAMES = { model: "Get the model", start: "Start the server", load: "Wait for it to load", speed: "Speed",
  concurrency: "Parallel", needle: "Recall", capability: "Capability", standard: "Standard", report: "Report" };

const S = { cfg: null, profile: null, runs: [], lib: [], onServer: {}, scans: {}, checked: false, model: "", server: null,
  page: "run", job: null, lines: 0, selRuns: new Set(), dlg: null, lastJobKind: null };

async function api(path, body) {
  const r = await fetch(path, { method: body ? "POST" : "GET", headers: { "X-Token": RB.token, "Content-Type": "application/json" },
    body: body ? JSON.stringify(body) : undefined });
  let j = {};
  try { j = await r.json(); } catch (e) { /* empty */ }
  if (!r.ok) throw new Error(j.error || `The app answered ${r.status}.`);
  return j;
}
let toastTimer;
function toast(msg, bad) {
  const t = $("toast");
  t.textContent = msg; t.className = "toast on" + (bad ? " bad" : "");
  clearTimeout(toastTimer); toastTimer = setTimeout(() => (t.className = "toast"), bad ? 6000 : 3000);
}
const prof = () => S.cfg.profiles[S.profile];

// ------------------------------------------------------------------ state and routing
async function loadState() {
  const s = await api("/api/state");
  S.cfg = s.config; S.runs = s.runs; S.cfgPath = s.config_path; S.defaults = s.default_suites;
  const names = Object.keys(S.cfg.profiles);
  if (!S.profile || !names.includes(S.profile)) S.profile = localStorage.rbProfile in S.cfg.profiles ? localStorage.rbProfile : (S.cfg.default_profile in S.cfg.profiles ? S.cfg.default_profile : names[0]);
  $("profile").innerHTML = names.map((n) => `<option ${n === S.profile ? "selected" : ""}>${h(n)}</option>`).join("");
  const servers = Object.keys(prof().servers || {});
  if (!servers.includes(S.server)) S.server = servers[0] || null;
}
async function loadLibrary(check) {
  try {
    const r = await api(`/api/library?profile=${encodeURIComponent(S.profile)}${check ? "&check=1" : ""}`);
    S.lib = r.models; S.scans = r.scans;
    if (check) { S.onServer = r.on_server; S.checked = !r.error; if (r.error) toast(`Could not ask the server which models it has: ${r.error}`, true); }
  } catch (e) { toast(e.message, true); }
  if (S.page === "run") renderModelPick();
  if (S.page === "models") { renderSources(); renderLib(); }
}
function route() {
  S.page = (location.hash || "#run").slice(1);
  if (!$("page-" + S.page)) S.page = "run";
  document.querySelectorAll(".page").forEach((p) => (p.hidden = p.id !== "page-" + S.page));
  document.querySelectorAll(".nav a").forEach((a) => a.classList.toggle("on", a.dataset.page === S.page));
  render();
}
function render() {
  if (!S.cfg) return;
  if (S.page === "run") { renderModelPick(); renderServers(); renderSuites(); }
  if (S.page === "models") { renderSources(); renderLib(); }
  if (S.page === "results") renderRuns();
  if (S.page === "machines") renderMachines();
}

// ------------------------------------------------------------------ the rig (sidebar)
let gpuTimer;
async function pollGpus() {
  clearTimeout(gpuTimer);
  const rig = $("rig");
  let r;
  try { r = await api(`/api/gpus?profile=${encodeURIComponent(S.profile)}`); } catch (e) { r = { ok: false, error: e.message, gpus: [] }; }
  const busy = S.job && S.job.busy;
  const state = r.gpus.length ? (busy ? "busy" : "ok") : "bad";
  const where = prof().ssh ? h(prof().ssh.host) : "this computer";
  let html = `<div class="rig-head"><span><i class="dot ${state}"></i>${where}</span><button type="button" id="rig-refresh">Refresh</button></div>`;
  if (!r.gpus.length) {
    html += `<div class="rig-empty">${r.ok ? "No NVIDIA GPU answered." : "Cannot reach the server. Check the address on the Machines page, and that <code>ssh</code> works without a password."}</div>`;
  }
  for (const g of r.gpus) {
    const used = g.mem_used || 0, total = g.mem_total || 1, pct = Math.round((100 * used) / total);
    const link = g.pcie_gen ? `PCIe ${g.pcie_gen} x${g.pcie_width}` : "";
    html += `<div class="slot ${g.util > 5 ? "" : "idle"}" title="${h(g.name)}">
      <div class="slot-name">GPU ${g.index} <small>${h(g.name.replace(/NVIDIA |GeForce /g, ""))}</small></div>
      <div class="bar ${pct > 90 ? "hot" : ""}"><i style="width:${pct}%"></i></div>
      <div class="slot-stats"><span>${(used / 1024).toFixed(1)} / ${(total / 1024).toFixed(0)} GB</span><span>${num(g.util, 0)}%</span>
      <span>${num(g.temp, 0)}°C</span><span>${num(g.power, 0)} W</span></div>
      <div class="slot-stats"><span>${link}</span></div></div>`;
  }
  rig.innerHTML = html;
  $("rig-refresh").onclick = pollGpus;
  if (!document.hidden) gpuTimer = setTimeout(pollGpus, busy ? 5000 : 30000);
}
document.addEventListener("visibilitychange", () => { if (!document.hidden && S.cfg) pollGpus(); });

// ------------------------------------------------------------------ run page
function modelPath(m) {
  if (S.onServer[m.id]) return S.onServer[m.id];
  const store = prof().model_store || "~/models";
  const folder = m.name.replace(/[^A-Za-z0-9._-]+/g, "-");
  return m.format === "Safetensors" ? `${store}/${folder}` : `${store}/${folder}/${m.items[0]}`;
}
function modelStatus(m) {
  if (S.onServer[m.id]) return `<span class="chip ok">On the server</span>`;
  if (!S.checked) return `<span class="chip">${h(m.source)}</span>`;
  return `<span class="chip warn">Copies to the server</span>`;
}
function renderModelPick() {
  const f = $("model-filter").value.toLowerCase();
  const rows = [`<div class="opt" role="radio" tabindex="0" data-id="" aria-checked="${S.model === ""}"><span class="radio"></span>
    <div><div class="opt-name">What the server is serving now</div><div class="opt-meta">Nothing is copied. Use this for a server you started yourself.</div></div><span></span></div>`];
  for (const m of S.lib) {
    if (f && !(m.name + m.quant + m.source).toLowerCase().includes(f)) continue;
    rows.push(`<div class="opt" role="radio" tabindex="0" data-id="${h(m.id)}" aria-checked="${S.model === m.id}"><span class="radio"></span>
      <div><div class="opt-name">${h(m.name)}${m.quant ? `<span class="chip">${h(m.quant)}</span>` : ""}${m.vision ? `<span class="chip">vision</span>` : ""}</div>
      <div class="opt-meta">${h(m.format)}${m.parts > 1 ? `, ${m.parts} parts` : ""}, ${gib(m.size)}, in ${h(m.source)}</div></div>${modelStatus(m)}</div>`);
  }
  if (!S.lib.length) rows.push(`<div class="opt" style="cursor:default"><span></span><div class="opt-meta">No models in the library yet. <a href="#models">Add a model folder</a> to pick a model here.</div><span></span></div>`);
  const pick = $("model-pick");
  pick.innerHTML = rows.join("");
  pick.querySelectorAll(".opt[data-id]").forEach((o) => {
    const choose = () => { S.model = o.dataset.id; $("start").checked = S.model !== ""; renderModelPick(); renderServers(); };
    o.onclick = choose;
    o.onkeydown = (e) => { if (e.key === " " || e.key === "Enter") { e.preventDefault(); choose(); } };
  });
}
function renderServers() {
  const servers = prof().servers || {};
  $("server-pick").innerHTML = Object.entries(servers).map(([n, s]) =>
    `<button type="button" role="radio" aria-checked="${n === S.server}" data-n="${h(n)}">${h(n)}</button>`).join("") ||
    `<span class="muted" style="padding:6px 10px">No servers yet. Add one on the Machines page.</span>`;
  $("server-pick").querySelectorAll("button").forEach((b) => (b.onclick = () => { S.server = b.dataset.n; renderServers(); }));
  const s = servers[S.server];
  let cmd = s ? (s.start || "No start command: RigBench tests whatever is already serving on port " + s.port + ".") : "";
  if (s && s.start) {
    const m = S.lib.find((x) => x.id === S.model);
    cmd = cmd.replaceAll("{port}", s.port);
    if (m) cmd = cmd.replaceAll("{model}", modelPath(m));
  }
  $("server-cmd").textContent = cmd;
  $("server-cmd").hidden = !s;
}
function renderSuites() {
  const box = $("suites");
  if (box.children.length) return;
  box.innerHTML = Object.entries(SUITES).map(([k, [t, d]]) =>
    `<label class="tile"><input type="checkbox" value="${k}" ${S.defaults.includes(k) ? "checked" : ""}><b>${t}</b><span>${d}</span></label>`).join("");
}
function runOptions() {
  const o = { profile: S.profile, server: S.server, model_id: S.model,
    suites: [...$("suites").querySelectorAll("input:checked")].map((i) => i.value) };
  for (const k of ["label", "lengths", "levels", "needle_lengths", "repeats", "thinking", "model"]) o[k] = $(k).value;
  for (const k of ["quick", "start", "stop_after", "allow_code_exec"]) o[k] = $(k).checked;
  return o;
}
async function startJob(path, body) {
  try {
    await api(path, body);
    S.lines = 0; $("log").textContent = ""; $("live").hidden = false;
    $("live").scrollIntoView({ behavior: "smooth", block: "start" });
    if (S.page !== "run") location.hash = "#run";
    pollJob(); pollGpus();
  } catch (e) { toast(e.message, true); }
}
$("run").onclick = () => {
  const o = runOptions();
  if (!o.suites.length) return toast("Pick at least one test.", true);
  if (!S.server) return toast("Add a server on the Machines page first.", true);
  startJob("/api/run", o);
};
$("check").onclick = () => startJob("/api/check", { profile: S.profile, server: S.server });
$("model-filter").oninput = renderModelPick;

// ------------------------------------------------------------------ live job
let jobTimer;
function phases(job) {
  const st = job.state || {};
  if (job.kind === "copy") return ["model"];
  if (job.kind === "check") return [];
  const list = [];
  if (st.model_id) list.push("model");
  list.push("start", "load", ...(st.suites || []), "report");
  return list;
}
function renderJob(job) {
  const st = job.state || {};
  const title = { run: "Testing", copy: "Copying a model", check: "Testing the connection" }[job.kind] || "Working";
  $("live-title").textContent = job.busy ? title : st.ok === false ? `${title}: stopped with an error` : `${title}: finished`;
  const sub = st.error || (job.busy ? "You can leave this page; the work goes on." : "");
  $("live-sub").textContent = sub;
  const list = phases(job);
  let cur = st.phase === "done" ? list.length : Math.max(0, list.indexOf(st.phase === "begin" ? list[0] : st.phase));
  if (st.phase === "start" && !list.includes("start")) cur = 0;
  $("track").innerHTML = list.map((p, i) => {
    const cls = i < cur ? "done" : i === cur ? (job.busy ? "now" : st.ok === false ? "fail" : "done") : "";
    return `<li class="${cls}"><i></i><span>${h(PHASE_NAMES[p] || p)}</span></li>`;
  }).join("");
  const p = st.progress;
  $("progress").hidden = !p;
  if (p) {
    const pct = Math.min(100, (100 * p.done) / (p.total || 1));
    $("progress-bar").style.width = pct.toFixed(1) + "%";
    const left = p.rate > 0 ? Math.max(0, (p.total - p.done) / p.rate) : null;
    $("progress-text").textContent = `${h(p.label)}: ${gib(p.done)} of ${gib(p.total)}, ${(p.rate / 2 ** 20).toFixed(0)} MB/s` +
      (left != null ? `, about ${left > 90 ? Math.round(left / 60) + " min" : Math.round(left) + " s"} left` : "");
  }
  $("live-stop").hidden = !job.busy;
  $("live-close").hidden = job.busy;
  $("live-report").hidden = !(st.run && !job.busy);
  if (st.run) $("live-report").href = `/runs/${encodeURIComponent(st.run)}/report.html`;
  if (job.kind === "check" || st.ok === false) $("log-wrap").open = true;
}
async function pollJob() {
  clearTimeout(jobTimer);
  let job;
  try { job = await api(`/api/job?since=${S.lines}`); } catch (e) { jobTimer = setTimeout(pollJob, 4000); return; }
  if (job.lines.length) {
    const log = $("log"), atEnd = log.scrollTop + log.clientHeight >= log.scrollHeight - 8;
    log.textContent += (log.textContent ? "\n" : "") + job.lines.join("\n");
    if (atEnd) log.scrollTop = log.scrollHeight;
    S.lines = job.count;
  }
  const was = S.job && S.job.busy;
  S.job = job;
  if (job.kind) { $("live").hidden = $("live").dataset.closed === "1" && !job.busy; renderJob(job); }
  $("run").disabled = $("check").disabled = job.busy;
  if (was && !job.busy) {
    await loadState();
    if (job.kind === "copy") { S.checked = false; loadLibrary(true); toast(job.state.ok === false ? "The copy did not finish." : "Copied to the server.", job.state.ok === false); }
    if (job.kind === "run") { toast(job.state.ok === false ? "The test stopped with an error." : "Test finished. The report is ready."); loadLibrary(true); }
    render();
  }
  if (job.busy) $("live").dataset.closed = "0";
  jobTimer = setTimeout(pollJob, job.busy ? 1000 : 5000);
}
$("live-stop").onclick = () => api("/api/stop", {}).then(() => toast("Stopping after the current step."));
$("live-close").onclick = () => { $("live").hidden = true; $("live").dataset.closed = "1"; };

// ------------------------------------------------------------------ models page
function whereLabel(w) {
  if (w === "this") return "This computer";
  if (w === "server") return `The server (${S.profile})`;
  return w.startsWith("machine:") ? w.slice(8) : w;
}
function renderSources() {
  const srcs = prof().model_sources || [];
  const ids = Object.keys(S.scans);
  if (!srcs.length) {
    $("sources").innerHTML = `<div class="empty"><b>No model folders yet</b>Add the folder on the server where your models are, and any other folder that holds models.</div>`;
    return;
  }
  $("sources").innerHTML = srcs.map((s, i) => {
    const sc = S.scans[ids[i]] || {};
    const state = sc.error ? `<span class="chip bad" title="${h(sc.error)}">Cannot read</span>` : sc.scanned ? `${sc.count} model${sc.count === 1 ? "" : "s"}` : "Not scanned yet";
    return `<div class="source"><div class="source-top"><h2>${h(s.name)}</h2><span class="chip ${s.where === "server" ? "ok" : ""}">${h(whereLabel(s.where))}</span></div>
      <div class="source-path">${h(s.path)}</div>
      <div class="source-foot"><span>${state}</span><div><button class="btn ghost small" data-scan="${ids[i]}">Scan</button><button class="btn ghost small danger" data-rm="${i}">Remove</button></div></div></div>`;
  }).join("");
  $("sources").querySelectorAll("[data-scan]").forEach((b) => (b.onclick = () => scan(b.dataset.scan, b)));
  $("sources").querySelectorAll("[data-rm]").forEach((b) => (b.onclick = async () => {
    const s = srcs[+b.dataset.rm];
    if (!confirm(`Remove the folder "${s.name}" from RigBench? The files stay where they are.`)) return;
    srcs.splice(+b.dataset.rm, 1);
    await saveConfig(S.cfg); loadLibrary(false);
  }));
}
async function scan(sid, btn) {
  const label = btn ? btn.textContent : "";
  if (btn) { btn.disabled = true; btn.textContent = "Scanning"; }
  try {
    const r = await api("/api/scan", { profile: S.profile, source: sid || null });
    const found = Object.values(r).reduce((a, x) => a + x.count, 0), bad = Object.values(r).filter((x) => x.error);
    toast(bad.length ? `Could not read a folder: ${bad[0].error}` : `Found ${found} model${found === 1 ? "" : "s"}.`, bad.length > 0);
  } catch (e) { toast(e.message, true); }
  if (btn) { btn.disabled = false; btn.textContent = label; }
  await loadLibrary(true);
}
function renderLib() {
  const f = $("lib-filter").value.toLowerCase();
  const rows = S.lib.filter((m) => !f || (m.name + m.quant + m.source + m.format).toLowerCase().includes(f));
  $("models-count").textContent = S.lib.length ? `${S.lib.length} model${S.lib.length === 1 ? "" : "s"}` : "Models";
  const busy = S.job && S.job.busy;
  $("lib").innerHTML = `<thead><tr><th>Model</th><th>Format</th><th class="num">Size</th><th>Folder</th><th>On the server</th><th></th></tr></thead><tbody>` +
    (rows.map((m) => {
      const there = S.onServer[m.id];
      const status = there ? `<span class="chip ok" title="${h(there)}">Yes</span>` : S.checked ? `<span class="chip warn">Not yet</span>` : `<span class="chip">Checking</span>`;
      return `<tr><td><div class="name">${h(m.name)}${m.quant ? `<span class="chip">${h(m.quant)}</span>` : ""}${m.vision ? `<span class="chip">vision</span>` : ""}</div>
        <div class="sub">${h(m.rel)}</div></td><td>${h(m.format)}${m.parts > 1 ? `<div class="sub">${m.parts} parts</div>` : ""}</td>
        <td class="num">${gib(m.size)}</td><td>${h(m.source)}</td><td>${status}</td>
        <td class="acts">${!there && S.checked ? `<button class="btn ghost small" data-copy="${h(m.id)}" ${busy ? "disabled" : ""}>Copy to server</button>` : ""}
        <button class="btn small" data-test="${h(m.id)}">Test</button></td></tr>`;
    }).join("") || `<tr class="empty-row"><td colspan="6">${S.lib.length ? "No model matches the filter." : "Scan a folder to list its models."}</td></tr>`) + "</tbody>";
  $("lib").querySelectorAll("[data-copy]").forEach((b) => (b.onclick = () => startJob("/api/copy", { profile: S.profile, model_id: b.dataset.copy })));
  $("lib").querySelectorAll("[data-test]").forEach((b) => (b.onclick = () => { S.model = b.dataset.test; $("start").checked = true; location.hash = "#run"; }));
}
$("lib-filter").oninput = renderLib;
$("scan-all").onclick = (e) => scan(null, e.target);

// ------------------------------------------------------------------ add-folder dialog with a folder browser
function dlgWheres() {
  const w = [["this", "This computer"], ["server", "The server"]];
  for (const m of Object.keys(S.cfg.machines || {})) w.push(["machine:" + m, m]);
  return w;
}
async function dlgBrowse(path) {
  const d = S.dlg;
  $("dlg-info").textContent = "Reading the folder";
  try {
    const r = await api("/api/browse", { profile: S.profile, where: d.where, path });
    if (r.error) { $("dlg-info").textContent = `Cannot open ${path}: ${r.error}`; return; }
    d.path = r.path; d.parent = r.parent; d.sep = r.sep || "/";
    $("dlg-path").value = r.path;
    $("dlg-dirs").innerHTML = r.dirs.map((n) => `<li><button type="button" data-d="${h(n)}">${h(n)}</button></li>`).join("") ||
      `<li class="hint" style="padding:6px 14px">No folders inside.</li>`;
    $("dlg-dirs").querySelectorAll("button").forEach((b) => (b.onclick = () => dlgBrowse(d.path.replace(/[\\/]$/, "") + d.sep + b.dataset.d)));
    $("dlg-info").textContent = r.model_files ? `${r.model_files} model file${r.model_files === 1 ? "" : "s"} directly in this folder. Subfolders are searched too.` :
      "No model files directly in this folder. Subfolders are searched too, up to five levels.";
    if (!$("dlg-name").dataset.touched) $("dlg-name").value = r.path.split(/[\\/]/).filter(Boolean).pop() || r.path;
  } catch (e) { $("dlg-info").textContent = e.message; }
}
async function dlgWhere(w) {
  S.dlg.where = w;
  $("dlg-where").innerHTML = dlgWheres().map(([k, t]) => `<button type="button" role="radio" aria-checked="${k === w}" data-w="${h(k)}">${h(t)}</button>`).join("");
  $("dlg-where").querySelectorAll("button").forEach((b) => (b.onclick = () => dlgWhere(b.dataset.w)));
  $("dlg-roots").innerHTML = ""; $("dlg-dirs").innerHTML = "";
  try {
    const r = await api("/api/browse", { profile: S.profile, where: w, roots: true });
    $("dlg-roots").innerHTML = (r.roots || []).map(([n, p]) => `<button type="button" data-p="${h(p)}">${h(n)}</button>`).join("");
    $("dlg-roots").querySelectorAll("button").forEach((b) => (b.onclick = () => dlgBrowse(b.dataset.p)));
  } catch (e) { $("dlg-info").textContent = e.message; return; }
  dlgBrowse(w === "server" ? (prof().model_store || "~") : "~");
}
$("add-source").onclick = () => {
  S.dlg = { where: "server", path: "~" };
  $("dlg-name").value = ""; delete $("dlg-name").dataset.touched;
  $("dlg").showModal(); dlgWhere(prof().ssh ? "server" : "this");
};
$("dlg-name").oninput = () => ($("dlg-name").dataset.touched = "1");
$("dlg-go").onclick = () => dlgBrowse($("dlg-path").value);
$("dlg-path").onkeydown = (e) => { if (e.key === "Enter") { e.preventDefault(); dlgBrowse($("dlg-path").value); } };
$("dlg-up").onclick = () => S.dlg.parent && dlgBrowse(S.dlg.parent);
$("dlg-cancel").onclick = () => $("dlg").close();
$("dlg-ok").onclick = async () => {
  const d = S.dlg, name = $("dlg-name").value.trim() || d.path;
  const p = prof();
  p.model_sources = p.model_sources || [];
  if (p.model_sources.some((s) => s.where === d.where && s.path === d.path)) return toast("That folder is already linked.", true);
  p.model_sources.push({ name, where: d.where, path: d.path });
  $("dlg").close();
  if (await saveConfig(S.cfg)) { await loadLibrary(false); const ids = Object.keys(S.scans); scan(ids[ids.length - 1]); }
};

// ------------------------------------------------------------------ results
function renderRuns() {
  const t = $("runs");
  if (!S.runs.length) {
    t.innerHTML = `<tbody><tr class="empty-row"><td>No results yet. Run a test and its report appears here.</td></tr></tbody>`;
    return;
  }
  t.innerHTML = `<thead><tr><th></th><th>Run</th><th>Server</th><th>Date</th><th class="num">Generation tok/s</th><th class="num">Most tok/s in parallel</th>
    <th class="num">Capability</th><th class="num">Recall</th><th></th></tr></thead><tbody>` + S.runs.map((r) => {
    const u = `/runs/${encodeURIComponent(r.name)}/`, sel = S.selRuns.has(r.name);
    return `<tr class="${sel ? "sel" : ""}"><td><input type="checkbox" data-run="${h(r.name)}" ${sel ? "checked" : ""} aria-label="Select ${h(r.label)}"></td>
      <td><div class="name">${h(r.label)}${r.errors ? `<span class="chip bad">${r.errors} error${r.errors > 1 ? "s" : ""}</span>` : ""}</div>
      <div class="sub">${h(r.model || "unknown model")}${r.quant ? ", " + h(r.quant) : ""}</div></td>
      <td>${h(r.server)}<div class="sub">${h(r.engine || "")}</div></td><td>${h((r.started || "").replace("T", " ").slice(0, 16))}</td>
      <td class="num">${num(r.h.decode_short)}</td><td class="num">${num(r.h.peak_aggregate)}</td><td class="num">${h(r.h.capability || "–")}</td>
      <td class="num">${h(r.h.needle || "–")}</td>
      <td class="acts"><a class="btn small" target="_blank" href="${u}report.html">Report</a><a class="btn ghost small" target="_blank" href="${u}README.md">Markdown</a>
      <a class="btn ghost small" href="${u}requests.csv" download>CSV</a></td></tr>`;
  }).join("") + "</tbody>";
  t.querySelectorAll("[data-run]").forEach((c) => (c.onchange = () => { c.checked ? S.selRuns.add(c.dataset.run) : S.selRuns.delete(c.dataset.run); renderRuns(); }));
  $("compare").disabled = S.selRuns.size < 2;
}
$("compare").onclick = async () => {
  try { const r = await api("/api/compare", { names: [...S.selRuns] }); window.open(r.url, "_blank"); } catch (e) { toast(e.message, true); }
};

// ------------------------------------------------------------------ machines
function field(label, key, value, ph, type = "text") {
  return `<label>${label}<input type="${type}" data-k="${key}" value="${h(value ?? "")}" placeholder="${h(ph || "")}"></label>`;
}
function renderMachines() {
  const p = prof(), ssh = p.ssh || {};
  const servers = Object.entries(p.servers || {});
  const machines = Object.entries(S.cfg.machines || {});
  const kinds = ["strata", "vllm", "llama.cpp", "sglang", "other"];
  $("machine-form").innerHTML = `
  <section class="card"><h2>Connection to ${h(S.profile)}</h2>
    <p class="hint">Leave the address empty when the server is this computer.</p>
    <div class="form-grid">${field("Address or SSH alias", "host", ssh.host, "gpu-server.local")}${field("User", "user", ssh.user, "your login on the server")}
    ${field("SSH port", "port", ssh.port || 22, "22", "number")}${field("Key file (optional)", "identity", ssh.identity, "~/.ssh/id_ed25519")}
    ${field("Description", "description", p.description, "2x RTX 5070 Ti, Ryzen 5 9600X, 64 GB")}${field("API key variable (optional)", "api_key_env", p.api_key_env, "RIGBENCH_API_KEY")}</div></section>
  <section class="card"><h2>Model storage on the server</h2>
    <p class="hint">Models that are not on the server are copied here before a test. Put it on the fast M.2 drive.</p>
    <div class="form-grid one">${field("Folder", "model_store", p.model_store, "~/models")}</div></section>
  <section class="card"><h2>Server programs</h2>
    <p class="hint">In the start command, <code>{model}</code> becomes the model's path on the server and <code>{port}</code> the port. Leave the start command empty for a server you start yourself.</p>
    ${servers.map(([n, s], i) => `<div class="srv" data-srv="${i}">
      <label>Name<input type="text" data-s="name" value="${h(n)}"></label>
      <label>Program<select data-s="engine">${kinds.map((k) => `<option ${k === (s.engine || "other") ? "selected" : ""}>${k}</option>`).join("")}</select></label>
      <label>Port<input type="number" data-s="port" value="${h(s.port || 8080)}"></label>
      <button type="button" class="btn ghost small danger" data-rmsrv="${i}">Remove</button>
      <label class="wide">Start command<textarea data-s="start" spellcheck="false">${h(s.start || "")}</textarea></label>
      <label class="wide">Stop command<input type="text" data-s="stop" value="${h(s.stop || "")}" placeholder="e.g. pkill -f '[v]llm serve'"></label></div>`).join("")}
    <p><button type="button" class="btn ghost small" id="add-srv">Add a server program</button></p></section>
  <section class="card"><h2>Other machines on your network</h2>
    <p class="hint">Machines that hold model folders, reached over SSH (macOS or Linux). A shared folder you mount on this computer, for example with Finder's Go, Connect to Server, needs no entry here: add it as a folder on this computer.</p>
    ${machines.map(([n, m], i) => `<div class="srv" data-mach="${i}">
      <label>Name<input type="text" data-m="name" value="${h(n)}"></label><label>Address<input type="text" data-m="host" value="${h(m.host)}"></label>
      <label>Port<input type="number" data-m="port" value="${h(m.port || 22)}"></label><button type="button" class="btn ghost small danger" data-rmm="${i}">Remove</button>
      <label>User<input type="text" data-m="user" value="${h(m.user || "")}"></label></div>`).join("")}
    <p><button type="button" class="btn ghost small" id="add-mach">Add a machine</button></p></section>`;
  $("cfg-path").textContent = `The file: ${S.cfgPath}`;
  $("cfg-raw").value = JSON.stringify(S.cfg, null, 2);
  $("add-srv").onclick = () => { collectMachines(); prof().servers["server " + (servers.length + 1)] = { engine: "other", port: 8080, start: "", stop: "" }; renderMachines(); };
  $("add-mach").onclick = () => { collectMachines(); S.cfg.machines["machine " + (machines.length + 1)] = { host: "", user: null, port: 22 }; renderMachines(); };
  document.querySelectorAll("[data-rmsrv]").forEach((b) => (b.onclick = () => { collectMachines(); delete prof().servers[servers[+b.dataset.rmsrv][0]]; renderMachines(); }));
  document.querySelectorAll("[data-rmm]").forEach((b) => (b.onclick = () => { collectMachines(); delete S.cfg.machines[machines[+b.dataset.rmm][0]]; renderMachines(); }));
}
function collectMachines() {
  const p = prof(), v = (k) => { const e = document.querySelector(`#machine-form [data-k="${k}"]`); return e ? e.value.trim() : ""; };
  const host = v("host");
  p.ssh = host ? { ...(p.ssh || {}), host, user: v("user") || null, port: +v("port") || 22, identity: v("identity") || null } : null;
  p.description = v("description"); p.api_key_env = v("api_key_env") || null; p.model_store = v("model_store") || "~/models";
  const servers = {};
  document.querySelectorAll("#machine-form [data-srv]").forEach((row) => {
    const g = (k) => row.querySelector(`[data-s="${k}"]`).value.trim();
    const old = Object.values(p.servers)[+row.dataset.srv] || {};
    if (g("name")) servers[g("name")] = { ...old, engine: g("engine"), port: +g("port") || 8080, start: g("start") || null, stop: g("stop") || null };
  });
  p.servers = servers;
  const machines = {};
  document.querySelectorAll("#machine-form [data-mach]").forEach((row) => {
    const g = (k) => row.querySelector(`[data-m="${k}"]`).value.trim();
    if (g("name")) machines[g("name")] = { host: g("host"), user: g("user") || null, port: +g("port") || 22 };
  });
  S.cfg.machines = machines;
}
async function saveConfig(cfg) {
  try { await api("/api/config", { config: cfg }); toast("Saved."); await loadState(); pollGpus(); return true; } catch (e) { toast(e.message, true); return false; }
}
$("save").onclick = async () => { collectMachines(); if (await saveConfig(S.cfg)) render(); };
$("save-raw").onclick = async () => {
  try { await api("/api/config", { text: $("cfg-raw").value }); toast("Saved."); await loadState(); render(); } catch (e) { toast(e.message, true); }
};
$("add-profile").onclick = async () => {
  const name = (prompt("A name for the new server machine:") || "").trim();
  if (!name) return;
  if (S.cfg.profiles[name]) return toast("A machine with that name exists.", true);
  collectMachines();
  S.cfg.profiles[name] = { description: "", ssh: { host: "", user: null, port: 22 }, model_store: "~/models", model_sources: [], servers: {} };
  S.profile = name; localStorage.rbProfile = name;
  renderMachines();
  toast("Fill in the address, then save.");
};

// ------------------------------------------------------------------ start
$("profile").onchange = async () => {
  S.profile = $("profile").value; localStorage.rbProfile = S.profile;
  S.onServer = {}; S.checked = false; S.model = "";
  const servers = Object.keys(prof().servers || {}); S.server = servers[0] || null;
  render(); pollGpus(); loadLibrary(true);
};
window.addEventListener("hashchange", route);
(async function init() {
  try { await loadState(); } catch (e) { toast(e.message, true); return; }
  route(); pollGpus(); pollJob(); loadLibrary(true);
})();

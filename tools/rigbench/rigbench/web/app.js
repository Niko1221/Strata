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
  S.platform = s.platform;
  S.cfg = s.config; S.runs = s.runs; S.cfgPath = s.config_path; S.defaults = s.default_suites;
  S.vault = s.vault; S.desktop = s.desktop;
  document.body.classList.toggle("desktop", !!s.desktop);
  const names = Object.keys(S.cfg.profiles);
  if (!S.profile || !names.includes(S.profile)) S.profile = names.includes(localStorage.rbProfile) ? localStorage.rbProfile : (names.includes(S.cfg.default_profile) ? S.cfg.default_profile : names[0] || null);
  $("profile").innerHTML = names.map((n) => `<option ${n === S.profile ? "selected" : ""}>${h(n)}</option>`).join("");
  $("profile").hidden = $("profile").previousElementSibling.hidden = !names.length;
  if (!S.profile) return;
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
  if (S.cfg && !S.profile) S.page = "server";
  document.querySelectorAll(".page").forEach((p) => (p.hidden = p.id !== "page-" + S.page));
  document.querySelectorAll(".nav a").forEach((a) => a.classList.toggle("on", a.dataset.page === S.page));
  render();
}
function render() {
  if (!S.cfg) return;
  if (S.page === "run") { renderModelPick(); renderServers(); renderSuites(); }
  if (S.page === "models") { renderSources(); renderLib(); }
  if (S.page === "results") renderRuns();
  if (S.page === "server") renderServer();
}

// ------------------------------------------------------------------ the rig (sidebar)
let gpuTimer;
async function pollGpus() {
  clearTimeout(gpuTimer);
  const rig = $("rig");
  if (!S.profile) { rig.innerHTML = `<div class="rig-empty">No server yet.</div><a class="btn small" href="#server">Connect a server</a>`; return; }
  let r;
  try { r = await api(`/api/gpus?profile=${encodeURIComponent(S.profile)}`); } catch (e) { r = { ok: false, error: e.message, gpus: [] }; }
  const busy = S.job && S.job.busy;
  S.gpuState = r; connState();
  const state = r.ok && r.gpus.length ? (busy ? "busy" : "ok") : r.ok ? "" : "bad";
  const where = prof().ssh ? h(prof().ssh.host) : "this computer";
  let html = `<div class="rig-head"><span><i class="dot ${state}"></i>${where}</span><button type="button" id="rig-refresh">Refresh</button></div>`;
  if (!r.gpus.length) {
    html += `<div class="rig-empty">${r.ok ? "No NVIDIA card answered." : `Cannot reach the server. <a href="#server">Check the connection</a>.`}</div>`;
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
    `<span class="muted" style="padding:6px 10px">No programs yet. <a href="#server">Look for them on the Server page.</a></span>`;
  $("server-pick").querySelectorAll("button").forEach((b) => (b.onclick = () => { S.server = b.dataset.n; renderServers(); }));
  const s = servers[S.server];
  let cmd = s ? (s.start || "No start command: RigBench tests whatever is already serving on port " + s.port + ".") : "";
  if (s && s.start) {
    const m = S.lib.find((x) => x.id === S.model);
    cmd = cmd.replaceAll("{port}", s.port);
    if (!m && cmd.includes("{model}")) cmd = "Pick a model above. " + cmd;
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
  if (!S.server) return toast("No program to start: look for programs on the Server page.", true);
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
  w.push(["new", "Another computer"]);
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
  const isNew = w === "new";
  $("dlg-machine").hidden = !isNew;
  $("dlg-browser").hidden = $("dlg-name-field").hidden = $("dlg-ok").hidden = isNew;
  if (isNew) { $("m-info").textContent = ""; $("m-host").focus(); return; }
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
$("m-connect").onclick = async () => {
  const host = $("m-host").value.trim(), user = $("m-user").value.trim(), pw = $("m-pass").value;
  if (!host) return toast("Enter the computer's address.", true);
  $("m-info").textContent = "Connecting";
  try {
    const r = await api("/api/machine/add", { name: host, ssh: { host, user, auth: pw ? "password" : "default" }, password: pw, remember: true });
    await loadState();
    $("m-pass").value = "";
    dlgWhere(r.where);
  } catch (e) { $("m-info").textContent = e.message; }
};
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
      <td class="acts"><a class="btn small" target="_blank" data-title="${h(r.label)}" href="${u}report.html">Report</a><a class="btn ghost small" target="_blank" data-title="${h(r.label)} summary" href="${u}README.md">Summary</a>
      <button class="btn ghost small" data-reveal="${h(r.name)}">${S.platform === "darwin" ? "Show in Finder" : "Show files"}</button></td></tr>`;
  }).join("") + "</tbody>";
  t.querySelectorAll("[data-reveal]").forEach((b) => (b.onclick = () => api("/api/reveal", { name: b.dataset.reveal }).catch((e) => toast(e.message, true))));
  t.querySelectorAll("[data-run]").forEach((c) => (c.onchange = () => { c.checked ? S.selRuns.add(c.dataset.run) : S.selRuns.delete(c.dataset.run); renderRuns(); }));
  $("compare").disabled = S.selRuns.size < 2;
}
$("compare").onclick = async () => {
  try { const r = await api("/api/compare", { names: [...S.selRuns] }); openWin(r.url, "Comparison"); } catch (e) { toast(e.message, true); }
};

// ------------------------------------------------------------------ server page: connect, sign-in, programs
const AUTH = [["password", "Password"], ["key", "Key file"], ["default", "This computer's SSH settings"]];
function blankForm(previous) {
  const p = previous ? S.cfg.profiles[previous] : null, ssh = (p && p.ssh) || {};
  return { previous: previous || null, host: ssh.host || "", user: ssh.user || "", port: ssh.port || 22,
    auth: ssh.auth || (ssh.identity ? "key" : "password"), identity: ssh.identity || "", password: "", passphrase: "",
    remember: true, useKey: true, info: null, busy: false, error: null, name: previous || "", store: p ? p.model_store : "" };
}
function formSsh(f) { return { host: f.host.trim(), user: f.user.trim(), port: +f.port || 22, auth: f.auth, identity: f.identity.trim() }; }
function signinLabel(ssh) {
  if (!ssh) return "This computer";
  const a = ssh.auth || (ssh.identity ? "key" : "default");
  if (a === "password") return "Password" + (S.vault ? ` (in ${S.vault} if you chose to remember it)` : "");
  if (a === "key") return `Key file ${ssh.identity || ""}`;
  return "This computer's SSH settings";
}
function renderServer() {
  const has = Object.keys(S.cfg.profiles).length > 0;
  if (!has && !S.form) S.form = blankForm(null);
  $("add-server").hidden = !has || (S.form && !S.form.previous);
  if (S.form) return renderConnect();
  const p = prof(), ssh = p.ssh;
  $("server-title").textContent = S.profile;
  $("server-lede").textContent = p.description || "";
  const servers = Object.entries(p.servers || {});
  $("server-body").innerHTML = `
  <section class="card">
    <div class="card-top"><h2>Connection</h2><span id="conn-state" class="state"><i class="dot"></i>Checking</span></div>
    <dl class="facts"><dt>Address</dt><dd>${ssh ? h(`${ssh.user ? ssh.user + "@" : ""}${ssh.host}${ssh.port && ssh.port != 22 ? ":" + ssh.port : ""}`) : "This computer"}</dd>
    <dt>Signs in with</dt><dd>${h(signinLabel(ssh))}</dd>${p.description ? `<dt>Hardware</dt><dd>${h(p.description)}</dd>` : ""}</dl>
    <div class="row-actions"><button class="btn ghost small" id="srv-change">Change address or sign-in</button>
    <button class="btn ghost small" id="srv-recheck">Look for programs again</button>
    <button class="btn ghost small danger" id="srv-remove">Remove this server</button></div>
  </section>
  <section class="card">
    <h2>Where copied models go</h2>
    <p class="hint">A model that is not on the server yet is copied into this folder on the server before it is tested. Put it on the fast M.2 drive.</p>
    <div class="inline"><input type="text" id="store" value="${h(p.model_store || "~/models")}" aria-label="Folder on the server"><button class="btn ghost" id="store-save">Save</button></div>
  </section>
  <section class="card">
    <h2>Programs that run models</h2>
    <p class="hint">RigBench starts one of these with the model you pick, then tests it.</p>
    <div class="progs">${servers.map(([n, s], i) => `<div class="prog">
      <div class="prog-top"><div><b>${h(n)}</b><span class="sub">${s.start ? "Started by RigBench" : "You start it yourself"}, port ${h(s.port)}</span></div>
      <button class="btn ghost small" data-edit="${i}">Edit</button></div>
      <div class="prog-edit" id="pe-${i}" hidden>
        <label>Start command<textarea data-pe="start" spellcheck="false">${h(s.start || "")}</textarea></label>
        <p class="hint"><code>{model}</code> becomes the model's path on the server and <code>{port}</code> the port.</p>
        <div class="form-grid"><label>Stop command<input type="text" data-pe="stop" value="${h(s.stop || "")}"></label>
        <label>Port<input type="number" data-pe="port" value="${h(s.port)}"></label></div>
        <div class="row-actions"><button class="btn small" data-psave="${i}">Save</button><button class="btn ghost small danger" data-pdel="${i}">Remove</button></div>
      </div></div>`).join("") || `<p class="muted">None yet. Press <b>Look for programs again</b> after installing vLLM, llama.cpp or Strata on the server, or add one below.</p>`}</div>
    <details class="more"><summary>Add a program yourself</summary>
      <div class="form-grid"><label>Name<input type="text" id="np-name" placeholder="e.g. SGLang"></label><label>Port<input type="number" id="np-port" value="8000"></label></div>
      <label class="field">Start command<textarea id="np-start" spellcheck="false" placeholder="python -m sglang.launch_server --model-path {model} --port {port} --tp 2"></textarea></label>
      <label class="field">Stop command<input type="text" id="np-stop" placeholder="pkill -f '[s]glang.launch_server'"></label>
      <p><button class="btn small" id="np-add">Add the program</button></p>
    </details>
  </section>
  <details class="more raw"><summary>Edit the settings file (advanced)</summary>
    <p class="hint">${h(S.cfgPath)}</p><textarea id="cfg-raw" spellcheck="false">${h(JSON.stringify(S.cfg, null, 2))}</textarea>
    <button class="btn ghost" id="save-raw">Save the file</button></details>`;
  connState();
  $("srv-change").onclick = () => { S.form = blankForm(S.profile); renderServer(); };
  $("srv-recheck").onclick = recheck;
  $("srv-remove").onclick = async () => {
    if (!confirm(`Remove ${S.profile} from RigBench? Nothing on the server changes, and saved results stay.`)) return;
    try { await api("/api/profile/remove", { profile: S.profile }); S.profile = null; toast("Removed."); await loadState(); render(); pollGpus(); } catch (e) { toast(e.message, true); }
  };
  $("store-save").onclick = async () => { prof().model_store = $("store").value.trim() || "~/models"; await saveConfig(S.cfg); };
  document.querySelectorAll("[data-edit]").forEach((b) => (b.onclick = () => { const e = $("pe-" + b.dataset.edit); e.hidden = !e.hidden; }));
  document.querySelectorAll("[data-psave]").forEach((b) => (b.onclick = async () => {
    const i = +b.dataset.psave, [n, s] = servers[i], box = $("pe-" + i), g = (k) => box.querySelector(`[data-pe="${k}"]`).value.trim();
    prof().servers[n] = { ...s, start: g("start") || null, stop: g("stop") || null, port: +g("port") || s.port };
    await saveConfig(S.cfg); renderServer();
  }));
  document.querySelectorAll("[data-pdel]").forEach((b) => (b.onclick = async () => {
    const [n] = servers[+b.dataset.pdel];
    if (!confirm(`Remove ${n} from this list? Nothing is uninstalled.`)) return;
    delete prof().servers[n]; await saveConfig(S.cfg); renderServer();
  }));
  $("np-add").onclick = async () => {
    const n = $("np-name").value.trim();
    if (!n) return toast("Give the program a name.", true);
    prof().servers[n] = { engine: "other", port: +$("np-port").value || 8000, start: $("np-start").value.trim() || null, stop: $("np-stop").value.trim() || null };
    await saveConfig(S.cfg); renderServer();
  };
  $("save-raw").onclick = async () => {
    try { await api("/api/config", { text: $("cfg-raw").value }); toast("Saved."); await loadState(); render(); } catch (e) { toast(e.message, true); }
  };
}
function connState() {
  const el = $("conn-state");
  if (!el || !S.gpuState) return;
  const ok = S.gpuState.ok;
  el.innerHTML = `<i class="dot ${ok ? "ok" : "bad"}"></i>${ok ? "Connected" : "Cannot connect"}`;
  if (!ok && S.gpuState.error) el.title = S.gpuState.error;
}
async function recheck(e) {
  const btn = e && e.target; if (btn) { btn.disabled = true; btn.textContent = "Looking"; }
  try {
    const ssh = prof().ssh;
    const info = await api("/api/connect/test", { ssh: ssh || {} });
    if (!info.ok) throw new Error(info.message);
    await api("/api/connect/save", { name: S.profile, previous: S.profile, ssh, info });
    toast("Updated."); await loadState(); render();
  } catch (err) { toast(err.message, true); if (btn) { btn.disabled = false; btn.textContent = "Look for programs again"; } }
}
function renderConnect() {
  const f = S.form, editing = !!f.previous;
  $("server-title").textContent = editing ? `Change how RigBench reaches ${f.previous}` : Object.keys(S.cfg.profiles).length ? "Add a server" : "Connect your server";
  $("server-lede").textContent = "RigBench signs in to the server over SSH, the same way Terminal's ssh command does. Your password or key never leaves this computer.";
  const info = f.info;
  const auth = f.auth;
  let signin = "";
  if (auth === "password") signin = `<div class="form-grid"><label>Password<input type="password" id="f-password" autocomplete="off" value="${h(f.password)}"></label></div>` +
    (S.vault ? `<label class="switch"><input type="checkbox" id="f-remember" ${f.remember ? "checked" : ""}><span></span>Remember the password in ${h(S.vault)}</label>` :
      `<p class="hint">RigBench keeps the password only while it is open.</p>`);
  if (auth === "key") signin = `<div class="form-grid"><label>Key file<span class="inline"><input type="text" id="f-identity" value="${h(f.identity)}" placeholder="~/.ssh/id_ed25519">${S.desktop ? `<button type="button" class="btn ghost small" id="f-choose">Choose</button>` : ""}</span></label>
    <label>Passphrase, if the key has one<input type="password" id="f-passphrase" autocomplete="off" value="${h(f.passphrase)}"></label></div>` +
    (S.vault ? `<label class="switch"><input type="checkbox" id="f-remember" ${f.remember ? "checked" : ""}><span></span>Remember the passphrase in ${h(S.vault)}</label>` : "");
  if (auth === "default") signin = `<p class="hint">Uses your keys in ~/.ssh and your ~/.ssh/config. Choose this if <code>ssh</code> in Terminal already signs in without a password.</p>`;
  let result = "";
  if (f.busy) result = `<div class="note"><i class="dot busy"></i>${h(f.busy)}</div>`;
  else if (f.error) result = `<div class="note bad"><b>${h(f.error.message)}</b>${f.error.detail ? `<details><summary>Details</summary><pre class="log">${h(f.error.detail)}</pre></details>` : ""}</div>`;
  $("server-body").innerHTML = `
  <section class="card">
    <h2>Server</h2>
    <div class="form-grid"><label>Address<input type="text" id="f-host" value="${h(f.host)}" placeholder="192.168.1.50 or rb-home.local" autocapitalize="off" spellcheck="false"></label>
    <label>User name<input type="text" id="f-user" value="${h(f.user)}" placeholder="your login on the server" autocapitalize="off" spellcheck="false"></label></div>
    <label class="field">Sign in with<div class="seg" id="f-auth">${AUTH.map(([k, t]) => `<button type="button" role="radio" aria-checked="${k === auth}" data-a="${k}">${t}</button>`).join("")}</div></label>
    ${signin}
    <details class="more"><summary>More options</summary><div class="form-grid"><label>SSH port<input type="number" id="f-port" value="${h(f.port)}"></label></div></details>
    <div class="row-actions"><button class="btn" id="f-connect" ${f.busy ? "disabled" : ""}>Connect</button>
    ${Object.keys(S.cfg.profiles).length ? `<button class="btn ghost" id="f-cancel">Cancel</button>` : ""}</div>
    ${result}
  </section>` + (info ? foundCard(info) : "");
  const keep = () => {
    for (const k of ["host", "user", "port", "password", "identity", "passphrase"]) { const e = $("f-" + k); if (e) f[k] = e.value; }
    const r = $("f-remember"); if (r) f.remember = r.checked;
    const u = $("f-usekey"); if (u) f.useKey = u.checked;
    const n = $("f-name"); if (n) f.name = n.value;
    const st = $("f-store"); if (st) f.store = st.value;
  };
  $("f-auth").querySelectorAll("button").forEach((b) => (b.onclick = () => { keep(); f.auth = b.dataset.a; f.info = null; f.error = null; renderConnect(); }));
  if ($("f-choose")) $("f-choose").onclick = async () => { keep(); const p = await desk().choose_file(f.identity); if (p) { f.identity = p; renderConnect(); } };
  if ($("f-cancel")) $("f-cancel").onclick = () => { S.form = null; renderServer(); };
  $("f-connect").onclick = async () => {
    keep();
    if (!f.host.trim()) return toast("Enter the server's address.", true);
    if (f.auth === "password" && !f.password) return toast("Enter the password.", true);
    f.busy = "Connecting"; f.error = null; f.info = null; renderConnect();
    try {
      const info = await api("/api/connect/test", { ssh: formSsh(f), password: f.password, passphrase: f.passphrase, remember: f.remember });
      f.busy = null;
      if (info.ok) { f.info = info; if (!f.name) f.name = info.hostname || f.host; if (!f.store) f.store = info.store; }
      else f.error = info;
    } catch (e) { f.busy = null; f.error = { message: e.message }; }
    renderConnect();
  };
  if ($("f-save")) $("f-save").onclick = async () => {
    keep();
    f.busy = "Saving"; renderConnect();
    try {
      let ssh = formSsh(f);
      if (f.auth === "password" && f.useKey) {
        f.busy = "Setting up key sign-in"; renderConnect();
        const r = await api("/api/connect/key", { ssh, password: f.password });
        ssh = r.ssh;
        if (!r.info.ok) throw new Error(r.info.message);
      }
      const r = await api("/api/connect/save", { name: f.name.trim(), previous: f.previous, ssh, info: f.info, store: f.store.trim() });
      S.form = null; S.profile = r.profile; localStorage.rbProfile = r.profile;
      await loadState(); render(); pollGpus(); loadLibrary(true);
      toast(f.previous ? "Saved." : "Server added. Next, link the folders that hold your models.");
      if (!f.previous) location.hash = "#models";
    } catch (e) { f.busy = null; f.error = { message: e.message }; renderConnect(); }
  };
}
function foundCard(info) {
  const f = S.form;
  const gpus = info.gpus.map((g) => `<li><b>GPU ${g.index}</b> ${h(g.name.replace(/NVIDIA |GeForce /g, ""))}${g.memory_gb ? `, ${g.memory_gb} GB` : ""}${g.pcie ? `, ${h(g.pcie)}` : ""}</li>`).join("");
  const progs = Object.entries(info.programs).map(([k, v]) => `<li>${v ? `<span class="chip ok">Found</span> ${h(k)} <span class="sub">${h(v)}</span>` : `<span class="chip">Not found</span> ${h(k)}`}</li>`).join("");
  const drives = (info.disks || []).slice(0, 4).map((d) => `${h(d.mount)}${d.nvme ? " (NVMe)" : ""}: ${d.free_gb.toLocaleString()} GB free`).join(", ");
  return `<section class="card found">
    <h2>Connected to ${h(info.hostname || f.host)}</h2>
    <p class="muted">${h([info.os, info.cpu, info.ram_gb ? info.ram_gb + " GB memory" : ""].filter(Boolean).join(". "))}</p>
    <div class="cols"><div><h3>Graphics cards</h3><ul class="plain">${gpus || "<li>No NVIDIA card answered.</li>"}</ul></div>
    <div><h3>Programs that run models</h3><ul class="plain">${progs}</ul></div></div>
    <div class="form-grid"><label>Name for this server<input type="text" id="f-name" value="${h(f.name)}"></label>
    ${f.previous ? "" : `<label>Where copied models go<input type="text" id="f-store" value="${h(f.store)}"></label>`}</div>
    ${f.previous ? "" : `<p class="hint">Drives: ${drives || "not read"}.</p>`}
    ${f.auth === "password" ? `<label class="switch"><input type="checkbox" id="f-usekey" ${f.useKey ? "checked" : ""}><span></span>Sign in with a key from now on (recommended)</label>
      <p class="hint">RigBench makes a key for this computer and adds it to the server with your password, once. After that no password is needed or kept.</p>` : ""}
    <div class="row-actions"><button class="btn" id="f-save">${f.previous ? "Save changes" : "Add this server"}</button></div>
  </section>`;
}
$("add-server").onclick = () => { S.form = blankForm(null); renderServer(); };
async function saveConfig(cfg) {
  try { await api("/api/config", { config: cfg }); toast("Saved."); await loadState(); pollGpus(); return true; } catch (e) { toast(e.message, true); return false; }
}

// ------------------------------------------------------------------ desktop window helpers
const desk = () => window.pywebview && window.pywebview.api;
function openWin(path, title) { if (desk()) desk().open_window(path, title || "RigBench"); else window.open(path, "_blank"); }
document.addEventListener("click", (e) => {
  const a = e.target.closest("a[target=_blank]");
  if (a && desk() && (a.getAttribute("href") || "").startsWith("/")) { e.preventDefault(); openWin(a.getAttribute("href"), a.dataset.title); }
});

// ------------------------------------------------------------------ start
$("profile").onchange = async () => {
  S.profile = $("profile").value; localStorage.rbProfile = S.profile;
  S.onServer = {}; S.checked = false; S.model = ""; S.form = null; S.gpuState = null;
  const servers = Object.keys(prof().servers || {}); S.server = servers[0] || null;
  render(); pollGpus(); loadLibrary(true);
};
window.addEventListener("hashchange", route);
(async function init() {
  try { await loadState(); } catch (e) { toast(e.message, true); return; }
  if (!S.profile) location.hash = "#server";
  route(); pollGpus(); pollJob(); if (S.profile) loadLibrary(true);
})();

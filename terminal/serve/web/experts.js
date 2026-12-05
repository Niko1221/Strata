// #5723 + Live VRAM vs. RAM Residency View (GET api/expert-heat, serve/expert_heat.py).
// When the engine provides a live residency snapshot (`live`), rows are layers and columns are experts painted
// GREEN for VRAM-resident experts and RED/AMBER for RAM-offloaded experts (brightness tracks live heat/rank),
// with a per-layer residency & blob-size bar chart and dummy-profile alert. Falls back cleanly to rank-only mode
// for older engines without `--expert-residency-snapshot`.
"use strict";
(function (root) {
  const POLL_MS = 30000, LIVE_POLL_MS = 4000, ROW_PX = 8;
  let deps = {headers: () => ({})}, timer = null, heat = null, view = null, mode = "live", active = false, pollGen = 0;

  function init(d) { deps = {...deps, ...d}; }
  async function fetchHeat() {
    const r = await fetch("api/expert-heat", {headers: deps.headers()});
    if (r.status === 404) return null;
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    return r.json();
  }
  async function probe() {
    try { const h = await fetchHeat(); return !!(h && h.configured); } catch (e) { return false; }
  }
  // 1.0 for the first ranked pair down to 0.08 for the last; 0 for a pair the file does not rank
  function shade(rank, ranked) {
    if (!(rank >= 0) || !(ranked > 0)) return 0;
    return 1 - 0.92 * (ranked > 1 ? rank / (ranked - 1) : 0);
  }
  // Decode LSB-first bit `idx` from a hex-encoded byte array written by write_residency_snapshot().
  function bitAt(hex, idx) {
    if (!hex || idx < 0) return false;
    const byteIdx = idx >> 3;
    const pos = byteIdx * 2;
    if (pos + 2 > hex.length) return false;
    const byteVal = parseInt(hex.slice(pos, pos + 2), 16);
    if (Number.isNaN(byteVal)) return false;
    return ((byteVal >> (idx & 7)) & 1) === 1;
  }
  // Decode uint8 quantized live heat (0..255) for pair `idx` from hex string.
  function heatU8At(hex, idx) {
    if (!hex || idx < 0) return 0;
    const pos = idx * 2;
    if (pos + 2 > hex.length) return 0;
    const v = parseInt(hex.slice(pos, pos + 2), 16);
    return Number.isNaN(v) ? 0 : v;
  }
  function cellAt(x, y, w, h, layers, experts) {
    if (x < 0 || y < 0 || x >= w || y >= h) return null;
    return {layer: Math.min(layers - 1, Math.floor(y / (h / layers))), expert: Math.min(experts - 1, Math.floor(x / (w / experts)))};
  }
  function savedLine(h, timeStr) {
    const every = h.every_min;
    if (h.live && h.live.updated_at != null && h.saved_at == null) {
      const at = timeStr(h.live.updated_at * 1000);
      return `Live engine residency updated at ${at} (${h.live.reason || "live"}).`;
    }
    if (h.saved_at == null) return every > 0 ? `It saves every ${every} minutes and when it stops.` : "";
    const at = timeStr(h.saved_at * 1000);
    return every > 0 ? `Saved by the engine at ${at}. It saves every ${every} minutes and when it stops.` : `Saved by the engine at ${at}.`;
  }
  function tipFor(h, cell) {
    if (!cell) return "";
    const idx = cell.layer * h.experts + cell.expert;
    const r = h.rank ? h.rank[idx] : -1;
    if (!h.live) {
      return r >= 0 ? `Layer ${cell.layer}, expert ${cell.expert}: rank ${r + 1} of ${h.ranked}` : "";
    }
    const inVram = bitAt(h.live.resident_bits_hex, idx);
    const parts = [`Layer ${cell.layer}, expert ${cell.expert}: ${inVram ? "VRAM (resident)" : "RAM (offloaded)"}`];
    const lb = h.live.layer_bytes && h.live.layer_bytes[cell.layer];
    if (lb > 0) parts.push(`${(lb / (1024 * 1024)).toFixed(2)} MiB`);
    if (r >= 0 && h.ranked > 0) parts.push(`rank ${r + 1} of ${h.ranked}`);
    const hu = heatU8At(h.live.heat_u8_hex, idx);
    if (hu > 0) parts.push(`live heat ${Math.round((hu / 255) * 100)}%`);
    return parts.join(" · ");
  }
  function layerTipFor(live, layerIdx) {
    if (!live || layerIdx < 0 || layerIdx >= live.layers) return "";
    const res = (live.layer_resident && live.layer_resident[layerIdx]) || 0;
    const pct = live.experts > 0 ? (100 * res / live.experts).toFixed(1) : "0.0";
    const lb = live.layer_bytes && live.layer_bytes[layerIdx];
    const mib = lb > 0 ? ` · ${(lb / (1024 * 1024)).toFixed(2)} MiB/expert` : "";
    return `Layer ${String(layerIdx).padStart(2, "0")}: ${res}/${live.experts} in VRAM (${pct}%)${mib}`;
  }

  function renderKpis() {
    const kpiEl = view && view.querySelector("#experts-kpis");
    const alertEl = view && view.querySelector("#experts-alert");
    const modeWrap = view && view.querySelector("#experts-mode-wrap");
    const legEl = view && view.querySelector("#experts-legend");
    const capEl = view && view.querySelector("#experts-caption");
    const live = heat && heat.live;
    if (!kpiEl || !alertEl) return;
    if (!live) {
      kpiEl.hidden = true;
      alertEl.hidden = true;
      if (modeWrap) modeWrap.hidden = true;
      if (legEl) legEl.hidden = true;
      if (capEl) capEl.textContent = "Darker means the model used that expert more.";
      return;
    }
    const pct = live.total_pairs > 0 ? (100 * live.resident_count / live.total_pairs) : 0;
    const kpis = [
      {cls: "experts-kpi--vram", label: "VRAM Resident", val: `${live.resident_count.toLocaleString()} / ${live.total_pairs.toLocaleString()} (${pct.toFixed(1)}%)`},
      {cls: live.offloaded_count > 0 ? "experts-kpi--ram" : "", label: "RAM Offloaded", val: `${live.offloaded_count.toLocaleString()}${live.ram_mib != null ? ` (${live.ram_mib} MiB)` : ""}`},
      {cls: "", label: "Active KV Context", val: `${(live.kv_cells || 0).toLocaleString()} tok${live.kv_grow_on ? " · Elastic" : ""}`},
      {cls: "", label: "Adaptive Tier", val: live.adapt_active ? "ON" : "IDLE"},
    ];
    if (live.hit_rate != null) {
      const pcie = live.pcie_share ? ` (+${(live.pcie_share * 100).toFixed(1)}% PCIe)` : "";
      kpis.push({cls: "experts-kpi--vram", label: "Last Decode Hit Rate", val: `${(live.hit_rate * 100).toFixed(1)}%${pcie}`});
    }
    kpiEl.textContent = "";
    for (const k of kpis) {
      const box = document.createElement("div");
      box.className = `experts-kpi ${k.cls}`.trim();
      const lbl = document.createElement("span");
      lbl.className = "experts-kpi-label";
      lbl.textContent = k.label;
      const val = document.createElement("span");
      val.className = "experts-kpi-val";
      val.textContent = k.val;
      box.appendChild(lbl);
      box.appendChild(val);
      kpiEl.appendChild(box);
    }
    kpiEl.hidden = false;
    if (modeWrap) modeWrap.hidden = !heat.rank;
    const effectiveLive = mode === "live" || !heat.rank;
    if (legEl) legEl.hidden = !effectiveLive;
    if (capEl) {
      capEl.textContent = effectiveLive
        ? "Live hardware map: Green cells execute in GPU VRAM; Red/Amber cells stream from host RAM/PCIe. Hover any cell to inspect."
        : "Profile rank order: Darker means higher priority in the saved STRP profile.";
    }
    alertEl.hidden = false;
    if (live.is_dummy_profile) {
      alertEl.className = "experts-alert experts-alert--warn";
      alertEl.textContent = "Uncalibrated identity STRP profile detected ((0,0)..(L-1,E-1)): eviction will drop top layers first instead of cold experts. Run terminal/tools/make_profile.py with --dump-routing (or enable --expert-profile-save) to calibrate a real profile.";
    } else if (live.offloaded_count === 0) {
      alertEl.className = "experts-alert experts-alert--ok";
      alertEl.textContent = "100% of MoE experts are currently resident in GPU VRAM (zero-doorbell path active; zero PCIe/CPU expert misses).";
    } else {
      let minLayer = 0, minPct = 101;
      if (live.layer_resident && live.experts > 0) {
        for (let l = 0; l < live.layer_resident.length; l++) {
          const lp = 100 * live.layer_resident[l] / live.experts;
          if (lp < minPct) { minPct = lp; minLayer = l; }
        }
      }
      alertEl.className = "experts-alert experts-alert--info";
      const lowTxt = minPct <= 100 ? ` (lowest VRAM residency: L${String(minLayer).padStart(2, "0")} at ${minPct.toFixed(1)}%)` : "";
      alertEl.textContent = `${live.offloaded_count.toLocaleString()} experts currently offloaded to RAM${lowTxt}. ${live.adapt_active ? "Adaptive promotion is active for hot misses." : "Static profile placement active."}`;
    }
  }

  function drawLayerBars() {
    const wrap = view && view.querySelector("#experts-layers-wrap");
    const canvas = view && view.querySelector("#experts-layers");
    const live = heat && heat.live;
    if (!wrap || !canvas || !live || !live.layer_resident || !live.layer_resident.length) {
      if (wrap) wrap.hidden = true;
      return;
    }
    wrap.hidden = false;
    const w = Math.max(200, wrap.clientWidth || 400), h = 56, dpr = root.devicePixelRatio || 1;
    canvas.style.width = `${w}px`; canvas.style.height = `${h}px`;
    canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    const n = live.layer_resident.length;
    const bw = w / n;
    for (let l = 0; l < n; l++) {
      const frac = live.experts > 0 ? Math.max(0, Math.min(1, live.layer_resident[l] / live.experts)) : 0;
      const x = l * bw;
      const barW = Math.max(1.5, bw - 1.5);
      const vramH = Math.round(frac * (h - 6));
      if (frac < 1) {
        ctx.fillStyle = "rgba(239, 68, 68, 0.38)";
        ctx.fillRect(x, 3, barW, (h - 6) - vramH);
      }
      ctx.fillStyle = "#10b981";
      ctx.fillRect(x, h - 3 - vramH, barW, vramH);
    }
  }

  function draw() {
    const canvas = view && view.querySelector("#experts-grid");
    const live = heat && heat.live;
    if (!canvas || !heat || (!heat.rank && !live)) { if (canvas) canvas.hidden = true; return; }
    canvas.hidden = false;
    const layers = heat.layers || live.layers, experts = heat.experts || live.experts;
    const w = Math.max(200, canvas.parentElement.clientWidth), h = layers * ROW_PX, dpr = root.devicePixelRatio || 1;
    canvas.style.width = `${w}px`; canvas.style.height = `${h}px`;
    canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    const cw = w / experts, ch = h / layers;
    const useLive = !!live && (mode === "live" || !heat.rank);
    if (useLive) {
      const hasHeat = !!(live.heat_u8_hex && live.heat_u8_hex.length >= layers * experts * 2);
      for (let l = 0; l < layers; l++) {
        for (let e = 0; e < experts; e++) {
          const idx = l * experts + e;
          const inVram = bitAt(live.resident_bits_hex, idx);
          let intensity = 0.55;
          if (hasHeat) {
            const hu = heatU8At(live.heat_u8_hex, idx);
            intensity = hu > 0 ? 0.35 + 0.65 * (hu / 255) : 0.28;
          } else if (heat.rank && heat.ranked > 0) {
            intensity = 0.25 + 0.75 * shade(heat.rank[idx], heat.ranked);
          }
          ctx.fillStyle = inVram ? "#10b981" : "#ef4444";
          ctx.globalAlpha = intensity;
          ctx.fillRect(e * cw, l * ch, Math.max(1, cw), Math.max(1, ch - 1));
        }
      }
      ctx.globalAlpha = 1;
      return;
    }
    const color = getComputedStyle(document.documentElement).getPropertyValue("--st-accent").trim() || "#4f6bed";
    ctx.fillStyle = color;
    for (let l = 0; l < layers; l++) {
      for (let e = 0; e < experts; e++) {
        const a = shade(heat.rank[l * experts + e], heat.ranked);
        if (!a) continue;
        ctx.globalAlpha = a;
        ctx.fillRect(e * cw, l * ch, Math.max(1, cw), Math.max(1, ch - 1));
      }
    }
    ctx.globalAlpha = 1;
  }

  function render() {
    if (!view) return;
    view.querySelector("#experts-saved").textContent = heat ? savedLine(heat, deps.timeStr || ((t) => new Date(t).toLocaleTimeString())) : "";
    view.querySelector("#experts-error").textContent = heat && heat.error ? heat.error : "";
    renderKpis();
    draw();
    drawLayerBars();
  }
  async function refresh(gen) {
    if (!active || !view || gen !== pollGen) return;
    let nextHeat;
    try { nextHeat = await fetchHeat(); } catch (e) { nextHeat = {error: String(e.message || e)}; }
    if (!active || !view || gen !== pollGen) return;
    heat = nextHeat;
    render();
    schedulePoll(gen);
  }
  function schedulePoll(gen) {
    if (!active || !view || gen !== pollGen) return;
    if (timer) clearTimeout(timer);
    const ms = heat && heat.live ? LIVE_POLL_MS : POLL_MS;
    timer = setTimeout(() => {
      if (!active || !view || gen !== pollGen) return;
      if (!document.hidden) refresh(gen); else schedulePoll(gen);
    }, ms);
  }
  function start(el) {
    view = el;
    if (!view.dataset.wired) {
      view.dataset.wired = "1";
      const canvas = view.querySelector("#experts-grid"), tip = view.querySelector("#experts-tip");
      canvas.addEventListener("mousemove", (ev) => {
        if (!heat || (!heat.rank && !heat.live)) return;
        const box = canvas.getBoundingClientRect();
        const useLiveTip = !!(heat.live && (mode === "live" || !heat.rank));
        const layers = useLiveTip ? heat.live.layers : (heat.layers || heat.live.layers);
        const experts = useLiveTip ? heat.live.experts : (heat.experts || heat.live.experts);
        tip.textContent = tipFor(heat, cellAt(ev.clientX - box.left, ev.clientY - box.top, box.width, box.height, layers, experts));
      });
      canvas.addEventListener("mouseleave", () => { tip.textContent = ""; });
      const lcan = view.querySelector("#experts-layers"), ltip = view.querySelector("#experts-layer-tip");
      if (lcan && ltip) {
        lcan.addEventListener("mousemove", (ev) => {
          if (!heat || !heat.live) return;
          const box = lcan.getBoundingClientRect();
          const idx = Math.max(0, Math.min(heat.live.layers - 1, Math.floor(((ev.clientX - box.left) / Math.max(1, box.width)) * heat.live.layers)));
          ltip.textContent = layerTipFor(heat.live, idx);
        });
        lcan.addEventListener("mouseleave", () => { ltip.textContent = ""; });
      }
      for (const b of view.querySelectorAll(".experts-mode-btn")) {
        b.addEventListener("click", () => {
          mode = b.dataset.mode || "live";
          for (const x of view.querySelectorAll(".experts-mode-btn")) x.classList.toggle("is-active", x === b);
          renderKpis();
          draw();
        });
      }
      root.addEventListener("resize", () => { if (active && view) { draw(); drawLayerBars(); } });
    }
    stop();
    active = true;
    const gen = ++pollGen;
    refresh(gen);
  }
  function stop() { active = false; ++pollGen; if (timer) clearTimeout(timer); timer = null; }

  const api = {init, probe, start, stop, shade, bitAt, heatU8At, cellAt, savedLine, tipFor, layerTipFor, POLL_MS, LIVE_POLL_MS};
  root.StrataExperts = api;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
})(typeof globalThis !== "undefined" ? globalThis : this);

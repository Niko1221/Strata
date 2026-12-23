// Monitor shows the engine's saved expert_profile_save ranks. Rows are layers, columns are
// experts. This is historical usage, not live token routing or current VRAM residency.
"use strict";
(function (root) {
  const POLL_MS = 30000, ROW_PX = 8;
  // Both sizes share one snapshot. Do no network or drawing work outside Monitor.
  let deps = null, view = null, canvas = null, compact = true, selected = null, heat = null;
  let timer = 0, pending = null, nextCheck = 0, visibleAt = 0, frame = 0, observer = null;
  let drawing = null, reveal = false;
  const get = id => view.querySelector("#" + id);

  function init(d) {
    if (deps && deps.model !== d.model) reset();
    deps = {headers: () => ({}), ...d};
  }
  // Accept unranked cells. Reject a broken profile before assigning canvas dimensions or using a partial grid.
  function profile(data) {
    if (data?.configured !== true) return {disabled:true, error:"There is no expert profile for this model."};
    const info = {
      configured:true,
      every_min:Number.isFinite(data.every_min) && data.every_min > 0 ? data.every_min : 0,
      saved_at:Number.isFinite(data.saved_at) && data.saved_at > 0 && data.saved_at * 1000 <= Date.now() + 300000 ? data.saved_at : null,
    };
    if (data.error) return {...info, error:"The saved profile is unavailable. Checking again shortly."};
    const {layers, experts, rank, ranked} = data;
    if (rank == null) return {...info, error:"Waiting for the first saved profile."};
    if (!Number.isInteger(layers) || layers < 1 || layers > 1024 ||
        !Number.isInteger(experts) || experts < 1 || experts > 8192 ||
        !Array.isArray(rank) || rank.length !== layers * experts || rank.length > 1048576 ||
        !Number.isInteger(ranked) || ranked < 0 || ranked > rank.length ||
        rank.some(r => r !== null && (!Number.isInteger(r) || r < -1 || r >= ranked))) {
      return {...info, error:"Cannot read the expert profile. Checking again shortly."};
    }
    if (!ranked || !rank.some(r => r != null && r >= 0)) return {...info, error:"No experts ranked yet."};
    return {...info, layers, experts, rank, ranked};
  }
  async function fetchHeat(signal) {
    const r = await fetch("api/expert-heat", {headers: deps.headers(), signal, cache:"no-store"});
    if (r.status === 401 || r.status === 403) return {disabled:true, error:"Check the API key under About to view expert activity."};
    if (r.status === 404) return profile(null);
    if (!r.ok) throw new Error();
    return profile(await r.json());
  }
  // 1.0 for the first ranked pair down to 0.08 for the last; 0 for a pair the file does not rank
  function shade(rank, ranked) {
    if (!Number.isInteger(rank) || rank < 0 || !(ranked > rank)) return 0;
    return 1 - 0.92 * (ranked > 1 ? rank / (ranked - 1) : 0);
  }
  // the (layer, expert) under a point of a grid w x h drawn for layers x experts
  function cellAt(x, y, w, h, layers, experts) {
    if (!(layers > 0 && experts > 0 && x >= 0 && y >= 0 && x < w && y < h)) return null;
    return {layer: Math.min(layers - 1, Math.floor(y / (h / layers))), expert: Math.min(experts - 1, Math.floor(x / (w / experts)))};
  }
  function savedLine(h, timeStr) {
    const every = h.every_min;
    const schedule = every > 0 ? `It saves every ${every === 1 ? "minute" : every + " minutes"} and when it stops.` : "";
    if (h.saved_at == null) return schedule;
    return `Saved by the engine at ${timeStr(h.saved_at * 1000)}. ${schedule}`.trim();
  }
  function tipFor(h, cell) {
    if (!cell) return "";
    const r = h.rank[cell.layer * h.experts + cell.expert];
    return shade(r, h.ranked) ? `Layer ${cell.layer}, expert ${cell.expert}: rank ${r + 1} of ${h.ranked}` : "";
  }

  // Never label a saved ranking as live activity. In particular a profile may predate the current run.
  function age(h) {
    if (!h.saved_at) return "Save time unavailable";
    const minutes = Math.floor((Date.now() - h.saved_at * 1000) / 60000);
    if (minutes < 1) return "Saved just now";
    if (minutes < 60) return `Saved ${minutes} min ago`;
    if (minutes < 1440) return `Saved ${Math.floor(minutes / 60)} hr ago`;
    const days = Math.floor(minutes / 1440);
    return `Saved ${days} day${days > 1 ? "s" : ""} ago`;
  }
  function returnFocus() {
    // When a poll removes the focused canvas, leave the keyboard at the active view's tab.
    document.querySelector('.st-tab[aria-selected="true"]')?.focus({preventScroll:true});
  }
  function hideGrid() {
    drawing = null;
    canvas.hidden = true;
    if (canvas.width) canvas.width = 0;
  }
  function draw() {
    if (!canvas) return;
    if (!heat?.rank) { hideGrid(); return; }
    const wrap = canvas.parentElement;
    const w = wrap.clientWidth;
    if (!w) return;
    const h = compact ? parseInt(getComputedStyle(wrap).getPropertyValue("--expert-preview-height"), 10) || 88 : heat.layers * ROW_PX;
    const dpr = Math.min(2, root.devicePixelRatio || 1);
    // Each pair gets a real backing pixel even on a narrow phone. Downsample once instead of overpainting
    // adjacent ranks. Bound the total pixel count on devices with a small canvas memory budget.
    const width = Math.max(heat.experts, Math.round(w * dpr));
    const height = Math.max(heat.layers, Math.min(Math.round(h * dpr), Math.floor(12000000 / width)));
    const color = getComputedStyle(document.documentElement).getPropertyValue("--st-accent").trim() || "#21865c";
    // Observing a freshly rendered wrapper can schedule a second frame at the same size.
    if (drawing?.rank === heat.rank && drawing.w === w && drawing.h === h && drawing.dpr === dpr && drawing.color === color) return;
    canvas.hidden = false;
    canvas.style.width = `${w}px`; canvas.style.height = `${h}px`;
    canvas.width = width; canvas.height = height;
    let ctx;
    try { ctx = canvas.getContext("2d"); } catch { /* Browser disallows canvas rendering. */ }
    if (!ctx) {
      hideGrid();
      get("monitor-experts-status").textContent = "This browser cannot display the activity grid.";
      get("open-experts").hidden = get("expert-detail").hidden = get("monitor-experts-grid").parentElement.hidden = true;
      get("open-experts").setAttribute("aria-expanded", "false");
      inspect(null);
      return;
    }
    drawing = {rank:heat.rank, w, h, dpr, color};
    ctx.fillStyle = color;
    const cw = width / heat.experts, ch = height / heat.layers;
    const gap = ch >= 4 ? Math.round(dpr) : 0;
    for (let l = 0; l < heat.layers; l++) {
      const y = Math.round(l * ch), cellHeight = Math.round((l + 1) * ch) - y - gap;
      for (let e = 0; e < heat.experts; e++) {
        const a = shade(heat.rank[l * heat.experts + e], heat.ranked);
        if (!a) continue;
        ctx.globalAlpha = a;
        const x = Math.round(e * cw);
        ctx.fillRect(x, y, Math.round((e + 1) * cw) - x, cellHeight);
      }
    }
    ctx.globalAlpha = 1;
  }
  function redraw() {
    if (!view || document.hidden || !heat?.rank || frame) return;
    frame = requestAnimationFrame(() => {
      frame = 0;
      draw();
      if (selected && document.activeElement === canvas) revealSelection();
    });
  }

  // Move just the marker while inspecting. The heat map stays on one canvas, even for thousands of pairs.
  function inspect(cell, hover = false) {
    if (!view) return;
    if (hover && cell?.layer === selected?.layer && cell?.expert === selected?.expert) return;
    const tip = get("experts-tip"), marker = view.querySelector(".expert-marker");
    if (compact || !heat?.rank || !cell || cell.layer >= heat.layers || cell.expert >= heat.experts) cell = null;
    selected = cell;
    marker.hidden = !cell;
    if (cell) {
      marker.style.left = `${100 * (cell.expert + 0.5) / heat.experts}%`;
      // The grid's parent may be a short scrolling window onto a much taller canvas.
      marker.style.top = (cell.layer + 0.5) * ROW_PX + "px";
    }
    const label = cell ? tipFor(heat, cell) || `Layer ${cell.layer}, expert ${cell.expert}: unranked` : "";
    tip.setAttribute("aria-live", hover ? "off" : "polite");
    if (tip.textContent !== label) tip.textContent = label;
  }
  function revealSelection() {
    const wrap = canvas.parentElement;
    const top = selected.layer * ROW_PX, bottom = top + ROW_PX;
    if (top < wrap.scrollTop) wrap.scrollTop = top;
    else if (bottom > wrap.scrollTop + wrap.clientHeight) wrap.scrollTop = bottom - wrap.clientHeight;
    // Scroll the label, not the marker. At the last column its outline extends past the canvas.
    get("experts-tip").scrollIntoView({block:"nearest", inline:"nearest"});
  }
  function wireGrid(canvas) {
    const marker = document.createElement("span");
    marker.className = "expert-marker";
    marker.hidden = true;
    canvas.after(marker);
    canvas.parentElement.tabIndex = -1;
    canvas.setAttribute("aria-keyshortcuts", "ArrowUp ArrowDown ArrowLeft ArrowRight Home End Control+Home Control+End Escape");
    canvas.setAttribute("aria-label", "Expert activity by layer. Arrow keys inspect a cell. Escape clears the selection or collapses the grid.");
    function point(ev, hover) {
      if (!heat?.rank) return;
      const box = canvas.getBoundingClientRect();
      inspect(cellAt(ev.clientX - box.left, ev.clientY - box.top, box.width, box.height, heat.layers, heat.experts), hover);
    }
    canvas.addEventListener("pointermove", e => { if (e.pointerType === "mouse") point(e, true); });
    canvas.addEventListener("pointerleave", e => {
      if (e.pointerType === "mouse" && document.activeElement !== canvas) inspect(null, true);
    });
    canvas.addEventListener("click", e => point(e, false));
    canvas.addEventListener("focus", () => {
      if (!selected && canvas.matches(":focus-visible")) inspect({layer:0, expert:0});
    });
    canvas.addEventListener("keydown", e => {
      if (!heat?.rank || e.altKey || e.metaKey || e.isComposing) return;
      let {layer, expert} = selected || {layer:0, expert:0};
      switch (e.key) {
        case "ArrowUp": layer = Math.max(0, layer - 1); break;
        case "ArrowDown": layer = Math.min(heat.layers - 1, layer + 1); break;
        case "ArrowLeft": expert = Math.max(0, expert - 1); break;
        case "ArrowRight": expert = Math.min(heat.experts - 1, expert + 1); break;
        case "Home": expert = 0; if (e.ctrlKey) layer = 0; break;
        case "End": expert = heat.experts - 1; if (e.ctrlKey) layer = heat.layers - 1; break;
        case "Escape":
          e.preventDefault();
          if (selected) inspect(null);
          else toggle();
          return;
        default: return;
      }
      e.preventDefault();
      inspect({layer, expert});
      revealSelection();
    });
  }

  function showCard() {
    // Tall grids should open at their heading rather than scrolling the user past the controls.
    const panel = view.closest(".view");
    view.scrollIntoView({block:panel && view.clientHeight > panel.clientHeight ? "start" : "nearest"});
  }
  function toggle() {
    if (!view || !heat?.rank) return;
    compact = !compact;
    render();
    if (!compact) canvas.parentElement.scrollTop = 0;
    (compact ? get("open-experts") : canvas).focus({preventScroll:true});
    showCard();
  }
  function render() {
    if (!view) return;
    const hadFocus = view.contains(document.activeElement);
    const ready = !!heat?.rank, full = ready && !compact;
    const button = get("open-experts"), preview = get("monitor-experts-grid");
    const next = full ? get("experts-grid") : preview;
    // Release the former backing store before allocating the other size.
    if (canvas && canvas !== next) hideGrid();
    canvas = next;
    view.hidden = !heat?.configured;
    get("monitor-experts-status").textContent = view.hidden ? "" :
      heat.error || `${heat.layers} layers × ${heat.experts} experts · ${age(heat)}`;
    button.hidden = !ready;
    button.setAttribute("aria-expanded", String(full));
    button.querySelector("span").textContent = full ? "Collapse" : "Expand";
    preview.parentElement.hidden = !ready || full;
    get("expert-detail").hidden = !full;
    const clock = deps?.timeStr || (t => new Date(t).toLocaleTimeString());
    get("experts-saved").textContent = full ? savedLine(heat, clock) : "";
    inspect(full ? selected : null);
    draw();
    if (hadFocus && button.hidden) returnFocus();
    if (reveal && heat) {
      reveal = false;
      if (!view.hidden) showCard();
    }
  }
  function schedule() {
    clearTimeout(timer);
    if (!view || document.hidden || !heat || heat.disabled || pending) return;
    timer = setTimeout(refresh, Math.max(0, nextCheck - Date.now()));
  }
  async function load(req) {
    const timeout = setTimeout(() => req.abort(), 10000);
    let next;
    try { next = await fetchHeat(req.signal); }
    catch {
      // A temporary network error clears the drawing without navigating away from an already open grid.
      next = {configured:!!heat?.configured, error:"Couldn’t load the expert profile. Checking again shortly."};
    } finally { clearTimeout(timeout); }
    if (pending?.req !== req) return !!heat?.configured;
    pending = null;
    nextCheck = Date.now() + POLL_MS;
    // A profile may be saved only once every few minutes. Preserve the backing store if only its age changed.
    if (next.rank && heat?.rank && next.layers === heat.layers && next.experts === heat.experts &&
        next.ranked === heat.ranked && next.rank.every((value,i) => value === heat.rank[i])) next.rank = heat.rank;
    heat = next;
    render();
    schedule();
    return !!next.configured;
  }
  function refresh(force = false) {
    if (!deps || !view || document.hidden) return;
    if (pending) return pending.promise;
    if (!force && Date.now() < nextCheck) {
      schedule();
      return Promise.resolve(!!heat?.configured);
    }
    clearTimeout(timer);
    const req = new AbortController();
    pending = {req, promise:load(req)};
    return pending.promise;
  }
  function pause() {
    clearTimeout(timer);
    if (frame) cancelAnimationFrame(frame);
    frame = 0;
    if (pending) { pending.req.abort(); pending = null; nextCheck = 0; }
  }
  function onVisibilityChange() {
    if (document.hidden) { pause(); return; }
    if (!view) return;
    render();
    const force = Date.now() >= visibleAt && !heat?.disabled;
    if (force) visibleAt = Date.now() + POLL_MS;
    refresh(force);
  }
  function start(el, expand = false) {
    if (!deps) return;
    if (!view) {
      view = el;
      if (!el.dataset.wired) {
        el.dataset.wired = "1";
        wireGrid(get("experts-grid"));
        get("open-experts").addEventListener("click", toggle);
        get("monitor-experts-grid").addEventListener("click", toggle);
      }
      if (root.ResizeObserver) {
        observer = new ResizeObserver(redraw);
        observer.observe(view);
      }
      root.addEventListener("resize", redraw);
      document.addEventListener("visibilitychange", onVisibilityChange);
    }
    if (expand) { compact = false; reveal = true; }
    render();
    refresh();
  }
  function stop() {
    if (!view) return;
    if (view.contains(document.activeElement)) returnFocus();
    pause();
    observer?.disconnect();
    root.removeEventListener("resize", redraw);
    document.removeEventListener("visibilitychange", onVisibilityChange);
    hideGrid();
    inspect(null);
    view.hidden = true;
    get("monitor-experts-status").textContent = get("experts-saved").textContent = "";
    get("expert-detail").hidden = get("open-experts").hidden = true;
    get("open-experts").setAttribute("aria-expanded", "false");
    view = canvas = observer = null;
    compact = true;
    reveal = false;
  }
  function reset() {
    stop();
    heat = selected = deps = null;
    nextCheck = visibleAt = 0;
  }

  const api = {init, start, stop, reset, redraw, shade, cellAt, savedLine, tipFor, POLL_MS};
  root.StrataExperts = api;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
})(typeof globalThis !== "undefined" ? globalThis : this);

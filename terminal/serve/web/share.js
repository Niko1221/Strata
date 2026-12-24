// Monitor snapshots are painted from a small allowlist. Never serialize the page or the metrics response.
(() => {
  "use strict";
  const trigger = $("monitor-share");
  const valid = n => Number.isFinite(n) && n >= 0;
  const number = (v, places, unit = "") => valid(v) ? fmt(v, places) + unit : "–";

  function capture(m) {
    const age = Date.now() - metricsUpdatedAt;
    if (!m || metricsFailures || !metricsUpdatedAt || !valid(age) || age > 5000) return null;
    const {speed, prefill, speedLabel, prefillLabel} = monitorRates(m.live || {}, m.totals, m.requests?.[0]);
    const hw = m.hardware || {}, raw = m.history?.tok_s;
    const trace = Array.isArray(raw) ? raw.slice(-120).map(n => valid(n) ? n : null) : [];
    const metrics = [
      ["GPU load", number(hw.gpu_util <= 100 ? hw.gpu_util : null, 0, "%")],
      ["VRAM", number(valid(hw.gpu_mem_used) ? hw.gpu_mem_used / 1073741824 : null, 1, " GiB")],
      ["GPU temp", number(hw.gpu_temp, 0, " °C")],
      ["Power", number(hw.gpu_power, 0, " W")],
    ];
    if (!valid(speed) && !valid(prefill) && !trace.some(valid) && metrics.every(([, v]) => v === "–")) return null;
    const id = m.engine?.model;
    // The model field may itself contain a filesystem path, remote endpoint or credential.
    const model = typeof id === "string" && /^[A-Za-z0-9][A-Za-z0-9._ +()-]{0,47}$/.test(id) &&
      !/(?:sk-|api[_ -]?key|token|password|bearer |secret|localhost|\d+\.\d+\.\d+\.\d+)/i.test(id) ? id : "";
    return {model, trace, metrics, rates: [[speedLabel, number(speed, 1)], [prefillLabel, number(prefill, 0)]]};
  }

  function paint(canvas, sample, model) {
    const {rates, trace, metrics} = sample;
    const summary = ["Strata Monitor", model, ...rates.map(([k,v]) => k + " · " + (v === "–" ? v : v + " tok/s")),
      metrics.map(([k,v]) => k + " " + v).join("   ·   ")].filter(Boolean).join("\n");
    canvas.setAttribute("aria-label", summary);
    let c;
    try { c = canvas.getContext("2d"); } catch { return summary; }
    if (!c) return summary;
    const dark = document.documentElement.dataset.theme === "dark";
    const ink = dark ? "#f1f3f4" : "#1d2020", dim = dark ? "#b2b9bc" : "#565e63";
    const green = dark ? "#47d39b" : "#078456", rule = dark ? "#353939" : "#dee3e1";
    const font = getComputedStyle(canvas).fontFamily;
    c.setTransform(2, 0, 0, 2, 0, 0);
    c.direction = "ltr";
    function text(s, x, y, size, weight = 500, color = ink, max = 540, align = "left") {
      c.textAlign = align;
      c.font = weight + " " + size + "px " + font;
      c.fillStyle = color;
      c.fillText(s, x, y, max);
      return Math.min(max, c.measureText(s).width);
    }
    function line(x, y, w, h = 1) { c.fillStyle = rule; c.fillRect(x, y, w, h); }
    c.fillStyle = dark ? "#191c1e" : "#fbfcfb";
    c.fillRect(0, 0, 600, 400);
    c.lineCap = c.lineJoin = "round";
    for (let i = 0; i < 3; i++) {
      const mid = i === 1;
      c.beginPath(); c.lineWidth = 5; c.strokeStyle = mid ? "#10b981" : ink;
      c.moveTo(mid ? 32 : 36, 34 + i * 8); c.lineTo(mid ? 56 : 52, 34 + i * 8); c.stroke();
    }
    text("strata", 68, 51, 29, 740);
    text("Monitor", 570, 49, 21, 550, dim, 160, "right");
    if (model) text(model, 30, 87, 21, 570);
    else line(30, 78, 540);
    for (const [i, [label, value]] of rates.entries()) {
      const x = 30 + 285 * i;
      text(label, x, 127, 21, 500, dim, 252);
      const width = text(value, x - 1, 182, 50, 630, ink, 193);
      if (value !== "–") text("tok/s", x + width + 8, 181, 18, 500, dim);
    }
    const peak = Math.max(...trace.filter(valid), 1);
    line(30, 210, 540); line(30, 251, 540); line(30, 292, 540);
    const fill = c.createLinearGradient(0, 210, 0, 292);
    fill.addColorStop(0, dark ? "#47d39b38" : "#07845622"); fill.addColorStop(1, "#10b98100");
    // Split around unavailable readings. Genuine zeroes remain on the baseline.
    const xAt = i => trace.length === 1 ? 300 : 30 + 540 * i / (trace.length - 1);
    const yAt = i => 292 - 80 * trace[i] / peak;
    for (let i = 0; i < trace.length; i++) {
      if (trace[i] === null) continue;
      const start = i;
      c.beginPath(); c.moveTo(xAt(i), yAt(i));
      while (valid(trace[i + 1])) { i++; c.lineTo(xAt(i), yAt(i)); }
      c.strokeStyle = green; c.lineWidth = 2.8; c.stroke();
      c.lineTo(xAt(i), 292); c.lineTo(xAt(start), 292); c.closePath();
      c.fillStyle = fill; c.fill();
      if (i === start || i === trace.length - 1) {
        c.beginPath(); c.arc(xAt(i), yAt(i), 4, 0, Math.PI * 2); c.fillStyle = green; c.fill();
      }
    }
    text(trace.some(valid) ? "Recent decode speed" : "No decode samples", 30, 315, 18, 500, dim);
    for (const [i, [label, value]] of metrics.entries()) {
      const x = 30 + 142 * i;
      text(label, x, 354, 19, 500, dim);
      text(value, x, 382, 24, 580, ink, 125);
    }
    return summary;
  }

  function openPreview(sample) {
    const dialog = document.createElement("dialog");
    dialog.className = "snapshot";
    dialog.dir = "ltr";
    dialog.lang = "en";
    dialog.setAttribute("aria-labelledby", "snapshot-title");
    dialog.setAttribute("aria-describedby", "snapshot-note");
    dialog.innerHTML = '<div class="snapshot-head"><h2 id="snapshot-title">Share snapshot</h2>' +
      '<button class="st-btn st-btn--icon" aria-label="Close preview" autofocus><svg class="st-icon" viewBox="0 0 24 24" fill="none" aria-hidden="true"><path d="M6 6l12 12M18 6L6 18" stroke="currentColor" stroke-width="1.75" stroke-linecap="round"/></svg></button></div>' +
      '<canvas class="snapshot-card" width="1200" height="800" role="img"></canvas>' +
      '<label><input type="checkbox">Include model name</label>' +
      '<p id="snapshot-note">Readings are frozen. Chats, addresses and device names stay private.</p>' +
      '<div class="snapshot-actions">' +
      '<button class="st-btn st-btn--secondary" data-action="save">' + icon("download", "st-icon st-icon--sm") + 'Save PNG</button>' +
      '<button class="st-btn st-btn--secondary" data-action="text">' + icon("copy", "st-icon st-icon--sm") + 'Copy text</button>' +
      '<button class="st-btn st-btn--secondary" data-action="image">' + icon("image", "st-icon st-icon--sm") + 'Copy image</button>' +
      '<button class="st-btn st-btn--secondary" data-action="share" hidden>Share…</button></div>' +
      '<textarea class="st-input" readonly hidden rows="4" aria-label="Snapshot text"></textarea>' +
      '<p role="status"></p>';
    const el = selector => dialog.querySelector(selector);
    const canvas = el("canvas"), include = el("input"), fallback = el("textarea");
    const save = el("[data-action=save]"), copy = el("[data-action=text]");
    const image = el("[data-action=image]"), share = el("[data-action=share]");
    const status = el("[role=status]");
    const say = (text, error = false) => { status.textContent = text; status.toggleAttribute("data-error", error); };
    const manual = () => {
      fallback.hidden = false;
      fallback.focus(); fallback.select();
      say("Select and copy the text above.");
    };
    let revision = 0;
    // Keep focus on the initiating button while a browser permission prompt or share sheet is open.
    // A native disabled button can drop focus to the document body when the operation is asynchronous.
    const run = async (item, action, success) => {
      const rev = revision;
      if (item.hasAttribute("aria-busy")) return;
      item.setAttribute("aria-busy", "true");
      item.setAttribute("aria-disabled", "true");
      try { await action(); if (revision === rev) say(success); }
      catch (err) {
        if (revision !== rev) return;
        if (item === copy) manual();
        else if (item === share && err?.name === "AbortError") say("Sharing cancelled.");
        else say("Couldn’t " + (item === image ? "copy the image." : "share the image.") + " Try Save PNG instead.", true);
      } finally {
        item.removeAttribute("aria-busy");
        item.removeAttribute("aria-disabled");
      }
    };
    function update() {
      const rev = ++revision;
      fallback.hidden = true;
      say("");
      fallback.value = paint(canvas, sample, include.checked ? sample.model : "");
      copy.disabled = false;
      save.disabled = image.disabled = share.disabled = true;
      const ready = blob => {
        if (rev !== revision || !dialog.open) return;
        canvas.hidden = save.hidden = !blob;
        dialog.classList.toggle("snapshot-text", !blob);
        if (!blob) {
          image.hidden = share.hidden = true;
          fallback.hidden = false;
          say("Image unavailable. You can still copy the readings.");
          return;
        }
        // File sharing, clipboard images and PNG downloads are independent browser capabilities.
        const filename = "strata-monitor.png";
        let payload;
        try {
          if (navigator.share && navigator.canShare && window.File) {
            const files = [new File([blob], filename, {type:"image/png", lastModified:0})];
            if (navigator.canShare({files})) payload = {files};
          }
        } catch { /* Browser policy can block file sharing. */ }
        share.hidden = !payload;
        try {
          image.hidden = !(navigator.clipboard?.write && window.ClipboardItem && ClipboardItem.supports?.("image/png") !== false);
        } catch { image.hidden = true; }
        save.parentElement.toggleAttribute("data-odd", image.hidden !== share.hidden);
        const primary = !share.hidden ? share : !image.hidden ? image : save;
        for (const b of [save, image, share]) {
          b.classList.toggle("snapshot-primary", b === primary);
          b.disabled = false;
        }
        save.onclick = () => {
          try {
            const a = document.createElement("a");
            a.href = URL.createObjectURL(blob); a.download = filename;
            setTimeout(() => URL.revokeObjectURL(a.href), 30000);
            a.click();
            say("PNG download requested.");
          } catch { say("Couldn’t save the image. Try Copy text instead.", true); }
        };
        image.onclick = () => run(image, () => navigator.clipboard.write([new ClipboardItem({"image/png":blob})]), "Image copied.");
        share.onclick = () => run(share, () => navigator.share(payload), "Sent to the share sheet.");
      };
      // Encode before the click to retain transient activation on mobile share sheets.
      try { if (canvas.getContext("2d")) canvas.toBlob(ready); else ready(null); }
      catch { ready(null); }
    }
    include.parentElement.hidden = !sample.model;
    include.onchange = update;
    copy.onclick = () => run(copy, () => navigator.clipboard.writeText(fallback.value), "Text copied.");
    el(".snapshot-head button").onclick = () => dialog.close();
    dialog.onclick = e => {
      if (e.target !== dialog) return;
      const r = dialog.getBoundingClientRect();
      if (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom) dialog.close();
    };
    const monitor = $("view-monitor");
    const observer = new MutationObserver(() => {
      if (monitor.hidden) dialog.close();
      else if (dialog.open) update();
    });
    dialog.onclose = () => {
      observer.disconnect();
      revision++;
      dialog.remove();
      const target = trigger.disabled || monitor.hidden ? document.querySelector('.st-tab[aria-selected="true"]') : trigger;
      target?.focus({preventScroll:true});
    };
    document.body.append(dialog);
    try {
      dialog.showModal();
      update();
      observer.observe(monitor, {attributes:true, attributeFilter:["hidden"]});
      observer.observe(document.documentElement, {attributes:true, attributeFilter:["data-theme"]});
    } catch (e) { observer.disconnect(); dialog.remove(); throw e; }
  }

  trigger.onclick = () => {
    try {
      const sample = capture(lastMetrics);
      if (sample) openPreview(sample);
      else toast("warn", "No current readings", "Wait for Monitor to receive a fresh sample, then try again.");
    } catch {
      toast("error", "Couldn’t open snapshot", "Keep Monitor open and try again after the next update.");
    }
  };
})();

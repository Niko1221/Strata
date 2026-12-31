/**
 * Cleanroom MIT pre-download token/s speed and bottleneck estimator.
 *
 * Pure JS, zero external dependencies — shared by both the host server and web UI.
 * Produces honest estimated ranges from detected GPU memory bandwidth, active
 * parameter count, quant bits-per-weight, residency split, and speculative drafter.
 */

const GPU_BANDWIDTH_TABLE = [
  // Blackwell
  [/\brtx\s*5090\b/i, 1792],
  [/\brtx\s*5080\b/i, 960],
  [/\brtx\s*5070\s*ti\b/i, 896],
  [/\brtx\s*5070\b/i, 672],
  [/\brtx\s*5060\s*ti\b/i, 448],
  [/\brtx\s*5060\b/i, 448],
  [/\b(?:dgx\s*spark|gb10)\b/i, 273],
  // Ada
  [/\brtx\s*4090\b/i, 1008],
  [/\brtx\s*4080(?:\s*super)?\b/i, 717],
  [/\brtx\s*4070\s*ti\s*super\b/i, 672],
  [/\brtx\s*4070(?:\s*ti|\s*super)?\b/i, 504],
  [/\brtx\s*4060(?:\s*ti)?\b/i, 288],
  // Ampere
  [/\brtx\s*3090(?:\s*ti)?\b/i, 936],
  [/\brtx\s*3080\s*ti\b/i, 912],
  [/\brtx\s*3080\b/i, 760],
  [/\brtx\s*3070(?:\s*ti)?\b/i, 448],
  [/\brtx\s*3060(?:\s*ti)?\b/i, 360],
  // AMD
  [/\b(?:r9700|rx\s*9070(?:\s*xt)?)\b/i, 640],
  [/\brx\s*7900\s*xtx\b/i, 960],
  [/\brx\s*7900\s*xt\b/i, 800],
  [/\b(?:8060s|strix\s*halo)\b/i, 256],
  // Apple Silicon
  [/\bm[345]\s*ultra\b/i, 800],
  [/\bm[12]\s*ultra\b/i, 800],
  [/\bm[345]\s*max\b/i, 546],
  [/\bm[12]\s*max\b/i, 400],
  [/\bm[1-5]\s*pro\b/i, 273],
  [/\bapple\s*m[1-5]\b/i, 120],
  // Intel Arc
  [/\b(?:arc\s*(?:pro\s*)?b70|b580)\b/i, 456],
  [/\b(?:arc\s*)?a770\b/i, 560],
];

const BOTTLENECK_LABELS = Object.freeze({
  vram: 'VRAM',
  pcie: 'PCIe/RAM',
  cpu: 'CPU RAM',
  ssd: 'SSD spill',
  unified: 'Unified',
});

/**
 * Look up nominal memory bandwidth (GB/s) for a GPU name with safe VRAM-tier fallback.
 */
export function gpuBandwidthGbs(gpuName, vramGb = 0, unified = false, backend = '') {
  const name = String(gpuName ?? '');
  for (const [re, gbs] of GPU_BANDWIDTH_TABLE) {
    if (re.test(name)) return gbs;
  }
  if (unified) return 180;
  if (String(backend ?? '').toLowerCase() === 'cpu' || !(Number(vramGb) > 0)) return 48;
  const v = Number(vramGb) || 0;
  if (v >= 24) return 800;
  if (v >= 16) return 560;
  if (v >= 12) return 440;
  if (v >= 8) return 320;
  return 120;
}

/**
 * Parse realistic effective bits-per-weight from a quant or model name.
 */
export function parseQuantBits(quantOrModel) {
  const s = String(quantOrModel ?? '').toUpperCase();
  if (/IQ1_S/.test(s)) return 1.55;
  if (/IQ1_M/.test(s)) return 1.75;
  if (/IQ2_XXS/.test(s)) return 2.15;
  if (/IQ2_XS/.test(s)) return 2.35;
  if (/IQ2_S|IQ2_M/.test(s)) return 2.65;
  if (/Q2_K_XL|Q2_K|UD35/.test(s)) return 3.1;
  if (/IQ3_XXS/.test(s)) return 3.15;
  if (/IQ3_S/.test(s)) return 3.55;
  if (/Q3_K/.test(s)) return 3.6;
  if (/IQ4_XS|Q4_K|NVFP4|FP4/.test(s)) return 4.5;
  if (/Q5_K/.test(s)) return 5.6;
  if (/Q6_K/.test(s)) return 6.6;
  if (/Q8_0/.test(s)) return 8.5;
  if (/BF16|FP16/.test(s)) return 16.0;
  return 4.5;
}

function parseActiveParamsB(model) {
  const text = [model?.label, model?.family, model?.sourceFamily, model?.name, model?.model, model?.id]
    .filter(Boolean)
    .join(' ');

  const activeMatch = /\bA(\d+(?:\.\d+)?)B\b/i.exec(text);
  if (activeMatch) return Number(activeMatch[1]);

  if (/qwen4/i.test(text)) return 3.0;
  if (/qwen3\.?8|flash-next|\bqwen\b|\bcoder\b|\bunsloth\b|\bgyro\b|\bswift\b/i.test(text)) return 3.0;
  if (/qwen3\.?6|ornith/i.test(text)) return 3.0;
  if (/nemochonk/i.test(text)) return 7.0;
  if (/glimmer/i.test(text)) return 30.0;
  if (/hy4/i.test(text)) return 3.5;
  if (/dsv41|deepseek/i.test(text)) return 12.0;
  if (/ling/i.test(text)) return 3.2;
  if (/inkling/i.test(text)) return 3.0;
  if (Number(model?.experts_gb) > 0) return 3.0;

  const totalMatch = /(?:^|[\s_-])(\d+(?:\.\d+)?)B\b/i.exec(String(model?.params ?? text));
  const totalB = totalMatch ? Number(totalMatch[1]) : 14.0;
  const experts = Number(model?.experts ?? 0);
  return totalB * (experts > 0 ? 0.12 : 1.0);
}

function extractHardware(hardware) {
  if (!hardware || typeof hardware !== 'object') return null;

  // Full Hardware object from server/hardware.mjs
  if (hardware.memory && hardware.accelerator) {
    const primaryGpu = Array.isArray(hardware.gpus)
      ? (hardware.gpus.find(g => g && g.backend !== 'cpu' && !g.software) ?? hardware.gpus[0] ?? null)
      : null;
    const ramGb = Number(hardware.memory.totalGb ?? 0);
    const vramGb = Number(hardware.accelerator.usableVramGb ?? primaryGpu?.vramGb ?? 0);
    const unified = Boolean(hardware.accelerator.unified ?? primaryGpu?.unified);
    const backend = String(hardware.accelerator.backend ?? primaryGpu?.backend ?? '');
    const gpuName = String(primaryGpu?.name ?? hardware.accelerator.label ?? '');
    if (!(ramGb > 0) && !(vramGb > 0)) return null;
    return { ramGb, vramGb, unified, backend, gpuName };
  }

  // FitHardware object ({ ram_gb, vram_gb, shared, gpuName, backend })
  const ramGb = Number(hardware.ram_gb ?? 0);
  const vramGb = Number(hardware.vram_gb ?? 0);
  const unified = Boolean(hardware.shared);
  const backend = String(hardware.backend ?? '');
  const gpuName = String(hardware.gpuName ?? '');
  if (!(ramGb > 0) && !(vramGb > 0)) return null;
  return { ramGb, vramGb, unified, backend, gpuName };
}

function resolveDrafterMultipliers(model, options) {
  const drafter = String(options?.drafter ?? '').trim().toLowerCase();
  if (drafter === 'off' || drafter === 'none') return [1.0, 1.05];
  if (drafter === 'dflash2' || (model?.glimmer?.dflash && !drafter)) return [1.95, 2.35];
  if (drafter === 'mtp' || options?.hasDraft || model?.hasDraft || model?.qwen4?.mtp_default) return [1.45, 1.75];
  return [1.0, 1.05];
}

/**
 * Estimate chat/coding decode tok/s and prefill tok/s for a model on the detected hardware.
 * Returns null if hardware information is missing or invalid.
 */
export function estimateModelSpeed(model, hardware, options = {}) {
  const hw = extractHardware(hardware);
  if (!hw || !model || typeof model !== 'object') return null;

  const activeB = Math.max(0.5, parseActiveParamsB(model));
  const quantBits = parseQuantBits([model.quant, model.model, model.label, model.id].filter(Boolean).join(' '));
  const activeBytesGb = Math.max(0.25, (activeB * quantBits) / 8);

  const bwGbs = gpuBandwidthGbs(hw.gpuName, hw.vramGb, hw.unified, hw.backend);
  const totalNeedGb = Math.max(
    0.5,
    Number(options.fitNeededGb ?? model.memory_gb ?? model.fit_gb ?? model.diskGb ?? model.download_gb ?? activeBytesGb),
  );

  let vramFrac = 0;
  let ramFrac = 0;
  let ssdFrac = 0;
  if (options.fit && typeof options.fit === 'object') {
    const vf = Math.max(0, Number(options.fit.vramUseGb ?? 0));
    const rf = Math.max(0, Number(options.fit.ramUseGb ?? 0));
    const sf = Math.max(0, Number(options.fit.spillGb ?? 0));
    const sum = vf + rf + sf;
    if (sum > 0) {
      vramFrac = vf / sum;
      ramFrac = rf / sum;
      ssdFrac = sf / sum;
    }
  }
  if (vramFrac + ramFrac + ssdFrac === 0) {
    if (hw.unified) {
      const cap = Math.max(1, hw.ramGb * 0.85);
      ssdFrac = Math.max(0, totalNeedGb - cap) / totalNeedGb;
      vramFrac = 1 - ssdFrac;
    } else if (hw.vramGb <= 0) {
      const cap = Math.max(1, hw.ramGb * 0.8);
      ssdFrac = Math.max(0, totalNeedGb - cap) / totalNeedGb;
      ramFrac = 1 - ssdFrac;
    } else {
      const vramRoom = Math.max(0, hw.vramGb - 1.2);
      const ramRoom = Math.max(0, hw.ramGb * 0.75);
      const onGpu = Math.min(totalNeedGb, vramRoom);
      const onRam = Math.min(Math.max(0, totalNeedGb - onGpu), ramRoom);
      const onSsd = Math.max(0, totalNeedGb - onGpu - onRam);
      vramFrac = onGpu / totalNeedGb;
      ramFrac = onRam / totalNeedGb;
      ssdFrac = onSsd / totalNeedGb;
    }
  }

  // Weighted harmonic mean across residency tiers.
  const vramEff = Math.max(10, bwGbs * 0.72);
  const ramEff = hw.vramGb <= 0 && !hw.unified ? 48 : Math.max(16, Math.min(64, bwGbs * 0.18));
  const ssdEff = 3.5;
  const invBw = (vramFrac / vramEff) + (ramFrac / ramEff) + (ssdFrac / ssdEff);
  const effBwGbs = invBw > 0 ? 1 / invBw : vramEff;

  const [specChat, specCode] = resolveDrafterMultipliers(model, options);
  const baseTokS = effBwGbs / activeBytesGb;

  const cal = Number(options.calibratedFactor);
  const hasCal = Number.isFinite(cal) && cal > 0;
  const factor = hasCal ? cal : 1.0;

  const chatTokS = Math.max(1, Math.round(baseTokS * specChat * factor));
  const codingTokS = Math.max(chatTokS, Math.round(baseTokS * specCode * factor));
  const prefillTokS = Math.max(10, Math.round(baseTokS * (hw.vramGb > 0 ? 18 : 6) * factor));

  let bottleneck = 'vram';
  if (ssdFrac > 0.02) bottleneck = 'ssd';
  else if (hw.vramGb <= 0 && !hw.unified) bottleneck = 'cpu';
  else if (hw.unified) bottleneck = 'unified';
  else if (ramFrac > 0.08) bottleneck = 'pcie';

  const label = BOTTLENECK_LABELS[bottleneck];
  const confidence = hasCal ? 'measured' : 'estimated';
  const summary = `~${chatTokS}–${codingTokS} tok/s · ${label}`;

  return {
    chatTokS,
    codingTokS,
    prefillTokS,
    bottleneck,
    confidence,
    label,
    summary,
  };
}

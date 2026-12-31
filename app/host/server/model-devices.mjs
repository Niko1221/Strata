export function vendorName(value) {
  const name = typeof value === 'string' ? value.trim().toLowerCase() : undefined;
  switch (name) {
    case 'cuda': return 'nvidia';
    case 'hip': return 'amd';
    case 'metal': return 'apple';
    case 'sycl': return 'intel';
    default: return name;
  }
}

/** Match the compact card names persisted in gpu_cards by the native launcher. */
export function gpuShortName(card) {
  const name = String(card.name || `GPU ${card.index + 1}`);
  return name.replace(/^(?:NVIDIA GeForce|NVIDIA|GeForce|AMD Radeon|AMD|Intel\(R\)|Intel) /i, '').trim();
}

/** Older configs have no identity. A known name or PCI bus mismatch requires
 * another explicit choice, even if the device ordinal stayed the same. */
export function gpuIdentityMatches(card, identity) {
  if (!card) return false;
  if (identity == null) return true;
  if (typeof identity !== 'string') return false;
  const [name, bus, extra] = identity.split('|');
  if (!name.trim() || extra !== undefined) return false;
  const expected = name.trim().toLowerCase();
  if (expected !== gpuShortName(card).toLowerCase() && expected !== String(card.name ?? '').trim().toLowerCase()) return false;
  return !bus || !card.bus || bus.trim().toLowerCase() === String(card.bus).trim().toLowerCase();
}

/** Resolve one vendor, even before Control reports an engine selection.
 * Retain an unavailable device for diagnostics, never the other vendor's GPU 0. */
export function engineCards(gpus, engineVendor) {
  let vendor = vendorName(engineVendor);
  if (!Array.isArray(gpus) || vendor === 'cpu') return [];
  // An integrated GPU can have zero dedicated memory. Only explicit CPU or
  // software devices are excluded here. Control supplies the usable flag.
  const cards = gpus.filter(c => Number.isSafeInteger(c?.index) && c.index >= 0 &&
    vendorName(c.vendor) !== 'cpu' && vendorName(c.backend) !== 'cpu' && c.software !== true &&
    !/^(?:CPU(?: only)?$|Microsoft Basic Render Driver\b|llvmpipe\b)/i.test(c.name ?? ''));
  if (!vendor) {
    const usable = cards.filter(c => c.usable !== false && vendorName(c.vendor));
    const pool = usable.length ? usable : cards.filter(c => vendorName(c.vendor));
    const first = pool.find(c => vendorName(c.vendor) === 'nvidia') ??
      pool.reduce((best, c) => !best || (Number(c.vram_gb) || 0) > (Number(best.vram_gb) || 0) ? c : best, undefined);
    vendor = vendorName(first?.vendor);
  }
  const byIndex = new Map();
  for (const c of cards) {
    const make = vendorName(c.vendor);
    if (make && make !== vendor) continue;
    const existing = byIndex.get(c.index);
    if (!existing || (!existing.vendor && make)) byIndex.set(c.index, c);
  }
  return [...byIndex.values()];
}

/** An iGPU can run the engine without adding a separate VRAM pool. Older probes
 * sometimes return only the Radeon model name or HIP architecture. */
export function sharesMemory(c) {
  if (!c) return false;
  const vendor = vendorName(c.vendor);
  if (c.integrated || c.unified || c.uma || Number(c.unified_gb) > 0 || vendor === 'apple') return true;
  const name = c.name ?? '';
  return /\bgfx115[01]\b|\bstrix\s*(point|halo)\b|\b80[456]0s\b/i.test([c.arch, name].join(' ')) ||
    ((vendor === 'amd' || /\b(AMD|Radeon)\b/i.test(name)) && /\b(780|880|890)M\b/i.test(name));
}

// Empty fields in a GPU list must never resolve to the first adapter.
export function legacyIndexes(gpu) {
  if (gpu == null) return [];
  const values = Array.isArray(gpu) ? gpu : String(gpu).split(',');
  return values.map(x => /^\d+$/.test(String(x).trim()) ? Number(x) : NaN);
}

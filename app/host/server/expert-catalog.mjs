import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

/**
 * Bundled catalog of active tunable STRATA_* engine flags generated from terminal/data/settings-register.json.
 * Filtered cleanly per active model family and GPU backend so Expert Mode exposes every real opt-in & flag.
 */
let cachedCatalog = null;

function loadCatalog() {
  if (cachedCatalog) return cachedCatalog;
  try {
    const raw = readFileSync(fileURLToPath(new URL('./expert-settings-catalog.json', import.meta.url)), 'utf8');
    const parsed = JSON.parse(raw);
    cachedCatalog = Array.isArray(parsed) ? parsed : [];
  } catch {
    cachedCatalog = [];
  }
  return cachedCatalog;
}

export function familyKeyOf({ arch, model }) {
  const a = String(arch ?? '').toLowerCase();
  const m = String(model ?? '').toLowerCase();
  if (a.includes('qwen4') || a.includes('q4_lite') || m.includes('qwen4')) return 'qwen4';
  if (a.includes('hy4') || /^hy4(?:\.1)?-flash/.test(m)) return 'hy4';
  if (a.includes('inkling') || m.includes('inkling')) return 'inkling';
  if (a.includes('ling32') || m.includes('ling-3.2') || m.includes('ling32')) return 'ling32';
  if (a.includes('nemochonk') || m.includes('nemochonk')) return 'nemochonk';
  if (a.includes('glimmer') || m.includes('glimmer')) return 'glimmer';
  if (a.includes('deepseek') || a.includes('dsv41') || m.includes('deepseek')) return 'dsv41';
  return 'shared';
}

function normalizeBackend(backend) {
  const b = String(backend ?? '').toLowerCase();
  if (b === 'nvidia' || b === 'cuda') return 'cuda';
  if (b === 'amd' || b === 'rocm' || b === 'hip') return 'hip';
  if (b === 'intel' || b === 'sycl') return 'sycl';
  if (b === 'apple' || b === 'metal') return 'metal';
  if (b === 'cpu') return 'cpu';
  return '';
}

function humanizeFlagName(name) {
  return String(name ?? '')
    .replace(/^STRATA_/, '')
    .split('_')
    .filter(Boolean)
    .map(part => {
      if (/^(?:GPU|CPU|VRAM|RAM|KV|FP8|FP16|FP4|BF16|INT8|Q4|Q8|IQ|MTP|KVA|PLE|SWA|MLA|GDN|NVFP4|CUDA|HIP|ROCM|SYCL|METAL|NCCL|P2P|DMA|SSD|MMAP|SSE|AVX|CUDA13|AD102|SM\d+|RDNA\d*|GFX\d+|A770|B70|B65|B60|DGX|GB10|UMA|PCIE|API|HTTP|JSON|IO|TP|EP|DP|PP|BF|V2|V3)$/i.test(part)) {
        return part.toUpperCase();
      }
      return part.charAt(0).toUpperCase() + part.slice(1).toLowerCase();
    })
    .join(' ');
}

const STATUS_RANK = { 'opt-in': 0, default: 1, rollback: 2 };

export function expertCatalogFor({ arch = null, model = '', backend = null } = {}) {
  const catalog = loadCatalog();
  const fam = familyKeyOf({ arch, model });
  const be = normalizeBackend(backend);
  const out = [];
  for (const item of catalog) {
    const fams = Array.isArray(item.f) ? item.f : ['shared'];
    const famMatch = fams.includes('shared') || fams.includes(fam);
    if (!famMatch) continue;
    const backends = Array.isArray(item.b) ? item.b : [];
    const beMatch = !be || !backends.length || backends.includes(be) || backends.includes('cpu');
    if (!beMatch) continue;
    out.push({
      name: item.n,
      label: humanizeFlagName(item.n),
      status: item.s,
      parse: item.p || 'flag',
      defaultState: item.d || '',
      backends,
      familySpecific: fams.includes(fam) && !fams.includes('shared'),
      note: item.t || '',
    });
  }
  out.sort((a, b) =>
    Number(b.familySpecific) - Number(a.familySpecific)
    || (STATUS_RANK[a.status] ?? 9) - (STATUS_RANK[b.status] ?? 9)
    || a.name.localeCompare(b.name),
  );
  return out;
}

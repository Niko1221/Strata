import { sharesMemory, vendorName } from '../../server/model-devices.mjs';
import type { GpuInfo } from './types';
import type { NativeState } from './native';

type NativeGpu = NonNullable<NativeState['hardware']>['gpus'][number];
type InventoryGpu = Pick<GpuInfo, 'name' | 'vramGb' | 'unified'> & { backend?: string; vendor?: string };

/** Inventory total only. Placement and fit continue to use separate budgets. */
export function memoryInventory(hardware: { memory: { totalGb: number }; accelerator?: { unified: boolean }; gpus: InventoryGpu[] }) {
  const ram = hardware.memory.totalGb;
  const graphics = hardware.gpus.filter(g => g.backend !== 'cpu');
  const dedicated = graphics.filter(g => !sharesMemory(g));
  const vram = dedicated.reduce((sum, gpu) => sum + Math.max(0, gpu.vramGb || 0), 0);
  const shared = !vram && (dedicated.length < graphics.length || hardware.accelerator?.unified === true);
  return { ram, vram, total: ram + vram, shared };
}

/**
 * The cards worth listing in the first-run memory card. A processor's built-in graphics (a Ryzen's "AMD Radeon(TM) Graphics" with a 0.5 GB share
 * of RAM) came up as a second GPU on a PC with one real card ("VRAM · 2 GPUs", "2 GPUs connected"), while the Terminal and the Models page
 * count one. A card with a known size under 1 GB is left out when another card has 4 GB or more; a size of 0 (not read) is kept (#3727).
 */
export function listedGpus<T extends { vramGb: number; unified?: boolean }>(gpus: T[]): T[] {
  const real = gpus.some(g => !g.unified && g.vramGb >= 4);
  return real ? gpus.filter(g => g.unified || !(g.vramGb > 0 && g.vramGb < 1)) : gpus;
}

/**
 * Either probe may be the only one that recognises an iGPU. Match every card once,
 * even those with known sizes, before filling gaps from Control (#3727). A shared
 * address space is already in RAM, regardless of either probe's reported VRAM.
 */
export function inventoryCards(hostGpus: GpuInfo[], nativeGpus: NativeGpu[]) {
  const host = hostGpus.filter(g => g.backend !== 'cpu');
  const engine = nativeGpus.filter(g => vendorName(g.vendor) !== 'cpu' && !/^cpu( only)?$/i.test(g.name));
  if (!host.length) return listedGpus(engine.map((g, i) => {
    const unified = sharesMemory(g);
    return { id: `native-${i}`, name: g.name, unified, vramGb: unified ? 0 : g.vram_gb };
  }));
  const norm = (value: string) => value.toLowerCase().replace(/\(tm\)|\(r\)|[^a-z0-9]/g, '');
  const matches = new Map<GpuInfo, NativeGpu>();
  const remaining = new Set(engine);
  const rules: ((a: string, b: string, g: NativeGpu) => boolean)[] = [
    (a, b) => a === b,
    (a, b) => !!a && !!b && (a.includes(b) || b.includes(a)),
    (a, b, g) => /^(amd)?radeongraphics$/.test(a) && b.includes('radeon') && sharesMemory(g),
  ];
  for (const same of rules) {
    for (const card of host) {
      if (matches.has(card)) continue;
      const match = engine.find(g => remaining.has(g) && same(norm(card.name), norm(g.name), g));
      if (match) { matches.set(card, match); remaining.delete(match); }
    }
  }
  return listedGpus(host.map((g, i) => {
    let match = matches.get(g);
    if (!match && host.length === engine.length) {
      const fallback = remaining.size === 1 ? [...remaining][0] : engine[i];
      if (remaining.has(fallback) && (!g.vendor || g.vendor === 'unknown' || !fallback.vendor || vendorName(fallback.vendor) === g.vendor)) {
        match = fallback;
        remaining.delete(fallback);
      }
    }
    const unified = sharesMemory(g) || sharesMemory(match);
    return { id: g.id ?? String(i), name: g.name, unified, vramGb: unified ? 0 : g.vramGb > 0 ? g.vramGb : match?.vram_gb ?? 0 };
  }));
}

export function memoryReading(used:number,total:number){const safeTotal=Number.isFinite(total)?Math.max(0,total):0;const safeUsed=Number.isFinite(used)?Math.max(0,used):0;return {used:Math.min(safeUsed,safeTotal),total:safeTotal,free:Math.max(0,safeTotal-safeUsed),over:Math.max(0,safeUsed-safeTotal)};}

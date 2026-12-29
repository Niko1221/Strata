/** Follow Control's image placement. CPU picture decoding is independent of model execution. */
import { sharesMemory as isUnifiedCard } from '../../server/model-devices.mjs';
import type { FitHardware } from './native-fit';

/** The Vision shard in GiB (1,742,110,720 bytes, nemochonk_family.FILES). */
export const NEMOCHONK_VISION_GIB = 1.62;
/** The card size from which the picture reader runs on the card. */
export const NEMOCHONK_VISION_GPU_MIN_GB = 24;
/** A "24 GB" card can report a little under 24: this much below the line still counts as the line (the launcher's VISION_SLACK_GIB). */
const REPORTED_SLACK_GB = 1.0;
export type PicturesDevice = 'cpu' | 'gpu';
export interface PicturesCard { vram_gb?: number | null; uma?: boolean | null; unified_gb?: number | null; vendor?: string | null }

/** A unified-memory chip: the installer marks it `uma`, or gives the unified pool it shares with the processor. */
export { isUnifiedCard };

/** The device the pictures are read on: the person's choice (cpu or gpu) wins; Automatic (anything else) follows the rule: unified memory or a card of 24 GB or more reads on the card, the rest on the processor. */
export function nemochonkPicturesDevice(card: PicturesCard | null | undefined, choice?: string | null, unified?: boolean | null, resolved?: PicturesDevice | null): PicturesDevice {
  if (choice === 'cpu' || choice === 'gpu') return choice;
  if (resolved === 'cpu' || resolved === 'gpu') return resolved;
  if (unified === true || isUnifiedCard(card)) return 'gpu';
  const vram = Number(card?.vram_gb);
  return Number.isFinite(vram) && vram >= NEMOCHONK_VISION_GPU_MIN_GB - REPORTED_SLACK_GB ? 'gpu' : 'cpu';
}

/** What the reader takes: RAM on the processor, video memory on the card. */
export const nemochonkPicturesCost = (device: PicturesDevice): { ramGb: number; vramGb: number } => device === 'cpu' ? { ramGb: NEMOCHONK_VISION_GIB, vramGb: 0 } : { ramGb: 0, vramGb: NEMOCHONK_VISION_GIB };

/** The PC's memory left for the model once the reader has its share (the fit figures count the 1.62 GiB where the reader runs). */
export function nemochonkFitHardware(hw: FitHardware, device: PicturesDevice): FitHardware {
  const cost = nemochonkPicturesCost(device);
  return { ...hw, ram_gb: hw.ram_gb == null ? hw.ram_gb : Math.max(0, Number(hw.ram_gb) - cost.ramGb), vram_gb: hw.vram_gb == null ? hw.vram_gb : Math.max(0, Number(hw.vram_gb) - cost.vramGb) };
}

/** The one line the Models page and the setup screen say under Read pictures. */
export const nemochonkPicturesNote = (device: PicturesDevice): string => device === 'cpu'
  ? 'Pictures: read on the processor (needs ~1.6 GiB RAM)'
  : 'Pictures: read on the graphics card (uses ~1.6 GiB of video memory)';

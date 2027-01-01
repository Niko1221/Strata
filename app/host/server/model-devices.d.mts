export function vendorName(value?: string | null): string | undefined;
interface NamedGpu { index: number; name: string; bus?: string }
export function gpuShortName(card: NamedGpu): string;
export function gpuIdentityMatches(card: NamedGpu | undefined, identity: unknown): boolean;
export function engineCards<T extends { index: number; vendor?: string; usable?: boolean; vram_gb?: number }>(
  gpus?: readonly T[] | null,
  engineVendor?: string | null,
): T[];
export function sharesMemory(card?: {
  name?: string; vendor?: string | null; arch?: string | null; integrated?: boolean; unified?: boolean;
  uma?: boolean | null; unified_gb?: number | null;
} | null): boolean;
export function legacyIndexes(gpu: unknown): number[];

export type SpeedBottleneck = 'vram' | 'pcie' | 'cpu' | 'ssd' | 'unified';
export type SpeedConfidence = 'measured' | 'estimated';

export interface SpeedEstimate {
  chatTokS: number;
  codingTokS: number;
  prefillTokS: number;
  bottleneck: SpeedBottleneck;
  confidence: SpeedConfidence;
  label: string;
  summary: string;
}

export interface SpeedEstimateOptions {
  fit?: { vramUseGb?: number; ramUseGb?: number; spillGb?: number } | null;
  fitNeededGb?: number;
  drafter?: string | null;
  hasDraft?: boolean;
  calibratedFactor?: number;
}

export function gpuBandwidthGbs(
  gpuName?: string | null,
  vramGb?: number,
  unified?: boolean,
  backend?: string,
): number;

export function parseQuantBits(quantOrModel?: string | null): number;

export function estimateModelSpeed(
  model: Record<string, any> | null | undefined,
  hardware: Record<string, any> | null | undefined,
  options?: SpeedEstimateOptions,
): SpeedEstimate | null;

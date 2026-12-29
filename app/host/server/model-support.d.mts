import type { NativeState, NativeSize } from '../src/lib/native';
export const GPU_REQUIRED: string;
export function gpuReason(hardware?: NativeState['hardware']): string | null;
export function backendReason(hardware: NativeState['hardware'], family: string, model: string, version?: NativeSize): string | null;

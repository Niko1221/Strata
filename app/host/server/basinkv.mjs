/** Fixed Windows CUDA profile for the pinned BasinKV llama-server. */
import { execFile } from 'node:child_process';
import { join } from 'node:path';
import { promisify } from 'node:util';
import { modelMemoryFromMetadata } from './model-memory-geometry.mjs';

export const BASINKV_BACKEND = 'BasinKV';
const RESIDENT_TOKENS = 2048;
const MAX_CONTEXT = 131072;
const run = promisify(execFile);

export async function basinKvDevice(env = process.env, execute = run) {
  const mask = env.CUDA_VISIBLE_DEVICES?.split(',').map(value => value.trim().toLowerCase());
  // Use the driver-installed query. UUIDs keep CUDA device order independent of display order.
  const command = join(env.SystemRoot ?? 'C:/Windows', 'System32', 'nvidia-smi.exe');
  const result = await execute(command, [
    '--query-gpu=uuid,compute_cap', '--format=csv,noheader,nounits',
  ], { encoding: 'utf8', timeout: 4000, windowsHide: true, maxBuffer: 32768 }).catch(() => null);
  const device = result?.stdout.split(/\r?\n/).map(line => line.split(',').map(value => value.trim()))
    .find(([uuid, capability]) => capability === '12.0' &&
      /^GPU-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}$/i.test(uuid) &&
      (!mask || mask.includes(uuid.toLowerCase())));
  if (!device) throw new Error('BasinKV needs a visible NVIDIA CUDA SM120a card. Use automatic GPU placement and a compatible driver.');
  return device[0];
}

export function basinKvArgs({ context, parallel, flashAttention, gpuLayers }) {
  if (parallel !== 1) throw new Error('BasinKV currently needs one parallel slot on Windows.');
  if (!flashAttention || gpuLayers !== 999) {
    throw new Error('BasinKV needs Flash Attention on and automatic GPU layer placement.');
  }
  if (!Number.isSafeInteger(context) || context < RESIDENT_TOKENS || context > MAX_CONTEXT) {
    throw new Error('Choose a context from 2K to 128K for the Windows BasinKV profile.');
  }
  return [
    '--oasiskv', '--oasiskv-resident', String(RESIDENT_TOKENS), '--oasiskv-cap', '8',
    '--oasiskv-index', 'quest', '--oasiskv-alpha', '0.25', '--oasiskv-kv-quant', 'int8',
    '--no-context-shift',
  ];
}

export function basinKvHostBytes(metadata, context) {
  if (metadata['general.architecture'] !== 'qwen35moe') {
    throw new Error('The Windows BasinKV profile currently supports Qwen3.6-class MoE GGUF models.');
  }
  const normalized = { ...metadata };
  for (const key of ['qwen35moe.attention.head_count', 'qwen35moe.attention.head_count_kv']) {
    const values = metadata[key];
    if (!Array.isArray(values)) continue;
    const positive = new Set(values.filter(value => value > 0));
    if (values.length !== metadata['qwen35moe.block_count'] || positive.size !== 1 ||
        values.some(value => !Number.isSafeInteger(value) || value < 0)) {
      throw new Error('The GGUF attention geometry is incompatible with BasinKV.');
    }
    normalized[key] = positive.values().next().value;
  }
  const layout = modelMemoryFromMetadata(normalized);
  if (layout.kind !== 'hybrid' || !layout.fullAttentionLayers ||
      layout.keyLength !== layout.valueLength || layout.keyLength > 512 ||
      context > layout.contextLimit) {
    throw new Error('The GGUF attention geometry or context limit is incompatible with BasinKV.');
  }
  // Use full-context FP16 size as a conservative allowance for INT8 host backing and transfers.
  const bytes = context * layout.fullAttentionLayers * layout.kvHeads * (layout.keyLength + layout.valueLength) * 2;
  if (!Number.isSafeInteger(bytes)) throw new Error('BasinKV host-memory accounting overflowed.');
  return bytes;
}

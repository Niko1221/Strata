/**
 * Managed download, SHA-256 verification, and launch-argument binding for
 * alesha-pro/Looped-Qwen3.8-Flash-Next (recommended by Tamanekokko/Strata-AMD-Maxxing).
 */
import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, renameSync, statSync, unlinkSync, writeFileSync, createReadStream, createWriteStream } from 'node:fs';
import { dirname, join } from 'node:path';
import { pipeline } from 'node:stream/promises';
import { Readable } from 'node:stream';

export const LOOP_ADAPTER_SPEC = Object.freeze({
  id: 'looped-qwen38-flash-next',
  name: 'Looped Qwen3.8-Flash-Next (alesha-pro)',
  repo: 'alesha-pro/Looped-Qwen3.8-Flash-Next',
  commit: '6dd1db3e9e66ae80e29cfc816f604cc0960e0cec',
  safetensors: {
    filename: 'ckpt_final.safetensors',
    bytes: 280990961,
    sha256: '021b46c882468bd623b81a887ebd3ed2dcbc4c3a00a53e1ebb3b7c1d21230602',
  },
  metadata: {
    filename: 'ckpt_final.json',
    bytes: 839,
  },
  /** Default RH-ShinkaEvolve CUDA kernel schedule (updated from real-GPU receipt). */
  defaultCudaCfg: 'vec=4,smem=1,tile_r=4,bs_a=256,bs_b=256,blas=8',
});

let activeDownload = null;
const downloadState = {
  downloading: false,
  downloadedBytes: 0,
  totalBytes: LOOP_ADAPTER_SPEC.safetensors.bytes,
  error: '',
};

export function defaultAdaptersRoot(dataDir) {
  const base = dataDir || process.env.STRATA_DATA_DIR || (process.env.LOCALAPPDATA ? join(process.env.LOCALAPPDATA, 'Strata') : null);
  return base ? join(base, 'adapters', LOOP_ADAPTER_SPEC.id) : null;
}

export function loopAdapterPaths(dataDir) {
  const dir = defaultAdaptersRoot(dataDir);
  if (!dir) return null;
  return {
    dir,
    safetensors: join(dir, LOOP_ADAPTER_SPEC.safetensors.filename),
    metadata: join(dir, LOOP_ADAPTER_SPEC.metadata.filename),
  };
}

function fileSha256(filePath) {
  return new Promise((resolve, reject) => {
    const hash = createHash('sha256');
    const stream = createReadStream(filePath);
    stream.on('data', chunk => hash.update(chunk));
    stream.on('error', reject);
    stream.on('end', () => resolve(hash.digest('hex')));
  });
}

export function loopAdapterStatus(dataDir) {
  const paths = loopAdapterPaths(dataDir);
  let installed = false;
  let bytes = 0;
  if (paths && existsSync(paths.safetensors) && existsSync(paths.metadata)) {
    try {
      const st = statSync(paths.safetensors);
      bytes = st.size;
      installed = st.size === LOOP_ADAPTER_SPEC.safetensors.bytes;
    } catch {
      installed = false;
    }
  }
  const progressPct = downloadState.totalBytes > 0
    ? Math.min(100, Math.round((downloadState.downloadedBytes / downloadState.totalBytes) * 100))
    : 0;
  return {
    id: LOOP_ADAPTER_SPEC.id,
    name: LOOP_ADAPTER_SPEC.name,
    repo: LOOP_ADAPTER_SPEC.repo,
    commit: LOOP_ADAPTER_SPEC.commit,
    installed,
    path: paths?.safetensors ?? null,
    jsonPath: paths?.metadata ?? null,
    bytes,
    expectedBytes: LOOP_ADAPTER_SPEC.safetensors.bytes,
    sha256: LOOP_ADAPTER_SPEC.safetensors.sha256,
    downloading: downloadState.downloading,
    progressPct: installed ? 100 : progressPct,
    error: downloadState.error,
  };
}

async function fetchToFile(url, destPath, onBytes) {
  mkdirSync(dirname(destPath), { recursive: true });
  const partPath = `${destPath}.part`;
  const resp = await fetch(url, { redirect: 'follow' });
  if (!resp.ok || !resp.body) {
    throw new Error(`Download failed (${resp.status} ${resp.statusText}) for ${url}`);
  }
  const out = createWriteStream(partPath);
  const body = Readable.fromWeb(resp.body);
  let total = 0;
  body.on('data', chunk => {
    total += chunk.length;
    if (onBytes) onBytes(total);
  });
  try {
    await pipeline(body, out);
    renameSync(partPath, destPath);
    return total;
  } catch (err) {
    try { unlinkSync(partPath); } catch {}
    throw err;
  }
}

export async function downloadLoopAdapter(dataDir) {
  const existing = loopAdapterStatus(dataDir);
  if (existing.installed) return existing;
  if (activeDownload) return activeDownload;

  const paths = loopAdapterPaths(dataDir);
  if (!paths) throw new Error('Cannot resolve Strata data directory for adapter download.');

  downloadState.downloading = true;
  downloadState.downloadedBytes = 0;
  downloadState.totalBytes = LOOP_ADAPTER_SPEC.safetensors.bytes;
  downloadState.error = '';

  const base = `https://huggingface.co/${LOOP_ADAPTER_SPEC.repo}/resolve/${LOOP_ADAPTER_SPEC.commit}`;
  activeDownload = (async () => {
    try {
      await fetchToFile(`${base}/${LOOP_ADAPTER_SPEC.metadata.filename}`, paths.metadata);
      await fetchToFile(`${base}/${LOOP_ADAPTER_SPEC.safetensors.filename}`, paths.safetensors, n => {
        downloadState.downloadedBytes = n;
      });
      const actualSha = await fileSha256(paths.safetensors);
      if (actualSha !== LOOP_ADAPTER_SPEC.safetensors.sha256) {
        try { unlinkSync(paths.safetensors); } catch {}
        throw new Error(`SHA-256 mismatch for ${LOOP_ADAPTER_SPEC.safetensors.filename}: got ${actualSha}`);
      }
      return loopAdapterStatus(dataDir);
    } catch (err) {
      downloadState.error = err instanceof Error ? err.message : String(err);
      throw err;
    } finally {
      downloadState.downloading = false;
      activeDownload = null;
    }
  })();

  return activeDownload;
}

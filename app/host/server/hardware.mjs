/**
 * Hardware detection.
 *
 * Real probes, cross-platform, never fatal: if a command is missing we fall back
 * to Node's os module and a missing GPU verdict. The onboarding wizard shows exactly
 * what was found.
 */
import { sharesMemory } from './model-devices.mjs';
import os from 'node:os';
import { readFile } from 'node:fs/promises';
import { parseCpuTopology, parseWindowsProcessors, parseNvidiaDevices, detectDrmGpus } from './device-probes.mjs';
import { MODELS_DIR, diskFreeGb, diskTotalGb } from './store.mjs';
import { probe, round } from './util.mjs';
import { parseDxAdapters, windowsOtherGpus } from './windows-gpu.mjs';
import { win32BridgeRequest } from './win32-bridge.mjs';

let cached = null;
let cachedAt = 0;
/** The second look, with more time, that follows one in which a probe ran out of time. */
let second = null;
/** What is known once a second look that is under way has ended. */
export const settled = async () => (await second) ?? cached;

/**
 * The last detected hardware, synchronously.
 *
 * Callers that build config (the expert param list, for one) are synchronous and
 * cannot await a detection pass, but they still need to know how many cores the
 * machine has. Returns null before the first detection, so callers must have a
 * sensible fallback rather than assuming a machine shape.
 */
export function cachedHardware() {
  return cached ?? null;
}

function testHardware() {
  const raw = process.env.STRATA_TEST_HARDWARE;
  if (!raw) return null;
  try { const value = JSON.parse(raw); return value && typeof value === 'object' ? value : null; } catch { return null; }
}

export async function detect({ force = false, patient = false } = {}) {
  if (!force && cached && Date.now() - cachedAt < 30_000) return cached;

  const late = {};   // the parts with a question that ran out of time
  const asker = part => (cmd, args, timeout = 4000) => probe(cmd, args, patient ? Math.max(timeout, 10_000) : timeout, () => { late[part] = true; });
  const platform = process.platform;
  const arch = process.arch;
  // Tests only: STRATA_TEST_HARDWARE='{"totalGb":128,"freeGb":100,"gpus":[...]}' stands in for the probes, so a
  // test about routing or lifecycle does not depend on how much memory the machine running it has.
  const forced = testHardware();
  const totalGb = forced?.totalGb ?? os.totalmem() / 1024 ** 3;
  // os.freemem() ignores reclaimable pages, which reads as "0 GB free" on macOS.
  const freeGb = forced?.freeGb ?? (await availableMemoryGb(platform)) ?? os.freemem() / 1024 ** 3;

  const winHw = platform === 'win32'
    ? await win32BridgeRequest('/shell/win32/hardware', {
        timeoutMs: patient ? 10_000 : 5000,
        onTimeout: () => { late.cpu = true; late.gpus = true; },
      })
    : null;
  if (winHw?.cpuTimedOut) late.cpu = true;
  if (winHw?.gpusTimedOut) late.gpus = true;
  let [cpu, gpus] = await Promise.all([detectCpu(platform, asker('cpu'), winHw), forced?.gpus ?? detectGpus(platform, totalGb, asker('gpus'), winHw)]);
  // No answer in time is not an answer: a card is not gone, and the known processor stays.
  if (late.gpus && cached?.gpus.length >= gpus.length) gpus = cached.gpus;
  if (late.cpu && cached?.cpu.topologyKnown) cpu = cached.cpu;
  const accelerator = pickAccelerator(gpus, cpu, totalGb);

  const hw = {
    host: {
      name: os.hostname().replace(/\.local$/, ''),
      platform: platformLabel(platform),
      release: os.release(),
      arch,
      app: process.version,
    },
    cpu,
    processors: cpu.processors,
    memory: {
      totalGb: round(totalGb / 1, 1),
      freeGb: round(freeGb / 1, 1),
      usedGb: round(totalGb - freeGb, 1),
      pressure: freeGb / totalGb > 0.35 ? 'low' : freeGb / totalGb > 0.18 ? 'medium' : 'high',
    },
    disk: {
      path: MODELS_DIR,
      totalGb: round(diskTotalGb(MODELS_DIR), 0),
      freeGb: round(diskFreeGb(MODELS_DIR), 0),
      modelsDir: MODELS_DIR,
    },
    gpus,
    accelerator,
  };

  if ((late.cpu || late.gpus) && !patient) second ??= detect({ force: true, patient: true }).finally(() => { second = null; });
  cachedAt = Date.now();
  return cached = hw;
}

/** Reclaimable memory, not just the free list. */
export async function availableMemoryGb(platform) {
  if(platform==='linux') {
    try { const raw=await readFile('/proc/meminfo','utf8'); const available=Number(/MemAvailable:\s+(\d+)/.exec(raw)?.[1]); return available>0?available/1024**2:null; } catch { return null; }
  }
  if (platform !== 'darwin') return null;
  const out = await probe('vm_stat', []);
  if (!out) return null;
  const pageSize = Number(/page size of (\d+)/.exec(out)?.[1] ?? 4096);
  const pages = (label) => Number(new RegExp(`Pages ${label}:\\s+(\\d+)`).exec(out)?.[1] ?? 0);
  const reclaimable = pages('free') + pages('inactive') + pages('speculative') + pages('purgeable');
  if (!reclaimable) return null;
  return (reclaimable * pageSize) / 1024 ** 3;
}

async function detectCpu(platform, probe, winHw = null) {
  const logical = os.cpus(), threads = logical.length || 1;
  let model = logical[0]?.model?.trim() ?? 'Unknown processor', ghz=round((logical[0]?.speed??0)/1000,2), processors=[];
  if(platform==='darwin') {
    const [brand,physical,threadCount,packages]=await Promise.all([
      probe('sysctl',['-n','machdep.cpu.brand_string']),probe('sysctl',['-n','hw.physicalcpu']),probe('sysctl',['-n','hw.logicalcpu']),probe('sysctl',['-n','hw.packages'])
    ]);
    if(brand)model=brand;
    const cores=Number(physical),count=Number(packages),totalThreads=Number(threadCount)||threads;
    if(cores>0&&count>0&&cores%count===0&&totalThreads%count===0)processors=Array.from({length:count},(_,i)=>({id:`socket-${i}`,socket:String(i),model,cores:cores/count,threads:totalThreads/count,arch:process.arch,ghz,...(count===1?{logicalIds:logical.map((_,index)=>index)}:{})}));
  } else if(platform==='linux') {
    const raw=await probe('lscpu',['-b','-p=CPU,CORE,SOCKET']);
    const names=new Map();
    try { for(const block of (await readFile('/proc/cpuinfo','utf8')).split(/\n\s*\n/)) {
      const fields=Object.fromEntries(block.split('\n').filter(l=>l.includes(':')).map(l=>{const i=l.indexOf(':');return [l.slice(0,i).trim(),l.slice(i+1).trim()];}));
      if(fields['physical id']&&fields['model name'])names.set(fields['physical id'],fields['model name']);
    }}catch{}
    processors=parseCpuTopology(raw,model,process.arch,ghz,names);
  } else if(platform==='win32') {
    if (winHw?.ok && Array.isArray(winHw.processors) && winHw.processors.length) {
      processors = winHw.processors.map(p => ({
        id: String(p.id ?? 'CPU0'),
        socket: String(p.socket ?? '0'),
        model: String(p.model ?? model).trim(),
        cores: Number(p.cores) || threads,
        threads: Number(p.threads) || threads,
        ...(Array.isArray(p.logicalIds) ? { logicalIds: p.logicalIds } : {}),
        arch: process.arch,
        ghz: Number(p.ghz) || ghz,
      }));
    }
  }
  const names=[...new Set(processors.map(p=>p.model))];
  return {model:names.length===1?names[0]:names.length>1?names.join(' + '):model,cores:processors.length?processors.reduce((n,p)=>n+p.cores,0):threads,threads:processors.length?processors.reduce((n,p)=>n+p.threads,0):threads,arch:process.arch,ghz,processors,topologyKnown:!!processors.length};
}

async function detectGpus(platform, totalGb, probe, winHw = null) {
  const gpus = [];

  if (platform === 'darwin') {
    const raw = await probe('system_profiler', ['SPDisplaysDataType', '-json'], 8000);
    if (raw) {
      try {
        const parsed = JSON.parse(raw);
        const list = parsed?.SPDisplaysDataType ?? [];
        list.forEach((g, i) => {
          const name = g.sppci_model ?? g._name ?? 'Apple GPU';
          if (!name || /display/i.test(name)) return;
          const cores = Number(g.sppci_cores) || 0;
          gpus.push({
            id: `metal:${i}`,
            index: i,
            vendor: /apple/i.test(name) ? 'apple' : /amd|radeon/i.test(name) ? 'amd' : /intel/i.test(name) ? 'intel' : 'unknown',
            name: cores ? `${name} (${cores}-core GPU)` : name,
            // Apple silicon shares system memory; Metal's default wired limit is ~75%.
            vramGb: /apple/i.test(name)&&process.arch==='arm64' ? round(totalGb * 0.75, 1) : (Number.parseFloat(String(g.sppci_vram??g.spdisplays_vram??'')) || 0) * (/MB/i.test(String(g.sppci_vram??g.spdisplays_vram??''))?1/1024:1),
            unified: /apple/i.test(name)&&process.arch==='arm64',
            backend: 'metal',
          });
        });
      } catch {
        /* fall through */
      }
    }
    if (!gpus.length && process.arch === 'arm64') {
      const chip = await probe('sysctl', ['-n', 'machdep.cpu.brand_string']);
      gpus.push({
        id: 'metal:0',
        index: 0,
        vendor: 'apple',
        name: chip || 'Apple silicon GPU',
        vramGb: round(totalGb * 0.75, 1),
        unified: true,
        backend: 'metal',
      });
    }
  }

  const smi = await probe('nvidia-smi', ['--query-gpu=index,uuid,pci.bus_id,name,memory.total,driver_version','--format=csv,noheader,nounits']);
  gpus.push(...parseNvidiaDevices(smi));
  if(platform==='linux') {
    const drm=await detectDrmGpus();
    for(const gpu of drm) {
      const existing=gpus.find(g=>g.busId?.replace(/^00000000:/,'0000:')===gpu.busId);
      if(existing)existing.sensorPath=gpu.sensorPath;else gpus.push(gpu);
    }
  }
  if(platform==='win32') {
    if (winHw?.ok && Array.isArray(winHw.videoControllers)) {
      const rows = winHw.videoControllers.filter(row => row?.Name && !(/nvidia/i.test(row.Name) && gpus.some(g => g.vendor === 'nvidia')));
      const dx = rows.length ? parseDxAdapters(winHw.dxAdapters ?? []) : [];
      for (const card of windowsOtherGpus(rows, dx)) gpus.push({ ...card, index: gpus.length, unified: false, backend: 'vulkan' });
    }
  }
  gpus.forEach((g,i)=>{g.index=i; g.unified = sharesMemory(g);});

  return gpus;
}

function pickAccelerator(gpus, cpu, totalGb) {
  const best = [...gpus]
    .filter((g) => g.backend !== 'cpu')
    .sort((a, b) => b.vramGb - a.vramGb)[0];
  if (best) {
    return {
      backend: best.backend,
      label: best.name,
      usableVramGb: best.vramGb,
      unified: best.unified,
    };
  }
  return {
    backend: 'cpu',
    label: 'No compatible GPU detected',
    usableVramGb: 0,
    unified: false,
  };
}

function platformLabel(platform) {
  return platform === 'darwin' ? 'macOS' : platform === 'win32' ? 'Windows' : platform === 'linux' ? 'Linux' : platform;
}

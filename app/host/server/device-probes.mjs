/** Physical topology and GPU sensors; unavailable values stay null. */
import { readFile, readdir, realpath } from 'node:fs/promises';
import { probe, round } from './util.mjs';
import { windowsGpuReading } from './windows-gpu.mjs';

/** Unified GPUs share one system memory pool; dedicated GPUs each have their own. */
export function gpuMemoryTotals(devices, readings) {
  const id = gpu => gpu.id ?? `${gpu.vendor}:${gpu.index}`;
  const values = devices.map(gpu => readings.find(r => r.id === id(gpu))?.memoryUsedGb);
  const total = devices.filter(g => !g.unified).reduce((n,g) => n + g.vramGb,0)
    + Math.max(0,...devices.filter(g => g.unified).map(g => g.vramGb));
  if (!values.length || values.some(v => typeof v !== 'number' || !Number.isFinite(v))) return {used:null,total};
  const used = values.filter((_,i) => !devices[i].unified).reduce((n,v) => n+v,0)
    + Math.max(0,...values.filter((_,i) => devices[i].unified));
  return {used,total};
}

export function parseCacheSizeKb(raw) {
  const m = /^\s*(\d+(?:\.\d+)?)\s*([KMG])?B?\s*$/i.exec(String(raw ?? ''));
  if (!m) return null;
  const n = Number(m[1]), unit = (m[2] ?? 'K').toUpperCase();
  if (!Number.isFinite(n) || n <= 0) return null;
  return Math.round(unit === 'G' ? n * 1024 * 1024 : unit === 'M' ? n * 1024 : n);
}

export function parseCpuList(raw) {
  const out = new Set();
  for (const part of String(raw ?? '').split(',')) {
    const t = part.trim();
    if (!t) continue;
    const range = /^(\d+)-(\d+)$/.exec(t);
    if (range) {
      const a = Number(range[1]), b = Number(range[2]);
      if (a <= b && b - a <= 4096) for (let i = a; i <= b; i++) out.add(i);
    } else if (/^\d+$/.test(t)) {
      out.add(Number(t));
    }
  }
  return [...out].sort((a, b) => a - b);
}

/**
 * Identify AMD 3D V-Cache (X3D) single-CCD vs asymmetric dual-CCD topologies from Linux L3 cache domains
 * or processor model/L3 metadata. Pure function so host and unit tests share one rule.
 */
export function detectAmdX3dTopology({ model = '', cores = 0, threads = 0, l3Domains = [], logicalToCore = new Map() } = {}) {
  const name = String(model ?? '');
  const isAmd = /\bamd\b|\bryzen\b|\bepyc\b|\bthreadripper\b/i.test(name);
  const nameX3d = /\b\d{4}X3D\b/i.test(name);
  const normalized = (Array.isArray(l3Domains) ? l3Domains : [])
    .filter(d => d && Number(d.sizeKb) > 0 && Array.isArray(d.logicalIds) && d.logicalIds.length > 0)
    .map(d => {
      const logicalIds = [...new Set(d.logicalIds.map(Number).filter(Number.isInteger))].sort((a, b) => a - b);
      const seenCores = new Set(), physicalLogicalIds = [];
      for (const id of logicalIds) {
        const coreKey = logicalToCore.has(id) ? logicalToCore.get(id) : id;
        if (!seenCores.has(coreKey)) { seenCores.add(coreKey); physicalLogicalIds.push(id); }
      }
      const domainCores = logicalToCore.size > 0
        ? seenCores.size
        : (cores > 0 && threads > cores ? Math.max(1, Math.round(logicalIds.length * cores / threads)) : logicalIds.length);
      return { id: String(d.id ?? ''), sizeKb: Math.round(Number(d.sizeKb)), cores: domainCores, logicalIds, physicalLogicalIds };
    });

  const maxL3Kb = normalized.reduce((m, d) => Math.max(m, d.sizeKb), 0);
  const minL3Kb = normalized.length ? normalized.reduce((m, d) => Math.min(m, d.sizeKb), Infinity) : 0;
  const vcacheThresholdKb = 64 * 1024; // 64 MiB+ L3 per CCD (96 MiB on 5800X3D/7800X3D/9800X3D/7950X3D/9950X3D)
  const vcacheDomains = normalized.filter(d => d.sizeKb >= vcacheThresholdKb);
  const x3d = nameX3d || (isAmd && vcacheDomains.length > 0);
  if (!x3d) {
    return { x3d: false, asymmetricCcd: false, vcacheCores: 0, frequencyCores: 0, vcacheLogicalIds: [], vcachePhysicalCpuIds: [], l3Domains: normalized };
  }

  if (normalized.length >= 2 && vcacheDomains.length > 0 && maxL3Kb > minL3Kb) {
    const vcacheCores = vcacheDomains.reduce((n, d) => n + d.cores, 0);
    const frequencyCores = normalized.filter(d => d.sizeKb < vcacheThresholdKb).reduce((n, d) => n + d.cores, 0);
    const vcacheLogicalIds = [...new Set(vcacheDomains.flatMap(d => d.logicalIds))].sort((a, b) => a - b);
    const vcachePhysicalCpuIds = [...new Set(vcacheDomains.flatMap(d => d.physicalLogicalIds))].sort((a, b) => a - b);
    return { x3d: true, asymmetricCcd: true, vcacheCores, frequencyCores, vcacheLogicalIds, vcachePhysicalCpuIds, l3Domains: normalized };
  }

  if (normalized.length > 0) {
    const vcacheCores = vcacheDomains.length ? vcacheDomains.reduce((n, d) => n + d.cores, 0) : cores;
    const vcacheLogicalIds = [...new Set((vcacheDomains.length ? vcacheDomains : normalized).flatMap(d => d.logicalIds))].sort((a, b) => a - b);
    const vcachePhysicalCpuIds = [...new Set((vcacheDomains.length ? vcacheDomains : normalized).flatMap(d => d.physicalLogicalIds))].sort((a, b) => a - b);
    return { x3d: true, asymmetricCcd: false, vcacheCores, frequencyCores: 0, vcacheLogicalIds, vcachePhysicalCpuIds, l3Domains: normalized };
  }

  // Fallback when per-CCD cache sysfs/WMI data is unavailable (e.g., Windows Win32_Processor).
  const dualCcdSkew = /\b(?:7900|7950|9900|9950)X3D\b/i.test(name);
  const vcacheCores = dualCcdSkew && cores >= 12 ? Math.floor(cores / 2) : cores;
  return {
    x3d: true,
    asymmetricCcd: dualCcdSkew && cores >= 12,
    vcacheCores,
    frequencyCores: dualCcdSkew && cores >= 12 ? cores - vcacheCores : 0,
    vcacheLogicalIds: [],
    vcachePhysicalCpuIds: [],
    l3Domains: [],
  };
}

export async function readLinuxL3Domains(logicalIds = []) {
  const seen = new Map();
  const ids = logicalIds.length ? logicalIds : [];
  for (const cpuId of ids) {
    const base = `/sys/devices/system/cpu/cpu${cpuId}/cache/index3`;
    const [sizeRaw, sharedRaw, idRaw] = await Promise.all([
      read(`${base}/size`), read(`${base}/shared_cpu_list`), read(`${base}/id`),
    ]);
    const sizeKb = parseCacheSizeKb(sizeRaw);
    const list = parseCpuList(sharedRaw);
    if (!sizeKb || !list.length) continue;
    const key = idRaw || list.join(',');
    if (!seen.has(key)) seen.set(key, { id: key, sizeKb, logicalIds: list });
  }
  return [...seen.values()];
}

export function parseCpuTopology(raw, model, arch, ghz = 0, names = new Map()) {
  const sockets = new Map();
  for (const line of raw.split('\n')) {
    if (!line.trim() || line.startsWith('#')) continue;
    const [cpu, core, socket] = line.split(',').map(v=>v.trim());
    if (!/^\d+$/.test(cpu) || !/^\d+$/.test(core) || !/^\d+$/.test(socket)) continue;
    const entry = sockets.get(socket) ?? { cores:new Set(), threads:new Set(), logicalToCore:new Map() };
    entry.cores.add(core); entry.threads.add(cpu); entry.logicalToCore.set(Number(cpu), `${socket}:${core}`); sockets.set(socket,entry);
  }
  return [...sockets].map(([socket,s])=>({id:`socket-${socket}`,socket,model:names.get(socket)??model,cores:s.cores.size,threads:s.threads.size,logicalIds:[...s.threads].map(Number),logicalToCore:s.logicalToCore,arch,ghz}));
}
export function parseWindowsProcessors(raw, arch) {
  try {
    const parsed = JSON.parse(raw), rows = Array.isArray(parsed)?parsed:[parsed];
    return rows.filter(r=>r?.DeviceID&&Number(r.NumberOfCores)>0&&Number(r.NumberOfLogicalProcessors)>0).map(r=>({id:String(r.DeviceID),socket:String(r.SocketDesignation??r.DeviceID),model:String(r.Name??'Unknown processor').trim(),cores:Number(r.NumberOfCores),threads:Number(r.NumberOfLogicalProcessors),l3CacheKb:Number(r.L3CacheSize)||0,arch,ghz:round(Number(r.MaxClockSpeed??0)/1000,2)}));
  } catch { return []; }
}
const number = value => value!=null&&String(value).trim()!==''&&Number.isFinite(Number(value))?Number(value):null;
export function parseNvidiaDevices(raw) {
  return raw.split('\n').flatMap(line=>{
    const [index,uuid,bus,name,memory,driver]=line.split(',').map(s=>s.trim());
    if (!uuid?.startsWith('GPU-') || !name) return [];
    return [{id:uuid,index:Number(index),sensorIndex:Number(index),busId:bus?.toLowerCase(),vendor:'nvidia',name,vramGb:round((number(memory)??0)/1024,1),unified:false,backend:'cuda',driver}];
  });
}
/** A percentage reading; "[N/A]" and out-of-range values are no reading. */
const percentOf = v => { const n=number(v); return n!==null&&n>=0&&n<=100?n:null; };
export function parseNvidiaReadings(raw) {
  return raw.split('\n').flatMap(line=>{
    const [id,temp,load,memory,power,limit,gen,maxGen,width,fan,clock]=line.split(',').map(s=>s.trim());
    if (!id?.startsWith('GPU-')) return [];
    const t=number(temp),u=number(load),m=number(memory);
    const positive = v => { const n=number(v); return n!==null&&n>=0?n:null; };
    return [{id,temperatureC:t!==null&&t>=0&&t<=150?t:null,utilizationPct:u!==null&&u>=0&&u<=100?u:null,memoryUsedGb:m!==null&&m>=0?round(m/1024,2):null,powerW:positive(power),powerLimitW:positive(limit),pcieGen:positive(gen),pcieGenMax:positive(maxGen),pcieWidth:positive(width),pcieRxMbs:null,fanPct:percentOf(fan),clockMhz:positive(clock)}];
  });
}
/** A GP100 reports just under 200 GiB/s now and then, even idle (see serve/telemetry.py). No PCIe link carries that: 6.0 x16 is under 120 GiB/s. */
const PCIE_MBS_MAX=150*1024;
export function parsePcieThroughput(raw) {
  const values=new Map();
  for(const line of raw.split('\n')) {
    if(line.trim().startsWith('#'))continue;
    const fields=line.trim().split(/\s+/),index=number(fields[0]),rx=number(fields[1]);
    if(fields.length===3&&index!==null&&Number.isInteger(index)&&index>=0&&rx!==null&&rx>=0&&rx<=PCIE_MBS_MAX)values.set(index,rx);
  }
  return values;
}
async function read(path) { try {return (await readFile(path,'utf8')).trim();} catch {return '';} }
async function list(path) {try{return await readdir(path);}catch{return [];}}
/** A server's remote-console chip (ASPEED), a virtual display or a framebuffer is not a graphics card: no maker we know and no memory of its own. */
export function isComputeAdapter(vendor,vramBytes) { return vendor!=='unknown'||vramBytes>0; }
/** Small Ryzen RDNA2 iGPUs (512 MB–2 GB) coexist with discrete Radeon cards on AM5 X3D systems; big Strix Halo UMA chips (>= 32 GB) are excluded. */
export function isAmdIntegratedGpu(name, vramGb, hasDiscreteAmd = false) {
  const text = String(name ?? '');
  if (/gfx1151|strix\s*halo|\b80[456]0s\b/i.test(text) || vramGb >= 32) return false;
  if (/raphael|granite\s*ridge|phoenix|hawk\s*point|radeon\(tm\)\s*graphics\b/i.test(text) && vramGb <= 4) return true;
  return hasDiscreteAmd && vramGb > 0 && vramGb <= 2.5;
}
export function detectAmdGpuBackend(vendor, name, vramGb, integrated = false) {
  if (vendor !== 'amd') return 'vulkan';
  if (integrated) return 'vulkan';
  if (vramGb >= 3.5 || /\brx\s*[679]\d{3}\b|radeon\s+(?:ai\s+)?pro|instinct|navi\s*\d+|gfx1[12]\d{2}|strix\s*halo/i.test(String(name ?? ''))) return 'hip';
  return 'vulkan';
}
/**
 * The temperature of an amdgpu card from its hwmon inputs [{label, milli}]: the junction (hotspot) sensor, which is the one that throttles the card and the one
 * the vendor tools quote as the temperature that matters (#7198), else the edge sensor, else the first one that has a plausible value. Cards such as the
 * Instinct line have no edge sensor. 0 is no reading.
 */
export function pickGpuTemperature(inputs) {
  const ok=inputs.filter(i=>i.milli!==null&&i.milli>0&&i.milli<=150000);
  const first=re=>ok.find(i=>re.test(i.label??''));
  const chosen=first(/junction|hotspot/i)??first(/edge|^gpu/i)??ok.find(i=>!i.label)??ok.find(i=>!/mem/i.test(i.label??''));
  return chosen?chosen.milli/1000:null;
}
export async function detectDrmGpus() {
  const result=[];
  for(const card of (await list('/sys/class/drm')).filter(n=>/^card\d+$/.test(n))) {
    const cardPath=`/sys/class/drm/${card}`, device=`${cardPath}/device`;
    let resolved;try{resolved=await realpath(device);}catch{continue;}
    const busId=resolved.split('/').at(-1),vendorId=await read(`${device}/vendor`);
    const vendor={'0x1002':'amd','0x8086':'intel','0x10de':'nvidia'}[vendorId]??'unknown';
    const name=await probe('lspci',['-s',busId]);
    let bytes=number(await read(`${device}/mem_info_vram_total`));
    const visBytes=vendor==='amd'?number(await read(`${device}/mem_info_vis_vram_total`)):null;
    if(bytes===null&&vendor==='intel')bytes=number(await read(`${device}/tile0/physical_vram_size_bytes`))??number(await read(`${device}/lmem_total_bytes`));
    if(!isComputeAdapter(vendor,bytes))continue;
    const connectors=(await list(cardPath)).filter(n=>n.startsWith(`${card}-`));
    let drivesDisplay;
    if(connectors.length){
      const statuses=await Promise.all(connectors.map(c=>read(`${cardPath}/${c}/status`)));
      const known=statuses.filter(Boolean);
      if(known.length)drivesDisplay=known.some(s=>s==='connected');
    }
    const cleanName=name.replace(/^[^ ]+\s+[^:]+:\s*/,'')||`${vendor.toUpperCase()} GPU`;
    const vramGb=bytes===null?0:round(bytes/1024**3,1);
    const rebarEnabled=vendor==='amd'&&bytes>0&&visBytes!==null?visBytes>=bytes*0.9:undefined;
    result.push({
      id:`drm:${busId}`,index:result.length,busId,vendor,name:cleanName,vramGb,
      unified:vendor==='intel'&&!(bytes>0),
      backend:'vulkan',
      ...(drivesDisplay!==undefined?{drives_display:drivesDisplay}:{}),
      ...(rebarEnabled!==undefined?{rebarEnabled}:{}),
      sensorPath:device,
    });
  }
  const hasDiscreteAmd=result.some(g=>g.vendor==='amd'&&g.vramGb>=4);
  for(const g of result){
    if(g.vendor==='amd'){
      const integrated=isAmdIntegratedGpu(g.name,g.vramGb,hasDiscreteAmd);
      if(integrated)g.integrated=true;
      g.backend=detectAmdGpuBackend(g.vendor,g.name,g.vramGb,integrated);
    }
  }
  return result;
}
/** `transfer: false` skips the PCIe throughput sample (a second nvidia-smi); it only means something while a model runs. */
export async function readGpuTelemetry(gpus, { transfer: wantTransfer = true, windowsPoll = true, run = probe, windowsRead = windowsGpuReading } = {}) {
  const now=new Date().toISOString();
  const hasNvidia=gpus.some(g=>g.vendor==='nvidia');
  let raw=hasNvidia?await run('nvidia-smi',['--query-gpu=uuid,temperature.gpu,utilization.gpu,memory.used,power.draw,power.limit,pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,fan.speed,clocks.current.graphics','--format=csv,noheader,nounits'],2000):'';
  // Older drivers can reject a field; retain their basic sensors in that case.
  if(hasNvidia&&!raw)raw=await run('nvidia-smi',['--query-gpu=uuid,temperature.gpu,utilization.gpu,memory.used','--format=csv,noheader,nounits'],2000);
  const nvidia=new Map(parseNvidiaReadings(raw).map(r=>[r.id,r]));
  const transfer=hasNvidia&&wantTransfer?parsePcieThroughput(await run('nvidia-smi',['dmon','-s','t','-c','1'],1500)):new Map();
  const primaryLuids = new Set(gpus.map(gpu => gpu.luid));
  const sampledLuids = new Set();
  return Promise.all(gpus.map(async gpu=>{
    let reading=nvidia.get(gpu.id)??{id:gpu.id??`${gpu.vendor}:${gpu.index}`,temperatureC:null,utilizationPct:null,memoryUsedGb:null,powerW:null,powerLimitW:null,pcieGen:null,pcieGenMax:null,pcieWidth:null,pcieRxMbs:null};
    if(gpu.vendor==='nvidia')reading={...reading,pcieRxMbs:transfer.get(gpu.sensorIndex??gpu.index)??null};
    if(gpu.luid&&!nvidia.has(gpu.id)&&windowsPoll) {
      for (const luid of [gpu.luid, ...(gpu.alternateLuids ?? [])]) {
        if (sampledLuids.has(luid) || (luid !== gpu.luid && primaryLuids.has(luid))) continue;
        const counters = windowsRead(luid);
        if (!counters) continue;
        sampledLuids.add(luid);
        reading={
          ...reading,
          utilizationPct:counters.utilizationPct,
          memoryUsedGb:round(counters.memoryUsedGb,2),
          temperatureC:counters.temperatureC??null,
          ...(counters.sharedUsedGb!==undefined&&counters.sharedUsedGb!==null?{sharedUsedGb:round(counters.sharedUsedGb,2)}:{}),
        };
        break;
      }
    }
    if(gpu.sensorPath&&!nvidia.has(gpu.id)) {
      let temperature=null,power=null,powerLimit=null,fanPwm=null,clockHz=null;
      for(const hwmon of await list(`${gpu.sensorPath}/hwmon`)) {
        const folder=`${gpu.sensorPath}/hwmon/${hwmon}`,inputs=(await list(folder)).filter(n=>/^temp\d+_input$/.test(n));
        power ??= number(await read(`${folder}/power1_average`)) ?? number(await read(`${folder}/power1_input`));
        powerLimit ??= number(await read(`${folder}/power1_cap`));
        fanPwm ??= number(await read(`${folder}/pwm1`));          // 0-255, the fan's duty as the amdgpu driver reports it
        clockHz ??= number(await read(`${folder}/freq1_input`));  // the graphics clock in Hz
        const sensors=[];
        for(const input of inputs)sensors.push({label:await read(`${folder}/${input.replace('_input','_label')}`),milli:number(await read(`${folder}/${input}`))});
        temperature=pickGpuTemperature(sensors);
        if(temperature!==null)break;
      }
      const [utilization,bytes,gttUsedBytes,gttTotalBytes]=await Promise.all([
        read(`${gpu.sensorPath}/gpu_busy_percent`).then(number),
        read(`${gpu.sensorPath}/mem_info_vram_used`).then(number),
        read(`${gpu.sensorPath}/mem_info_gtt_used`).then(number),
        read(`${gpu.sensorPath}/mem_info_gtt_total`).then(number),
      ]);
      const gen=path=>read(path).then(raw=>({2.5:1,5:2,8:3,16:4,32:5,64:6}[Number.parseFloat(raw)]??null));
      const [pcieGen,pcieGenMax,width]=await Promise.all([gen(`${gpu.sensorPath}/current_link_speed`),gen(`${gpu.sensorPath}/max_link_speed`),read(`${gpu.sensorPath}/current_link_width`)]);
      reading={
        ...reading,
        fanPct:fanPwm!==null&&fanPwm>=0&&fanPwm<=255?Math.round(fanPwm/255*100):null,
        clockMhz:clockHz!==null&&clockHz>0?Math.round(clockHz/1e6):null,
        temperatureC:temperature,
        utilizationPct:utilization!==null&&utilization>=0&&utilization<=100?utilization:null,
        memoryUsedGb:bytes!==null&&bytes>=0?round(bytes/1024**3,2):null,
        ...(gttUsedBytes!==null&&gttUsedBytes>=0?{gttUsedGb:round(gttUsedBytes/1024**3,2)}:{}),
        ...(gttTotalBytes!==null&&gttTotalBytes>0?{gttTotalGb:round(gttTotalBytes/1024**3,2)}:{}),
        powerW:power!==null&&power>=0?power/1e6:null,
        powerLimitW:powerLimit!==null&&powerLimit>=0?powerLimit/1e6:null,
        pcieGen,pcieGenMax,pcieWidth:number(width),
      };
    }
    return {...reading,sampledAt:now,source:Object.entries(reading).some(([key,value])=>key!=='id'&&typeof value==='number')?'sensor':'none'};
  }));
}

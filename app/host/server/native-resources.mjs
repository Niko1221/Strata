import {USER_KEY,flagValue,setFlag,capture} from './native-user-args.mjs';
import {parseEngineVersion} from './engine-version.mjs';
import {isHy4} from './hy4.mjs';
import {isLing32} from './ling32.mjs';
import {isNemochonk} from './nemochonk.mjs';
import {isQwen4} from './qwen4.mjs';
import {isNativeStrata} from './native-strata.mjs';

/** The engine's own default reserve, and the one setup writes for pictures read on the GPU: neither is a choice of the person. */
const ENGINE_DEFAULT_RESERVE_MIB=700;
/** A card that drives no display needs little beside the engine; the engine keeps the last few hundred MiB for allocations it makes after the cache. */
const COMPUTE_ONLY_RESERVE_MIB=512;

const wholeMib=v=>v!==null&&v!==undefined&&v!==''&&Number.isFinite(Number(v))&&Number(v)>=0?Math.trunc(Number(v)):null;

/** The graphics memory the person asked to keep free, or null when they asked for nothing (#3215 #3270): the Expert setting of this load,
 *  "user_args", the setting saved for the model ("vram_reserve_mib", unless it is the value the app itself wrote last), or a value written by hand into "args"
 *  (not the engine's default 700, and not the one the app wrote). Any number counts, 0 too. */
function candidateReserve(config,values={},legacyDefaults=new Set()){
 if(values&&typeof values==='object'&&'vram_reserve_mib' in values){const v=wholeMib(values.vram_reserve_mib);if(v!==null)return v;}
 const user=wholeMib(flagValue(config?.[USER_KEY],'--vram-reserve-mib'));if(user!==null)return user;
 const applied=config?.ui_reserve_applied,legacy=applied===undefined&&config?.ui_resource_baseline!==undefined;   // 0.2.0-beta wrote the key itself, without saying so
 const key=wholeMib(config?.vram_reserve_mib),arg=wholeMib(flagValue(config?.args,'--vram-reserve-mib'));
 const keyOk=key!==null&&key!==applied,argOk=arg!==null&&arg!==applied&&arg!==ENGINE_DEFAULT_RESERVE_MIB;
 if(legacy)return [arg,key].map((n,i)=>(i===0?argOk:keyOk)?n:null).find(n=>n!==null&&!(n===1536||n===2048||legacyDefaults.has(n)))??null;   // a 0.2.0-beta file: the app wrote both, so what is not one of its own numbers is the person's
 return keyOk?key:argOk?arg:null;
}

/**
 * Bounded per-tier VRAM reserve policy for display cards across all modern AMD/NVIDIA sizes (8/12/16/20-24/32 GB):
 * - <= 8 GB (e.g., RX 9060 / 9060 XT 8 GB): 1024 MiB floor (1536 with GPU vision), work capped at 1280 MiB so reserves do not eat 25% of VRAM.
 * - <= 12 GB: 1280 MiB floor (1792 with GPU vision), work capped at 1536 MiB.
 * - <= 16 GB (e.g., RX 9070 / RX 9070 XT 16 GB): 1536 MiB floor (2048 with GPU vision), work capped at 1536 MiB (preserves #10791 Wayland safety).
 * - > 16 GB (e.g., 20/24 GB and 32 GB Radeon AI PRO R9700): 1024 MiB floor (2048 with GPU vision), work capped at 2048 MiB (prevents 20% = 6.4 GiB waste on 32 GB).
 */
export function displayVramTier(minVramGb){
 if(!Number.isFinite(minVramGb)||minVramGb<=0)return {floor:1536,picturesFloor:2048,workCap:1536};
 if(minVramGb<=8.5)return {floor:1024,picturesFloor:1536,workCap:1280};
 if(minVramGb<=12.5)return {floor:1280,picturesFloor:1792,workCap:1536};
 if(minVramGb<=16.5)return {floor:1536,picturesFloor:2048,workCap:1536};
 return {floor:1024,picturesFloor:2048,workCap:2048};
}

/** Recommended operating tier for latest-gen AMD VRAM sizes (8, 12, 16, 20-24, 32 GB, and UMA). */
export function recommendedAmdVramProfile(vramGb, { drivesDisplay = true, unified = false } = {}) {
 const gb = Number(vramGb) || 0;
 if (unified) return { tier: 'uma', reserveMib: 0, recommendedContext: 65536, recommendedKv: 'int8', visionMode: 'gpu', defaultParallel: 2 };
 const tier = displayVramTier(gb);
 const reserveMib = !drivesDisplay ? COMPUTE_ONLY_RESERVE_MIB : tier.floor;
 if (gb <= 8.5) return { tier: '8gb', reserveMib: !drivesDisplay ? 384 : tier.floor, recommendedContext: 32768, recommendedKv: 'q4_0', visionMode: 'cpu', defaultParallel: 1 };
 if (gb <= 12.5) return { tier: '12gb', reserveMib, recommendedContext: 32768, recommendedKv: 'k8v4', visionMode: 'adaptive', defaultParallel: 1 };
 if (gb <= 16.5) return { tier: '16gb', reserveMib, recommendedContext: 65536, recommendedKv: 'int8', visionMode: 'adaptive', defaultParallel: 1 };
 if (gb <= 24.5) return { tier: '24gb', reserveMib, recommendedContext: 131072, recommendedKv: 'int8', visionMode: 'gpu', defaultParallel: 2 };
 return { tier: '32gb+', reserveMib, recommendedContext: 131072, recommendedKv: 'int8', visionMode: 'gpu', defaultParallel: 4 };
}

/** What the app keeps free when the person asked for nothing: [work, performance]. A card that drives a display (or is not known to be headless) gets a
 *  tier-bounded reserve (1024 MiB on 8 GB, 1280 MiB on 12 GB, 1536 MiB on 16 GB, 1024 MiB above 16 GB; capped at 2048 MiB in "work" above 16 GB so 24/32 GB cards
 *  do not sacrifice 4.8-6.4 GiB). A card the probe says drives no display (e.g., monitor on Ryzen X3D iGPU) keeps 512 MiB (700 with pictures) on either profile. */
export function defaultReserves(config,hardware,baselineReserve=0){
 const placement=Array.isArray(config.gpu)?config.gpu:[config.gpu??0];
 const placed=(hardware?.gpus??[]).filter(g=>placement.includes(g.index)),gpuMemory=placed.map(g=>g.vram_gb).filter(n=>Number.isFinite(n)&&n>0);
 const minVram=gpuMemory.length?Math.min(...gpuMemory):0;
 const headless=placed.length>0&&placed.every(computeOnly);   // no display on the card (the desktop is on an integrated GPU): no desktop to keep room for
 /* Only a picture reader that runs on the GPU needs VRAM of its own: the CPU reader (vision.gpu false) took the same 2048 floor and cost a 12 GB card a quarter of its expert cache (0.2.3 tuning, notes-023-tune.md). */
 const pictures=config.vision?(typeof config.vision==='object'?Boolean(config.vision.gpu):true):false;
 const tier=displayVramTier(minVram);
 const floor=headless?(pictures?ENGINE_DEFAULT_RESERVE_MIB:COMPUTE_ONLY_RESERVE_MIB):tier.floor;
 const safety=headless?floor:Math.max(pictures?tier.picturesFloor:floor,baselineReserve);
 /* A card that shares the PC's memory (Strix Halo, other APUs) has no memory of its own to keep a fifth of: that fifth is RAM, and "Leave 20% for my work" already keeps it
  *  through the RAM budget. A fifth of the shared pool here held back 16 GB of expert cache for nothing (#3510); the display floor stays. */
 const shared=placed.length>0&&placed.some(g=>g.uma===true||g.unified===true);
 /* A chip that shares the PC's memory has no memory of its own for the driver to page out of (#2065 is a display card's): the reserve is the one setup wrote into
  *  the run config (Windows Strix Halo: 700, strata_control/setup_config.py UMA_WIN_RESERVE_MIB, pictures on or off), on both profiles, so the app's Load starts the
  *  engine as `strata launch` does (QAGUI-STRIX 11-09: the Load made it 1024, 2048 with pictures). A config with none of setup's (an old one): the one setup would
  *  write for this chip, which Control's hardware report carries (setup_reserve_mib, one-card runs only, as setup's rule); without that (Linux, an older Control)
  *  the floor below, as before (with no reserve at all a Windows engine applies its own 2560 MiB floor, which hung UD-Q4_K_XL on Strix Halo: G16). */
 if(shared){const own=baselineReserve>0?baselineReserve:placement.length===1&&placed.length===1&&wholeMib(placed[0].setup_reserve_mib)>0?wholeMib(placed[0].setup_reserve_mib):null;if(own!==null)return {work:own,performance:own};}
 /* "work" keeps up to a fifth of the card, bounded by the tier cap (1280 on 8 GB, 1536 on 12-16 GB, 2048 above 16 GB). */
 const fifth=minVram>0?Math.floor(minVram*1024*.2):0;
 return {work:minVram>0&&!headless&&!shared?Math.max(safety,Math.min(fifth,tier.workCap)):safety,performance:safety};
}

/** The reserve the person asked for (null: nothing) and the default for each profile. A 0.2.0-beta file has the key and the same number in "args" with no note that the
 *  app wrote them: a number that is one of the app's two defaults is the app's, any other is the person's. */
export function reserveChoice(config,hardware,values={},baselineReserve=0){
 const defaults=defaultReserves(config,hardware,config.ui_resource_baseline?.reserve??baselineReserve);
 const asked=candidateReserve(config,values,new Set([defaults.work,defaults.performance]));
 return {asked,defaults};
}
export const explicitReserve=(config,values={},hardware=null)=>reserveChoice(config,hardware,values).asked;

/** True when the probe says this card drives no display: only compute runs on it. Unknown counts as a display card. */
const computeOnly=g=>g?.drives_display===false;

/**
 * Physical-core worker sizing with AMD 3D V-Cache (X3D) CCD awareness:
 * - On asymmetric dual-CCD X3D CPUs (7900X3D/7950X3D/9900X3D/9950X3D), "work" mode caps workers to the 96 MiB V-Cache CCD
 *   (vcacheCores - 1) to avoid cross-CCD Infinity Fabric thrashing while leaving the frequency CCD free for desktop/UI/IO.
 * - Opt-in `x3dVcacheOnly: true` in "performance" pins worker count to the full V-Cache CCD physical core count (e.g. 8 on 9950X3D).
 * - Single-CCD X3D (7800X3D/9800X3D) and standard CPUs keep physical-core 80% ceiling in "work" (never SMT threads).
 */
export function x3dPoolWorkers(cpu, profile, { x3dVcacheOnly = false } = {}) {
 const cores = Number(cpu?.cores) || 0;
 const vcacheCores = Number(cpu?.vcacheCores) || 0;
 if (profile === 'performance') {
  if (x3dVcacheOnly && cpu?.x3d && vcacheCores > 1) return vcacheCores;
  return null;
 }
 if (profile !== 'work' || cores <= 1) return null;
 if (cpu?.x3d && cpu?.asymmetricCcd && vcacheCores > 1) {
  return Math.max(1, Math.min(vcacheCores - 1, Math.ceil(vcacheCores * 0.85)));
 }
 return Math.max(1, Math.min(cores - 1, Math.ceil(cores * 0.8)));
}

/** Headroom is a worker/memory budget, not a hard utilisation throttle. */
export function resourceSettings(config,hardware,profile,model={},values={}){
 if(!['work','performance'].includes(profile))throw new Error('Choose a resource preference.');
 /* Hy4-Flash (strata-hy4), Inkling-2-Mini (strata-inkling), Ling-3.2-Air (strata-ling32) and Qwen4-35B-A3B (strata-q4-lite) take none of these Flash-Next options: their arguments stay as setup wrote them. */
 if(isNativeStrata(config))return {args:[...(config.args??[])],ui_resource_baseline:{}};
 const args=[...(config.args??[])];
 const remove=flag=>{for(let at=args.indexOf(flag);at>=0;at=args.indexOf(flag))args.splice(at,2);};
 const value=flag=>{const at=args.indexOf(flag);return at>=0?Number(args[at+1])||0:0;};
 const first=reserveChoice(config,hardware,values).asked;
 const baseline=config.ui_resource_baseline??{workers:value('--pool-workers'),reserve:first!==null?0:Math.max(Number(config.vram_reserve_mib)||0,value('--vram-reserve-mib'))};
 const {asked,defaults}=reserveChoice(config,hardware,values,baseline.reserve);
 if(profile==='performance'&&config.ui_resource_profile==='work'){
  remove('--pool-workers');if(baseline.workers>0)args.push('--pool-workers',String(baseline.workers));
 }
 const workers=x3dPoolWorkers(hardware?.cpu,profile,{x3dVcacheOnly:Boolean(values?.x3dVcacheOnly)});
 if(workers!==null){
  const at=args.indexOf('--pool-workers'),previous=at>=0?Number(args[at+1]):0;
  remove('--pool-workers');
  args.push('--pool-workers',String(previous>0?Math.min(previous,workers):workers));
 }
 // Preserve calibrated worker counts and the installation's safety/vision reserve.
 /* A reserve the person set is theirs, 0 included: no floor and no share of the card (#3215 #3270). Without one the card gets the safety default (defaultReserves). */
 const reserve=asked!==null?asked:defaults[profile];
 remove('--vram-reserve-mib');args.push('--vram-reserve-mib',String(reserve));
 // RAM: "leave 20% for my work". An engine that knows the setting (RAM_KEEP_MIN_ENGINE and newer) is asked to keep W GiB of the RAM free, W = ramKeepGib(RAM), as the env STRATA_RAM_KEEP_GIB: it decides from
 // the RAM that is free at its start, not from the PC's total, using the full RAM copy of the experts (the arena) only if W GiB stay free after it and otherwise keeping the hottest experts in a RAM copy
 // that leaves max(W, its own safety headroom) free. An env variable and not the flag --ram-keep-gib, so that an engine without the setting never meets an argument it does not know. The engine in use
 // is the one the Engine tab selected (its version, model.engineVersion, or the folder named in the run config's exe); an older engine, or one whose version cannot be read, gets the rule of 0.2.9
 // unchanged, which every engine understands: a RAM budget of 80% of the PC (--resident-budget-gib, which implies --mmap-experts) when the model's experts do not fit there (the setup rule: experts plus
 // 10 GB), and a STRATA_RESIDENT_HEADROOM_GIB of 20% of the RAM. Full performance (and `strata serve`) pass nothing: the whole system, the arena whenever it fits; either rule is taken out again.
 if(baseline.ramBudget)remove('--resident-budget-gib');
 let env=null;
 const dropEnv=name=>{if(config.env&&name in config.env){env={...(env??config.env)};delete env[name];}};
 if(baseline.ramHeadroom)dropEnv('STRATA_RESIDENT_HEADROOM_GIB');
 if(baseline.ramKeep)dropEnv('STRATA_RAM_KEEP_GIB');
 const ram=Number(hardware?.ram_gb)||0,arena=Number(model?.arenaGb)||0;let ramKeep=false,ramBudget=false,ramHeadroom=false;
 // The person's own RAM choice wins: a RAM mode or --ram-keep-gib in their args, and STRATA_RAM_KEEP_GIB or STRATA_RESIDENT_HEADROOM_GIB of theirs in the env (the engine reads those first).
 const mineEnv=Boolean((env??config.env)?.STRATA_RAM_KEEP_GIB);
 const modes=['--resident-experts','--mmap-experts','--resident-budget-gib','--ram-keep-gib'];
 if(profile==='work'&&ram>0&&arena>0&&!modes.some(f=>args.includes(f))){
  if(engineKnowsRamKeep(engineVersionOfExe(config?.exe)??model?.engineVersion)){
   if(!mineEnv){env={...(env??config.env??{}),STRATA_RAM_KEEP_GIB:String(ramKeepGib(ram))};ramKeep=true;}
  }else if(ram*.8<arena+10){
   args.push('--resident-budget-gib',String(Math.max(8,Math.min(Math.floor(ram*.8)-10,Math.floor(arena/1.073741824)))));ramBudget=true;
   if(!(env??config.env)?.STRATA_RESIDENT_HEADROOM_GIB){env={...(env??config.env??{}),STRATA_RESIDENT_HEADROOM_GIB:String(Math.ceil(ram*.2))};ramHeadroom=true;}
  }
 }
 return {args,vram_reserve_mib:reserve,...(asked!==null?{}:{ui_reserve_applied:reserve}),...(env?{env}:{}),ui_resource_baseline:{...baseline,ramBudget,ramHeadroom,ramKeep}};
}

/** The `args` of the config of THIS start, with the RAM budget "Leave 20% for my work" runs with. setup writes two numbers (setup.py resident_budget_gib, the one place of the rule, so the app holds
 *  no copy of it): --resident-budget-gib in "args" is the RAM less 17 GB (47 on 64 GB), which `strata launch`, `strata serve`, Docker and "Full performance" use, and "ui_budget_work_gib" is the
 *  earlier rule, the RAM less 24 GB (40; 16.6 GiB really free under a 64 GiB limit, against 9.3 GiB at 47). "work" starts the engine with the second; the swap is made on the started copy only and
 *  is never saved (resourceSettings, which is what every write of the run config takes, does not touch the budget), so a Terminal start of the same file reads setup's number.
 *  Left as it is: any other profile; a config with no work number (a 0.2.16 install that was not moved yet, a budget the person asked setup for, a layer split, unified memory where both rules are 24);
 *  a budget of the person's (user_args, or a change of "args" since the file was written, as capture() reads them); a --ram-keep-gib of theirs, or a STRATA_RAM_KEEP_GIB /
 *  STRATA_RESIDENT_HEADROOM_GIB of theirs in the env (their RAM setting says how much to leave: no number of ours). `cfg` is the config of the start, its env after resourceSettings.
 *  Returns `cfg.args` itself when nothing changes, else a new list. */
export function launchBudgetArgs(cfg,profile){
 const args=Array.isArray(cfg?.args)?cfg.args:[],work=Number(cfg?.ui_budget_work_gib),at=args.indexOf('--resident-budget-gib'),have=at>=0?Number(args[at+1]):NaN;
 if(profile!=='work'||!(work>0)||!Number.isFinite(have)||have===work)return cfg?.args;
 if(flagValue(capture(cfg),'--resident-budget-gib')!==null||args.includes('--ram-keep-gib')||cfg.env?.STRATA_RAM_KEEP_GIB||cfg.env?.STRATA_RESIDENT_HEADROOM_GIB)return cfg.args;
 const next=[...args];next[at+1]=String(work);return next;
}

/** The RAM, in GiB, "Leave 20% for my work" asks the engine to keep free: a fifth of the PC's RAM rounded up, never under 5 or over 8
 *  (5 at 24 GB, 7 at 32 GB, 8 at 64 GB and above). The engine adds it to the arena's need and, when the arena does not fit, leaves it free beside the RAM copy. It is sent as the env variable STRATA_RAM_KEEP_GIB. */
export const ramKeepGib=ram=>Math.min(8,Math.max(5,Math.ceil((Number(ram)||0)*.2)));

export function validRamReserve(value) {
 return Number.isSafeInteger(value)&&value>0;
}

/** Apply the shared reserve to the launch copy. Clearing it restores the saved model options. */
export function withRamReserve(config,reserve) {
 if(!validRamReserve(reserve))return config;
 const env={...config.env,STRATA_RAM_KEEP_GIB:String(reserve)};
 if(env.STRATA_RESIDENT_HEADROOM_GIB!==undefined&&Number(env.STRATA_RESIDENT_HEADROOM_GIB)<reserve)
  env.STRATA_RESIDENT_HEADROOM_GIB=String(reserve);
 const flag='--ram-keep-gib';
 const args=setFlag(config.args,flag,null);
 const user=Array.isArray(config[USER_KEY])?{[USER_KEY]:setFlag(config[USER_KEY],flag,null)}:{};
 return {...config,...user,args,env};
}

/** The first engine version that reads STRATA_RAM_KEEP_GIB / --ram-keep-gib (the setting was added in 0.1.56, the engine of the 0.2.9 update; the released 0.2.9 engine is 0.1.55). An engine older than this, or one whose version cannot be read, gets the
 *  rule of 0.2.9 instead. Lower it (or raise the engine's version) only together with the release that carries the setting. */
export const RAM_KEEP_MIN_ENGINE='0.1.56';
/** True when the engine with this version string knows the setting. Unknown or unreadable: false (the 0.2.9 rule works on every engine, an ignored env variable would keep no room). */
export function engineKnowsRamKeep(version){
 const have=parseEngineVersion(version),need=parseEngineVersion(RAM_KEEP_MIN_ENGINE);
 if(!have||!need)return false;
 for(let i=0;i<4;i++){const a=have[i]??0,b=need[i]??0;if(a!==b)return a>b;}
 return true;
}
/** The version in the folder a run config's exe names (.../engine/0.1.55-windows-x86_64-cuda-cuda13/strata.exe), or null (the exe "component:strata-engine" means the active engine, whose version the caller gives). */
export const engineVersionOfExe=exe=>{const m=/engine[\\/](\d+(?:\.\d+)+)-/.exec(String(exe??''));return m?m[1]:null;};


/* One automatic second try after a start that died. Returns null when there is nothing safer to try (the caller then reports the first
   failure as it was) or {config, words, detail}: the same run config with ONE safer memory setting, a sentence for the user and the
   technical line for Details. The caller tries once and never again, and does not save this config. */
export function saferStart(config,hardware,model,failure){
 const text=String(failure??'');
 // The engine refused an oversized prompt chunk at the start (an APU whose pool the expert cache fills; the person or the environment named the chunk): the same chunk would fail again, and a memory setting is not the cause.
 if(/prompt chunk does not fit/i.test(text))return null;
 // A start that died for a reason that is not memory (a missing or bad DLL, a crash, a blocked file) is not helped by a memory setting, and must not be called a memory failure.
 if(/0xC0000135|0xC000007B|0xC0000142|0xC000001D|0xC0000005|0xC0000409|0xC0000022|error while loading shared libraries|cannot open shared object file|\bENOENT\b|exit code 127|exit code 139|illegal instruction/i.test(text))return null;
 const ranOut=/out of memory|memory guard|\boom\b|\bkilled\b|exit code 137|cannot allocate|not enough memory|bad_alloc|insufficient memory|no VRAM (?:is|was) left/i.test(text),first=ranOut?'The first start ran out of memory':'The first start did not finish';
 // Native Strata families (Qwen4, Hy4, Ling32, NemoChonk) have no Flash-Next resident budget flag, but on tight 8-16 GB cards stepping down an oversized context (128K -> 64K -> 32K) can rescue an OOM load.
 if(isHy4(config)||isLing32(config)||isQwen4(config)||isNemochonk(config)){
  if(!ranOut)return null;
  const args=[...(config.args??[])];
  const flagIdx=args.findIndex(a=>a==='--max-context'||a==='--context');
  const curCtx=flagIdx>=0&&flagIdx+1<args.length?Number(args[flagIdx+1])||0:Number(config.max_context??config.context)||0;
  if(!(curCtx>32768))return null;
  const nextCtx=curCtx>65536?65536:32768;
  const nextCfg={...config,args};
  if(flagIdx>=0&&flagIdx+1<args.length)args[flagIdx+1]=String(nextCtx);
  else if(config.max_context)nextCfg.max_context=nextCtx;
  else if(config.context)nextCfg.context=nextCtx;
  else args.push('--max-context',String(nextCtx));
  return {config:nextCfg,words:`${first}, so Strata started again with a shorter conversation context (${nextCtx} tokens, was ${curCtx}). Nothing is saved; change it in the model's settings if you want it permanently.`,detail:`context ${nextCtx} (was ${curCtx})`};
 }
 if(!/server_exited|exited before|died before|engine stopped|pinned-memory-exhausted|mapped staging|out of memory|memory guard|\bkilled\b/i.test(text))return null;
 // The engine stopped because the GPU's expert cache got no room (a 8-12 GB card with reserve and pictures on): ask for less kept free
 // (floor 768 MiB on <= 8 GB cards, 1024 MiB above so the driver does not page VRAM to RAM, #2065) and, when that is not enough, a shorter context. Never saved.
 if(/no VRAM (?:is|was) left for the expert cache|needs the profile-filled VRAM expert tier/i.test(text)){
  const args=[...(config.args??[])],at=args.indexOf('--vram-reserve-mib'),cur=at>=0?Number(args[at+1])||0:Number(config.vram_reserve_mib)||0;
  const placement=Array.isArray(config.gpu)?config.gpu:[config.gpu??0];
  const placed=(hardware?.gpus??[]).filter(g=>placement.includes(g.index)).map(g=>Number(g.vram_gb)).filter(n=>Number.isFinite(n)&&n>0);
  const minFloor=placed.length&&Math.min(...placed)<=8.5?768:1024;
  const short=Number((text.match(/about (\d+) MiB more than this card has free/)??[])[1])||700,need=short+256;
  const notes=[];let left=need;
  if(cur>minFloor){const next=Math.max(minFloor,cur-need);left=need-(cur-next);if(next<cur){if(at>=0)args[at+1]=String(next);else args.push('--vram-reserve-mib',String(next));notes.push(`${next} MiB of graphics memory kept free for other programs (was ${cur})`);}}
  const cx=args.indexOf('--max-context'),ctx=cx>=0?Number(args[cx+1])||0:0,sess=text.match(/takes (\d+) MiB at (\d+) tokens/);
  if(left>0&&ctx>16384&&sess){
   const session=Number(sess[1]),tokens=Number(sess[2]);let next=ctx;
   while(next>16384&&session*(ctx-next)/tokens<left)next=Math.max(16384,Math.floor(next/2));
   if(next<ctx){args[cx+1]=String(next);notes.push(`a shorter conversation context (${next} tokens, was ${ctx})`);}
  }
  if(!notes.length)return null;
  return {config:{...config,args},words:`This graphics card had no room left for the model's expert cache, so Strata started again with ${notes.join(' and ')}. Nothing is saved; change it in the model's settings if you want it permanently.`,detail:notes.join('; ')};
 }
 const args=[...(config.args??[])],env={...(config.env??{})};
 const ram=Number(hardware?.ram_gb)||0,arena=Number(model?.arenaGb)||0;
 // Windows lets a program lock only about half the RAM for the graphics card; the engine pins the model's experts up to that.
 // When it ran out of locked memory, pin less of them: they stay in RAM, a little slower to reach.
 if(/pinned-memory-exhausted|mapped staging/i.test(text)&&!env.STRATA_ARENA_PIN_GIB){
  const hint=Number((text.match(/STRATA_ARENA_PIN_GIB=(\d+)/)??[])[1]);
  const gib=hint>0?hint:ram>0?Math.max(4,Math.floor(ram/2)-8):16;
  env.STRATA_ARENA_PIN_GIB=String(gib);
  return {config:{...config,env},words:`Windows would not lock as much memory as the model asked for, so Strata started again and locks ${gib} GB of the model instead of all of it. Replies may start a little slower.`,detail:`STRATA_ARENA_PIN_GIB=${gib}`};
 }
 if(['--resident-experts','--mmap-experts'].some(f=>args.includes(f)))return null;
 const at=args.indexOf('--resident-budget-gib');
 if(at>=0){
  const next=Math.floor((Number(args[at+1])||0)*.7);if(next<8)return null;
  args[at+1]=String(next);
  return {config:{...config,args},words:`${first}, so Strata started again and keeps less of the model in RAM (${next} GB); more of it is read from the SSD, which is slower.`,detail:`--resident-budget-gib ${next}`};
 }
 if(!(ram>0&&arena>0))return null;
 const budget=Math.max(8,Math.floor(ram*.5)-4);if(budget>=arena)return null;
 args.push('--resident-budget-gib',String(budget));
 return {config:{...config,args},words:`${first}, so Strata started again in low-memory mode: ${budget} GB of the model stays in RAM and the rest is read from the SSD. It is slower, but it should load.`,detail:`--resident-budget-gib ${budget}`};
}

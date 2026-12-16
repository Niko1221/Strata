import { nativeServingPolicy, servingSettingsView, assertServingSettings, applyServingPatch, servingValue, SERVING_FLAGS } from './native-serving-policy.mjs';
import { validateNativeSettings } from './native-settings.mjs';
import { probeQ36Capabilities, verifiedQ36MemoryCapability } from './q36-kv-capabilities.mjs';
import { q36FileSha256 } from './q36-run-contract.mjs';
import { steeringView, admitSteering } from './activation-steering.mjs';
import { PROJECTION_KEY, projectionView, projectionRequested, clearOwnedProjection, admitProjection, probeRefusalProjection } from './refusal-projection.mjs';

// These stored overrides must remain visible even when the selected adapter cannot use them.
const overrides = Object.keys(SERVING_FLAGS);
const flags = new Set(Object.values(SERVING_FLAGS).flat());
export function storedServingValues(config) {
  return Object.fromEntries(overrides.map(key => [key, servingValue(config,key)]));
}

export function createServingSettings({record, nativeFields, catalog, control, repo, save, steeringContext, probe = probeQ36Capabilities}) {
  const knownMemory = new Map();
  function projectionContext(model,cfg,policy,selected) {
    const {family,exe,probe=probeRefusalProjection}=steeringContext(model,policy);
    const root=control?.control?.dir ?? repo();
    const target=selected??exe;
    const trusted=target && (!cfg.exe||cfg.exe==='component:strata-engine'||cfg.exe===target);
    const capability=policy.id==='q38' && trusted ? probe(target) : null;
    return {root,policy,family,backend:cfg.backend,capability};
  }
  function familyOf(model) {
    return catalog()?.families?.find(f => f.sizes?.some(s => s.id === model))?.family ?? null;
  }
  async function inspect(model,config) {
    const family = familyOf(model);
    let policy = nativeServingPolicy(config,family);
    if (policy.id === 'q36') {
      // Do not execute a path taken from a user-editable settings file on a GET.
      const engine = control ? await control.engine() : null;
      const exe = engine?.usable ? engine.engine?.exe : null;
      const result = await probe(exe);
      const kv = result?.kvCapability ?? (result?.schema === 1 ? result : null);
      const memory = verifiedQ36MemoryCapability(result?.memoryCapability, exe ? q36FileSha256(exe) : null);
      knownMemory.set(model,{exe,memory});
      policy = nativeServingPolicy(config,family,kv,memory);
    }
    return policy;
  }
  async function settingsKv(model) {
    const { config } = record(model);
    const policy = await inspect(model,config);
    const view = servingSettingsView(config,policy,nativeFields());
    await selectRunner(model,policy);
    const activationSteering=steeringView(config,steeringContext(model,policy));
    const refusalProjection = projectionView(config,projectionContext(model,config,policy));
    if(config.activation_steering?.enabled)Object.assign(refusalProjection,{supported:false,reason:'Turn off activation steering first.'});
    view.fields.push({id:PROJECTION_KEY,label:'Refusal-direction removal',type:'boolean',supported:refusalProjection.supported,unavailableReason:refusalProjection.reason});
    return {...view,activationSteering,refusalProjection,q36KvCapability:policy.kvCapability ?? {status:'unknown',quality:'experimental-unqualified'},q36MemoryCapability:policy.memoryCapability};
  }
  // Save-time verification and the synchronous path share the same schema. No
  // capability is inferred from an arbitrary filename or an earlier GET.
  function checkedCandidate(model,config,patch,policy) {
    const candidate = applyServingPatch(config,patch);
    const active = policy ?? nativeServingPolicy(config,familyOf(model));
    assertServingSettings(candidate,active);
    return checkedVectors(model,candidate,active);
  }
  function checkRequest(model,values,captured) {

    const config = captured ?? record(model).config;
    const patch = validateNativeSettings(values ?? {});
    const candidate = applyServingPatch(config,patch);
    const known = knownMemory.get(model);
    const memory = known?.memory && known.exe ? verifiedQ36MemoryCapability(known.memory,q36FileSha256(known.exe)) : null;
    const policy = nativeServingPolicy(config,familyOf(model),null,memory);
    checkedVectors(model,candidate,policy);
    // Only check negotiated fields here; other adapters have their own load validators.
    if (overrides.some(k => candidate[k] != null) || [candidate.args,candidate.user_args].some(list => Array.isArray(list) && list.some(v => flags.has(String(v).split('=')[0]))))
      assertServingSettings(candidate,policy,{negotiating:true,memoryKnown:!!known});
  }
  async function selectRunner(model,policy) {
    if(policy.id!=='q38dense' || !control)return;
    const runner=await control.engine({backend:'cuda',nativeRunner:'qwen38_dense'}).catch(()=>null);
    steeringContext(model,policy,runner?.usable?runner.engine?.exe:null);
  }
  async function saveChecked(model,input) {
    if (!input || typeof input !== 'object' || Array.isArray(input)) throw new Error('Native settings must be an object.');
    // The GUI names the switch refusal_projection; older clients post the storage key.
    if(Object.hasOwn(input.values??{},'refusal_projection') && input.values[PROJECTION_KEY]===input.base?.[PROJECTION_KEY]){
      const values={...input.values};delete values[PROJECTION_KEY];input={...input,values};
    }

    const before = record(model);
    const policy = await inspect(model,before.config);
    if(input.values?.activation_steering?.enabled ?? before.config.activation_steering?.enabled)await selectRunner(model,policy);
    const current = record(model);
    if (current.path !== before.path || JSON.stringify(current.config) !== JSON.stringify(before.config))
      throw new Error('The settings changed while checking the engine. Read them again before saving.');
    return save(model,input,policy);
  }
  function checkedVectors(model,candidate,policy){
    const root=control?.control?.dir ?? repo();
    if(candidate[PROJECTION_KEY]===false)candidate=clearOwnedProjection(candidate,root);
    admitSteering(candidate,steeringContext(model,policy));
    if(projectionRequested(candidate,root))admitProjection(candidate,projectionContext(model,candidate,policy));
    return candidate;
  }
  return {settingsKv,saveChecked,checkedCandidate,checkRequest,inspectServing:inspect,projectionContext};
}

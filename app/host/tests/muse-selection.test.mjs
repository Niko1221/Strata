import test from 'node:test';
import assert from 'node:assert/strict';
import { museSelection } from '../server/muse-selection.mjs';
import { NATIVE_FIELDS, SPEED_SWITCHES } from '../server/native-settings.mjs';
const main = {index:0,name:'GPU A',bus:'0000:01:00.0'};
const helper = {index:1,name:'GPU B'};
const query = async()=>({stdout:'0, 00000000:01:00.0, GPU A\n1, 00000000:04:00.0, GPU B\n'});
const options = {cards:[helper,main],qsa:true,vramOnly:false,ram:12288,vram:null};
test('Muse preserves helper-first PCI order and excludes off cards',async()=>{
 const env={STRATA_MUSE_DEVICE:'0',STRATA_MUSE_GPUS:'0,1',STRATA_MUSE_QSA_INDEX:'local'};
 const {local}=await museSelection(options,env,query);
 assert.equal(local.STRATA_MUSE_GPUS,'0000:04:00.0,0000:01:00.0');
 assert.equal(local.STRATA_MUSE_DEVICE,undefined);
 assert.equal(local.STRATA_MUSE_RAM_BUDGET_MIB,'12288');
 assert.equal(env.STRATA_MUSE_GPUS,'0,1');
 const one=await museSelection({...options,cards:[main],qsa:false,vramOnly:true},env,query);
 assert.equal(one.local.STRATA_MUSE_GPUS,main.bus);
 assert.equal(one.local.STRATA_MUSE_QSA_INDEX,'off');
 assert.equal(one.local.STRATA_MUSE_RAM_BUDGET_MIB,undefined);
});
test('Muse rejects stale, duplicate, malformed and missing cards or budgets',async()=>{
 for(const diff of [{cards:[main,main]},{cards:[{...main,bus:'0000:04:00.0'}]},{cards:[]},{cards:[{...main,name:'GPU B'}]},{ram:-1},{vram:'--model'},{ctx:512},{ctx:2000000},{ctx:'32768'}])
   await assert.rejects(museSelection({...options,...diff},{},query));
});
test('Muse accepts valid context length up to 1M model-card limit and forwards STRATA_MUSE_CTX',async()=>{
 const res=await museSelection({...options,ctx:32768},{},query);
 assert.equal(res.ctx,32768);
 assert.equal(res.local.STRATA_MUSE_CTX,'32768');
 const maxCtx=await museSelection({...options,ctx:1048576},{},query);
 assert.equal(maxCtx.ctx,1048576);
 assert.equal(maxCtx.local.STRATA_MUSE_CTX,'1048576');
 const def=await museSelection(options,{},query);
 assert.equal(def.ctx,8224);
});
test('expert catalog retains the v0.2.35 field and speed switch ids',()=>{
 const ids=new Set([...NATIVE_FIELDS,...SPEED_SWITCHES].map(f=>f.id));
 for(const id of 'reasoning_budget_tokens fit_max_tokens anthropic_thinking effort_position aliases idle_unload_s lazy_load mtp ling_mtp effort nemo_effort q4_mtp q4_loop ling_skip thinking drafting batchMtp parallel engine_silence_s api_monitor layer_split gpu_order split_skip_if_fits vram_elastic vram_reserve_mib prompt_cache_spread vision_tokens vision_min_tokens mcp_timeout_s mcp_max_rounds mcp_max_result_chars faster_long_prompts faster_12gb_nvidia faster_radeon_9000 route_tail_skip'.split(' ')) assert.ok(ids.has(id),id);
});

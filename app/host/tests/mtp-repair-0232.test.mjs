/**
 * 0.2.32, the owner's "Auto-repair on Load": a Qwen4 .strata tier on the main engine whose draft layer (MTP) is missing while Drafting Auto means the MTP on this card is repaired IN the Load.
 * Control's plan says so (strata drafting plan: mtp_needed + mtp_repair, terminal/strata_control/qwen4_mtp_repair.py); the Load runs the installer with Drafting still Auto (no --mtp word, so the
 * person's choice stays Auto), only for the missing layer (drafterOnly: no engine step, no other model stopped), then reads the plan again. A failed download never stops the Load: one plain line,
 * the model starts without drafting, the offer stays, and the next Load tries again. Any other drafter choice in this Load (Off, On, DFlash2) is the person's and is left alone.
 */
import './helpers/isolate-profile.mjs';   // a test run never writes the owner's real Strata profile
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { qwen4MtpChoice } from '../server/qwen4.mjs';

const src = readFileSync(fileURLToPath(new URL('../server/native-control.mjs', import.meta.url)), 'utf8');
const loadBlock = src.slice(src.indexOf('let drafts=await draftPlan(args,configFile),noSplit=false;'), src.indexOf('const drafterOffer=drafterOfferOf(drafts,config,args)'));
const repairFn = src.slice(src.indexOf('async function repairMtpLayer('), src.indexOf('/* Qwen replaced the draft layer of Qwen4-35B-A3B on 2026-12-07.'));

test('the Load repairs a missing draft layer when Control says mtp_repair, whatever button started it', () => {
  assert.ok(loadBlock.length > 0 && repairFn.length > 0);
  assert.match(loadBlock, /if\(packaged&&drafts\?\.mtp_repair===true&&drafts\?\.mtp_needed===true&&isQwen4\(config\)&&qwen4MtpChoice\(config\)==='auto'/);
  assert.doesNotMatch(loadBlock.split('mtp_repair===true')[1].split('{')[0], /downloadDrafter/, 'the repair is not limited to the Models screen\'s own Load');
  const repairAt = loadBlock.indexOf('await repairMtpLayer(job,args,config,drafts?.mtp_gb===0)'), mtpAt = loadBlock.indexOf('if(args.downloadDrafter===true&&drafts?.mtp_needed===true');
  assert.ok(repairAt > 0 && mtpAt > repairAt, 'the repair runs before the existing drafter steps, which then see the repaired plan');
  assert.match(loadBlock, /await repairMtpLayer\(job,args,config,drafts\?\.mtp_gb===0\);if\(job\.state!=='running'\)return;await refresh\(true\);config=checkedSettingsConfig\(readFileSync\(recordFile\(args\.model\)\.path,'utf8'\)\);drafts=await draftPlan\(args,configFile\);/);
});

test('a Load that names another drafter choice is left alone', () => {
  assert.match(loadBlock, /\(args\.values\?\.q4_mtp===undefined\|\|args\.values\.q4_mtp==='auto'\)&&args\.values\?\.drafting===undefined/);
  assert.equal(qwen4MtpChoice({ drafting: 'off' }), 'auto', 'setup writes drafting "off" into every main config: that is DFlash2\'s word, the draft layer is still Auto');
  assert.equal(qwen4MtpChoice({ mtp: false }), 'off');
  assert.equal(qwen4MtpChoice({ mtp: true }), 'on');
  assert.equal(qwen4MtpChoice({ drafting: 'dflash2' }), 'dflash2');
});

test('the installer keeps Drafting Auto and fetches only the layer', () => {
  assert.match(repairFn, /await install\(job,\{family:fam\.family,model:size\.model,vision:[^}]*drafterOnly:true\}\)/);
  assert.doesNotMatch(repairFn, /drafter:'mtp'|mtp:'on'/, 'no --mtp word: the saved choice stays Auto (setup repairs under Auto: qwen4_main_repairs_drafter)');
  assert.match(src, /const MTP_REPAIR_SUMMARY='The draft layer \(MTP\) is missing; downloading it once so replies use it again…';/);
});

test('a layer file already on the disk (Control: mtp_gb 0) is turned back on without a download', () => {
  assert.match(src, /const MTP_REPAIR_ON='Turning the draft layer \(MTP\) back on: its file is already on this computer, nothing is downloaded…';/);
  assert.match(repairFn, /job\.summary=onDisk\?MTP_REPAIR_ON:MTP_REPAIR_SUMMARY;/);
});

test('a failed download never stops the Load and says one plain line', () => {
  assert.match(src, /const MTP_REPAIR_FAILED='The draft layer \(MTP\) could not be downloaded now, so the model starts without it\. It is tried again at the next Load\.';/);
  assert.match(repairFn, /catch\{if\(job\.state==='running'\)\{job\.drafterNote=MTP_REPAIR_FAILED;emit\(\);\}return false;\}/);
  assert.match(loadBlock, /if\(drafts\?\.mtp_needed===true\)\{job\.drafterNote=job\.drafterNote\?\?MTP_REPAIR_FAILED;\}/);
  assert.match(loadBlock, /job\.summary='Loading the model…';job\.details=undefined;emit\(\);\}/);
});

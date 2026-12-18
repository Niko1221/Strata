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
import { basename, dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { isQwen4Family, qwen4MtpChoice } from '../server/qwen4.mjs';
import { capture as captureUserArgs, flagValue, merge as mergeUserArgs } from '../server/native-user-args.mjs';

const src = readFileSync(fileURLToPath(new URL('../server/native-control.mjs', import.meta.url)), 'utf8');
const loadBlock = src.slice(src.indexOf('let drafts=await draftPlan(args,configFile),noSplit=false;'), src.indexOf('const drafterOffer=drafterOfferOf(drafts,config,args)'));
const repairFn = src.slice(src.indexOf('async function repairMtpLayer('), src.indexOf('/* Qwen replaced the draft layer of Qwen4-35B-A3B on 2026-12-07.'));

const loadSaysAutoSrc = src.slice(src.indexOf('const loadSaysAuto='), src.indexOf(';', src.indexOf('const loadSaysAuto=')) + 1);
const loadSaysAuto = new Function(`${loadSaysAutoSrc} return loadSaysAuto;`)();
const repairPlanFn = src.slice(src.indexOf('async function qwen4RepairPlan('), src.indexOf('async function repairMtpLayer('));
const draftPlanFn = src.slice(src.indexOf('async function draftPlan('), src.indexOf('async function withPlanFile('));

test('the Load repairs a missing draft layer when Control says mtp_repair, whatever button started it', () => {
  assert.ok(loadBlock.length > 0 && repairFn.length > 0 && repairPlanFn.length > 0);
  assert.match(loadBlock, /const q4RepairAsked=packaged&&isQwen4\(config\)&&qwen4MtpChoice\(config\)==='auto'&&loadSaysAuto\(args\.values\?\.q4_mtp\)&&loadSaysAuto\(args\.values\?\.drafting\);/);
  assert.match(loadBlock, /if\(q4Repair\?\.mtp_repair===true&&q4Repair\?\.mtp_needed===true\)\{/);
  assert.doesNotMatch(loadBlock.split('q4RepairAsked=')[1].split('{')[0], /downloadDrafter/, 'the repair is not limited to the Models screen\'s own Load');
  const repairAt = loadBlock.indexOf('await repairMtpLayer(job,args,config,q4Repair?.mtp_gb===0)'), mtpAt = loadBlock.indexOf('if(args.downloadDrafter===true&&drafts?.mtp_needed===true');
  assert.ok(repairAt > 0 && mtpAt > repairAt, 'the repair runs before the existing drafter steps, which then see the repaired plan');
  assert.match(loadBlock, /await repairMtpLayer\(job,args,config,q4Repair\?\.mtp_gb===0\);if\(job\.state!=='running'\)return;await refresh\(true\);config=checkedSettingsConfig\(readFileSync\(recordFile\(args\.model\)\.path,'utf8'\)\);drafts=await draftPlan\(args,configFile\);/);
});

test('0.2.32 QA (Vast RTX 5080, a 0.2.31 install updated): the repair asks Control its own plan, because draftPlan asks nothing for a Qwen4 model that is not on DFlash2', () => {
  // the cause: draftPlan returns null for every Qwen4 config whose drafter is not DFlash2 (its plan is the DFlash2 pack's), so a repair keyed on draftPlan's answer never ran
  assert.match(draftPlanFn, /if\(denseConfig\(c0\)\|\|isLing32\(c0\)\|\|\(isQwen4\(c0\)&&!q4Df2\)\)return null;/);
  assert.doesNotMatch(loadBlock.split('q4RepairAsked=')[1].split('await repairMtpLayer')[0], /drafts\?\.mtp_repair|drafts\?\.mtp_needed/, 'the decision reads qwen4RepairPlan, not draftPlan');
  assert.match(repairPlanFn, /control\.draftingPlan\(\{configPath:planFile,mode:'auto'/, 'the plan is asked with Drafting Auto');
  assert.match(loadBlock, /if\(\(await qwen4RepairPlan\(args,configFile\)\)\?\.mtp_needed===true\)\{job\.drafterNote=job\.drafterNote\?\?MTP_REPAIR_FAILED;\}/);
});

test('a Load whose Drafting menu says Auto is Auto (the Models screen sends values.drafting "auto")', () => {
  for (const v of [undefined, null, 'auto', 'Auto', ' AUTO ']) assert.equal(loadSaysAuto(v), true, String(v));
  for (const v of ['off', 'mtp', 'on', 'dflash2', '']) assert.equal(loadSaysAuto(v), false, String(v));
  // the 0.2.31-written config of that install: "drafting": "off" (DFlash2's word), no draft-layer keys: Auto
  assert.equal(qwen4MtpChoice({ drafting: 'off', model_name: 'qwen4-35b-a3b-compact', args: ['--pack', 'p', '--native', 'm/main/compact/Qwen4-35B-A3B-Compact.gguf', '--kv-grow', '--spec', '2'] }), 'auto');
});

test('a Load that names another drafter choice is left alone', () => {
  assert.equal(loadSaysAuto('off'), false);
  assert.equal(loadSaysAuto('dflash2'), false);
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

test('repair and explicit MTP installs carry the existing Qwen4 context to Setup', async () => {
  const contextFn = src.match(/function qwen4DrafterContext\(args,config\)\{[\s\S]*?^\}/m)?.[0] ?? '';
  const installFn = src.slice(src.indexOf('async function installMtpLayer('), src.indexOf('/* 0.2.32, the owner\'s "Auto-repair on Load"'));
  const install = [];
  const snapshot = { catalog: { families: [{ family: 'qwen4-35b-a3b', sizes: [{ id: 'compact', model: 'Compact' }] }] } };
  const sourceDirFn = (src.match(/export function mtpSourceDir\(config,native\)\{[\s\S]*?^\}/m)?.[0] ?? '').replace(/^export /, '');
  const create = new Function('snapshot', 'install', 'emit', 'flagValue', 'captureUserArgs', 'mergeUserArgs',
    'isQwen4Family', 'dirname', 'basename', 'join', 'existsSync', 'MTP_REPAIR_ON', 'MTP_REPAIR_SUMMARY',
    `${sourceDirFn}\n${contextFn}\n${installFn}\n${repairFn}\nreturn {repairMtpLayer,installMtpLayer};`);
  const { repairMtpLayer, installMtpLayer } = create(snapshot, async (_job, args) => install.push(args), () => {},
    flagValue, captureUserArgs, mergeUserArgs, isQwen4Family, dirname, basename, join, () => true, 'repair on disk', 'repair');
  const job = { state: 'running' };
  const args = { model: 'compact' };
  for (const [words, asked, expected] of [
    [['--max-context', '32768'], undefined, 32768],
    [['--max-ctx', '65536'], undefined, 65536],
    [['--ctx', 32768], 65536, 65536],
    [['--max-ctx', '--vision', '--max-context', '32768'], '', 32768],
    [['--max-context', '--vision'], undefined, undefined],
  ]) {
    const config = { args: [...words, '--native', join('models', 'Compact.gguf')], vision: true };
    await repairMtpLayer(job, { ...args, context: asked }, config);
    await installMtpLayer(job, { ...args, context: asked }, config, { keepRunning: true });
    assert.equal(install.length, 2);
    assert.equal(install[0].drafter, undefined);
    assert.equal(install[1].drafter, 'mtp');
    assert.equal(install[1].gguf_dir, 'models');
    for (const payload of install.splice(0)) {
      assert.equal(payload.context, expected);
      assert.equal(payload.vision, 'yes');
      assert.equal(payload.drafterOnly, true);
    }
  }
});

test('a layer file already on the disk (Control: mtp_gb 0) is turned back on without a download', () => {
  assert.match(src, /const MTP_REPAIR_ON='Turning the draft layer \(MTP\) back on: its file is already on this computer, nothing is downloaded…';/);
  assert.match(repairFn, /job\.summary=onDisk\?MTP_REPAIR_ON:MTP_REPAIR_SUMMARY;/);
});

test('a failed download never stops the Load and says one plain line', () => {
  assert.match(src, /const MTP_REPAIR_FAILED='The draft layer \(MTP\) could not be downloaded now, so the model starts without it\. It is tried again at the next Load\.';/);
  assert.match(repairFn, /catch\{if\(job\.state==='running'\)\{job\.drafterNote=MTP_REPAIR_FAILED;emit\(\);\}return false;\}/);
  assert.match(loadBlock, /if\(\(await qwen4RepairPlan\(args,configFile\)\)\?\.mtp_needed===true\)\{job\.drafterNote=job\.drafterNote\?\?MTP_REPAIR_FAILED;\}/);
  assert.match(loadBlock, /job\.summary='Loading the model…';job\.details=undefined;emit\(\);\}/);
});

test('#9852: the MTP fetch names the folder that holds the tier file, never a Strata conversion folder (metal/<tier>, main/<tier>)', () => {
  const sourceDirFn = (src.match(/export function mtpSourceDir\(config,native\)\{[\s\S]*?^\}/m)?.[0] ?? '').replace(/^export /, '');
  assert.ok(sourceDirFn.length > 0);
  const exists = new Set([join('home', 'mine')]);
  const mtpSourceDir = new Function('dirname', 'basename', 'existsSync', `${sourceDirFn}\nreturn mtpSourceDir;`)(dirname, basename, p => exists.has(p));
  const fam = join('models', 'qwen4-35b-a3b');
  assert.equal(mtpSourceDir({}, join(fam, 'metal', 'compact', 'Qwen4-35B-A3B-Compact.gguf')), fam);
  assert.equal(mtpSourceDir({}, join(fam, 'main', 'balanced', 'Qwen4-35B-A3B-Balanced.gguf')), fam);
  assert.equal(mtpSourceDir({}, join('own', 'ggufs', 'Qwen4-UD-Q4_K_XL-00001-of-00002.gguf')), join('own', 'ggufs'));
  assert.equal(mtpSourceDir({ own_gguf_dir: join('home', 'mine') }, join(fam, 'main', 'compact', 'C.gguf')), join('home', 'mine'));
  assert.equal(mtpSourceDir({ own_gguf_dir: join('gone') }, join(fam, 'metal', 'compact', 'C.gguf')), fam, 'a remembered folder that is gone is not used');
  assert.equal(mtpSourceDir({}, ''), undefined);
});

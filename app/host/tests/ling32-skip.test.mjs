// 0.2.26 Ling-3.2-Air: the Expert skip choice (Off / Medium) of the Models page and the settings. Owner 2026-12-03: an optional setting, OFF by default; Medium is the engine's --skip-tau 0.05.
// The saved form is the Terminal's (terminal/strata_cli/launch/runner.py derive_config, strata_control/ling32_fit.py): the two entries `--skip-tau 0.05` in the engine args, nothing else, so the app and
// `strata launch --expert-skip` are one setting.  What is pinned: the pure choice/patch functions (a saved config with and without the pair, the Terminal's pair, a hand-written value, the other args untouched),
// the default (no choice = no change of the config or of the engine argv), the wiring of the host and of the screens, and that the level is the Terminal's.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { ling32SkipChoice, ling32SkipTau, ling32WithSkip, withoutLing32Skip, LING32_SKIP_FLAG, LING32_SKIP_MEDIUM, LING32_SKIP_CHOICES } from '../server/ling32.mjs';
import { capture, merge, USER_KEY, WRITTEN_KEY } from '../server/native-user-args.mjs';
import { APP_OWNED_FIELDS } from '../server/native-settings.mjs';

const root = join(import.meta.dirname, '..');
const src = path => readFileSync(join(root, path), 'utf8');
const ARGS = ['--model', 'C:/m/Ling-3.2-Air-SQ-96.strata', '--ctx', '32768', '--chunk', '2048', '--tc', '16', '--tc-moe', '128', '--graph', '--mla-kernel', 'simt', '--vision', 'C:/m/Ling-3.2-Air-Vision.strata'];
const fresh = () => ({ exe: 'component:strata-ling32', arch: 'ling32', model_name: 'ling-3.2-air-sq-96', port: 8095, drafting: 'off', thinking: 'off', ling32_mtp: 'C:/m/Ling-3.2-Air-MTP.strata', args: [...ARGS], [WRITTEN_KEY]: [...ARGS] });
// what the Terminal's derive_config writes for `--expert-skip medium`: the pair in args (and, as the launcher stamps it, in the copy of what it wrote)
const terminalMedium = () => { const a = [...ARGS, '--skip-tau', '0.05']; return { ...fresh(), args: a, [WRITTEN_KEY]: [...a] }; };

test('the level is the Terminal\'s: Medium is --skip-tau 0.05, one level, Off by default', () => {
  assert.equal(LING32_SKIP_FLAG, '--skip-tau');
  assert.equal(LING32_SKIP_MEDIUM, '0.05');
  assert.deepEqual(LING32_SKIP_CHOICES, ['off', 'medium']);
  const fit = readFileSync(join(root, '..', '..', 'terminal', 'strata_control', 'ling32_fit.py'), 'utf8');
  assert.match(fit, /^SKIP_TAU_MEDIUM = 0\.05$/m, 'the Terminal\'s Medium');
  assert.match(fit, /^EXPERT_SKIP_WORDS = \("off", "medium"\)$/m, 'the Terminal offers the same two words');
  assert.match(fit, /\["--skip-tau", f"\{SKIP_TAU_MEDIUM:g\}"\]/, 'the Terminal writes the same pair');
});

test('a fresh Ling config is Off and nothing in it names the skip', () => {
  const cfg = fresh();
  assert.equal(ling32SkipChoice(cfg), 'off');
  assert.equal(ling32SkipTau(cfg.args), 0);
  assert.ok(!JSON.stringify(cfg).includes('skip-tau'));
  assert.equal(ling32SkipChoice({}), 'off');
  assert.equal(ling32SkipChoice(undefined), 'off');
});

test('Medium writes the pair into the args and into user_args, nothing else changes; Off takes both away again', () => {
  const on = ling32WithSkip(fresh(), 'medium');
  assert.equal(ling32SkipChoice(on), 'medium');
  assert.deepEqual(on.args, [...ARGS, '--skip-tau', '0.05'], 'the argv is the old one plus the pair');
  assert.deepEqual(on[USER_KEY], ['--skip-tau', '0.05']);
  assert.equal(on.args.filter(a => a === '--skip-tau').length, 1);
  assert.deepEqual(on[WRITTEN_KEY], on.args, 'what the app wrote is not taken for a hand edit later');
  for (const k of ['exe', 'arch', 'port', 'thinking', 'ling32_mtp', 'drafting']) assert.deepEqual(on[k], fresh()[k], k);
  const again = ling32WithSkip(on, 'medium');
  assert.deepEqual(again.args, on.args, 'twice is still one pair');
  assert.deepEqual(again[USER_KEY], on[USER_KEY]);
  const off = ling32WithSkip(on, 'off');
  assert.equal(ling32SkipChoice(off), 'off');
  assert.deepEqual(off.args, ARGS, 'back to the exact default argv');
  assert.equal(off[USER_KEY], undefined, 'no user option left');
  assert.deepEqual(off[WRITTEN_KEY], ARGS);
});

test('it persists: a later Load merges the saved user options back over the generated args', () => {
  const on = ling32WithSkip(fresh(), 'medium');
  const regenerated = [...ARGS];                                   // what setup or a Load generates again: no pair
  assert.deepEqual(merge(regenerated, capture(on)), [...ARGS, '--skip-tau', '0.05']);
  const off = ling32WithSkip(on, 'off');
  assert.deepEqual(merge(regenerated, capture(off)), ARGS, 'Off stays off');
});

test('the Terminal\'s pair is read as Medium, and Off removes it', () => {
  const t = terminalMedium();
  assert.equal(ling32SkipChoice(t), 'medium');
  const off = ling32WithSkip(t, 'off');
  assert.deepEqual(off.args, ARGS);
  assert.equal(ling32SkipChoice(off), 'off');
  assert.deepEqual(merge(off.args, capture(off)), ARGS, 'nothing brings it back');
  const same = ling32WithSkip(t, 'medium');
  assert.equal(same.args.filter(a => a === '--skip-tau').length, 1);
});

test('a value written by hand is shown as custom and only an explicit choice changes it', () => {
  const hand = { ...fresh(), args: [...ARGS, '--skip-tau', '0.08'] };
  assert.equal(ling32SkipChoice(hand), 'custom');
  assert.equal(ling32WithSkip(hand, 'custom'), hand, 'the menu\'s "custom" is no choice: the config stays');
  assert.equal(ling32WithSkip(hand, null), hand);
  assert.equal(ling32WithSkip(hand, 'strong'), hand);
  assert.equal(ling32SkipChoice(ling32WithSkip(hand, 'medium')), 'medium');
  assert.deepEqual(ling32WithSkip(hand, 'medium').args.filter(a => a === '0.08'), []);
  assert.equal(ling32SkipChoice(ling32WithSkip(hand, 'off')), 'off');
  assert.equal(ling32SkipChoice({ ...fresh(), args: [...ARGS, '--skip-tau', '0'] }), 'off', 'tau 0 is off');
  assert.equal(ling32SkipChoice({ ...fresh(), args: [...ARGS, '--skip-tau'] }), 'off', 'a pair without a value names nothing');
  assert.deepEqual(withoutLing32Skip(['--a', '1', '--skip-tau', '0.05', '--b']), ['--a', '1', '--b']);
  assert.deepEqual(withoutLing32Skip(['--skip-tau', '--b']), ['--b']);
});

test('other options a person set by hand stay when the skip changes', () => {
  const cfg = { ...fresh(), [USER_KEY]: ['--vram-reserve-mib', '1024'], args: [...ARGS, '--vram-reserve-mib', '1024'], [WRITTEN_KEY]: [...ARGS, '--vram-reserve-mib', '1024'] };
  const on = ling32WithSkip(cfg, 'medium');
  assert.deepEqual(capture(on).join(' '), '--vram-reserve-mib 1024 --skip-tau 0.05');
  assert.ok(on.args.includes('--vram-reserve-mib') && on.args.includes('1024'));
  const off = ling32WithSkip(on, 'off');
  assert.deepEqual(off[USER_KEY], ['--vram-reserve-mib', '1024']);
  assert.ok(!off.args.includes('--skip-tau'));
});

test('the host: a Load or a settings save with the choice writes it; a Load without one never touches the config', () => {
  const control = src('server/native-control.mjs');
  assert.match(control, /lingSkip:isLing32\(cfg\)\?ling32SkipChoice\(cfg\):undefined/, 'the installed row carries the saved choice');
  assert.match(control, /values\.ling_skip=ling32SkipChoice\(config\)/, 'the settings show it');
  assert.match(control, /else if\(key==='ling_skip'\)\{lingSkip=value\?\?'off';\}/, 'the settings save');
  assert.match(control, /if\(lingSkip!==undefined&&isLing32\(next\)\)next=ling32WithSkip\(next,lingSkip\)/);
  assert.match(control, /if\(isLing32\(cfg\)&&cfg\.ling_skip!==undefined\)\{if\(LING32_SKIP_CHOICES\.includes\(cfg\.ling_skip\)\)/, 'the start carries the Load\'s choice; no choice = no change');
  assert.match(control, /LING32_SKIP_CHOICES\.includes\(args\.values\?\.ling_skip\)&&ling32SkipChoice\(config\)!==args\.values\.ling_skip/, 'a Load saves a changed choice with the model');
  assert.match(control, /function writeConfigExact\(/, 'a removed option must not come back from the file on disk');
  assert.match(control, /ling_skip:args\.ling_skip/, 'the first load after a setup carries the choice');
  // the choice is never turned into a setup flag: setup (installArgs) takes only its own list
  assert.ok(!/allowed=\[[^\]]*skip/.test(control), 'no setup flag');
  // only a Ling config is ever touched
  assert.ok(control.includes('else if(!isLing32(cfg))delete cfg.ling_skip'), 'other families drop the key');
  assert.match(src('server/native-settings.mjs'), /id:'ling_skip',label:'Expert skip',group:'Serving',type:'enum',choices:\['off','medium','custom'\]/);
  assert.match(src('server/index.mjs'), /method==='PATCH'\)\{const saved=native\.save\(nativeSettings\[1\],await readBody\(req\)\);Promise\.resolve\(native\.refresh\?\.\(true\)\)/, 'a settings save re-reads the installed list, so the Models page shows the new choice');
  // the app owns this field (the host turns it into the run config pair): without this the settings call it "needs a newer native Strata installation" (serve/server.py never names it) and refuse to save it
  assert.ok(APP_OWNED_FIELDS.includes('ling_skip'), 'a supported settings field');
  assert.ok(APP_OWNED_FIELDS.includes('ling_mtp'), 'Draft layer (MTP) for Ling is the app\'s own too: it was disabled in the settings and a save was refused (0.2.25)');
});

test('the screens: a row next to the Draft layer, Off / Medium, only on a Ling card with an engine, and the plain explanation', () => {
  const panel = src('src/components/NativeModels.tsx'), settings = src('src/components/NativeSettings.tsx');
  assert.match(panel, /\[lingSkip, setLingSkip\] = useState\('off'\)/, 'default Off');
  assert.match(panel, /setLingSkip\(installed\.lingSkip \?\? 'off'\)/);
  assert.match(panel, /tr\("Expert skip"\)/);
  assert.match(panel, /\{ value: 'off', label: tr\("Off"\) \}, \{ value: 'medium', label: tr\("Medium"\) \}/);
  assert.match(panel, /Faster answers with a small cost in accuracy\. Off \(the default\) gives the exact answers\./);
  assert.match(panel, /\{ling\.engine_exists !== false && !ling\.mac \? <div className="native-choice__row"><div className="native-choice__col"><span className="native-choice__label">\{tr\("Expert skip"\)\}/, 'not on a Mac (its engine has no skip), not without an engine');
  assert.match(panel, /ling_skip: lingSkip/, 'a Load carries the choice only when it changed');
  assert.match(panel, /ling_skip: lingSkip \} : \{\}\), vision/, 'a download carries it only when Medium');
  assert.match(src('src/lib/qwen4.ts'), /id === 'ling_skip'/, 'only Ling shows the choice in the settings (nativeFieldShown)');
  assert.match(settings, /field\.id === 'ling_skip'/);
  assert.ok(!/tok\/s/.test(panel.slice(panel.indexOf('Expert skip'), panel.indexOf('Expert skip') + 900)), 'no speed figure in the panel');
});

test('the strings are in all ten languages and in the panel', () => {
  const dir = join(root, 'src', 'locales');
  const langs = ['en', 'de', 'fr', 'es', 'ru', 'pt', 'zh', 'ja', 'ko', 'he'];
  const cat = Object.fromEntries(langs.map(l => [l, JSON.parse(readFileSync(join(dir, `gtui-${l}.json`), 'utf8'))]));
  for (const l of langs) for (const k of ['lg22', 'lg23', 'lg24']) assert.ok(typeof cat[l][k] === 'string' && cat[l][k].length > 3, `${l} ${k}`);
  for (const l of langs.slice(1)) for (const k of ['lg22', 'lg23', 'lg24']) assert.notEqual(cat[l][k], cat.en[k], `${l} ${k} is translated`);
  assert.equal(cat.en.lg22, 'Expert skip');
  assert.equal(cat.en.lg23, 'Faster answers with a small cost in accuracy. Off (the default) gives the exact answers. Medium lets the engine skip the experts that matter least for each word it writes: about 1 word in 60 differs. Applies the next time the model loads.');
  const field = src('server/native-settings.mjs');
  assert.ok(field.includes(cat.en.lg23), 'the settings hint is the same sentence');
  assert.ok(src('src/components/NativeModels.tsx').includes(cat.en.lg23));
});

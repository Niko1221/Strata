import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, mkdirSync, readFileSync, symlinkSync, writeFileSync } from 'node:fs';
import { join, resolve, sep } from 'node:path';
import { createHash } from 'node:crypto';
import { nativeFixture } from './helpers/native-fixture.mjs';
import { inspectConversationCache } from '../server/conversation-cache.mjs';

const controlRoot = resolve('../../terminal');
const modulePath = 'strata_control/conversation_cache.py';
const installed = existsSync(join(controlRoot, modulePath));
const model = 'iq2_xs';
const digest = value => createHash('sha256').update(value).digest('hex');

test('only an installed Inkling model with a compatible Control may manage disk storage', async t => {
  const f = nativeFixture();
  t.after(f.cleanup);
  await f.control.refresh(true);
  await assert.rejects(f.control.conversationCache('../other'), /installed/);
  await assert.rejects(f.control.conversationCache(model), /does not support/);
  writeFileSync(join(f.repo, 'strata-iq2_xs.json'), JSON.stringify({arch:'inkling2_loop', args:['--native','x.strata']}));
  await assert.rejects(f.control.conversationCache(model), /Update Strata Control/);
});

test('Control and host bind a cache confirmation to exact settings, preserve unrelated files and respect retention overrides',
  { skip: !installed && 'Requires the integrated Terminal adapter' }, async t => {
  const f = nativeFixture();
  const previous = {...process.env};
  t.after(async () => { process.env = previous; await f.cleanup(); });
  const dir = f.directory;
  const python = process.env.STRATA_PYTHON || (process.platform === 'win32' ? 'python.exe' : 'python3');
  Object.assign(process.env, {XDG_STATE_HOME:dir, LOCALAPPDATA:dir, STRATA_PYTHON:python,
    PYTHONDONTWRITEBYTECODE:'1', PYTHONPATH:controlRoot});
  delete process.env.STRATA_CONVERSATION_CACHE_GB;
  symlinkSync(join(controlRoot,'strata_control'),join(f.repo,'strata_control'),process.platform === 'win32' ? 'junction' : 'dir');
  const path = join(f.repo, 'strata-iq2_xs.json');
  const raw = JSON.stringify({arch:'inkling2_loop',backend:'cuda',conversation_cache_gb:3,
    args:['--native',join(f.repo,'my model.strata')]});
  writeFileSync(path, raw);
  await f.control.refresh(true);
  const inspect = (mode='inspect',version) => f.control.conversationCache(model,{mode,version});
  const first = await inspect();
  assert.ok(first.location.startsWith(dir + sep));
  assert.equal(first.limitBytes, 3 * 2**30);
  const child = join(first.location, 'a'.repeat(64));
  mkdirSync(child, {recursive:true});
  const cached = join(child, 'conv-0a0a0a0a0a0a0a0a.inc');
  const other = join(child, 'history.json');
  writeFileSync(cached, 'data');
  writeFileSync(other, 'keep');
  const {version, bytes} = await inspect();
  assert.equal(bytes, 4);
  writeFileSync(path, raw+' ');
  await assert.rejects(inspect('clear', version), /settings changed/i);
  await assert.rejects(inspectConversationCache({cwd:f.repo,env:process.env,python:{command:python,args:[]},
    expected:digest(raw),path,clear:true}), /changed/i);
  assert.ok(existsSync(cached));
  const off = await inspect('disable', (await inspect()).version);
  assert.equal(off.enabled, false);
  assert.equal(off.files, 1);
  const on = await inspect('enable', off.version);
  assert.equal(on.limitBytes, 3 * 2**30);
  assert.deepEqual(JSON.parse(readFileSync(path,'utf8')).args,JSON.parse(raw).args);
  process.env.STRATA_CONVERSATION_CACHE_GB = '0';
  const override = await inspect();
  assert.ok(override.overridden && !override.enabled);
  await assert.rejects(inspect('enable', override.version), /custom cache settings/);
  const cleared = await inspect('clear', override.version);
  assert.equal(cleared.clearedBytes, 4);
  assert.equal(cleared.files, 0);
  assert.equal(existsSync(cached), false);
  assert.equal(readFileSync(other,'utf8'), 'keep');
});

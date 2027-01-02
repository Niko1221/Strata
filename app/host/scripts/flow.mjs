#!/usr/bin/env node
/** Current UI journeys. Use a disposable preview with simulated hardware.
 * STRATA_URL=http://127.0.0.1:5272 node scripts/flow.mjs settingssearch
 * A route handler isolates test writes. Never submit to a model or change
 * a real task, download, sharing setting, folder or skill during capture.
 */
import assert from 'node:assert/strict';
import { mkdirSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { chromium } from 'playwright-core';
import { requireChromium } from './browser.mjs';
import { preparePage, screens, visit } from './ui-fixture.mjs';

const BASE = (process.env.STRATA_URL ?? 'http://localhost:5272').replace(/\/$/, '');
const shots = resolve(process.env.STRATA_SHOTS ?? '.shots');
const button = (root, name) => root.getByRole('button', { name, exact: true });
const press = (page, key) => page.keyboard.press(key);
const closed = locator => locator.waitFor({ state: 'hidden' });
const focused = locator => locator.evaluate(el => new Promise(resolve => {
  const start = performance.now();
  function check() {
    if (el === document.activeElement && !el.closest('[inert]')) return resolve(true);
    if (performance.now() - start > 1200) return resolve(false);
    requestAnimationFrame(check);
  }
  check();
})).then(value => assert.equal(value, true, 'Focus did not reach ' + locator));
const shot = async (page, name) => {
  await page.evaluate(() => document.fonts.ready);
  await page.waitForTimeout(330);
  await page.screenshot({path: join(shots, name + '.png')});
};
const turn = 'chat/read_test';
const contextShots = new Map([
  ['railweight', '450-rail-weight'], ['railclose', '330-rail-close'],
  ['rail', '190-context-rail'], ['panel', '100-context-panel'],
]);
const cases = new Map();
function scenario(name, route, run, aliases = []) {
  cases.set(name, {name, route, run, aliases});
}

scenario('chat', turn, async page => {
  assert.equal(await page.locator('.st-msg--assistant').count(), 5);
  const last = page.locator('.st-msg--assistant').last();
  assert.match(await last.innerText(), /The right setting/);
  const code = last.locator('pre code');
  assert.match(await code.innerText(), /answer = 42/);
  const wrap = button(last, 'Wrap lines');
  await wrap.click();
  assert.equal(await button(last, 'Unwrap lines').getAttribute('aria-pressed'), 'true');
  await shot(page, '21-chat-done');
  await visit(page, BASE, 'monitor', 'light');
  await shot(page, '22-monitor-after-chat');
  await visit(page, BASE, 'serving', 'light');
  await shot(page, '23-serving-with-requests');
});

scenario('turnnav', turn, async page => {
  await press(page,'ControlOrMeta+Shift+F');
  await page.locator('.app[data-focus=true]').waitFor();
  const list = page.locator('.main__body.chat');
  const box = await list.boundingBox();
  assert.ok(box);
  await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2);
  await page.mouse.wheel(0, -520);
  await page.waitForFunction(() => {
    const el = document.querySelector('.main__body.chat');
    return el.scrollHeight - el.clientHeight - el.scrollTop > 400;
  });
  const position = await list.evaluate(el => el.scrollTop);
  await press(page, 'Alt+ArrowUp');
  await page.waitForFunction(before => document.querySelector('.main__body.chat').scrollTop < before, position);
  await shot(page, '290-turn-nav');
  await press(page, 'ControlOrMeta+ArrowDown');
  await page.waitForFunction(() => {
    const el = document.querySelector('.main__body.chat');
    return el.scrollHeight - el.clientHeight - el.scrollTop < 5;
  });
}, ['jumplatest']);

scenario('focus', turn, async page => {
  const composer = page.locator('textarea').last();
  await composer.fill('Draft kept during focus mode');
  await shot(page, '130-chat-normal');
  await press(page, 'ControlOrMeta+Shift+F');
  await page.locator('.app[data-focus=true]').waitFor();
  await shot(page, '131-focus-mode');
  await press(page, 'Escape');
  await closed(page.locator('.app[data-focus=true]'));
  assert.equal(await composer.inputValue(), 'Draft kept during focus mode');
}, ['focusmode']);

scenario('performance', turn, async (page, flow) => {
  const button = page.locator('.chat-toolbar .header-context-meter');
  const dialog = page.locator('#chat-performance');
  await button.click();
  const meter = dialog.getByRole('meter', { name: 'Context window used' });
  await meter.waitFor({ state: 'visible' });
  const usage = await meter.getAttribute('aria-valuenow');
  if (usage === null || !(Number(usage) >= 0 && Number(usage) <= 100)) throw new Error('Invalid context meter');
  if (await button.getAttribute('aria-expanded') !== 'true') throw new Error('The performance panel is missing its open state');
  const name = contextShots.get(flow) ?? '143-performance';
  if (flow !== 'railclose') await shot(page, name);
  await page.keyboard.press('Escape');
  await dialog.waitFor({ state: 'hidden' });
  assert.equal(await button.getAttribute('aria-expanded'), 'false');
  await focused(button);
  if (flow === 'railclose') await shot(page, name);
}, [...contextShots.keys(), 'railgeometry', 'contexthistory', 'telemetry']);

scenario('sidebar', turn, async page => {
  await button(page, 'Hide sidebar').click();
  await closed(page.locator('.nav'));
  await button(page, 'Show sidebar').click();
  await page.locator('.nav').waitFor();
  const trigger = button(page, 'Search chats');
  await trigger.click();
  const search = page.getByRole('combobox', { name: 'Search all chats' });
  await focused(search);
  await search.fill('Reading');
  await page.getByRole('option').filter({hasText:'Reading check'}).first().waitFor();
  await shot(page, '170-sidebar-keys');
  await press(page, 'Escape');
  if (await search.isVisible()) await press(page, 'Escape');
  await closed(search);
  await focused(trigger);
});

scenario('sessionmenu', turn, async page => {
  const item = button(page, 'Actions for Reading check');
  await item.focus();
  await press(page, 'Enter');
  const archive = page.getByRole('menuitem', {name:/^Archive/});
  await archive.waitFor();
  await press(page, 'End');
  await focused(page.getByRole('menuitem').last());
  await shot(page, '200-session-menu');
  await press(page, 'Escape');
  await focused(item);
  await item.click();
  await archive.click();
  await closed(item);
  await button(page, 'Search chats').click();
  await page.getByText(/^Archive(d)?$/).first().click();
  await page.getByRole('option').filter({hasText:'Reading check'}).first().waitFor();
  await shot(page, '490-archive');
}, ['archive']);

scenario('branch', turn, async page => {
  const last = page.locator('.st-msg--assistant').last();
  await last.hover();
  await button(last, 'Branch from here').click();
  const modal = page.getByRole('dialog',{name:'Branch from here'});
  const title = modal.getByRole('textbox');
  await title.fill('Second reading');
  await press(page, 'Escape');
  await closed(modal);
  assert.equal(await page.locator('.st-msg').count(), 10);
  await last.hover();
  await button(last, 'Branch from here').click();
  await title.fill('Second reading');
  await press(page, 'Enter');
  await closed(modal);
  await button(page, 'Actions for Second reading').waitFor();
  await button(page, 'Actions for Reading check').waitFor();
  await shot(page, '240-branch-continue');
});

scenario('palette', 'chat', async page => {
  const trigger = page.locator('.nav-new');
  await trigger.focus();
  await press(page, 'ControlOrMeta+k');
  const input = page.locator('.modal[data-open=true] input');
  await focused(input);
  await input.fill('monitor');
  const option = page.getByRole('option').filter({hasText:/Monitor/}).first();
  await option.waitFor();
  await shot(page, '121-palette-filtered');
  await press(page, 'Escape');
  if (await input.isVisible()) await press(page, 'Escape');
  await closed(input);
  await focused(trigger);
  await press(page, 'ControlOrMeta+Slash');
  const keys = page.getByRole('dialog',{name:'Keyboard shortcuts'});
  await keys.waitFor();
  await shot(page, '122-shortcuts');
  await press(page, 'Escape');
  await closed(keys);
}, ['overlays', 'dismissal']);

scenario('commands', 'chat', async page => {
  const input = page.locator('textarea').last();
  await input.fill('/mon');
  await page.getByText('/monitor',{exact:true}).first().waitFor();
  await shot(page, '81-slash-filtered');
  await press(page, 'Escape');
  await closed(page.getByText('/monitor',{exact:true}).first());
  assert.equal(await input.inputValue(), '/mon');
});

scenario('sampling', turn, async page => {
  await button(page, 'Chat options').click();
  await page.getByRole('menuitem',{name:'Response settings'}).click();
  const dialog = page.getByRole('dialog',{name:'Response settings'});
  await dialog.waitFor();
  await dialog.getByRole('tab').last().click();
  assert.equal(await dialog.getByRole('tab').last().getAttribute('aria-selected'),'true');
  await shot(page, '96-sampling-changed');
  await press(page,'Escape');
  await closed(dialog);
});

scenario('settingssearch', 'chat', async page => {
  const more = button(page, 'More');
  await more.click();
  await page.keyboard.type('sett');
  await focused(page.getByRole('menuitem',{name:'Settings'}));
  await press(page,'Enter');
  const input = page.getByRole('searchbox',{ name:'Search settings' });
  await focused(input);
  await input.fill('reading size');
  await input.evaluate(el => el.setSelectionRange(2, 6));
  await page.setViewportSize({width:540,height:720});
  await page.locator('.settings-layout[data-compact]').waitFor();
  await focused(input);
  assert.deepEqual(await input.evaluate(el => [el.selectionStart, el.selectionEnd]), [2,6]);
  await page.setViewportSize({width:1512,height:860});
  await closed(page.locator('.settings-layout[data-compact]'));
  await focused(input);
  await press(page, 'ArrowDown');
  await focused(page.locator('.settings-hit').first());
  await press(page, 'Enter');
  await page.locator('[data-settings-target="Reading size"]').first().waitFor();
  await press(page, 'ControlOrMeta+f');
  await input.fill('no-such-setting');
  await page.locator('.settings-search-empty').waitFor();
  await press(page, 'Escape');
  assert.equal(await input.inputValue(), '');
  await input.fill('theme');
  await press(page, 'Enter');
  await page.getByRole('radio',{ name:'Dark',exact:true }).click();
  await page.locator('html[data-theme=dark]').waitFor();
  await shot(page, '280-settings-search');
  await page.getByRole('radio',{ name:'System',exact:true }).click();
  await press(page,'Escape');
  await closed(input);
  await focused(more);
}, ['overlayresize', 'settingsreset']);

scenario('aboutengine', 'settings', async page => {
  await page.getByRole('tab',{name:'About',exact:true}).click();
  assert.equal(await page.locator('.settings-engine-disclosure').count(),0);
  await shot(page,'480-about');
  await page.locator('.settingsindex__search').fill('privacy');
  await press(page,'Enter');
  await page.locator('[data-settings-target=privacy]').waitFor();
  await shot(page,'340-privacy');
}, ['privacy']);

scenario('setup', 'setup', async page => {
  const dialog = page.locator('.model-help');
  await button(dialog,'Browse models').waitFor();
  await shot(page, '40-model-help');
  await press(page, 'Escape');
  await closed(dialog);
  await page.locator('.chat-toolbar').waitFor();
});

scenario('drafting', 'models', async (page, flow) => {
  const configure = page.locator('.library-row').first().getByRole('button', {name:/Configure/});
  await configure.focus();
  await press(page,'Enter');
  const picker = page.locator('.model-drafter');
  const retry = picker.getByRole('button',{name:'Retry'});
  await retry.press('Enter');
  await picker.getByText('Auto uses MTP on this computer.').waitFor();
  await picker.locator('[role="combobox"]:focus').waitFor();
  const control = picker.locator('button').first();
  await control.focus();
  await press(page,'Enter');
  await page.getByText('DFlash2 · Download 1.2 GB', {exact:true}).waitFor();
  await shot(page, '482-drafting-choices-' + flow);
  await page.getByText('DFlash2 · Download 1.2 GB', {exact:true}).click();
  await button(page, 'Download DFlash2').click();
  const confirm = page.getByRole('dialog',{name:'Add drafting'});
  await confirm.waitFor();
  await confirm.getByText('Download 1.2 GB',{exact:true}).waitFor();
  await shot(page, '483-drafting-review-' + flow);
  await press(page,'Escape');
  await closed(confirm);
  assert.ok(await button(page,'Download DFlash2').isEnabled());
}, ['drafting-dark']);

scenario('models', 'models', async page => {
  const current = page.locator('.library-row').first();
  await current.waitFor();
  await current.getByRole('button', { name:/Configure/ }).waitFor();
  assert.equal(await current.getByRole('button', { name:/Unload/ }).isEnabled(),false);
  await current.getByText('Recommended for this computer').waitFor();
  await shot(page, '470-model-weight');
  const engines = button(page,'Engines');
  await engines.focus();
  await press(page,'Enter');
  await page.locator('.engine-list').getByRole('heading',{name:'Installed engines'}).waitFor();
  assert.equal(await engines.getAttribute('aria-current'),'page');
  await shot(page,'480-model-engines');
  await button(page,'Discover').click();
  const list = page.locator('.model-discover');
  const picker = page.locator('.version-menu');
  const trigger = list.locator('.version-trigger').first();
  await trigger.click();
  // This fixture's ready build is also the engine pick. Those entries merge.
  await picker.locator('.version-group[data-group="GSQ-RCO"]').click();
  await picker.locator('.version-row[data-id="iq3_s"]').click();
  await closed(picker);
  assert.match(await trigger.innerText(), /GSQ-RCO · IQ3_S/);
  await list.getByRole('button', {name:/Download · .*GSQ-RCO · IQ3_S/}).waitFor();
  const search = list.getByRole('searchbox');
  await search.fill('no-such-model');
  await closed(list.locator('.model-discover__row'));
  await press(page,'Escape');
  assert.equal(await search.inputValue(),'');
  await list.locator('.model-discover__row').first().waitFor();
  await shot(page, '380-download-cost');
}, ['loadguard','rowweight','whythisone','dlcost']);

scenario('expert', 'tuning', async page => {
  await page.getByRole('heading',{name:'Expert settings'}).first().waitFor();
  const context = page.getByRole('combobox',{name:'Conversation context'});
  const current = await context.innerText();
  await context.click();
  await page.getByRole('listbox').waitFor();
  await press(page, 'End');
  await press(page, 'Escape');
  await focused(context);
  assert.equal(await context.innerText(), current);
  await shot(page,'30-tuning-expert');
}, ['paramgroups','expert-light']);

scenario('actionerror', 'tuning', async page => {
  const panel = page.locator('.native-settings-file');
  await panel.getByRole('alert').waitFor();
  assert.ok(await button(panel,'Open settings file').isDisabled());
  await button(panel,'Try again').click();
  await panel.getByRole('alert').waitFor({state:'hidden'});
  assert.ok(await button(panel,'Open settings file').isEnabled());
  await shot(page,'220-action-error');
});

scenario('monitor', 'monitor', async page => {
  const plot = page.locator('.monitor-plot').first();
  await plot.hover();
  await plot.focus();
  await press(page, 'Home');
  const from = await plot.getAttribute('aria-valuenow');
  await press(page, 'End');
  assert.ok(Number(await plot.getAttribute('aria-valuenow')) > Number(from));
  await shot(page,'410-spark-hover');
  await button(page,'Share snapshot').click();
  const sheet = page.locator('.monitor-share');
  const image = sheet.locator('img');
  await image.waitFor();
  const url = await image.getAttribute('src');
  await sheet.getByLabel('Model name').uncheck();
  await page.waitForFunction(old => {
    const image = document.querySelector('.monitor-share img');
    return image && image.src !== old;
  }, url);
  assert.doesNotMatch(await image.getAttribute('alt'), /Qwen3/);
  await shot(page, '420-snapshot-privacy');
  await press(page,'Escape');
  await closed(sheet);
}, ['sparkhover']);

scenario('serving', 'serving', async page => {
  const sharing = button(page,'Sharing options');
  await sharing.click();
  await button(page,'Share on local network').click();
  const key = button(page,'Create an API key (recommended)');
  await key.click();
  await focused(page.locator('#api-key'));
  await button(page,'Cancel').click();
  await focused(key);
  await press(page,'Escape');
  await focused(sharing);
  await button(page,'Connect an app').click();
  const guide = page.locator('.serving-guide');
  await guide.locator('.serving-value').first().waitFor();
  await guide.getByRole('tab',{name:'Anthropic'}).click();
  await guide.locator('details > summary').click();
  await guide.locator('details[open]').waitFor();
  await shot(page,'550-endpoints');
  await press(page,'Escape');
  await closed(guide);
  await page.getByText('No requests yet',{exact:true}).waitFor();
}, ['endpoints','empties']);

scenario('requests', 'serving', async page => {
  const log = page.locator('.request-log');
  await button(log,'Duration').click();
  assert.match(await log.locator('th[aria-sort=descending]').innerText(),/Duration/);
  assert.match(await log.locator('tbody tr').first().innerText(), /Editor/);
  const search = page.getByLabel('Search requests');
  await search.fill('Terminal');
  assert.equal(await log.locator('tbody tr').count(),1);
  await shot(page,'260-serving-filter');
  await search.fill('none');
  await button(page,'Clear filters').click();
  assert.equal(await log.locator('tbody tr').count(),2);
}, ['servingsort','servingfilter']);

scenario('downloads', 'models', async page => {
  await button(page,'Downloads').click();
  const dialog = page.locator('.downloads-dialog');
  const item = dialog.locator('[data-download-id="second"]');
  await button(item,'Review storage').click();
  await page.locator('.settings-dialog').getByRole('heading', {name:'Storage',exact:true}).first().waitFor();
  await page.waitForSelector('[data-download-id="second"][data-state="paused"]');
  await press(page,'Escape');
  await closed(page.locator('.settings-dialog'));
  await focused(item.locator('.dl-toggle'));
  await item.locator('.dl-toggle').click();
  await item.getByRole('button',{name:/Pause/}).waitFor();
  await item.locator('.dl-toggle').click();
  await item.getByRole('button',{name:/Resume/}).waitFor();
  await item.locator('.dl-cancel').click();
  await focused(button(page,'Keep download'));
  await press(page,'Escape');
  await focused(item.locator('.dl-cancel'));
  await shot(page,'downloads-recovery');
});

scenario('tasks', 'tasks?view=schedule', async page => {
  const run = button(page,'Run once · Review notes');
  await run.click();
  const confirm = page.locator('.task-confirm');
  await focused(button(confirm,'Cancel'));
  await button(confirm,'Run once').waitFor();
  await page.evaluate(async () => { await window.startTaskRun(); window.dispatchEvent(new Event('strata:tasks')); });
  await confirm.getByRole('alert').waitFor();
  assert.equal(await button(confirm,'Run once').count(),0);
  await shot(page,'tasks-changed-review');
  await press(page,'Escape');
  await closed(confirm);
  await button(page,'New task').first().click();
  const editor = page.locator('.task-editor');
  await focused(editor.locator('[name=title]'));
  await press(page,'Escape');
  await closed(editor);
});

scenario('skills', 'skills', async page => {
  const search = page.getByRole('searchbox').first();
  await search.fill('no-such-skill');
  await page.locator('.skill-empty').waitFor();
  await press(page,'Escape');
  await page.locator('.skill-row').first().waitFor();
  await page.locator('.skill-create').click();
  const editor = page.locator('.skill-editor');
  await focused(editor.locator('#skill-name'));
  await editor.getByRole('combobox',{name:'Skill workspace scope'}).waitFor();
  await shot(page,'180-skills-instructions');
  await press(page,'Escape');
  await closed(editor);
}, ['skillgroups','skillscope']);

scenario('addskill', 'skills', async page => {
  await page.locator('.skill-import').click();
  await button(page,'Choose folder').click();
  const editor = page.locator('.skill-editor');
  const scope = editor.getByRole('combobox',{name:'Skill workspace scope'});
  await scope.click();
  await press(page,'Home');
  await press(page,'Enter');
  const choice = await scope.innerText();
  await button(editor,'Import skill').click();
  await button(editor,'Review again').click();
  const discard = page.getByRole('button',{name:/Discard/});
  if (await discard.count()) await discard.click();
  await page.waitForFunction(() => document.getElementById('skill-body')?.value === 'Revised instructions');
  assert.equal(await scope.innerText(), choice);
  await shot(page,'570-add-from-folder');
  await button(editor,'Import skill').click();
  await closed(editor);
  await page.locator('.skills-page [role=alert]').first().waitFor();
});

scenario('loaderror', 'chat', async page => {
  let failed = true;
  await page.route(/\/Tasks-[^/]+\.js$/, r => failed ? r.abort() : r.continue());
  await page.locator('.nav a[href="#/tasks"]').click();
  await page.locator('.app-recovery [role=alert]').waitFor();
  await shot(page,'230-load-error');
  failed = false;
  await button(page.locator('.app-recovery'),'Retry').click();
  await page.locator('.tasks-page').waitFor();
});

for (const theme of ['light','dark']) {
  scenario(theme === 'light' ? 'tour' : 'tour-dark', 'chat', async page => {
    for (const route of Object.keys(screens)) {
      await visit(page,BASE,route,theme);
      await shot(page, 'tour-' + theme + '-' + route);
    }
  }, theme === 'light' ? ['light'] : []);
}

// Host fixtures model the visible response, including errors and concurrent changes.
// Unknown writes fail the run and never reach the host.
async function fixture(page, name, problems) {
  let phase = 'failed', revision = 0, imports = 0;
  const task = { id:'review', title:'Review notes', prompt:'Review notes', enabled:false, mode:'bypass',
    version:1, frequency:'daily', at:'08:00', weekday:1, timeZone:'UTC' };
  const transfer = id => ({ id, title:'Example Q4', state:id === 'first' ? 'paused' : phase,
    phase:'downloading', total_bytes:2e9, done_bytes:1e9, percent:50, current:null, speed_bps:0,
    error:id === 'second' && phase === 'failed' ? 'ENOSPC' : null,
    files:[{name:'example',to:'/Downloads/' + id, state:phase, done_bytes:1e9, total_bytes:2e9}] });
  await page.route('**/api/**', async r => {
    const {pathname:path} = new URL(r.request().url());
    const get = r.request().method() === 'GET';
    const reply = (json, status = 200) => r.fulfill({ json, status });
    if (name === 'drafting' && path === '/api/native' && get) {
      const data = await (await r.fetch()).json();
      data.capabilities.dflash2 = true;
      data.packaged = true;
      data.instances = []; data.defaultId = null; data.jobs = [];
      return reply(data);
    }
    if (name === 'drafting' && path === '/api/native/drafter-options') {
      if (phase === 'failed') { phase = 'ready'; return reply({}); }
      return reply({auto:'mtp', options:[{id:'mtp',label:'MTP',state:'ready'},{id:'dflash2',label:'DFlash2',state:'download',gb:1.2}]});
    }
    if (path.startsWith('/api/chats')) return r.fallback();
    if (name === 'downloads' && phase === 'failed' && new URL(page.url()).hash.includes('settings=1')) phase = 'paused';
    if (path === '/api/native/downloads') return reply({items:name === 'downloads' ? [transfer('first'),transfer('second')] : [], active:1,worker:true});
    if (name === 'downloads' && /^\/api\/native\/downloads\/second\/(pause|resume)$/.test(path)) {
      phase = path.endsWith('pause') ? 'paused' : 'running';
      return reply({});
    }
    if (name === 'tasks' && path === '/api/tasks' && get) return reply({tasks:[task]});
    if (name === 'requests' && path === '/api/serving' && get) {
      const response = await r.fetch();
      const json = await response.json();
      json.requests = ['Editor','Terminal'].map((client,i)=>({client,id:'request'+i,model:'Q4',
        endpoint:'/v1/chat/completions',state:'done',durationMs:i?200:2500,tokensIn:5,tokensOut:13,at:new Date(Date.now()+i).toISOString()}));
      return reply(json);
    }
    if (name === 'addskill') {
      if (path === '/api/skills/preview') return reply({name:'Review',folder:'/Example',token:String(++revision),
        body:revision > 1 ? 'Revised instructions' : 'Original instructions',triggers:[],description:'Example'});
      if (path === '/api/skills/add') {
        if (++imports === 1) return reply({code:'skill-review-required',error:'The file changed.'},409);
        if (imports > 2 || r.request().postDataJSON().token !== '2') problems.push('Unexpected or stale skill import');
        return reply({id:'review',skills:[{id:'review'}]});
      }
      if (path === '/api/skills' && imports === 2) return reply({error:'Rescan unavailable'},400);
    }
    if (get && path.startsWith('/api/native/tune/')) return reply({presets:[],applied:false,changed:[],args:[],env:{}});
    if (get && name === 'actionerror' && path.endsWith('/settings-file') && ++revision === 1) return reply({});
    if (get && path.endsWith('/settings-file')) return reply({model:path.split('/')[4],issues:[],ok:true});
    if (get) return r.continue();
    if (['/api/shell/title','/api/shell/prefs','/api/native/plan'].includes(path)) return reply({});
    problems.push('Unexpected mutation ' + path);
    return reply({error:'Mutation blocked by flow fixture'},400);
  });
  if (name === 'tasks') await page.exposeFunction('startTaskRun', () => Object.assign(task,{status:'running',lastRunAt:new Date().toISOString()}));
}

export const suite = [...cases.keys()];
export const names = new Map([...cases.values()].flatMap(spec => [spec.name,...spec.aliases].map(key => [key,spec.name])));
export async function run(browser, flow) {
  const test = cases.get(names.get(flow));
  if (!test) throw new Error('Unknown or retired flow ' + flow);
  const page = await browser.newPage({ viewport:{width:1512,height:860}, locale:'en-US' });
  page.setDefaultTimeout(5000);
  const issues = [];
  page.on('pageerror', e => issues.push(e.message));
  page.on('console', m => {
    if (m.type() !== 'error') return;
    const url = m.location().url;
    if (test.name === 'loaderror' && /\/Tasks-[^/]+\.js$/.test(url)) return;
    if (test.name === 'addskill' && /\/api\/skills(\/add)?$/.test(url)) return;
    issues.push(m.text() + ' ' + url);
  });
  try {
    mkdirSync(shots,{recursive:true});
    const theme = flow.endsWith('-dark') ? 'dark' : 'light';
    await preparePage(page,theme,12,test.route === turn,5);
    await fixture(page,test.name,issues);
    if (test.name === 'tasks') { await page.goto(BASE + '/#/tasks?view=schedule'); await page.locator('.tasks-page').waitFor(); }
    else await visit(page,BASE,test.route,theme);
    await test.run(page,flow);
    assert.deepEqual(issues,[]);
  } catch (e) {
    if (issues.length) console.error(issues.join('\n'));
    await page.screenshot({path:join(shots,flow+'-failure.png')}).catch(()=>{});
    throw e;
  } finally { await page.close(); }
}

export async function execute(flows) {
  for (const flow of flows) if (!names.has(flow)) throw new Error('Unknown or retired flow ' + flow + '. Available: ' + [...names.keys()].join(', '));
  const browser = await chromium.launch({executablePath:requireChromium()});
  const failed = [];
  try {
    for (const flow of flows) {
      try { await run(browser,flow); console.log('PASS',flow); }
      catch (e) { failed.push(flow); console.error('FAIL',flow,e.stack); }
    }
  } finally { await browser.close(); }
  if (failed.length) throw Error(failed.length + ' of ' + flows.length + ' failed: ' + failed.join(', '));
  console.log('Passed ' + flows.length + ' UI journeys.');
}
if (import.meta.url === pathToFileURL(process.argv[1]).href) await execute([process.argv[2] ?? 'chat']);

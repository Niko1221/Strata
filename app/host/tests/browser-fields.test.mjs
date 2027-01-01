// The sidebar browser and the fields of a page that are special: locked, drawn again, with limits. What a step can not do, it says.
import './helpers/isolate-profile.mjs';
import test from 'node:test';
import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { browser, listen, project, refOf, shut, skip } from './helpers/browser-project.mjs';
import { removeFolder } from './helpers/stop-host.mjs';

test('fields that are locked, drawn again, watched as React does it, or have limits', { skip, timeout: 120_000 }, async t => {
  const { dir, ws, tools } = project(), call = await browser(t, { ws, closed: tools.closed }); t.after(() => removeFolder(dir));
  let page; const open = async html => { page = await call('browser_open', { html: '<!doctype html><title>F</title>' + html, title: 'F' }); };
  const type = (name, text) => call('browser_type', { ref: refOf(page, new RegExp(`"${name}"`)), text });
  await open('<fieldset disabled><label>day <input type=date value=2026-01-01></label><label>name <input value=Ann></label><label>pick <select aria-label=pick><option>A<option>B</select></label></fieldset><label>fixed <input value=Bob readonly></label><label>wakes <input readonly onfocus="this.readOnly=false"></label><label>dawn <input type=date readonly onfocus="this.readOnly=false"></label>');
  assert.match(page, /"day" value="2026-01-01" \[disabled\]/, 'the look at the page says it too');
  for (const [name, text, kind, old] of [['day', '2026-09-09', 'date', '2026-01-01'], ['name', 'Eve', 'input', 'Ann'], ['pick', 'B', 'select', 'A'], ['fixed', 'Eve', 'input', 'Bob']]) assert.match(await type(name, text), new RegExp(`^ERROR The ${kind} field @e\\d+ is locked on this page\\. Its value is still "${old}"`), name);
  const look = await call('browser_snapshot'); for (const old of ['"day" value="2026-01-01"', '"name" value="Ann"', '"pick" value="A"', '"fixed" value="Bob"']) assert.ok(look.includes(old), old);
  assert.match(await type('wakes', 'Eve'), /value="Eve"/, 'a field that opens when it gets the focus'); assert.match(await type('dawn', '2026-03-04'), /value="2026-03-04"/, 'a date field gets no click, so the focus must come from the step');
  const redrawn = field => open(`<div id=b></div><script>const draw=()=>b.innerHTML='${field}';draw();addEventListener("mousemove",draw,{once:true})</script>`);
  await redrawn('<label>day <input type=date></label>'); assert.match(await type('day', '2026-03-04'), /^ERROR Element @e\d+ is no longer on the page\. Call browser_snapshot/);
  await redrawn('<select aria-label=pick><option>A<option>B</select>'); assert.match(await type('pick', 'B'), /^ERROR Element @e\d+ is no longer on the page/);
  await redrawn('<label>name <input></label>'); assert.match(await type('name', 'Eve'), /value="Eve"/, 'a text field drawn again is typed into');
  // React keeps the last value it saw in a setter of the field itself, and passes over an event that brings nothing new.
  await open('<label>day <input type=date id=i></label><p id=o>quiet</p><script>const p=Object.getOwnPropertyDescriptor(HTMLInputElement.prototype,"value");let seen="";Object.defineProperty(i,"value",{get(){return p.get.call(this)},set(v){seen=v;p.set.call(this,v)}});i.addEventListener("input",()=>{if(i.value!==seen)o.textContent="HEARD "+i.value})</script>');
  assert.match(await type('day', '2026-03-04'), /HEARD 2026-03-04/);
  await open('<label>pin <input type=number id=i></label><p id=o>quiet</p><script>i.addEventListener("click",()=>o.textContent="CLICKED")</script>');
  assert.match(await type('pin', '9'), /value="9"[^]*CLICKED/, 'a number field is clicked first');
  await open('<label>zoom <input type=range min=0 max=1 step=0.1 value=0.3></label><label>late <input type=date max=2026-06-01></label><label>free <input type=date></label>');
  assert.match(await type('zoom', '50%'), /Its value is still "0\.3"\. Write it like this: 0\.3, not under 0, not over 1, in steps of 0\.1\.$/);
  assert.match(await type('late', 'May'), /Write it like this: 2026-06-01, not over 2026-06-01\.$/); assert.match(await type('free', 'May'), /Write it like this: 2026-12-31\.$/);
});

test('typing into a list box chooses the entry of that name or value; without one it says which there are and keeps the choice', { skip, timeout: 120_000 }, async t => {
  const { dir, ws, tools } = project(), call = await browser(t, { ws, closed: tools.closed }); t.after(() => removeFolder(dir));
  const page = await call('browser_open', { html: '<!doctype html><title>F</title><select id=s aria-label=size onchange="o.textContent=\'CHOSEN \'+s.value"><option value=1>Small<option value=2>Big size</select><p id=o>quiet</p>', title: 'F' });
  const type = text => call('browser_type', { ref: refOf(page, /"size"/), text });
  assert.match(await type('big size'), /CHOSEN 2/, 'by its name, and the page hears of it');
  assert.match(await type('Huge'), /^ERROR The list @e\d+ has no option "Huge"\. Options: Small, Big size$/);
  assert.match(await call('browser_snapshot'), /"size" value="2"/, 'the choice stays');
  assert.match(await type('1'), /CHOSEN 1/, 'by its value');
});

test('a text field that the page draws again keeps no old text, or the step says that it is gone', { skip, timeout: 120_000 }, async t => {
  const { dir, ws, tools } = project(), call = await browser(t, { ws, closed: tools.closed }); t.after(() => removeFolder(dir));
  const sent = []; let when = 'mousemove', field = ''; const s = createServer((q, r) => { if (q.url.startsWith('/save')) sent.push(new URL(q.url, 'http://x').searchParams.get('who')); r.writeHead(200, { 'content-type': 'text/html' });
    r.end(q.url.startsWith('/save') ? '<title>Saved</title>' : `<!doctype html><title>Edit</title><form action=/save id=b></form><p>${'more words '.repeat(60)}</p><script>const draw=()=>b.innerHTML='${field}';draw();addEventListener("${when}",draw,{once:true,capture:true})</script>`); });
  const url = `http://127.0.0.1:${await listen(s)}/`; t.after(() => shut(s));
  const type = async (on, html) => { when = on; field = html; const page = await call('browser_open', { url }); return call('browser_type', { ref: refOf(page, /"who"/), text: 'Eve', submit: true }); };
  const NAME = '<label>who <input name=who value="Ann Miller"></label>', GONE = /^ERROR Element @e\d+ is no longer on the page\. Call browser_snapshot/;
  await type('mousemove', NAME); assert.deepEqual(sent.splice(0), ['Eve'], 'not "Ann MillerEve"');
  await type('mousemove', '<label>who <textarea name=who>Ann Miller</textarea></label>'); await call('browser_press', { key: 'Tab' }); assert.match(await call('browser_snapshot'), /textbox "who" value="Eve"/);
  for (const on of ['mousedown', 'mouseup', 'click']) assert.match(await type(on, NAME), GONE, on); assert.deepEqual(sent, [], 'nothing is sent');
  // A step in between, and the page is told whole again: the refs of before are worth nothing.
  assert.doesNotMatch(await call('browser_hover', { x: 5, y: 5 }), /^Page changes only/);
  assert.match(await type('input', NAME), GONE, 'a page that draws the field again when it is emptied'); assert.deepEqual(sent, []);
  assert.match(await type('mousemove', NAME.replace('<input', '<input readonly')),/^ERROR The input field @e\d+ is locked/, 'the new field is locked');
});

test('what the step says about a field is short and right: long locked text, limits that the present value breaks, password in capitals', { skip, timeout: 120_000 }, async t => {
  const { dir, ws, tools } = project(), call = await browser(t, { ws, closed: tools.closed }); t.after(() => removeFolder(dir));
  const page = await call('browser_open', { html: `<!doctype html><title>F</title><label>licence <textarea readonly id=l></textarea></label><script>l.value="word ".repeat(60000)</script><label>pass <input type=PASSWORD></label>${[['late', 'date min=2026-06-01 max=2026-06-30 value=2026-01-01'], ['qty', 'number min=5 value=2'], ['odd', 'number min=0 max=10 step=5 value=3'], ['whole', 'number'], ['free', 'number step=any']].map(([n, a]) => `<label>${n} <input type=${a}></label>`).join('')}`, title: 'F' });
  const type = (name, text) => call('browser_type', { ref: refOf(page, new RegExp(`"${name}"`)), text });
  const locked = await type('licence', 'x'); assert.match(locked, /^ERROR The textarea field @e\d+ is locked on this page\. Its value is still "word word /); assert.ok(locked.length < 300, `${locked.length} characters`);
  for (const [name, like] of [['late', '2026-06-01, not under 2026-06-01, not over 2026-06-30'], ['qty', '5, not under 5'], ['odd', '0, not under 0, not over 10, in steps of 5'], ['whole', '0'], ['free', '12.5']]) assert.ok((await type(name, 'many')).endsWith(`Write it like this: ${like}.`), `${name}: ${await type(name, 'many')}`);
  const look = await call('browser_snapshot'); for (const old of ['"late" value="2026-01-01"', '"qty" value="2"', '"odd" value="3"']) assert.ok(look.includes(old), 'the old value stays: ' + old);
  assert.match(await type('pass', 'x'), /^ERROR Typing into password fields is blocked/);
});

test('a character goes into no password field and into none that cannot be seen; in Plan nothing is typed into a page of the web', { skip, timeout: 120_000 }, async t => {
  const { dir, ws, tools } = project(), call = await browser(t, { ws, closed: tools.closed }); t.after(() => removeFolder(dir));
  const inner = '<input type=password id=p oninput="parent.said?.(this.value.length)">', site = createServer((q, r) => { r.setHeader('content-type', 'text/html'); r.end(q.url === '/in' ? inner : `<!doctype html><title>W</title><label>pass <input type=password></label><label>name <input></label><p id=o>quiet</p><iframe src=/in width=200 height=40></iframe><b-open></b-open><b-shut></b-shut><p>end</p><script>const said=n=>o.textContent="HEARD "+n;
    document.querySelector("input").oninput=e=>said(e.target.value.length);for(const mode of ["open","closed"])customElements.define(mode==="open"?"b-open":"b-shut",class extends HTMLElement{constructor(){super();const r=this.attachShadow({mode});r.innerHTML="<input type=password>";r.firstChild.oninput=()=>said(1);this.go=()=>r.firstChild.focus()}});
    addEventListener("keydown",e=>{if(e.key==="ArrowDown")frames[0].document.querySelector("input").focus();if(e.key==="ArrowUp")document.querySelector("b-open").go();if(e.key==="ArrowRight")document.querySelector("b-shut").go()})</script>`); });
  const url = `http://127.0.0.1:${await listen(site)}/`; t.after(() => shut(site));
  const press = (key, mode) => call('browser_press', { key }, 'c', { mode }), page = await call('browser_open', { url });
  const NO = /^ERROR Typing into password fields is blocked for safety\.$/;
  await call('browser_click', { ref: refOf(page, /"pass"/) }); for (const key of ['h', '7', '!', 'Space']) assert.match(await press(key), NO, key);
  for (const key of ['ArrowUp', 'ArrowRight']) { assert.doesNotMatch(await press(key), /^ERROR/); assert.match(await press('h'), NO, key); }
  await call('browser_click', { ref: refOf(page, /"name"/) }); assert.doesNotMatch(await press('ArrowDown'), /^ERROR/); assert.match(await press('h'), NO, 'in a frame of the same site');
  assert.match(await call('browser_snapshot'), /quiet/, 'nothing arrived in any of them'); assert.doesNotMatch(await press('Tab'), /^ERROR/);
  await call('browser_click', { ref: refOf(page, /"name"/) }); for (const key of ['h', ' ', 'Enter', 'Backspace', 'Delete']) assert.match(await press(key, 'plan'), /^ERROR Plan \(read-only\) mode blocks typing/, key);
  assert.doesNotMatch(await press('End', 'plan'), /^ERROR/); assert.doesNotMatch(await press('h'), /^ERROR/); assert.match(await call('browser_snapshot'), /"name" value="h"/);
});

test('a password is found in every closed part of a page; games in a frame, switches and texts of components take their keys', { skip, timeout: 120_000 }, async t => {
  const { dir, ws, tools } = project(), call = await browser(t, { ws, closed: tools.closed }); t.after(() => removeFolder(dir)); let port;
  const PAGES = { '/in': '<input type=password id=p autofocus style="width:280px;height:80px" oninput="parent.said?.()">',
    '/div': '<div id=h></div><script>const r=h.attachShadow({mode:"closed"});r.innerHTML="<input>";r.firstChild.type="password";r.firstChild.oninput=said;b.onclick=()=>r.firstChild.focus()</script>',
    '/object': '<object id=h data=/in type=text/html width=300 height=60></object><script>b.onclick=()=>h.contentDocument.getElementById("p").focus()</script>',
    '/other': () => `<iframe id=h src="http://127.0.0.1:${port}/in" width=300 height=100></iframe><script>b.onclick=()=>h.focus()</script>`,
    '/switch': '<my-switch id=h tabindex=0>x</my-switch><script>h.onkeydown=said;b.onclick=()=>h.focus()</script>',
    '/text': '<my-text id=h></my-text><script>const r=h.attachShadow({mode:"closed"});r.innerHTML="<p contenteditable>x</p>";r.firstChild.oninput=said;b.onclick=()=>r.firstChild.focus()</script>' };
  const site = createServer((q, r) => { const page = PAGES[q.url]; r.setHeader('content-type', 'text/html'); r.end(q.url === '/in' ? page : `<!doctype html><title>W</title><button id=b>go in</button><p id=o>quiet</p><script>const said=()=>o.textContent="HEARD"</script>${typeof page === 'function' ? page() : page}`); });
  port = await listen(site); t.after(() => shut(site)); const press = (key, mode) => call('browser_press', { key }, 'c', { mode });
  for (const [path, says] of [['/div', /^ERROR Typing into password fields/], ['/object', /^ERROR Typing into password fields/], ['/other', /^ERROR Strata cannot see which field of this page has the focus\./], ['/switch'], ['/text']]) {
    await call('browser_click', { ref: refOf(await call('browser_open', { url: `http://localhost:${port}${path}` }), /"go in"/) });
    for (const key of ['h', 'Space']) { const said = await press(key); if (says) assert.match(said, says, path); else assert.doesNotMatch(said, /^ERROR/, path); }
    assert.match(await call('browser_snapshot'), says ? /quiet/ : /HEARD/, path);
  }
  await call('browser_open', { title: 'Game', html: `<!doctype html><title>Game</title><p id=o>quiet</p><iframe sandbox="allow-scripts" width=300 height=100 srcdoc="<body tabindex=0>click me<script>onkeydown=e=>parent.postMessage(e.key,'*')</script>"></iframe><script>onmessage=e=>o.textContent+=" GOT "+e.data</script>` });
  await call('browser_click', { x: 60, y: 90 }); assert.doesNotMatch(await press('w'), /^ERROR/); assert.doesNotMatch(await press('d', 'plan'), /^ERROR/, 'Plan may try its own page'); assert.match(await call('browser_snapshot'), /GOT w GOT d/);
});

test('a key does on the page what it does under a hand: Home and End scroll, a character is written, and a key that is not there is named', { skip, timeout: 120_000 }, async t => {
  const { dir, ws, tools } = project(), call = await browser(t, { ws, closed: tools.closed }); t.after(() => removeFolder(dir));
  const press = key => call('browser_press', { key }), look = async (want, what) => { let said; for (const end = Date.now() + 8000; Date.now() < end; await new Promise(r => setTimeout(r, 200))) if (want.test(said = await call('browser_snapshot'))) return; assert.fail(`${what}: ${said.slice(0, 400)}`); };
  await call('browser_open', { html: '<!doctype html><title>F</title><p id=o style="position:fixed">y 0</p><div style="height:4000px"></div><script>addEventListener("scroll",()=>o.textContent="y "+(scrollY>2000?"end":Math.round(scrollY)))</script>', title: 'F' });
  await press('End'); await look(/y end/, 'End'); await press('home'); await look(/y 0/, 'Home, in small letters');
  const page = await call('browser_open', { html: '<!doctype html><title>F</title><label>word <input id=i></label><p id=o></p><script>i.addEventListener("keydown",e=>o.textContent+=" "+e.code)</script>', title: 'F' });
  await call('browser_click', { ref: refOf(page, /"word"/) });
  // 46 is "." and the key Delete, 39 is an apostrophe and the arrow to the right: the caret stands before the b.
  for (const key of ['a', 'b', 'ArrowLeft', '.', "'", 'ü', 'Backspace', 'Z', '7', 'Space', ' ']) assert.doesNotMatch(await press(key), /^ERROR/, key);
  await look(/value="a\.'Z7 +b"/, 'the text'); await look(/KeyA KeyB ArrowLeft .*Backspace KeyZ Digit7 Space Space/, 'the names of the keys');
  for (const key of ['Ctrl+A', 'F5']) assert.equal(await press(key), `ERROR There is no key "${key}" here. Keys: Enter, Tab, Escape, Backspace, Delete, ArrowDown, ArrowUp, ArrowLeft, ArrowRight, PageDown, PageUp, Home, End, Space, or one character.`);
});

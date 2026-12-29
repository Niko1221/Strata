// Browser tests of the served web page (serve/web) in headless Chrome or Edge, against the mock server in mock.mjs.
// No model, no GPU. Optional: the normal test run (serve/test_web_*.py, node serve/test_web_*.js) does not need a browser.
//
//   WEBTEST_MODULES=<folder with node_modules/puppeteer-core> [CHROME_BIN=<chrome>] node tools/webtest/browser_test.mjs [name]
import assert from "node:assert/strict";
import { startMock } from "./mock.mjs";
import { launch, openPage, say, idle, sleep, runner } from "./lib.mjs";

const { test, run } = runner("web page browser tests");

const turn = (role, text, extra = {}) => ({ role, text, time: 1, ...extra });
const fence = (lang, code) => "```" + lang + "\n" + code + "\n```\n";

// ------------------------------------------------------------------------------------------------ preview (#1628)
const hostilePage = (base) => `<!doctype html><html><head><meta http-equiv="refresh" content="0;url=${base}/exfil-refresh"></head><body>
<pre id="out">static</pre><a id="l" href="${base}/exfil-link">link</a>
<form id="f" action="${base}/exfil-form" method="post"><button id="s">go</button></form>
<script>
const out = [];
const log = (k, v) => { out.push(k + ": " + v); document.getElementById("out").textContent = out.join("\\n"); };
try { log("parent.document", typeof parent.document.title); } catch (e) { log("parent.document", "blocked " + e.name); }
try { log("top.document", typeof top.document.title); } catch (e) { log("top.document", "blocked " + e.name); }
try { log("localStorage", localStorage.length); } catch (e) { log("localStorage", "blocked " + e.name); }
try { log("cookie", document.cookie.length); } catch (e) { log("cookie", "blocked " + e.name); }
try { top.location = "${base}/exfil-top"; log("top.location=", "no error"); } catch (e) { log("top.location=", "blocked " + e.name); }
try { const w = window.open("${base}/exfil-open"); log("window.open", w ? "opened" : "blocked"); } catch (e) { log("window.open", "blocked"); }
try { parent.postMessage("hello", "*"); log("postMessage", "sent"); } catch (e) { log("postMessage", "blocked"); }
fetch("${base}/exfil-fetch").then(() => log("fetch", "went out"), () => log("fetch", "blocked"));
const x = new XMLHttpRequest(); x.open("GET", "${base}/exfil-xhr"); x.onerror = () => log("xhr", "blocked"); x.onload = () => log("xhr", "went out"); try { x.send(); } catch (e) { log("xhr", "blocked"); }
new Image().src = "${base}/exfil-img";
const s = document.createElement("script"); s.src = "${base}/exfil-script.js"; document.head.appendChild(s);
try { new WebSocket("ws://127.0.0.1:9/exfil-ws"); } catch (e) { log("websocket", "blocked"); }
log("ran", "yes");
</script></body></html>`;

async function hostileChat(mock) {
  return { chat: [turn("user", "page please"), turn("assistant", "Here:\n\n" + fence("html", hostilePage(mock.url)))] };
}
const exfil = (mock) => mock.state.calls.filter((c) => c.includes("exfil"));

test("preview: an svg block previews as a picture, with no script and no network", async ({ browser, mock }) => {
  const page = await openPage(browser, mock, { seed: { chat: [turn("user", "draw"), turn("assistant", "x\n\n" + fence("svg",
    '<svg xmlns="http://www.w3.org/2000/svg" width="80" height="80"><script>parent.__pwned=1</script><image href="' + mock.url + '/exfil-svg-img"/><circle cx="40" cy="40" r="30" fill="red" onload="parent.__pwned=2"/></svg>'))] } });
  await page.click("[data-preview-toggle]");
  const frame = await page.$("iframe");
  assert.equal(await frame.evaluate((f) => f.getAttribute("sandbox")), "", "the sandbox has no flags at all");
  assert.equal(await frame.evaluate((f) => f.getAttribute("referrerpolicy")), "no-referrer");
  const doc = await frame.evaluate((f) => f.srcdoc);
  assert.match(doc, /Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; img-src data:; base-uri 'none'; form-action 'none'"/);
  assert.match(doc, /<img [^>]*src="data:image\/svg\+xml/, "a well-formed svg is shown as an image: images run no script");
  await sleep(400);
  assert.equal(await page.evaluate(() => window.__pwned), undefined);
  assert.deepEqual(exfil(mock), []);
  await page.close();
});

test("preview: a page does not run scripts, load addresses or leave the sandbox until asked", async ({ browser, mock }) => {
  const page = await openPage(browser, mock, { seed: await hostileChat(mock) });
  const title = await page.title(), url = page.url();
  await page.click("[data-preview-toggle]");
  await sleep(600);
  const frame = await (await page.$("iframe")).contentFrame();
  assert.equal(await frame.evaluate(() => document.getElementById("out").textContent), "static", "the script did not run");
  assert.equal(await (await page.$("iframe")).evaluate((f) => f.getAttribute("sandbox")), "");
  assert.equal(page.lastDialog, undefined, "no dialog without the run button");
  await frame.click("#l").catch(() => {});                // a link in the page
  await frame.click("#s").catch(() => {});                // a form in the page
  await sleep(500);
  assert.deepEqual(exfil(mock), [], "no request left the preview");
  assert.equal(page.url(), url); assert.equal(await page.title(), title);
  await page.close();
});

test("preview: run with scripts keeps the page and the network out of reach", async ({ browser, mock }) => {
  const page = await openPage(browser, mock, { seed: await hostileChat(mock) });
  const url = page.url(), title = await page.title();
  const messages = [];
  await page.evaluate(() => { window.addEventListener("message", (e) => { window.__message = e.data; }); });
  await page.click("[data-preview-toggle]");
  await page.click("[data-preview-scripts]");
  assert.match(page.lastDialog, /Run this code with scripts/, "a warning comes first");
  const iframe = await page.$("iframe");
  assert.equal(await iframe.evaluate((f) => f.getAttribute("sandbox")), "allow-scripts", "scripts, and nothing else");
  await sleep(1200);
  const frame = await iframe.contentFrame();
  const out = await frame.evaluate(() => document.getElementById("out").textContent);
  for (const line of ["ran: yes", "parent.document: blocked SecurityError", "top.document: blocked SecurityError",
                      "localStorage: blocked SecurityError", "cookie: blocked SecurityError", "fetch: blocked", "xhr: blocked", "window.open: blocked"]) {
    assert.ok(out.includes(line), `${line}\n--- got:\n${out}`);
  }
  await frame.click("#l").catch(() => {});
  await frame.click("#s").catch(() => {});
  await sleep(800);
  assert.deepEqual(exfil(mock), [], "no address was reached from the preview: " + exfil(mock));
  assert.equal(page.url(), url, "the page did not navigate");
  assert.equal(await page.title(), title);
  assert.equal(await page.evaluate(() => document.querySelectorAll("iframe").length), 1, "no frame was added to the page");
  assert.equal(await page.evaluate(() => typeof localStorage.getItem("strata.chat")), "string", "the page's own store is untouched");
  // a message to the page is the only thing that can cross; the page has no listener of its own, so nothing happens with it
  assert.ok(!(await page.evaluate(() => /addEventListener\(["']message["']/.test(document.scripts[document.scripts.length - 1].textContent || ""))));
  // closing the preview ends the script
  await page.click("[data-preview-toggle]");
  assert.equal(await page.$eval(".st-code", (b) => b.classList.contains("st-code--run")), false);
  assert.equal(await page.$eval("iframe", (f) => f.getAttribute("sandbox")), "");
  assert.equal(await page.$eval("iframe", (f) => f.getAttribute("srcdoc")), null);
  await page.close();
});

test("preview: the page's CSP header is what keeps a link inside the preview from loading a web page", async ({ browser }) => {
  const link = (m) => ({ chat: [turn("user", "x"), turn("assistant", fence("html", `<a id="l" href="${m.url}/exfil-link">go</a>`))] });
  for (const csp of [false, true]) {
    const m = await startMock({ csp });
    try {
      const page = await openPage(browser, m, { seed: link(m) });
      assert.equal(page.mainHeaders["content-security-policy"], csp ? "frame-src 'none'" : undefined);
      await page.click("[data-preview-toggle]");
      const frame = await (await page.$("iframe")).contentFrame();
      await frame.waitForSelector("#l");
      // Isolate the page policy from the inert link handling in preview.js.
      assert.equal(await frame.$eval("#l", el => el.hasAttribute("href")), false);
      await frame.$eval("#l", (el, href) => { el.href = href; }, m.url + "/exfil-link");
      await frame.click("#l");
      await sleep(700);
      assert.equal(exfil(m).length, csp ? 0 : 1, csp ? "the policy stops navigation" : "the sandbox alone permits frame navigation");
      await page.close();
    } finally { await m.stop(); }
  }
});

// The Python browser suite provides the ephemeral port of a real Strata
// HTTP server backed by MockEngine. Check its route as well as the fixture.
if (process.argv[3] && process.argv[2] === "preview") {
  const port = Number(process.argv[3]);
  assert.ok(Number.isInteger(port) && port > 0 && port < 65536);
  test("preview: the served Chat page enforces isolation in the browser", async ({ browser, mock }) => {
    const server = { url: `http://127.0.0.1:${port}` };
    const page = await openPage(browser, server, { seed: await hostileChat(mock) });
    assert.equal(page.mainHeaders["content-security-policy"], "frame-src 'none'");
    await page.click("[data-preview-toggle]");
    for (const scripts of [false, true]) {
      if (scripts) await page.click("[data-preview-scripts]");
      const iframe = await page.$("iframe");
      assert.equal(await iframe.evaluate(el => el.getAttribute("sandbox")), scripts ? "allow-scripts" : "");
      const frame = await iframe.contentFrame();
      await frame.waitForSelector("#l");
      assert.equal(await frame.$eval("#l", el => el.hasAttribute("href")), false);
      if (scripts) await frame.waitForFunction(() => document.getElementById("out").textContent.includes("ran: yes"));
      await frame.click("#l");
      await sleep(500);
      assert.equal(frame.url(), "about:srcdoc");
      assert.ok(await page.$eval(".st-code pre", pre => pre.textContent.includes("/exfil-link")), "source stays intact");
      assert.deepEqual(exfil(mock), []);
    }
  });
}

test("preview: declining the warning runs nothing", async ({ browser, mock }) => {
  const page = await openPage(browser, mock, { seed: await hostileChat(mock), dialogs: "dismiss" });
  await page.click("[data-preview-toggle]");
  await page.click("[data-preview-scripts]");
  assert.ok(page.lastDialog);
  assert.equal(await page.$eval("iframe", (f) => f.getAttribute("sandbox")), "");
  assert.equal(await (await (await page.$("iframe")).contentFrame()).evaluate(() => document.getElementById("out").textContent), "static");
  await page.close();
});

test("preview: not offered for a half-written block, other languages or text that is not markup", async ({ browser, mock }) => {
  const page = await openPage(browser, mock, { seed: { chat: [turn("user", "x"),
    turn("assistant", fence("python", "<svg></svg>") + fence("html", "just words") + fence("svg", "not an svg") + "```html\n<p>unfinished")] } });
  assert.equal(await page.$$eval("[data-preview-toggle]", (e) => e.length), 0);
  await page.close();
});

test("preview: follows the theme and shows the code again", async ({ browser, mock }) => {
  const page = await openPage(browser, mock, { dark: false, seed: { chat: [turn("user", "x"), turn("assistant", fence("html", "<p>hello</p>"))] } });
  await page.click("[data-preview-toggle]");
  const doc = () => page.$eval("iframe", (f) => f.srcdoc);
  assert.match(await doc(), /color-scheme:light/);
  await page.click("#tab-btn-about");
  await page.select("#appearance", "dark");
  await page.click("#tab-btn-chat");
  assert.match(await doc(), /color-scheme:dark/, "the frame is built again when the theme changes");
  assert.equal(await page.$eval("pre", (p) => getComputedStyle(p).display), "none");
  await page.click("[data-preview-toggle]");
  assert.notEqual(await page.$eval("pre", (p) => getComputedStyle(p).display), "none");
  await page.close();
});

test("preview: from a streamed answer, only once the block is complete", async ({ browser, mock }) => {
  const page = await openPage(browser, mock);
  await say(page, "#svg draw a circle");
  await idle(page);
  assert.equal(await page.$$eval("[data-preview-toggle]", (e) => e.length), 1);
  await page.click("[data-preview-toggle]");
  const w = await (await page.$("iframe")).evaluate((f) => f.getBoundingClientRect().width);
  assert.ok(w > 100, "the frame has room");
  await page.close();
});

// ------------------------------------------------------------------------------------------------ math (#2972, #2974)
test("math: off by default, drawn when switched on, source kept", async ({ browser, mock }) => {
  const page = await openPage(browser, mock);
  await say(page, "#math please");
  await idle(page);
  assert.equal(await page.$$eval(".katex", (e) => e.length), 0, "off: the model's text as written");
  await page.evaluate(() => { settings.math = true; renderChat(); });
  await page.waitForSelector(".katex");
  assert.equal(await page.$$eval(".katex", (e) => e.length), 3, "the inline, the display and the blocked-command formula");
  const requestText = await page.evaluate(() => JSON.stringify(apiMessages()));
  assert.ok(requestText.includes("\\\\pi r^2") && requestText.includes("\\\\frac{n(n+1)}{2}"), "the request keeps the source");
  assert.equal(await page.$$eval("#chat a[href], #chat .chat-math img", (e) => e.length), 0, "no link or picture from a formula");
  assert.deepEqual(exfil(mock), []);
  assert.equal(await page.evaluate(() => messages.at(-1).text.includes("$\\pi r^2$")), true);
  await page.close();
});

// ------------------------------------------------------------------------------------------------ load / unload (#3550)
const btnText = (page) => page.$eval("#unload-btn", (b) => b.textContent);
const waitBtn = (page, text) => page.waitForFunction((t) => document.getElementById("unload-btn").textContent === t, { timeout: 8000 }, text);
const posts = (mock, what) => mock.state.calls.filter((c) => c === "POST " + what).length;

test("load/unload: About unloads after a confirmation and loads again", async ({ browser, mock }) => {
  mock.state.loaded = true; mock.state.calls.length = 0;
  const page = await openPage(browser, mock);
  await page.click("#tab-btn-about");
  await waitBtn(page, "Unload");
  await page.click("#unload-btn");
  assert.match(page.lastDialog, /Unload the model to free GPU memory/);
  await waitBtn(page, "Load");
  assert.equal(posts(mock, "/unload"), 1);
  assert.equal(await page.$eval("#pill-text", (e) => e.textContent), "Unloaded");
  await sleep(2500);                                       // the poll must agree, not flip the button back
  assert.equal(await btnText(page), "Load");
  await page.click("#unload-btn");
  await waitBtn(page, "Unload");
  assert.equal(posts(mock, "/load"), 1);
  assert.equal(await page.$eval("#pill-text", (e) => e.textContent), "Idle");
  await page.close();
});

test("load/unload: declining the question changes nothing", async ({ browser, mock }) => {
  mock.state.loaded = true; mock.state.calls.length = 0;
  const page = await openPage(browser, mock, { dialogs: "dismiss" });
  await page.click("#tab-btn-about");
  await waitBtn(page, "Unload");
  await page.click("#unload-btn");
  assert.match(page.lastDialog, /Unload the model to free GPU memory/);
  await sleep(500);
  assert.equal(posts(mock, "/unload"), 0);
  assert.equal(await btnText(page), "Unload");
  await page.close();
});

test("load/unload: not while an answer is being written", async ({ browser, mock }) => {
  mock.state.loaded = true;
  const page = await openPage(browser, mock);
  await waitBtn(page, "Unload");
  await say(page, "#hold please");
  await page.waitForFunction(() => busy !== null);
  await page.click("#tab-btn-about");
  assert.equal(await page.$eval("#unload-btn", (b) => b.disabled), true);
  assert.match(await page.$eval("#unload-btn", b => document.getElementById(b.getAttribute("aria-describedby")).textContent), /Stop the reply/);
  await page.click("#unload-btn");
  assert.equal(posts(mock, "/unload"), 0);
  assert.equal(page.lastDialog, undefined);
  await page.click("#tab-btn-chat");
  await page.click("#stop-btn");
  await idle(page);
  await page.waitForFunction(() => !document.getElementById("unload-btn").disabled, { timeout: 8000 });
  await page.close();
});

test("load/unload: an unloaded model is loaded by a message and the button follows", async ({ browser, mock }) => {
  mock.state.loaded = false;
  const page = await openPage(browser, mock);
  await waitBtn(page, "Load");
  await say(page, "hello");
  await idle(page);
  await waitBtn(page, "Unload");
  await page.close();
});

test("load/unload: phone header fits and model controls stay inside About", async ({ browser, mock }) => {
  for (const width of [320, 360, 390, 640]) {
    const page = await openPage(browser, mock, { width, height: 700 });
    await waitBtn(page, "Unload");
    const check = async ids => {
      const layout = await page.evaluate(ids => ({
        bounds: ids.map(id => {
          const { left, right, width } = document.getElementById(id).getBoundingClientRect();
          return [left, right, width];
        }),
        scroll: document.documentElement.scrollWidth,
        width: innerWidth,
      }), ids);
      assert.ok(layout.scroll <= layout.width, `${width}px: horizontal overflow`);
      for (const [left, right, size] of layout.bounds)
        assert.ok(size > 0 && left >= 0 && right <= layout.width, `${width}px: ${JSON.stringify(layout)}`);
    };
    await check(["tab-btn-chat", "tab-btn-monitor", "tab-btn-about"]);
    assert.equal(await page.$eval("#unload-btn", b => b.getClientRects().length), 0);
    await page.click("#tab-btn-about");
    await check(["unload-btn", "appearance"]);
    await page.close();
  }
});

// ------------------------------------------------------------------------------------------------ chat history (#1787, #2615, #3823, #4004)
const on = (extra = {}) => ({ sampling: { chatList: true, chatEdit: true, ...extra } });
const texts = (page) => page.evaluate(() => messages.map((m) => m.role[0] + ":" + (m.text || "")));
const sidebarTitles = (page) => page.$$eval(".chat-item__title", (e) => e.map((x) => x.textContent));
const ask = async (page, text) => { await say(page, text); await idle(page); await sleep(80); };
// Headless Chrome does not consistently map keyboard shortcuts to Select All across platforms.
const replaceText = async (page, selector, text) => {
  await page.click(selector);
  await page.$eval(selector, (el) => el.select());
  await page.keyboard.type(text);
};
const requestTexts = (mock, n = -1) => mock.state.requests.at(n).messages.map((m) => m.role[0] + ":" + (typeof m.content === "string" ? m.content : m.content[0].text));
const clickAction = async (page, i, label) => {
  const handle = await page.evaluateHandle((n, text) => [...document.querySelector(`[data-i="${n}"] .history-actions`).querySelectorAll("button")].find((b) => b.textContent === text), i, label);
  await handle.asElement().click();
};
const reset = (mock) => { mock.state.requests.length = 0; mock.state.aborted = 0; mock.state.completed = 0; mock.state.answers = 0; };
const htest = (name, fn) => test(name, async (ctx) => { reset(ctx.mock); await fn(ctx); });
// (a toast sits over the drawer's Apply button for a few seconds: clear it, as a person would wait for it)
const openSettings = async (page) => { await page.click("#sampling-btn"); await page.waitForSelector('#drawer[data-open="true"]'); await sleep(320); await page.evaluate(() => document.querySelectorAll(".st-toast").forEach((t) => t.remove())); };

// Reload before a pending keystroke timer fires. Inspect the network as well as the visible composer.
const draftState = page => page.evaluate(() => ({
  text:$("input").value, files:attachments.map(a => a.name), waiting:pending?.text, mode:pending?.mode,
}));
const readyDraft = page => page.waitForFunction(() => typeof draftReady !== "undefined" && draftReady &&
  !chatsLoading && !readingFiles() && health.images, {timeout:6000});
async function reopenDraft(page) {
  await page.reload({waitUntil:"domcontentloaded"});
  await readyDraft(page);
}
async function freshTab(context, mock, suffix = "") {
  const page = await context.newPage();
  await page.goto(mock.url + "/" + suffix, {waitUntil:"domcontentloaded"});
  await readyDraft(page);
  return page;
}
const fileDraft = async (page, name, text) => {
  await page.evaluate((n,t) => addFiles([new File([t], n, {type:"text/plain"})]),name,text);
  await page.waitForFunction(() => !readingFiles());
};

htest("drafts: closing and reopening a tab restores unsent text, full PNG and file contents only until sent", async ({browser,mock}) => {
  let page = await openPage(browser,mock,{width:390,height:844,dark:true});
  const context = page.browserContext();
  await page.type("#input","First line");
  await fileDraft(page,"private.txt","only in this draft");
  const url = await page.evaluate(async () => {
    const canvas = document.createElement("canvas");
    canvas.width = canvas.height = 2;
    const blob = await new Promise(resolve => canvas.toBlob(resolve));
    addFiles([new File([blob],"pic.png",{type:"image/png"})]);
    return canvas.toDataURL();
  });
  await page.waitForFunction(() => !readingFiles());
  await page.type("#input"," + café");
  await reopenDraft(page);
  assert.equal((await draftState(page)).text,"First line + café");
  await page.type("#input"," again");
  await page.close();
  page = await freshTab(context,mock,"?q=untrusted#images");
  assert.deepEqual(await page.evaluate(() => [$("input").value,attachments[0]?.text,attachments[1]?.url,imageMode]),
    ["First line + café again","only in this draft",url,false]);
  assert.equal(mock.state.requests.length,0);
  await page.click("#send-btn");
  await idle(page);
  assert.equal(mock.state.requests.length,1);
  const body = mock.state.requests[0].messages.at(-1).content;
  assert.ok(body[0].text.includes("only in this draft"));
  assert.equal(body[1].image_url.url,url);
  await reopenDraft(page);
  assert.deepEqual(await draftState(page), {text:"",files:[]});
  assert.equal(await page.evaluate(() => localStorage.getItem("strata.chat").includes("only in this draft")), false);
});

htest("drafts: first empty chat, identical titles, rapid switching, delete and Undo keep the right owner", async ({browser,mock}) => {
  const page = await openPage(browser,mock,{seed:on()});
  const id = await page.evaluate(() => chatId);
  await page.type("#input","one");
  await reopenDraft(page);
  assert.equal(await page.evaluate(() => chatId), id);
  assert.equal((await draftState(page)).text, "one");
  await fileDraft(page,"same.txt","A only");
  await page.click("#sidebar-new");
  const other = await page.evaluate(() => chatId);
  await page.type("#input","two");
  await fileDraft(page,"same.txt","B only");
  await reopenDraft(page);
  for (const [key,text,data] of [[id,"one","A only"],[other,"two","B only"],[id,"one","A only"]]) {
    await page.evaluate(k => openChat(k),key);
    await readyDraft(page);
    assert.deepEqual(await page.evaluate(() => [chatId,$("input").value,attachments[0]?.text]),[key,text,data]);
  }
  await page.evaluate(() => { for(let i=0;i<20;i++) openChat(chats.find(c=>c!==chat).id); });
  await reopenDraft(page);
  assert.deepEqual(await page.evaluate(() => [chatId,$("input").value,attachments[0]?.text]),[id,"one","A only"]);
  await page.evaluate(k => deleteChat(chats.find(c=>c.id===k)),other);
  await page.evaluate(() => [...document.querySelectorAll(".st-toast button")].find(b=>b.textContent==="Undo").click());
  await page.waitForFunction(() => chats.length===2);
  await reopenDraft(page);
  await page.evaluate(k => openChat(k),other);
  await readyDraft(page);
  assert.deepEqual(await page.evaluate(() => [$("input").value,attachments[0]?.text]),["two","B only"]);
  assert.equal(mock.state.requests.length,0);
});

htest("drafts: reload during streaming restores a manual queue separately from the next message and never auto-sends", async ({browser,mock}) => {
  const page = await openPage(browser,mock,{seed:on({whileBusy:"queue"})});
  await say(page,"#hold working");
  await page.waitForFunction(() => busy?.msg.text);
  await fileDraft(page,"secret.txt","queue body");
  await say(page,"waiting");
  await page.type("#input","independent");
  await reopenDraft(page);
  assert.deepEqual(await draftState(page),{text:"independent",files:[],waiting:"waiting",mode:"manual"});
  assert.equal(mock.state.requests.length,1);
  await page.click("#send-btn");
  await idle(page);
  assert.equal(mock.state.requests.length,2);
  assert.equal(requestTexts(mock).at(-1),"u:independent");
  assert.doesNotMatch(JSON.stringify(mock.state.requests[1]),/queue body|secret.txt|waiting/);
  await reopenDraft(page);
  assert.equal((await draftState(page)).mode,"manual");
  await page.click("[data-pending-now]");
  await idle(page);
  assert.equal(mock.state.requests.length,3);
  assert.match(requestTexts(mock).at(-1),/^u:waiting.*queue body/s);
  await reopenDraft(page);
  assert.deepEqual(await draftState(page),{text:"",files:[]});
});

htest("drafts: two live tabs can edit the same saved chat and reload without borrowing or overwriting", async ({browser,mock}) => {
  const a = await openPage(browser,mock,{seed:on()});
  await ask(a,"common");
  await a.type("#input","A private");
  await fileDraft(a,"same.txt","for A");
  const b = await freshTab(a.browserContext(),mock);
  assert.equal(await b.evaluate(() => chatId),await a.evaluate(() => chatId));
  assert.deepEqual(await draftState(b),{text:"",files:[]});
  await b.type("#input","B private");
  await fileDraft(b,"same.txt","for B");
  // Reload concurrently. Health polling intentionally sleeps on hidden
  // pages, so reveal each tab before waiting for its capabilities.
  await Promise.all([a,b].map(p=>p.reload({waitUntil:"domcontentloaded"})));
  for (const [page,letter] of [[a,"A"],[b,"B"]]) {
    await page.bringToFront();
    await readyDraft(page);
    assert.deepEqual(await page.evaluate(() => [$("input").value,attachments[0]?.text]),[letter+" private","for "+letter]);
  }
  await b.close();
  const c = await freshTab(a.browserContext(),mock);
  assert.equal((await draftState(c)).text,"B private");
  assert.equal(mock.state.requests.length,1);
});

htest("drafts: a pending file read can be resumed, and a removed file stays gone", async ({browser,mock}) => {
  const page = await openPage(browser,mock);
  await page.evaluate(() => {
    FileReader.prototype.readAsArrayBuffer = () => {};
    addFiles([new File(["before close"],"slow.txt",{type:"text/plain"})]);
  });
  await reopenDraft(page);
  assert.equal(await page.evaluate(() => attachments[0]?.text),"before close");
  await page.click("#attachments .st-btn");
  await reopenDraft(page);
  assert.deepEqual(await draftState(page),{text:"",files:[]});
});

htest("drafts: a new single chat stays empty, Undo restores input, and edited image settings survive", async ({browser,mock}) => {
  const page = await openPage(browser,mock);
  await page.type("#input","private");
  await page.click("#new-btn");
  await page.evaluate(() => [...document.querySelectorAll(".st-toast button")].find(b=>b.textContent==="Undo").click());
  await reopenDraft(page);
  assert.equal((await draftState(page)).text,"private");
  await page.click("#new-btn");
  await reopenDraft(page);
  assert.equal((await draftState(page)).text,"");
  await page.evaluate(() => { health.image_generation=true; setImageMode(true); $("img-size").selectedIndex=1; $("img-seed").value="0"; });
  await page.type("#input","A flower");
  const expected = await page.evaluate(() => imageDraft());
  await reopenDraft(page);
  assert.deepEqual(await page.evaluate(() => imageDraft()),expected);
  assert.equal((await draftState(page)).text,"A flower");
  assert.equal(mock.state.requests.length,0);
});

htest("drafts: swapping two unsent messages preserves their separate files across reload and Send", async ({browser,mock}) => {
  const page = await openPage(browser,mock,{seed:on({whileBusy:"queue"}),width:390,height:844});
  await say(page,"#hold now");
  await page.waitForFunction(() => busy?.msg.text);
  await fileDraft(page,"same.txt","payload A");
  await say(page,"first");
  await fileDraft(page,"same.txt","payload B");
  await page.type("#input","second");
  await reopenDraft(page);
  assert.equal(await page.$eval("[data-pending-back]",el=>el.textContent),"Swap");
  await page.click("[data-pending-back]");
  await reopenDraft(page);
  assert.deepEqual(await page.evaluate(()=>[$("input").value,attachments[0].text,pending.text,pending.files[0].text]),
    ["first","payload A","second","payload B"]);
  await page.click("#send-btn");
  await idle(page);
  assert.match(requestTexts(mock).at(-1),/^u:first.*payload A/s);
  assert.doesNotMatch(JSON.stringify(mock.state.requests.at(-1)),/payload B|second/);
  await page.click("[data-pending-back]");
  assert.deepEqual(await page.evaluate(()=>[$("input").value,attachments[0].text,pending]),["second","payload B",null]);
  assert.equal(mock.state.requests.length,2);
});

htest("drafts: changing Saved chats transfers the current payload without dropping other owners", async ({browser,mock}) => {
  const page = await openPage(browser,mock);
  await fileDraft(page,"a.txt","for chat A");
  await page.type("#input","original");
  const toggle = async () => {
    await openSettings(page);
    await page.click("#s-list");
    await page.click("#s-apply");
    await page.waitForFunction(() => !chatsLoading && $("drawer").dataset.open!=="true");
    await reopenDraft(page);
  };
  await toggle();
  const a = await page.evaluate(()=>chatId);
  assert.deepEqual(await page.evaluate(()=>[listOn,$("input").value,attachments[0]?.text]),[true,"original","for chat A"]);
  await page.click("#sidebar-new");
  await page.type("#input","second");
  await toggle();
  assert.deepEqual(await page.evaluate(()=>[listOn,$("input").value,attachments.length]),[false,"second",0]);
  await toggle();
  assert.equal((await draftState(page)).text,"second");
  await page.evaluate(k=>openChat(k),a);
  await readyDraft(page);
  assert.deepEqual(await page.evaluate(()=>[$("input").value,attachments[0]?.text]),["original","for chat A"]);
  assert.equal(mock.state.requests.length,0);
});

htest("drafts: typing never rewrites a committed attachment and clearing the draft clears both stores", async ({browser,mock}) => {
  const page = await openPage(browser,mock);
  await fileDraft(page,"secret.txt","data");
  const counts = () => page.evaluate(async () => {
    const db = await new Promise(resolve=>{ const r=indexedDB.open("strata-drafts"); r.onsuccess=()=>resolve(r.result); });
    const tx=db.transaction(["drafts","files"]);
    const results=await Promise.all(["drafts","files"].map(name=>new Promise(resolve=>{
      const r=tx.objectStore(name).count();r.onsuccess=()=>resolve(r.result);
    })));
    db.close(); return results;
  });
  assert.deepEqual(await counts(),[1,1]);
  await page.evaluate(() => {
    const put = IDBObjectStore.prototype.put;
    window.fileWrites=0;
    IDBObjectStore.prototype.put=function(...args) {
      if (this.name==="files") window.fileWrites++;
      return put.apply(this,args);
    };
  });
  await page.type("#input","The next few sentences are still being composed.");
  await page.evaluate(()=>flushDraft());
  assert.equal(await page.evaluate(()=>window.fileWrites),0);
  await page.click("#attachments .st-btn");
  await page.$eval("#input", el=>{el.value="";el.dispatchEvent(new Event("input"));});
  assert.deepEqual(await counts(),[0,0]);
  await reopenDraft(page);
  assert.deepEqual(await draftState(page),{text:"",files:[]});
});

htest("drafts: failed storage shows a warning, retries on edit and never sends input", async ({browser,mock}) => {
  const page = await openPage(browser,mock);
  await page.evaluate(() => {
    const put = IDBObjectStore.prototype.put;
    window.repair=()=>{IDBObjectStore.prototype.put=put;};
    IDBObjectStore.prototype.put=function(...args) {
      if (this.name==="drafts") throw new DOMException("Test full storage","QuotaExceededError");
      return put.apply(this,args);
    };
  });
  await page.type("#input","draft");
  await page.waitForSelector("#draft-warning");
  assert.equal((await draftState(page)).text,"draft");
  await page.evaluate(()=>window.repair());
  await page.type("#input"," repaired");
  await page.waitForSelector("#draft-warning",{hidden:true});
  await reopenDraft(page);
  assert.equal((await draftState(page)).text,"draft repaired");
  assert.equal(mock.state.requests.length,0);
});

htest("drafts: LAN without Web Locks and duplicated session IDs remain independent", async ({browser,mock}) => {
  const context = await browser.createBrowserContext();
  const open = async id => {
    const page = await context.newPage();
    await page.evaluateOnNewDocument(tab => {
      Object.defineProperty(navigator,"locks",{value:undefined});
      if (tab && !sessionStorage.getItem("strata.draftTab")) sessionStorage.setItem("strata.draftTab", tab);
    }, id);
    await page.goto(mock.url,{waitUntil:"domcontentloaded"});
    await readyDraft(page);
    return page;
  };
  const page=await open(null);
  await page.type("#input","owned");
  const second=await open(await page.evaluate(()=>sessionStorage.getItem("strata.draftTab")));
  assert.equal((await draftState(second)).text,"");
  await second.type("#input","copy");
  await reopenDraft(second);
  assert.equal((await draftState(second)).text,"copy");
  await page.bringToFront();
  await reopenDraft(page);
  assert.equal((await draftState(page)).text,"owned");
  assert.equal(mock.state.requests.length,0);
});

htest("drafts: a rejected upload, a waiting question and a newer draft survive closing together", async ({browser,mock}) => {
  let page=await openPage(browser,mock,{seed:on({whileBusy:"queue"})});
  const context=page.browserContext();
  await page.setRequestInterception(true);
  const isPost=r=>r.method()==="POST";
  page.on("request",r=>{if (!isPost(r)) r.continue();});
  const held=page.waitForRequest(isPost);
  await fileDraft(page,"private.txt","rejected content");
  await say(page,"retry later");
  const request=await held;
  await say(page,"waiting second");
  await page.type("#input","my third");
  await request.respond({status:413,body:"Too large"});
  await idle(page);
  await page.close();
  page=await freshTab(context,mock);
  assert.deepEqual(await page.evaluate(()=>[$("input").value,pending?.text,pending?.files[0]?.text,pending?.next?.text]),
    ["my third","retry later","rejected content","waiting second"]);
  await page.click("#send-btn");
  await idle(page);
  assert.deepEqual(requestTexts(mock),["u:my third"]);
  await page.click("[data-pending-back]");
  assert.deepEqual(await page.evaluate(()=>[attachments[0]?.text,pending?.text,pending?.mode]),
    ["rejected content","waiting second","manual"]);
});

htest("drafts: unavailable browser storage leaves a usable composer and an honest warning", async ({browser,mock}) => {
  const page=await openPage(browser,mock);
  await page.evaluateOnNewDocument(()=>Object.defineProperty(window,"indexedDB",{get(){throw Error("blocked");}}));
  await reopenDraft(page);
  await page.type("#input","stay here");
  await page.waitForSelector("#draft-warning");
  assert.equal((await draftState(page)).text,"stay here");
  assert.equal(mock.state.requests.length,0);
  assert.equal(await page.$eval("#send-btn",b=>b.disabled),false);
});
htest("history: a corrupt picture is rejected locally without losing the draft", async ({ browser, mock }) => {
  const page = await openPage(browser, mock);
  await page.type("#input", "keep this draft");
  await page.evaluate(() => addFiles([new File(["unreadable"], "broken.png", {type: "image/png"})]));
  await page.waitForFunction(() => document.querySelector(".st-toast--warn")?.textContent.includes("broken.png"));
  assert.equal(await page.$("#attachments .chip"), null);
  assert.equal(await page.$eval("#input", (e) => e.value), "keep this draft");
  assert.deepEqual(await texts(page), []);
  assert.equal(mock.state.requests.length, 0);
  await page.close();
});

htest("history: an unreadable picture goes back to the composer and can be removed", async ({ browser, mock }) => {
  const page = await openPage(browser, mock);
  await ask(page, "earlier question");
  const before = await texts(page);
  await page.setRequestInterception(true);
  let rejected = 0;
  page.on("request", (request) => {
    if (request.method() !== "POST" || !request.url().endsWith("/v1/chat/completions")) return request.continue();
    const body = JSON.parse(request.postData());
    if (!body.messages.some((m) => Array.isArray(m.content) && m.content.some((p) => p.type === "image_url"))) return request.continue();
    rejected++;
    return request.respond({status: 400, contentType: "application/json",
      body: JSON.stringify({error: {type: "invalid_request_error", message: "the image could not be read (invalid picture)"}})});
  });
  // Use a real PNG so browser validation succeeds and the server gets to reject the picture.
  await page.evaluate(async () => {
    const canvas = document.createElement("canvas");
    canvas.width = canvas.height = 1;
    const png = await new Promise((resolve) => canvas.toBlob(resolve, "image/png"));
    addFiles([new File([png], "picture.png", {type: "image/png"})]);
  });
  await page.waitForSelector("#attachments .chip:not(.is-reading)");
  await ask(page, "keep this question");
  assert.equal(rejected, 1);
  assert.deepEqual(await texts(page), before, "the rejected turn is outside the chat history");
  assert.equal(await page.$eval("#input", (e) => e.value), "keep this question");
  assert.equal(await page.$eval("#attachments .chip-name", (e) => e.textContent), "picture.png");
  assert.deepEqual(await page.evaluate(() => JSON.parse(localStorage.getItem("strata.chat")).map(m => m.role[0] + ":" + m.text)), before);
  await page.click("#attachments .chip button[aria-label='Remove · picture.png']");
  assert.equal(await page.$("#attachments .chip"), null);
  await page.focus("#input");
  await page.keyboard.press("Enter");
  await idle(page);
  assert.equal(rejected, 1, "the removed attachment is not sent again");
  assert.deepEqual(requestTexts(mock).filter((m) => m.startsWith("u:")), ["u:earlier question", "u:keep this question"]);
  await page.close();
});

htest("history: everything is off by default - the page is the page it was", async ({ browser, mock }) => {
  reset(mock);
  const page = await openPage(browser, mock);
  assert.equal(await page.$eval("#sidebar", (e) => e.hidden), true, "no list");
  assert.equal(await page.$eval("#new-btn", (e) => e.hidden), false, "the New chat button is there");
  await ask(page, "hello");
  assert.equal(await page.$$eval(".history-actions", (e) => e.length), 0, "no edit buttons");
  assert.deepEqual(mock.state.requests[0].messages, [{ role: "user", content: "hello" }]);
  assert.equal(Object.keys(mock.state.requests[0]).sort().join(), "messages,model,reasoning_effort,strata_conversation_id,stream", "the request carries only the expected fields");
  assert.match(mock.state.requests[0].strata_conversation_id, /^[a-f0-9]{32}$/, "tab-scoped conversation id is 32 hex chars");
  assert.equal(await page.evaluate(() => settings.whileBusy), "wait");
  const dbs = await page.evaluate(async () => (indexedDB.databases ? (await indexedDB.databases()).map((d) => d.name) : []));
  assert.ok(!dbs.includes("strata"), "the browser store is never opened while the list is off");
  assert.equal(await page.evaluate(() => JSON.parse(localStorage.getItem("strata.chat")).length), 2, "one chat in localStorage, as before");
  // Enter while an answer is being written does nothing
  await say(page, "#hold one");
  await page.waitForFunction(() => busy !== null);
  await page.type("#input", "second");
  await page.keyboard.press("Enter");
  await sleep(300);
  assert.equal(await page.$eval("#input", (e) => e.value), "second", "the text stays in the box");
  assert.equal(await page.$("#pending"), null);
  assert.equal(await page.$eval("#send-btn", (b) => b.disabled), true);
  assert.equal(mock.state.requests.length, 2);
  await page.click("#stop-btn");
  await idle(page);
  await page.close();
});

htest("list: chats are kept, found, renamed, deleted with an Undo, and survive a reload", async ({ browser, mock }) => {
  const page = await openPage(browser, mock, { seed: on() });
  assert.equal(await page.$eval("#sidebar", (e) => e.hidden), false);
  assert.equal(await page.$eval("#new-btn", (e) => e.hidden), true, "the list has its own New chat");
  await ask(page, "alpha question");
  await page.click("#sidebar-new");
  await ask(page, "beta question");
  assert.deepEqual((await sidebarTitles(page)).sort(), ["alpha question", "beta question"]);
  assert.equal(await page.$$eval(".sidebar-group", (e) => e.map((x) => x.textContent).join()), "Today");
  assert.equal(await page.$eval("#sidebar-foot", (e) => e.textContent), "2 chats · kept in this browser");
  // search: titles and message text
  await page.type("#sidebar-search", "alpha");
  assert.deepEqual(await sidebarTitles(page), ["alpha question"]);
  await page.$eval("#sidebar-search", (e) => { e.value = "Mock answer"; e.dispatchEvent(new Event("input")); });
  assert.equal((await sidebarTitles(page)).length, 2, "the search reads the answers too");
  await page.$eval("#sidebar-search", (e) => { e.value = ""; e.dispatchEvent(new Event("input")); });
  // rename: Enter keeps, Escape gives up, a click inside the field does not end it
  const row = async (title) => (await page.evaluateHandle((t) => [...document.querySelectorAll(".chat-item")].find((r) => r.querySelector(".chat-item__title") && r.querySelector(".chat-item__title").textContent === t), title)).asElement();
  await (await row("alpha question")).hover();
  await (await (await row("alpha question")).$("[data-rename]")).click();
  await page.click(".chat-item__input");                 // a click in the field
  assert.ok(await page.$(".chat-item__input"), "the rename is still open");
  await replaceText(page, ".chat-item__input", "Garden plan");
  await page.keyboard.press("Enter");
  assert.ok((await sidebarTitles(page)).includes("Garden plan"));
  await (await (await row("Garden plan")).$("[data-rename]")).click();
  await replaceText(page, ".chat-item__input", "discard this edit");
  await page.keyboard.press("Escape");
  assert.deepEqual((await sidebarTitles(page)).sort(), ["Garden plan", "beta question"]);
  // delete (not the open one), then Undo
  await (await row("Garden plan")).hover();
  await (await (await row("Garden plan")).$("[data-delete]")).click();
  assert.deepEqual(await sidebarTitles(page), ["beta question"]);
  const undo = ".st-toast:last-child .st-btn--secondary";
  assert.equal(await page.$eval(undo, (e) => e.textContent), "Undo");
  await page.click(undo);
  await page.waitForSelector('[data-open-chat][title="Garden plan"]');
  assert.deepEqual((await sidebarTitles(page)).sort(), ["Garden plan", "beta question"], "the chat is back");
  // Reload immediately after Undo. Both chats, the open one and the answers must survive.
  await page.reload({ waitUntil: "networkidle0" });
  assert.deepEqual((await sidebarTitles(page)).sort(), ["Garden plan", "beta question"]);
  assert.deepEqual(await texts(page), ["u:beta question", "a:Mock answer 2."]);
  await (await row("Garden plan")).click();
  assert.deepEqual(await texts(page), ["u:alpha question", "a:Mock answer 1."]);
  assert.deepEqual(page.errors, []);
  await page.close();
});

htest("list: Undo cannot overwrite a record restored by another tab", async ({ browser, mock }) => {
  const page = await openPage(browser, mock, {seed: on()});
  await ask(page, "original question");
  const id = await page.evaluate(() => chatId);
  await page.hover(".chat-item");
  await page.click(".chat-item [data-delete]");
  const other = await page.browserContext().newPage();
  await other.goto(mock.url, {waitUntil: "domcontentloaded"});
  await other.waitForFunction(() => listOn && !chatsLoading);
  // Restore a distinct copy under the same key before this tab's Undo.
  assert.equal(await other.evaluate((id) => chatStore.put({
    id, title: "other copy", time: Date.now(), messages: [{role: "user", text: "newer question"}],
  }), id), true);
  await page.bringToFront();
  await page.click(".st-toast:last-child .st-btn--secondary");
  await page.waitForSelector("#storage-warning");
  assert.match(await page.$eval("#storage-warning", e => e.textContent), /changed in another tab/);
  assert.equal(await page.$eval(".st-msg--user .st-bubble", e => e.textContent), "original question");
  await other.reload({waitUntil: "domcontentloaded"});
  await other.bringToFront();
  await other.waitForFunction(() => listOn && !chatsLoading);
  assert.deepEqual(await texts(other), ["u:newer question"]);
  await other.close();
  await page.close();
});

htest("list: switching it on keeps the chat on the screen; off keeps it as the single chat", async ({ browser, mock }) => {
  const page = await openPage(browser, mock);
  await ask(page, "before the list");
  await openSettings(page);
  await page.click("#s-list");
  await page.click("#s-apply");
  await page.waitForFunction(() => document.querySelectorAll(".chat-item").length === 1);
  assert.deepEqual(await sidebarTitles(page), ["before the list"], "the chat on the screen is the first one in the list");
  await page.click("#sidebar-new");
  await openSettings(page);
  await page.click("#s-list");
  await page.click("#s-apply");
  await page.waitForFunction(() => document.getElementById("sidebar").hidden);
  assert.equal(await page.evaluate(() => JSON.parse(localStorage.getItem("strata.chat")).length), 0, "the empty chat you were in is the single chat now");
  await page.close();
});

htest("rewind: edit and send again here, with an Undo that brings everything back", async ({ browser, mock }) => {
  reset(mock);
  const page = await openPage(browser, mock, { seed: on() });
  await ask(page, "q1"); await ask(page, "q2");
  await page.type("#input", "a draft");
  await clickAction(page, 2, "Rewind to here");
  assert.equal(await page.$$eval(".history-panel .st-btn", (e) => e.map((x) => x.textContent).join("|")), "Branch from here|Edit and send again here|Cancel");
  assert.equal(await page.$eval("#send-btn", (b) => b.disabled), true, "nothing can be sent while the panel is open");
  await page.$eval(".history-panel .history-choice .st-btn--secondary", (b) => b.click());
  assert.deepEqual(await texts(page), ["u:q1", "a:Mock answer 1."]);
  assert.equal(await page.$eval("#input", (e) => e.value), "q2", "the question is in the box");
  assert.equal(await page.$eval("#history-undo span", (e) => e.textContent), "2 messages hidden");
  await page.click("#history-undo button");
  assert.deepEqual(await texts(page), ["u:q1", "a:Mock answer 1.", "u:q2", "a:Mock answer 2."]);
  assert.equal(await page.$eval("#input", (e) => e.value), "a draft", "the draft that was in the box is back");
  assert.equal(await page.$("#history-undo"), null);
  // go back again, change the question, send: the request has only what is left, and the Undo is gone
  await clickAction(page, 2, "Rewind to here");
  await page.$eval(".history-panel .history-choice .st-btn--secondary", (b) => b.click());
  await replaceText(page, "#input", "q2 better");
  await page.keyboard.press("Enter");
  await idle(page);
  assert.deepEqual(requestTexts(mock), ["u:q1", "a:Mock answer 1.", "u:q2 better"]);
  assert.equal(await page.$("#history-undo"), null, "a new question ends the Undo");
  await page.close();
});

htest("rewind: an answer - continue from here; the box is untouched", async ({ browser, mock }) => {
  const page = await openPage(browser, mock, { seed: on() });
  await ask(page, "q1"); await ask(page, "q2");
  await page.type("#input", "keep me");
  await clickAction(page, 1, "Rewind to here");
  assert.equal(await page.$eval(".history-panel .history-choice .st-btn--secondary", (b) => b.textContent), "Continue from here");
  await page.$eval(".history-panel .history-choice .st-btn--secondary", (b) => b.click());
  assert.deepEqual(await texts(page), ["u:q1", "a:Mock answer 1."]);
  assert.equal(await page.$eval("#input", (e) => e.value), "keep me");
  await page.click("#history-undo button");
  assert.equal((await texts(page)).length, 4);
  await page.close();
});

htest("rewind: with the list off there is no branch, only a hint", async ({ browser, mock }) => {
  const page = await openPage(browser, mock, { seed: { sampling: { chatEdit: true } } });
  await ask(page, "q1");
  await clickAction(page, 0, "Rewind to here");
  assert.equal(await page.$$eval(".history-panel .st-btn", (e) => e.map((x) => x.textContent).join("|")), "Edit and send again here|Cancel");
  assert.match(await page.$eval(".history-panel p", (e) => e.textContent), /turn on Saved chats/);
  await page.keyboard.press("Escape");
  assert.equal(await page.$(".history-panel"), null, "Escape closes it");
  await page.close();
});

htest("branch: a new chat from here; the original stays; the title stays; a link back", async ({ browser, mock }) => {
  const page = await openPage(browser, mock, { seed: on() });
  await ask(page, "q1"); await ask(page, "q2");
  await page.type("#input", "original draft");
  await clickAction(page, 2, "Rewind to here");
  await page.evaluate(() => [...document.querySelectorAll(".history-panel .st-btn")].find((b) => b.textContent === "Branch from here").click());
  assert.deepEqual(await texts(page), ["u:q1", "a:Mock answer 1."]);
  assert.equal(await page.$eval("#input", (e) => e.value), "q2");
  assert.equal(await page.$eval("#chat-parent", (e) => e.textContent), "Branched from “q1”Open the original");
  assert.deepEqual((await sidebarTitles(page)).sort(), ["Branch of q1", "q1"]);
  await replaceText(page, "#input", "a new second question");
  await page.keyboard.press("Enter");
  await idle(page);
  assert.deepEqual(requestTexts(mock), ["u:q1", "a:Mock answer 1.", "u:a new second question"]);
  assert.deepEqual((await sidebarTitles(page)).sort(), ["Branch of q1", "q1"], "sending does not rename the branch");
  await page.click("#chat-parent .st-btn");
  assert.deepEqual(await texts(page), ["u:q1", "a:Mock answer 1.", "u:q2", "a:Mock answer 2."], "the original is untouched");
  assert.equal(await page.$eval("#input", (e) => e.value), "original draft");
  assert.equal(await page.$("#chat-parent:not([hidden])"), null);
  // a branch at the very first message: an empty chat that keeps its name after the first send
  await clickAction(page, 0, "Rewind to here");
  await page.evaluate(() => [...document.querySelectorAll(".history-panel .st-btn")].find((b) => b.textContent === "Branch from here").click());
  assert.deepEqual(await texts(page), []);
  assert.equal(await page.$eval("#input", (e) => e.value), "q1");
  await replaceText(page, "#input", "something else entirely");
  await page.keyboard.press("Enter");
  await idle(page);
  assert.deepEqual(requestTexts(mock), ["u:something else entirely"]);
  assert.deepEqual((await sidebarTitles(page)).filter(t => t.startsWith("Branch of q1")).sort(),
    ["Branch of q1 · 1","Branch of q1 · 2"], "identical titles need distinct labels");
  await page.close();
});

htest("regenerate: a new answer to the same question; Undo brings the old one back", async ({ browser, mock }) => {
  reset(mock);
  const page = await openPage(browser, mock, { seed: on() });
  await ask(page, "q1"); await ask(page, "q2");
  await clickAction(page, 3, "Regenerate");
  await idle(page);
  assert.deepEqual(requestTexts(mock), ["u:q1", "a:Mock answer 1.", "u:q2"], "the old answer is not sent");
  assert.deepEqual(await texts(page), ["u:q1", "a:Mock answer 1.", "u:q2", "a:Mock answer 3."]);
  await page.click("#history-undo button");
  assert.deepEqual(await texts(page), ["u:q1", "a:Mock answer 1.", "u:q2", "a:Mock answer 2."]);
  await page.close();
});

htest("edit answer: the text is saved, thinking and tools go, later messages are hidden, no request", async ({ browser, mock }) => {
  reset(mock);
  const page = await openPage(browser, mock, { seed: on() });
  await ask(page, "#think q1"); await ask(page, "q2");
  const before = mock.state.requests.length;
  await clickAction(page, 1, "Edit answer");
  assert.match(await page.$eval(".history-editor p", (e) => e.textContent), /Saving hides the 2 messages after it\./);
  await page.$eval(".history-editor textarea", (e) => { e.value = "The corrected answer"; });
  await page.click("[data-edit-save]");
  assert.deepEqual(await texts(page), ["u:#think q1", "a:The corrected answer"]);
  assert.equal(mock.state.requests.length, before, "no request");
  assert.equal(await page.evaluate(() => messages[1].reasoning), undefined, "the old thinking is gone");
  assert.equal(await page.$eval("#history-undo span", (e) => e.textContent), "Answer edited, 2 messages hidden");
  await ask(page, "q3");
  assert.deepEqual(requestTexts(mock), ["u:#think q1", "a:The corrected answer", "u:q3"], "the corrected text is what the model reads");
  await page.close();
});

htest("history: the buttons wait while an answer is written, and while something is open", async ({ browser, mock }) => {
  const page = await openPage(browser, mock, { seed: on() });
  await ask(page, "q1");
  await say(page, "#hold q2");
  await page.waitForFunction(() => busy !== null);
  assert.equal(await page.$$eval(".history-actions button:not([disabled])", (e) => e.length), 0);
  assert.equal(await page.$eval("#s-list", (e) => e.disabled), true, "the list switch waits too");
  await page.click("#stop-btn");
  await idle(page);
  assert.ok((await page.$$eval(".history-actions button:not([disabled])", (e) => e.length)) > 0);
  await clickAction(page, 1, "Edit answer");
  assert.equal(await page.$$eval(".history-actions button:not([disabled])", (e) => e.length), 0, "while an editor is open");
  await page.keyboard.press("Escape");
  assert.equal(await page.$(".history-editor"), null);
  await page.close();
});

htest("history: an attachment that was only kept by name is not sent as if it were whole", async ({ browser, mock }) => {
  reset(mock);
  const lost = [{ role: "user", text: "see file", time: 1, files: [{ name: "notes.txt" }], images: [] }, { role: "assistant", text: "ok", time: 2 }];
  const page = await openPage(browser, mock, { seed: { ...on(), chat: lost, sampling: { chatEdit: true } } });
  await clickAction(page, 1, "Regenerate");
  await sleep(200);
  assert.equal(mock.state.requests.length, 0, "no request with a missing file");
  assert.match(await page.$eval(".st-toast__title", (e) => e.textContent), /Attachments need to be added again/);
  await clickAction(page, 0, "Rewind to here");
  await page.$eval(".history-panel .st-btn--primary", (b) => b.click());
  assert.equal(await page.$eval("#input", (e) => e.value), "see file");
  assert.equal(await page.$$eval("#attachments .chip", (e) => e.length), 0);
  await page.close();
});

// ---- sending while an answer is written (#4004)
htest("while answering - a follow-up during a slow save waits for the committed question", async ({ browser, mock }) => {
  reset(mock);
  const page = await openPage(browser, mock, { seed: on({ whileBusy: "queue" }) });
  await page.evaluate(() => {
    const put = chatStore.put;
    chatStore.put = async (item, strict) => {
      if (strict) {
        chatStore.put = put;
        await new Promise(resolve => { window.releaseFirstWrite = resolve; });
      }
      return put(item, strict);
    };
  });
  await say(page, "First question");
  await page.waitForFunction(() => typeof window.releaseFirstWrite === "function");
  await say(page, "Queued second");
  await page.waitForFunction(() => pending?.text === "Queued second");
  assert.equal(mock.state.requests.length, 0, "no network request before the question commits");
  await page.type("#input", "Separate draft");
  await page.evaluate(() => window.releaseFirstWrite());
  await page.waitForFunction(() => messages.length === 4 && busy === null);
  const answer = await page.evaluate(() => messages[1].text);
  assert.ok(answer.length);
  assert.deepEqual(requestTexts(mock, 0), ["u:First question"]);
  assert.deepEqual(requestTexts(mock), ["u:First question", "a:" + answer, "u:Queued second"]);
  await reopenDraft(page);
  assert.equal(await page.$eval("#input", e => e.value), "Separate draft");
  assert.equal(await page.$("#pending"), null);
  assert.equal(mock.state.requests.length, 2, "one request per turn, no duplicate on reload");
  await page.close();
});

htest("while answering - send after: the message waits and goes when the answer is done", async ({ browser, mock }) => {
  reset(mock);
  const page = await openPage(browser, mock, { seed: on({ whileBusy: "queue" }) });
  await say(page, "#long first");
  // The composer becomes busy before the durable write allows a POST.
  await page.waitForFunction(() => busy?.msg.text.length > 0);
  assert.equal(await page.$eval("#send-btn", (b) => b.disabled), true, "an empty message cannot be queued");
  assert.match(await page.$eval("#composer-hint", (e) => e.textContent), /sends when the answer is done/);
  await page.type("#input", "second");
  assert.equal(await page.$eval("#send-btn", (b) => b.disabled), false, "Send can queue a follow-up");
  await page.click("#send-btn");
  assert.match(await page.$eval("#pending .pending__text", (e) => e.textContent), /Sends when this answer is done: “second”/);
  assert.equal(await page.$eval("#input", (e) => e.value), "", "the box is empty: the message is parked");
  assert.equal(mock.state.requests.length, 1, "the first reply is still streaming");
  await page.type("#input", "another draft");
  assert.equal(await page.$eval("#send-btn", (b) => b.disabled), true, "the queue only holds one message");
  await page.waitForFunction(() => messages.length === 4 && busy === null, { timeout: 20000 });
  assert.equal(await page.$("#pending"), null);
  assert.equal(await page.$eval("#input", (e) => e.value), "another draft");
  assert.equal(await page.$eval("#send-btn", (b) => b.disabled), false);
  assert.equal(mock.state.requests.length, 2);
  assert.deepEqual(requestTexts(mock), ["u:#long first", "a:" + await page.evaluate(() => messages[1].text), "u:second"]);
  assert.equal(mock.state.completed, 2, "both streams finished");
  assert.equal(mock.state.aborted, 0, "nothing was cut");
  await page.close();
});

htest("while answering - interrupt: the answer stops where it is and the message goes at once", async ({ browser, mock }) => {
  reset(mock);
  const page = await openPage(browser, mock, { seed: on({ whileBusy: "interject" }) });
  await say(page, "#long first");
  await page.waitForFunction(() => busy && busy.msg.text.length > 12);
  await say(page, "actually, second");
  await page.waitForFunction(() => messages.length === 4 && busy === null, { timeout: 20000 });
  assert.equal(mock.state.aborted, 1, "the first stream was cut");
  const got = await page.evaluate(() => messages.map((m) => ({ r: m.role, t: m.text, i: !!m.interrupted, meta: m.meta })));
  assert.equal(got[1].i, true); assert.ok(got[1].t.length > 12 && got[1].t.length < 200, "what was written stays: " + got[1].t.length);
  assert.match(got[1].meta, /nterrupted/);
  assert.deepEqual(requestTexts(mock), ["u:#long first", "a:" + got[1].t, "u:actually, second"], "the partial answer and the new message go to the model, in that order");
  assert.equal(await page.$("#pending"), null);
  assert.equal(await page.$eval(".st-msg--assistant .meta-text", (e) => /nterrupted/.test(e.textContent)), true);
  await page.close();
});

htest("while answering - interrupt waits for a running tool, then stops", async ({ browser, mock }) => {
  reset(mock);
  // the mock engine here has an MCP server for the page to offer
  const page = await openPage(browser, mock, { seed: on({ whileBusy: "interject" }) });
  await say(page, "#tool find it");
  await page.waitForFunction(() => busy && (busy.msg.tools || []).some((t) => t.state === "running"));
  await say(page, "never mind, second");
  assert.match(await page.$eval("#pending .pending__text", (e) => e.textContent), /Waiting for the tool to finish, then sending: “never mind, second”/);
  assert.equal(await page.evaluate(() => busy.cut), false, "the tool is not killed");
  await page.waitForFunction(() => messages.length === 4 && busy === null, { timeout: 20000 });
  const tool = await page.evaluate(() => messages[1].tools[0]);
  assert.equal(tool.state, "done"); assert.equal(tool.result, "The file says hello.", "the tool finished and its result is kept");
  assert.equal(mock.state.aborted, 1);
  assert.equal(requestTexts(mock).at(-1), "u:never mind, second");
  await page.close();
});

htest("while answering - a waiting message can be taken back, or sent now", async ({ browser, mock }) => {
  reset(mock);
  const page = await openPage(browser, mock, { seed: on({ whileBusy: "queue" }) });
  await say(page, "#hold one");
  await page.waitForFunction(() => busy !== null);
  await say(page, "later");
  await page.click("[data-pending-back]");
  assert.equal(await page.$eval("#input", (e) => e.value), "later", "back in the box");
  assert.equal(await page.$("#pending"), null);
  await page.$eval("#input", (e) => { e.value = ""; });
  await say(page, "now");
  await page.click("[data-pending-now]");                  // queue -> interrupt
  await page.waitForFunction(() => messages.length === 4 && busy === null || (busy && busy.msg.text === "Working on it" && messages.length === 4), { timeout: 20000 });
  assert.equal(requestTexts(mock).at(-1), "u:now");
  await page.click("#stop-btn").catch(() => {});
  await page.close();
});

htest("while answering - Stop keeps a waiting message for you to decide", async ({ browser, mock }) => {
  reset(mock);
  const page = await openPage(browser, mock, { seed: on({ whileBusy: "queue" }) });
  await say(page, "#hold one");
  await page.waitForFunction(() => busy !== null);
  await say(page, "later");
  await page.click("#stop-btn");
  await idle(page);
  await sleep(300);
  assert.equal(mock.state.requests.length, 1, "a stopped answer does not send the queued message by itself");
  assert.match(await page.$eval("#pending .pending__text", (e) => e.textContent), /Not sent yet: “later”/);
  await page.click("[data-pending-now]");
  await idle(page);
  await page.waitForFunction(() => messages.length === 4);
  assert.equal(requestTexts(mock).at(-1), "u:later");
  await page.close();
});

htest("while answering - a rejected direct upload never joins the next draft, even with a third message waiting", async ({browser, mock}) => {
  for (const waiting of [false, true]) {
    const page = await openPage(browser, mock, {width:390, height:844, seed:on({whileBusy:"queue"})});
    await page.setRequestInterception(true);
    const rejected = r => r.method() === "POST" && r.postData()?.includes("private contents");
    page.on("request", r => { if (!rejected(r)) return r.continue(); });
    const first = page.waitForRequest(rejected);
    await page.evaluate(() => addFiles([new File(["private contents"], "private.txt", {type:"text/plain"})]));
    await page.waitForFunction(() => !readingFiles());
    await say(page, "my upload");
    const request = await first;
    if (waiting) await say(page, "second message");
    await page.type("#input", "separate draft");
    await request.respond({status:413, body:"Too large"});
    await idle(page);
    assert.equal(await page.$eval("#input", el => el.value), "separate draft");
    assert.equal(await page.evaluate(() => attachments.length), 0);
    assert.match(await page.$eval("#pending", el => el.textContent), /my upload/);
    const count = mock.state.requests.length;
    await page.keyboard.press("Enter");
    await idle(page);
    assert.equal(mock.state.requests.length, count + 1);
    assert.deepEqual(requestTexts(mock), ["u:separate draft"]);
    await page.click("[data-pending-back]");
    assert.equal(await page.$eval("#input", el => el.value), "my upload");
    assert.equal(await page.evaluate(() => attachments[0].text), "private contents");
    if (waiting) {
      assert.match(await page.$eval("#pending", el => el.textContent), /second message/);
      assert.equal(await page.evaluate(() => pending.mode), "manual");
    } else assert.equal(await page.$("#pending"), null);
    await page.close();
  }
});

htest("while answering - a rejected queued file stays out of the next draft", async ({ browser, mock }) => {
  const page = await openPage(browser, mock, { seed: on({ whileBusy: "queue" }) });
  await page.setRequestInterception(true);
  let rejected = 0;
  page.on("request", r => {
    if (r.method() !== "POST" || !r.postData()?.includes("private notes")) return r.continue();
    rejected++;
    return r.respond({status: 413, body: "Too large"});
  });
  await say(page, "#hold first");
  await page.waitForFunction(() => busy?.msg.text);
  await page.evaluate(() => addFiles([new File(["private notes"], "draft.txt", {type:"text/plain"})]));
  await page.waitForFunction(() => !readingFiles());
  await say(page, "send file");
  await page.type("#input", "separate draft");
  await page.click("[data-pending-now]");
  await idle(page);
  assert.equal(rejected, 1);
  assert.equal(await page.$eval("#input", e => e.value), "separate draft");
  assert.equal(await page.$("#attachments .chip"), null);
  assert.match(await page.$eval("#pending .pending__text", e => e.textContent), /Not sent yet: “send file”/);
  await page.click("#send-btn");
  await idle(page);
  assert.equal(rejected, 1, "the newer draft did not carry the rejected file");
  assert.equal(requestTexts(mock).at(-1), "u:separate draft");
  await page.click("[data-pending-back]");
  assert.equal(await page.$eval("#input", e => e.value), "send file");
  assert.equal(await page.evaluate(() => attachments[0].text), "private notes");
  await page.close();
});

htest("history: another chat or New chat does not lose a waiting message", async ({ browser, mock }) => {
  const page = await openPage(browser, mock, { seed: on({ whileBusy: "queue" }) });
  await ask(page, "first chat");
  await say(page, "#hold running");
  await page.waitForFunction(() => busy?.msg.text);
  await page.evaluate(() => addFiles([new File(["private notes"], "draft.txt", {type:"text/plain"})]));
  await page.waitForFunction(() => !readingFiles());
  await say(page, "parked");
  await page.click("#sidebar-new");
  assert.equal(await page.$$eval(".chat-item", rows => rows.length), 1, "switching is locked while streaming");
  assert.match(await page.$eval("#pending .pending__text", (e) => e.textContent), /parked/);
  await page.click("#stop-btn");
  await idle(page);
  await page.click("#sidebar-new");
  assert.equal(await page.$eval("#input", (e) => e.value), "", "the new chat starts empty");
  assert.equal(await page.$("#pending"), null);
  assert.equal(await page.$("#attachments .chip"), null);
  await ask(page, "second chat");
  assert.deepEqual(requestTexts(mock), ["u:second chat"], "no text or file from the original chat was sent");
  await page.click('[data-open-chat][title="first chat"]');
  assert.equal(await page.$eval("#input", (e) => e.value), "parked", "back in the original chat");
  assert.equal(await page.$("#pending"), null);
  assert.equal(await page.evaluate(() => attachments[0].text), "private notes");
  await page.click("#send-btn");
  await idle(page);
  assert.equal(mock.state.requests.length, 4);
  assert.deepEqual(requestTexts(mock).filter(m => m.startsWith("u:")), ["u:first chat", "u:#hold running", "u:parked\n\nFile: draft.txt\n```\nprivate notes\n```"]);
  await page.close();
});

htest("while answering - thinking can return after output without hiding code or mixing the next turn", async ({ browser, mock }) => {
  const page = await openPage(browser, mock);
  await page.evaluate(() => {
    const original = window.fetch;
    window.fetch = (url, opts) => {
      if (url !== "v1/chat/completions") return original(url, opts);
      window.fetch = original;
      const enc = new TextEncoder();
      const stream = new ReadableStream({ start(c) {
        window.nextPart = (delta, final) => {
          c.enqueue(enc.encode("data: " + JSON.stringify({choices:[{delta, finish_reason:final ? "stop" : null}]}) + "\n\n"));
          if (final) { c.enqueue(enc.encode("data: [DONE]\n\n")); c.close(); }
        };
      }});
      return Promise.resolve(new Response(stream, {headers:{"Content-Type":"text/event-stream"}}));
    };
  });
  const part = (delta, final = false) => page.evaluate((d, f) => nextPart(d, f), delta, final);
  const thinking = active => page.waitForFunction(a => {
    const el = document.querySelector(".think-title");
    return el && (el.textContent === "Thinking…") === a;
  }, {}, active);
  await say(page, "write code");
  await page.waitForFunction(() => typeof window.nextPart === "function");
  await part({reasoning_content:"First"});
  await thinking(true);
  await part({content:fence("js", "const value = 42;")});
  await thinking(false);
  await part({reasoning_content:"Check"});
  await thinking(true);
  assert.match(await page.$eval(".st-code pre", el => el.textContent), /value = 42/);
  await part({content:"Finished"}, true);
  await idle(page);
  await thinking(false);
  await ask(page, "next turn");
  assert.equal(mock.state.requests.length, 1);
  assert.ok(requestTexts(mock).includes("u:next turn"));
  assert.equal((await texts(page)).at(-1), "a:Mock answer 1.");
  await page.close();
});

htest("while answering - an incomplete result never releases the queue, even with a stream terminator", async ({ browser, mock }) => {
  const page = await openPage(browser, mock, { seed: on({ whileBusy: "queue" }) });
  await page.setRequestInterception(true);
  let hold = true;
  const isReply = r => r.method() === "POST" && r.url().endsWith("/v1/chat/completions");
  page.on("request", r => { if (!isReply(r) || !hold) return r.continue(); });
  const partial = { choices: [{delta:{content:"Part of a reply"}}] };
  for (const [label, event, reason] of [
    ["token limit", partial, "length"],
    ["unconfirmed end", partial, null],
    ["thinking alone", {choices:[{delta:{reasoning_content:"Still thinking"}}]}, "stop"],
    ["tool still running", {strata_mcp:{event:"call", id:"work", name:"read"}}, "stop"],
    ["malformed delta", {choices:[{delta:{content:42}}]}, "stop"],
  ]) {
    hold = true;
    const intercept = page.waitForRequest(isReply);
    await say(page, label);
    const request = await intercept;
    await say(page, "do not send");
    hold = false;
    const chunks = [event, {choices:[{delta:{}, finish_reason:reason}]}];
    await request.respond({status:200, contentType:"text/event-stream",
      body:chunks.map(c => "data: " + JSON.stringify(c) + "\n\n").join("") + "data: [DONE]\n\n"});
    await idle(page);
    assert.equal(mock.state.requests.length, 0, label);
    assert.equal(await page.evaluate(() => pending?.mode), "manual", label);
    assert.ok(await page.evaluate(() => messages.at(-1).error || messages.at(-1).interrupted), label);
    assert.equal(await page.evaluate(() => messages.some(m => m.text === "[object Object]")), false);
    if (reason === "length") assert.equal(await page.evaluate(() => messages.at(-1).text), "Part of a reply");
    await page.click("[data-pending-back]");
    assert.equal(await page.$eval("#input", el => el.value), "do not send");
    await page.$eval("#input", el => { el.value = ""; el.dispatchEvent(new Event("input")); });
  }
});

htest("while answering - an incomplete stream keeps the waiting message separate from a newer draft", async ({ browser, mock }) => {
  const page = await openPage(browser, mock, { seed: on({ whileBusy: "queue" }) });
  await ask(page, "other chat");
  await page.click("#sidebar-new");
  await page.setRequestInterception(true);
  const isReply = r => r.method() === "POST" && r.url().endsWith("/v1/chat/completions");
  const intercept = r => { if (!isReply(r)) return r.continue(); };
  page.on("request", intercept);
  const first = page.waitForRequest(isReply);
  await say(page, "interrupted chat");
  const request = await first;
  await say(page, "waiting");
  await page.type("#input", "independent draft");
  await request.respond({status: 200, contentType: "text/event-stream",
    body: 'data: {"choices":[{"delta":{"content":"partial"}}]}\n\n'});
  page.off("request", intercept);
  await page.setRequestInterception(false);
  await idle(page);
  const notice = () => page.$eval("#pending .pending__text", e => e.textContent);
  assert.match(await notice(), /Not sent yet: “waiting”/);
  await page.click('[data-open-chat][title="other chat"]');
  assert.equal(await page.$eval("#input", e => e.value), "");
  assert.equal(await page.$("#pending"), null);
  await page.click('[data-open-chat][title="interrupted chat"]');
  assert.equal(await page.$eval("#input", e => e.value), "independent draft");
  assert.match(await notice(), /Not sent yet: “waiting”/);
  await page.click("#send-btn");
  await idle(page);
  assert.equal(mock.state.requests.length, 2, "a later success does not release the older queue");
  assert.equal(requestTexts(mock).at(-1), "u:independent draft");
  assert.match(await notice(), /Not sent yet: “waiting”/);
  await page.click("[data-pending-now]");
  await idle(page);
  assert.equal(requestTexts(mock).at(-1), "u:waiting");
  await page.close();
});

// ------------------------------------------------------------------------------------------------ language
htest("language: English until the user picks one; a pick translates the chat and is kept", async ({ browser, mock }) => {
  const page = await openPage(browser, mock, { seed: on() });
  assert.equal(await page.evaluate(() => StrataI18n.lang), "en");
  assert.equal(await page.$eval("html", (e) => e.lang), "en");
  assert.equal(await page.$eval("#tab-btn-chat", (e) => e.textContent.trim()), "Chat");
  await page.evaluate(() => { document.getElementById("tab-btn-about").click(); });
  await page.select("#lang", "de");
  await page.waitForFunction(() => StrataI18n.lang === "de");
  assert.equal(await page.$eval("html", (e) => e.lang), "de");
  assert.equal(await page.$eval("#tab-btn-chat", (e) => e.textContent.trim()), "Chat");
  assert.equal(await page.$eval("#tab-btn-about", (e) => e.textContent.trim()), "Info");
  await page.evaluate(() => { document.getElementById("tab-btn-chat").click(); });
  assert.equal(await page.$eval("#input", (e) => e.placeholder), "Fragen Sie, was Sie möchten…");
  await ask(page, "hallo");
  assert.equal(await page.$eval(".st-msg--user .st-msg__meta", (e) => e.textContent.startsWith("Sie · ")), true);
  assert.equal(await page.$eval(".history-actions button:last-child", (e) => e.textContent), "Bis hier zurückgehen");
  assert.equal(await page.$eval("#sidebar-foot", (e) => e.textContent), "1 Chat · in diesem Browser gespeichert");
  await page.reload({ waitUntil: "networkidle0" });
  assert.equal(await page.evaluate(() => StrataI18n.lang), "de", "kept in this browser");
  await page.select("#lang", "en");
  await page.waitForFunction(() => StrataI18n.lang === "en");
  assert.equal(await page.$eval("#input", (e) => e.placeholder), "Ask anything…");
  assert.deepEqual(page.errors.filter((e) => !e.includes("404")), [], "(About asks for /config, which the mock does not have)");
  await page.close();
});

htest("language: /?lang= is for one visit, an unknown code stays English, every language loads", async ({ browser, mock }) => {
  let page = await openPage(browser, mock, { query: "?lang=ru" });
  assert.equal(await page.$eval("#send-btn", (e) => e.getAttribute("aria-label")), "Отправить");
  assert.equal(await page.evaluate(() => localStorage.getItem("strata.lang")), null, "not remembered");
  await page.close();
  page = await openPage(browser, mock, { query: "?lang=xx" });
  assert.equal(await page.evaluate(() => StrataI18n.lang), "en");
  await page.close();
  for (const lang of ["de", "es", "ja", "ko", "pt", "ru", "zh"]) {
    page = await openPage(browser, mock, { query: "?lang=" + lang, seed: on() });
    assert.equal(await page.evaluate(() => StrataI18n.lang), lang);
    assert.notEqual(await page.$eval("#send-btn", (e) => e.getAttribute("aria-label")), "Send", lang);
    await ask(page, "hello " + lang);
    assert.deepEqual(page.errors, [], lang);
    await page.close();
  }
});

// ------------------------------------------------------------------------------------------------ IME keys (#5071)
// A headless browser has no IME: the events one sends are replayed in the page. Safari's commit is a compositionend, then
// keydown(Enter, keyCode 229, isComposing false); Chrome's commit and cancel are keydowns with isComposing true and keyCode 229.
const imeKeys = (page, selector, steps) => page.$eval(selector, (el, steps) => {
  for (const s of steps) {
    if (s === "start" || s === "end") { el.dispatchEvent(new CompositionEvent(s === "start" ? "compositionstart" : "compositionend", { bubbles: true, data: "日本語" })); continue; }
    const e = new KeyboardEvent("keydown", { key: s.key, code: s.key, isComposing: !!s.composing, bubbles: true, cancelable: true });
    Object.defineProperty(e, "keyCode", { value: 229 });
    el.dispatchEvent(e);
  }
}, steps);

htest("ime: the key that commits or cancels a conversion does not send, end a rename or close the answer editor (#5071)", async ({ browser, mock }) => {
  const page = await openPage(browser, mock, { seed: on() });
  await page.click("#input");
  await page.$eval("#input", (e) => { e.value = "日本語"; e.dispatchEvent(new Event("input")); });
  await imeKeys(page, "#input", ["start", "end", { key: "Enter" }]);            // Safari's order
  await imeKeys(page, "#input", ["start", { key: "Enter", composing: true }, "end"]);   // Chrome's
  await sleep(150);
  assert.equal(mock.state.requests.length, 0, "a commit Enter sent the message");
  await page.keyboard.press("Enter");
  await idle(page); await sleep(80);
  assert.deepEqual(await texts(page), ["u:日本語", "a:Mock answer 1."], "the next Enter sends, once");
  // rename: neither the commit Enter nor the cancelling Escape ends it; a real Enter keeps the name
  const row = await (await page.evaluateHandle(() => document.querySelector(".chat-item"))).asElement();
  await row.hover();
  await (await row.$("[data-rename]")).click();
  await page.$eval(".chat-item__input", (e) => { e.value = "庭の計画"; });
  await imeKeys(page, ".chat-item__input", ["start", "end", { key: "Enter" }]);
  await imeKeys(page, ".chat-item__input", ["start", { key: "Escape", composing: true }, "end"]);
  assert.ok(await page.$(".chat-item__input"), "the rename was ended by an IME key");
  await sleep(100);                                   // a person's next key comes later than the commit window (50 ms)
  await page.keyboard.press("Enter");
  assert.deepEqual(await sidebarTitles(page), ["庭の計画"]);
  // the answer editor: the cancelling Escape does not close it, a real Escape does
  await clickAction(page, 1, "Edit answer");
  await imeKeys(page, ".history-editor textarea", ["start", { key: "Escape", composing: true }, "end"]);
  assert.ok(await page.$(".history-editor"), "the editor was closed by an IME key");
  await sleep(100);
  await page.keyboard.press("Escape");
  assert.equal(await page.$(".history-editor"), null);
  assert.deepEqual(page.errors, []);
  await page.close();
});

test("files: strict decoding, replacement and mixed attachments survive reload", async ({browser,mock}) => {
  const page = await openPage(browser,mock);
  await page.type("#input","Translate");
  await page.evaluate(() => {
    const file = (name,bytes) => new File([new Uint8Array(bytes)],name,{type:"text/plain"});
    addFiles([file("budget.csv",[77,252,110,99,104,101,110,44,57,48,128]),
      file("le.txt",[255,254,252,0]), file("be.txt",[254,255,32,172]),
      file("bom.txt",[239,187,191,239,191,189])]);
  });
  await page.waitForFunction(() => !readingFiles() && $("file-notice"));
  await page.keyboard.press("Enter");
  await sleep(250);
  await reopenDraft(page);
  assert.equal(mock.state.requests.length,0);
  assert.equal(await page.$eval("#send-btn",b=>b.disabled),true);
  assert.match(await page.$eval("#file-notice",e=>e.textContent),/budget.csv.*UTF-8/);
  assert.deepEqual(await page.evaluate(()=>[$("input").value,...attachments.map(a=>a.text)]),["Translate","ü","€","�"]);
  await fileDraft(page,"budget.csv","München,90€");
  assert.equal(await page.$("#file-notice"),null);
  await page.click("#send-btn");
  await page.waitForFunction(()=>messages.length >= 2 && !busy);
  assert.equal(mock.state.requests.length,1);
  const body=requestTexts(mock)[0];
  assert.equal(body.split("München,90€").length,2);
  assert.match(body,/bom.txt\n```\n�\n/);
  await reopenDraft(page);
  assert.equal(await page.$$eval(".name-only",nodes=>nodes.length),4);
  assert.match(await page.$eval("#file-notice",e=>e.textContent),/Earlier files/);
  await ask(page,"A separate question");
  assert.equal(mock.state.requests.length,2);
  assert.doesNotMatch(JSON.stringify(mock.state.requests[1].messages),/budget.csv|München/);
  await page.close();
});

test("files: phone rejection keeps the prompt until explicit Send without file", async ({browser,mock}) => {
  const page = await openPage(browser,mock,{width:360,height:640});
  await page.type("#input","Plan");
  await page.evaluate(()=>addFiles([new File(["%PDF"],"route.pdf",{type:"application/pdf"})]));
  await page.keyboard.press("Enter");
  await page.setViewport({width:640,height:360});
  assert.equal(await page.$eval("#input",e=>e.value),"Plan");
  assert.equal(await page.$eval("#send-btn",b=>b.disabled),true);
  assert.match(await page.$eval("#file-notice",e=>e.textContent),/route.pdf.*screenshot/);
  assert.equal(mock.state.requests.length,0);
  await page.focus("#send-without-file");
  await page.keyboard.press("Enter");
  await page.waitForFunction(()=>messages.length >= 2 && !busy);
  assert.deepEqual(requestTexts(mock),["u:Plan"]);
  assert.equal(await page.$("#file-notice"),null);
  await page.close();
});

test("files: chat notices leave New chat and import reachable in both directions", async ({browser,mock}) => {
  for (const lang of ["en","he"]) {
    const page=await openPage(browser,mock,{width:1150,height:740,query:"?lang="+lang,seed:on()});
    await ask(page,"A first chat");
    await page.evaluate(()=>toast("success","Import complete","New chat",8000));
    await page.click("#sidebar-new");
    await page.waitForFunction(()=>messages.length===0,{timeout:2000});
    assert.ok(await page.$("#toasts .st-toast"));
    await page.focus("#sidebar-import");
    assert.equal(await page.evaluate(()=>document.activeElement.id),"sidebar-import");
    await page.close();
  }
});

test("answer rendering: nested fences keep indentation, copy state and a live preview", async ({ browser, mock }) => {
  const start = "1. ~~~html\n   <h1>Hi</h1>\n   ~~~\n2. ```python\n   if x:\n       print(1)\n";
  const page = await openPage(browser, mock, { width: 320, seed: { chat: [turn("user", "examples"), turn("assistant", start)] } });
  await page.evaluate(() => {
    Object.defineProperty(navigator, "clipboard", {value: {writeText: async text => { window.copied = text; }}});
    window.repaint = streaming => updateAssistant(document.querySelector(".st-msg--assistant"), messages[1], streaming);
    window.repaint(true);
  });
  assert.deepEqual(await page.$$eval("li [data-code-copy]", items => items.map(b => b.ariaLabel)), ["Copy code", "Copy code so far"]);
  await page.click("[data-preview-toggle]");
  await page.evaluate(() => { window.preview = document.querySelector("iframe"); });
  await page.focus("li + li [data-code-copy]");
  await page.keyboard.press("Enter");
  assert.equal(await page.evaluate(() => window.copied), "if x:\n    print(1)\n");
  await page.evaluate(() => { window.repaint(false); });
  assert.equal(await page.evaluate(() => document.activeElement.ariaLabel), "Copy partial code");
  await page.evaluate(() => { messages[1].text += "   ```\n3. ~~~~html\n   <p>still open\n   ~~~"; window.repaint(false); });
  assert.equal(await page.evaluate(() => document.activeElement.ariaLabel), "Copy code");
  assert.equal(await page.evaluate(() => window.preview === document.querySelector("iframe") && !!window.preview.dataset.opened), true);
  assert.equal(await page.$$eval("[data-preview-toggle]", nodes => nodes.length), 1);
  assert.deepEqual(await page.$$eval("li .st-code__status", nodes => nodes.map(e => e.textContent)), ["Partial"]);
  assert.deepEqual(page.errors, []);
  await page.close();
});

test("answer rendering: scoped definitions, late links, keyboard footnotes and raw copy", async ({ browser, mock }) => {
  const prose = "[map][m] [2] [3] [unsafe] [unknown] [^a] and again [^a].\n\n";
  const defs = "[m]: https://example.invalid/map?a=b&c=d\n[2]: http://example.invalid/gate\n[^a]: A **note**.\n" +
    "[unsafe]: javascript:alert(1)\n```txt\n[3]: https://example.invalid/fenced\n```";
  const chat = [turn("user", "first"), turn("assistant", "[2] [^a]\n\n[2]: https://first.invalid/\n[^a]: Earlier."),
    turn("user", "second"), turn("assistant", prose, { tools: [{ name: "check", at: prose.length, state: "done" }] })];
  const page = await openPage(browser, mock, { seed: { chat } });
  const last = '.st-msg[data-i="3"]';
  await page.focus("#input");
  assert.equal(await page.$(last + " .st-bubble a"), null);
  await page.evaluate((defs) => {
    Object.defineProperty(navigator, "clipboard", {value: {writeText: async text => { window.copied = text; }}});
    const el = document.querySelector('.st-msg[data-i="3"]');
    messages[3].text += defs;
    updateAssistant(el, messages[3], true);
    updateAssistant(el, messages[3], false);
  }, defs);
  assert.equal(await page.evaluate(() => document.activeElement.id), "input");
  assert.deepEqual(await page.$$eval(".st-bubble a[target]", nodes => nodes.map(a => [a.href, a.rel])), [
    ["https://first.invalid/", "noopener noreferrer"], ["https://example.invalid/map?a=b&c=d", "noopener noreferrer"],
    ["http://example.invalid/gate", "noopener noreferrer"]]);
  await page.focus(last + " sup:last-of-type a");
  const id = await page.evaluate(() => document.activeElement.id);
  await page.keyboard.press("Enter");
  assert.equal(await page.evaluate(() => document.activeElement.textContent), "a. A note. ↩");
  await page.keyboard.press("Tab");
  await page.keyboard.press("Enter");
  assert.equal(await page.evaluate(() => document.activeElement.id), id);
  await page.click(last + " [data-msg-copy]");
  assert.equal(await page.evaluate(() => window.copied), prose + defs);
  assert.deepEqual(page.errors, []);
  await page.close();
});


test("answer rendering: math skips nested code and reference destinations", async ({ browser, mock }) => {
  const source = "1. ~~~~python\n   print('$literal$')\n   ~~~\n   print('$$more$$')\n   ~~~~\n\n" +
    "After $x$ [docs][ref]\n\n[ref]: https://example.invalid/$segment$/";
  const page = await openPage(browser, mock, { seed: { chat: [turn("user", "math"), turn("assistant", source)] } });
  await page.evaluate(() => { settings.math = true; renderChat(); });
  assert.equal(await page.$eval("li pre", pre => pre.textContent), "print('$literal$')\n~~~\nprint('$$more$$')");
  assert.deepEqual(await page.$$eval("#chat [data-math]", slots => slots.map(el => el.dataset.math)), ["x"]);
  assert.equal(await page.$eval(".st-bubble a", link => link.href), "https://example.invalid/$segment$/");
  assert.deepEqual(page.errors, []);
  await page.close();
});


// R4. These use separate documents in one profile, a real origin and the
// request log. A warning after a stale request has left is a test failure.
for (const list of [false,true]) {
  htest("ownership: same revision accepts one writer and keeps the losing file " + (list ? "list" : "single"), async ({browser,mock}) => {
    const a=await openPage(browser,mock,{seed:list ? on() : {}});
    await ask(a,"Shared");
    const b=await freshTab(a.browserContext(),mock);
    for(const [p,mark] of [[a,"A"],[b,"B"]]) {
      await fileDraft(p,"same.txt","bytes-"+mark);
      await p.type("#input","draft-"+mark);
    }
    await Promise.all([a,b].map(p=>p.evaluate(()=>send())));
    assert.equal(mock.state.requests.length,2);
    const winner=requestTexts(mock).at(-1).includes("bytes-A") ? "A" : "B";
    const p=winner==="A"? b : a, losing=winner==="A"?"B":"A";
    await p.bringToFront();
    assert.ok(await p.$("#storage-warning"));
    await reopenDraft(p);
    assert.deepEqual(await p.evaluate(()=>[$("input").value,attachments[0]?.text,messages[2]?.text]),
      ["draft-"+losing,"bytes-"+losing,"draft-"+winner]);
    assert.equal(mock.state.requests.length,2);
  });
  htest("ownership: a reloaded tab cannot take over an active answer " + (list ? "list" : "single"), async ({browser,mock})=>{
    const a=await openPage(browser,mock,{seed:{sampling:{chatList:list,whileBusy:"queue"}}});
    await say(a,"#hold paused");
    await a.waitForFunction(()=>busy?.msg.text==="Working on it");
    await sleep(350);
    const b=await freshTab(a.browserContext(),mock);
    assert.ok(await b.evaluate(()=>messages.at(-1)?.interrupted));
    await ask(b,"Too early");
    assert.equal(mock.state.requests.length,1);
    assert.equal((await draftState(b)).text,"Too early");
    await a.bringToFront();
    await a.click("#stop-btn");await idle(a);
    await reopenDraft(a);
    assert.equal(await a.evaluate(()=>messages.at(-1).text),"Working on it");
    assert.equal(mock.state.requests.length,1);
  });
}
htest("ownership: stale parent commit cannot release a queued file", async ({browser,mock})=>{
  const p=await openPage(browser,mock,{seed:on({whileBusy:"queue"})});
  await say(p,"#long parent");
  await p.waitForFunction(()=>busy?.msg.text.length>0);
  await fileDraft(p,"waiting.txt","protected");
  await say(p,"Later");
  await p.type("#input","Another thought");
  // Simulate a competing edit from an older client without a turn lock.
  await p.evaluate(()=>new Promise((resolve,reject)=>{
    const req=indexedDB.open("strata");
    req.onsuccess=()=>{
      const db=req.result,tx=db.transaction("chats","readwrite"),store=tx.objectStore("chats");
      const read=store.get(chatId);
      read.onsuccess=()=>store.put({...read.result,_rev:"external-revision",title:"Other writer"});
      tx.oncomplete=()=>{db.close();resolve()};tx.onabort=reject;
    };
  }));
  await idle(p);
  assert.equal(mock.state.requests.length,1);
  await reopenDraft(p);
  assert.deepEqual(await p.evaluate(()=>[pending?.mode,pending?.text,pending?.files[0]?.text,$("input").value]),
    ["manual","Later","protected","Another thought"]);
  assert.equal(mock.state.requests.length,1);
});
htest("ownership: a failed draft write blocks transmission and keeps the file",async ({browser,mock})=>{
  const p=await openPage(browser,mock,{seed:on()});
  await fileDraft(p,"memo.txt","still here");
  await p.type("#input","Preserve");
  await p.evaluate(()=>{StrataDrafts.write=async()=>false});
  await p.keyboard.press("Enter");await idle(p);
  assert.equal(mock.state.requests.length,0);
  assert.deepEqual(await p.evaluate(()=>[messages.length,$("input").value,attachments[0].text]),[0,"Preserve","still here"]);
  assert.ok(await p.$("#draft-warning"));
});
htest("ownership: explicit fresh start survives toggling the saved list",async ({browser,mock})=>{
  const p=await openPage(browser,mock,{seed:on()});
  await ask(p,"Private");
  await p.evaluate(()=>setChatList(false,true));
  await p.click("#new-btn");
  await p.evaluate(()=>setChatList(true,true));
  await reopenDraft(p);
  assert.deepEqual(await texts(p),[]);
  await ask(p,"Fresh");
  assert.deepEqual(requestTexts(mock),["u:Fresh"]);
});
htest("ownership: reversing a settings change keeps both same-name documents",async ({browser,mock})=>{
  const a=await openPage(browser,mock,{seed:on()});
  await ask(a,"Shared lesson");
  const b=await freshTab(a.browserContext(),mock);
  await fileDraft(b,"notes.txt","Original");await b.type("#input","Original tab");
  await sleep(220);
  await a.evaluate(()=>setChatList(false,true));
  await reopenDraft(b);
  await fileDraft(b,"notes.txt","Separate");await b.type("#input","Separate tab");
  await b.waitForSelector("#other-drafts");
  await b.click("#other-drafts");await b.waitForSelector("dialog .snapshot-primary");
  await b.click("dialog .snapshot-primary");
  await b.waitForFunction(()=>!chatsLoading && $("input").value==="Original tab",{timeout:5500});
  assert.equal(await b.evaluate(()=>attachments[0].text),"Original");
  const other=await b.evaluate(()=>chats.find(c=>c.id!==chatId && StrataDrafts.has("chat:"+c.id)).id);
  await b.evaluate(id=>openChat(id),other);await readyDraft(b);
  assert.deepEqual(await b.evaluate(()=>[$("input").value,attachments[0].text]),["Separate tab","Separate"]);
  assert.equal(mock.state.requests.length,1);
});
htest("ownership: delete and Undo in a different tab preserve an edited draft",async ({browser,mock})=>{
  const a=await openPage(browser,mock,{seed:on()});
  await ask(a,"Original");
  const b=await freshTab(a.browserContext(),mock);
  await fileDraft(b,"same.txt","B only");await b.type("#input","One");await sleep(250);
  await a.evaluate(()=>deleteChat(chat));
  await a.evaluate(()=>[...document.querySelectorAll(".st-toast button")].find(b=>b.textContent==="Undo").click());
  await a.waitForFunction(()=>messages[0]?.text==="Original");
  await b.type("#input"," two");await sleep(250);
  await reopenDraft(b);
  assert.deepEqual(await b.evaluate(()=>[$("input").value,attachments[0]?.text]),["One two","B only"]);
});
htest("ownership: cold switching honors the last selected row", async ({browser,mock})=>{
  const p=await openPage(browser,mock,{seed:on()});
  for(let i=0;i<4;i++) {
    if(i)await p.click("#sidebar-new");
    await ask(p,"Chat "+i);
    await p.type("#input","Draft "+i);
  }
  await reopenDraft(p);
  await p.evaluate(()=>{
    const read=StrataDrafts.read;
    StrataDrafts.read=async key=>{await new Promise(r=>setTimeout(r,200));return read(key)};
    for(const i of [1,0,2])openChat(chats.find(c=>c.messages[0]?.text==="Chat "+i).id);
  });
  await readyDraft(p);
  assert.deepEqual(await p.evaluate(()=>[messages[0].text,$("input").value]),["Chat 2","Draft 2"]);
});
htest("ownership: an unrelated file never clears a rejected document",async ({browser,mock})=>{
  const p=await openPage(browser,mock);
  await p.type("#input","Review budget");
  await p.evaluate(()=>addFiles([new File([new Uint8Array([0xfc])],"budget.csv",{type:"text/csv"})]));
  await p.waitForSelector("#file-notice");
  await fileDraft(p,"payroll.csv","Separate");
  await reopenDraft(p);
  await p.focus("#input");await p.keyboard.press("Enter");await sleep(150);
  assert.ok(await p.$eval("#file-notice",e=>e.textContent.includes("budget.csv")));
  assert.equal(mock.state.requests.length,0);
});

// One browser, separate state and request history for each case. Always
// release contexts and listeners, including when a check throws.
const browser = await launch();
try {
  await run(async () => {
    const mock = await startMock();
    return { browser, mock, async close() {
      try {
        await Promise.all(browser.browserContexts().filter(c => c !== browser.defaultBrowserContext()).map(c => c.close()));
      } finally { await mock.stop(); }
    } };
  });
} finally { await browser.close(); }

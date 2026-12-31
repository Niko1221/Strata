/** Stable browser probes. Never send a chat or edit a user's conversation to measure its typography. */
const at = '2026-03-16T12:15:00Z';
const reply = 'The right setting depends on what you want to do next. If you plan to work on other documents while the model runs, leave enough memory for those applications. You can try another setting later and return to the first one if you prefer it. ';
const session = {
  id: 'read_test', title: 'Reading check', createdAt: at, updatedAt: at, tokensIn: 3, tokensOut: 240,
  messages: [
    { id: 'm1', at, role: 'user', content: 'Show a paragraph.' },
    { id: 'm2', at, role: 'assistant', contextUsed: 1200, contextMax: 32768, tokens: 240, inputTokens: 960, content: reply.repeat(6).trim() + '\n\n' + '```js\nconst answer = 42;\n```' },
  ],
};

export async function preparePage(page, theme, contentFontSize = 12, withChat = false, turns = 1) {
  const transcript = turns === 1 ? session : { ...session,
    messages: Array.from({ length: turns }, (_, i) =>
      session.messages.map(message => ({ ...message, id: message.id + '-' + i }))).flat(),
  };
  await page.route('**/api/chats**', r => r.fulfill({ json: r.request().method() !== 'GET' ? { rev: 2 }
    : r.request().url().includes(session.id) ? { rev: 1, session: transcript }
    : { chats: withChat ? [{ id: session.id, rev: 1, updatedAt: at }] : [] } }));
  await page.addInitScript(prefs => localStorage.setItem('strata.prefs.v2', JSON.stringify(prefs)), {
    theme, onboardingSeen: true, language: 'en', autoUpdateCheck: false, contentFontSize,
    replyWidth: 'comfortable', sizeDefaults: 2, uiScale: 0.9,
  });
}

export const screens = {
  chat: '.chat-toolbar',
  tasks: '.tasks-page',
  models: '.model-tabs, .native-choice, .model-run',
  tuning: '#native-expert-settings, .model-run',
  serving: '.serving-overview',
  monitor: '.monitor-dashboard',
  skills: '.skills-page',
  settings: '.settings-dialog',
  setup: '.model-help',
};

export async function visit(page, base, route, theme) {
  await page.goto(base + '/#/' + route, { waitUntil: 'domcontentloaded' });
  await page.locator(screens[route] ?? '.st-msg--assistant .st-bubble p').first().waitFor({ timeout: 8000 });
  await page.evaluate(() => document.fonts.ready);
  await page.waitForTimeout(500);
  const applied = await page.evaluate(() => document.documentElement.dataset.theme);
  if (applied !== theme) throw Error(route + ' rendered in ' + applied + ', expected ' + theme);
}

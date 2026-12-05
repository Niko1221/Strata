import { chromium } from 'playwright-core';
const chrome = `${process.env.HOME}/Library/Caches/ms-playwright/chromium-1255/chrome-mac-arm64/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing`;
const browser = await chromium.launch({ executablePath: chrome, headless: true });
const page = await browser.newPage({ viewport: { width: 1440, height: 960 } });
await page.goto('http://127.0.0.1:5288', { waitUntil: 'networkidle' });
await page.waitForTimeout(1200);
if (await page.locator('.modal__surface').count()) await page.getByRole('button', { name: 'Not now' }).click();
const dump = async (label) => {
  const data = await page.evaluate(() => {
    const content = document.querySelector('.content');
    const screen = document.querySelector('.screen');
    const text = (sel) => [...document.querySelectorAll(sel)].map((el) => el.textContent?.replace(/\s+/g, ' ').trim()).filter(Boolean);
    const clipped = [...document.querySelectorAll('.kpi__value, .kpi__sub, .card h2, .card h3, .settings-row, .model-card, .message__content, .btn')].filter((el) => el.scrollWidth > el.clientWidth + 2).map((el) => `${el.className}:${el.textContent?.slice(0, 40)}(${el.scrollWidth}/${el.clientWidth})`);
    return {
      title: document.querySelector('.topbar h1')?.textContent,
      content: content ? `${content.clientHeight}/${content.scrollHeight}` : null,
      screen: screen ? `${screen.clientHeight}/${screen.scrollHeight}` : null,
      cards: document.querySelectorAll('.card').length,
      headings: text('.card h2'),
      clipped,
    };
  });
  console.log(label, JSON.stringify(data));
};
await dump('stats');
await page.locator('.navitem').filter({ hasText: 'Models' }).click();
await page.waitForTimeout(400);
await dump('models');
await page.screenshot({ path: '/tmp/thestats-models.png', fullPage: true });
await page.locator('.content').evaluate((el) => el.scrollTo(0, el.scrollHeight));
await page.waitForTimeout(200);
await page.screenshot({ path: '/tmp/thestats-models-bottom.png', fullPage: true });
await page.locator('.navitem').filter({ hasText: 'Settings' }).click();
await page.waitForTimeout(400);
await dump('settings');
await page.screenshot({ path: '/tmp/thestats-settings.png', fullPage: true });
await page.locator('.content').evaluate((el) => el.scrollTo(0, el.scrollHeight));
await page.waitForTimeout(200);
await page.screenshot({ path: '/tmp/thestats-settings-bottom.png', fullPage: true });
await page.setViewportSize({ width: 390, height: 844 });
await page.locator('.navitem').filter({ hasText: 'Stats' }).click().catch(async () => { await page.locator('.topbar__menu').click(); await page.locator('.navitem').filter({ hasText: 'Stats' }).click(); });
await page.waitForTimeout(500);
const mobile = await page.evaluate(() => {
  const kpis = [...document.querySelectorAll('.kpi')].map((card) => {
    const value = card.querySelector('.kpi__value');
    return { text: value?.textContent, width: value?.clientWidth, scroll: value?.scrollWidth, card: card.clientWidth };
  });
  return { kpis, content: `${document.querySelector('.content')?.clientHeight}/${document.querySelector('.content')?.scrollHeight}` };
});
console.log('mobile', JSON.stringify(mobile));
await browser.close();

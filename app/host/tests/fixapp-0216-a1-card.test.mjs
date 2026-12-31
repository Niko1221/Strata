import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

test('a verified build loads directly without opening a download review', () => {
  const chat=readFileSync(new URL('../src/components/ChatWelcome.tsx',import.meta.url),'utf8');
  assert.match(chat,/if \(localReady\) void start\('load'\);/);
  assert.match(chat,/firstChatModels\(current, target.id\).local.find\(e => e.id === target.id\)/);
});

test('only review requests a transfer plan and revalidates the live selection', () => {
  const review=readFileSync(new URL('../src/components/ChatDownloadReview.tsx',import.meta.url),'utf8');
  assert.match(review,/currentRequest\(offer, choices, directory\)[\s\S]*api\/native\/plan[\s\S]*currentRequest\(offer, choices, directory\)/);
  assert.match(review,/planMatches\(plan, offer.version\)/);
});

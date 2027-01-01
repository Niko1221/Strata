import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { collectVisibleTextGroups, findInSegments, wrapIndex } from '../src/lib/find-in-chat.ts';

function makeText(text) {
  return { nodeType: 3, nodeValue: text };
}

function makeEl(tag, opts = {}, children = []) {
  const attrs = new Map(Object.entries(opts.attrs ?? {}));
  const classes = new Set((opts.className ?? '').split(/\s+/).filter(Boolean));
  return {
    nodeType: 1,
    tagName: tag.toUpperCase(),
    open: Boolean(opts.open),
    childNodes: children,
    hasAttribute: name => attrs.has(name),
    getAttribute: name => attrs.get(name) ?? null,
    matches: sel => sel.split(',').some(part => {
      const s = part.trim();
      if (s.startsWith('.')) return classes.has(s.slice(1));
      if (s.includes('.')) {
        const [t, c] = s.split('.');
        return tag.toUpperCase() === t.toUpperCase() && classes.has(c);
      }
      return tag.toUpperCase() === s.toUpperCase();
    }),
  };
}

test('G-22 (#9694): findInSegments matches across inline bold and code spans and handles Unicode case folding', () => {
  const pieces = [
    { text: 'Check ', node: 'n0' },
    { text: 'bold', node: 'n1' },
    { text: ' and ', node: 'n2' },
    { text: 'inline_code', node: 'n3' },
    { text: ' here.', node: 'n4' },
  ];
  const hits = findInSegments(pieces, 'bold and inline');
  assert.equal(hits.length, 1);
  assert.deepEqual(hits[0], { startNode: 'n1', startOffset: 0, endNode: 'n3', endOffset: 6 });

  // Turkish dotted capital I ('İ'.toLowerCase() has length 2) must not throw or overflow offsets
  const uni = [{ text: 'AİB needle', node: 'u0' }];
  const uniHits = findInSegments(uni, 'needle');
  assert.equal(uniHits.length, 1);
  assert.deepEqual(uniHits[0], { startNode: 'u0', startOffset: 4, endNode: 'u0', endOffset: 10 });
});

test('G-22 (#9694): folded <details> body is skipped until opened, and non-content controls are excluded', () => {
  const details = makeEl('details', { open: false }, [
    makeEl('summary', {}, [makeText('Thought for 2s')]),
    makeEl('div', { className: 'rz__body' }, [makeText('hidden secret token')]),
  ]);
  const root = makeEl('div', { className: 'chat__inner' }, [
    makeEl('p', {}, [
      makeText('Visible '),
      makeEl('strong', {}, [makeText('secret')]),
      makeText(' '),
      makeEl('code', {}, [makeText('token')]),
    ]),
    makeEl('div', { className: 'st-msg__actions' }, [makeText('secret token')]),
    details,
  ]);

  const countMatches = (el, q) => collectVisibleTextGroups(el).reduce((n, g) => n + findInSegments(g, q).length, 0);

  // While <details> is closed: matches only the visible paragraph (across <strong> + <code>), skipping actions and closed details body
  assert.equal(countMatches(root, 'secret token'), 1);

  // Once <details> opens: matches both the paragraph AND the revealed reasoning body
  details.open = true;
  assert.equal(countMatches(root, 'secret token'), 2);
});

test('G-22 (#9694): wrapIndex cycles forward and backward cleanly', () => {
  assert.equal(wrapIndex(0, 1, 3), 1);
  assert.equal(wrapIndex(2, 1, 3), 0);
  assert.equal(wrapIndex(0, -1, 3), 2);
  assert.equal(wrapIndex(0, 1, 0), -1);
});

test('G-22 (#9694): FindBar guards IME Enter and Ctrl+F + chat menu are wired', () => {
  const findBar = readFileSync(new URL('../src/components/FindBar.tsx', import.meta.url), 'utf8');
  const commands = readFileSync(new URL('../src/lib/commands.ts', import.meta.url), 'utf8');
  const toolbar = readFileSync(new URL('../src/components/ChatToolbar.tsx', import.meta.url), 'utf8');
  const chat = readFileSync(new URL('../src/screens/Chat.tsx', import.meta.url), 'utf8');

  assert.match(findBar, /useImeKeys\(\)/);
  assert.match(findBar, /if \(ime\.owns\(e\)\) return;/);
  assert.match(commands, /id:\s*'find'.*key:\s*'f'/);
  assert.match(toolbar, /FIND_EVENT/);
  assert.match(toolbar, /Find in chat/);
  assert.match(chat, /<FindBar/);
  assert.match(chat, /attributeFilter:\s*\['open',\s*'hidden'\]/);
});

test('P0 F-1 (React error #300): ChatScreen calls all FindBar hooks before early loading/unavailable returns', () => {
  const chat = readFileSync(new URL('../src/screens/Chat.tsx', import.meta.url), 'utf8');
  const start = chat.indexOf('export function ChatScreen(');
  assert.ok(start >= 0, 'ChatScreen component export found');
  // Scope strictly to the ChatScreen function body (before the next top-level declaration).
  const rest = chat.slice(start);
  const nextTop = rest.slice(1).search(/\n(?:export )?(?:function|interface|const) [A-Z]/);
  const body = nextTop > 0 ? rest.slice(0, nextTop + 1) : rest;

  const loadingReturn = body.indexOf('if (opening || (session?.summary && !failed && !offline)) return');
  assert.ok(loadingReturn > 0, 'early loading return found in ChatScreen()');

  const afterLoadingReturn = body.slice(loadingReturn);
  const hookCallRe = /\buse(?:State|Effect|Callback|Memo|Ref|LayoutEffect|Context|Reducer|Id|Transition|DeferredValue|ImperativeHandle|SyncExternalStore)\s*\(/g;
  const hooksAfterReturn = [...afterLoadingReturn.matchAll(hookCallRe)].map(m => m[0]);
  assert.deepEqual(
    hooksAfterReturn,
    [],
    `Found React hook calls after ChatScreen() early loading/unavailable return (causes React #300 when opening saved chats): ${hooksAfterReturn.join(', ')}`,
  );

  // Confirm the 6 G-22 FindBar hooks exist before the early return.
  const beforeLoadingReturn = body.slice(0, loadingReturn);
  assert.match(beforeLoadingReturn, /const scrollToFindMatch = useCallback\(/);
  assert.match(beforeLoadingReturn, /const closeFind = useCallback\(/);
  assert.match(beforeLoadingReturn, /const navigateFind = useCallback\(/);
  assert.match(beforeLoadingReturn, /window\.addEventListener\(FIND_EVENT/);
  assert.match(beforeLoadingReturn, /findChatMatches\(root, trimmed\)/);
  assert.match(beforeLoadingReturn, /useEffect\(\(\) => \(\) => clearFindHighlights\(\), \[\]\)/);
});

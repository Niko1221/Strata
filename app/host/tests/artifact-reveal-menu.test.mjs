import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { clampMenuPoint, revealLabel, revealTargetOf } from '../src/lib/artifact-reveal.ts';
import { openCommand } from '../server/chat-files.mjs';

test('G-27 (#12186): revealTargetOf resolves file:, raw attachment, and /examples/ previews and skips ephemeral previews', () => {
  assert.deepEqual(
    revealTargetOf({ id: 'file:scripts/build.bat', kind: 'code', title: 'build.bat' }, undefined, 'chat-1'),
    { kind: 'chat-file', sessionId: 'chat-1', path: 'scripts/build.bat' },
  );
  assert.deepEqual(
    revealTargetOf(
      { id: 'att-1', kind: 'pdf', title: 'spec.pdf', url: '/api/files/raw?sessionId=chat-1&path=.strata%2Fattachments%2Fspec.pdf' },
      undefined,
      'chat-1',
    ),
    { kind: 'chat-file', sessionId: 'chat-1', path: '.strata/attachments/spec.pdf' },
  );
  assert.deepEqual(
    revealTargetOf({ id: 'ex-1', kind: 'pdf', title: 'brief.pdf', url: '/examples/project-brief.pdf' }, undefined, undefined),
    { kind: 'example', path: '/examples/project-brief.pdf' },
  );
  assert.equal(
    revealTargetOf({ id: 'code-1', kind: 'code', title: 'snippet.py', content: 'print(1)' }, undefined, 'chat-1'),
    null,
  );
});

test('G-27 (#12186): revealLabel and OS openCommand map Windows, macOS, and Linux file managers', () => {
  assert.equal(revealLabel('Win32'), 'Reveal in folder');
  assert.equal(revealLabel('Linux x86_64'), 'Reveal in folder');
  assert.equal(revealLabel('MacIntel'), 'Show in Finder');

  assert.deepEqual(openCommand('folder', 'C:\\work\\run.bat', 'win32'), ['explorer.exe', ['/select,C:\\work\\run.bat']]);
  assert.deepEqual(openCommand('folder', '/tmp/work/run.sh', 'darwin'), ['open', ['-R', '/tmp/work/run.sh']]);
  assert.deepEqual(openCommand('folder', '/tmp/work/run.sh', 'linux'), ['xdg-open', ['/tmp/work']]);
});

test('G-27 (#12186): clampMenuPoint keeps context menu inside viewport and ArtifactPanel wires onContextMenu + toolbar icon', () => {
  assert.deepEqual(clampMenuPoint(1250, 780, { width: 1280, height: 800 }, { width: 220, height: 140 }), { left: 1052, top: 652 });
  assert.deepEqual(clampMenuPoint(-10, -5, { width: 1280, height: 800 }), { left: 8, top: 8 });

  const panel = readFileSync(new URL('../src/components/ArtifactPanel.tsx', import.meta.url), 'utf8');
  assert.match(panel, /onContextMenu=\{e => \{/);
  assert.match(panel, /if \(e\.shiftKey \|\| \(!revealTarget && !text\)\) return;/);
  assert.match(panel, /revealArtifactTarget\(revealTarget,/);
  assert.match(panel, /Open in default app/);
});

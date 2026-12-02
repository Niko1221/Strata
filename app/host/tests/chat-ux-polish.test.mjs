import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';

const root = join(import.meta.dirname, '..');

describe('Chat UX polish', () => {
  it('makes deliverables filenames clickable links matching their Open action', () => {
    const src = readFileSync(join(root, 'src/components/Deliverables.tsx'), 'utf8');
    assert.match(src, /className="fcard__link"[\s\S]*onClick=\{openInApp\}/);
    assert.match(src, /className="fcard__open"[\s\S]*onClick=\{openInApp\}/);
    assert.match(src, /className="fsum__name fsum__link"[\s\S]*onClick=\{\(\) => openFolder\(p\.open\)\}/);
  });

  it('opens a lightbox preview dialog when an attached image is clicked', () => {
    const src = readFileSync(join(root, 'src/components/ChatPhotos.tsx'), 'utf8');
    assert.match(src, /className="chat-photo__btn"[\s\S]*onClick=\{\(\) => setPreview\(i\)\}/);
    assert.match(src, /<Dialog open=\{!!preview\} wide title=\{preview\?\.name \?\? ''\} onClose=\{\(\) => setPreview\(null\)\} className="photo-lightbox">/);
    assert.match(src, /className="photo-lightbox__frame"/);
  });

  it('extends the chat telemetry bar with live CPU, GPU, VRAM, and RAM metrics', () => {
    const src = readFileSync(join(root, 'src/components/TelemetryPopover.tsx'), 'utf8');
    assert.match(src, /const hardware = useStore\(s => s\.hardware\)/);
    assert.match(src, /tr\("CPU \{0\} · GPU \{1\} · VRAM \{2\} · RAM \{3\}"/);
    assert.match(src, /title=\{tr\("System load"\)\}/);
    assert.match(src, /label=\{tr\("CPU load"\)\}/);
    assert.match(src, /label=\{tr\("VRAM used"\)\}/);
    assert.match(src, /label=\{tr\("System RAM"\)\}/);
  });

  it('offers a jump-to-last-prompt button alongside scroll-to-latest', () => {
    const src = readFileSync(join(root, 'src/screens/Chat.tsx'), 'utf8');
    const sprite = readFileSync(join(root, 'public/icons/sprite.svg'), 'utf8');
    assert.match(sprite, /<symbol id="i-arrow-up"/);
    assert.match(src, /const scrollToLastPrompt = useCallback\(/);
    assert.match(src, /className="jumplatest-group"/);
    assert.match(src, /className="jumplatest jumplatest--prompt"/);
    assert.match(src, /aria-label=\{tr\("Jump to your last prompt"\)\}/);
  });
});

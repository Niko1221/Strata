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
    assert.match(src, /className="chat-photo__btn"[\s\S]*onClick=\{\(\) => \{[\s\S]*?setOpen\(true\)/);
    assert.match(src, /open && <Dialog open wide title=\{photo\.name\} onClose=\{\(\) => setOpen\(false\)\} className="photo-lightbox">/);
    assert.match(src, /URL\.revokeObjectURL\(local\)/, 'the thumbnail releases its local URL when removed');
    assert.match(src, /className="photo-lightbox__frame"/);
  });

  it('shows live system readings in local chat performance without an extra polling loop', () => {
    const src = readFileSync(join(root, 'src/components/PerformancePanel.tsx'), 'utf8');
    assert.match(src, /nativeSensors\(native, hardware\)/);
    assert.match(src, /withHostSensors\(/);
    assert.doesNotMatch(src, /refreshNative\(/);
    assert.match(src, /!apiModel && <Device/);
    for(const label of ['CPU','GPU','VRAM','RAM']) assert.match(src, new RegExp(`["']${label}["']`));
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

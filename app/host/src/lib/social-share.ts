import { tr } from './i18n';
import { openExternal } from './open-external';

export type SocialTarget = 'x' | 'reddit';

export function buildXShareUrl(text: string): string {
  return 'https://x.com/intent/tweet?text=' + encodeURIComponent(text);
}

export function buildRedditShareUrl(title: string): string {
  return 'https://www.reddit.com/submit?type=IMAGE&title=' + encodeURIComponent(title);
}

export async function copyPngBlobToClipboard(blob: Blob): Promise<boolean> {
  if (typeof navigator === 'undefined' || !navigator.clipboard?.write || typeof ClipboardItem === 'undefined') {
    return false;
  }
  try {
    await navigator.clipboard.write([new ClipboardItem({ 'image/png': blob })]);
    return true;
  } catch {
    return false;
  }
}

export interface ShareImageOptions {
  target: SocialTarget;
  blob: Blob;
  text: string;
  title: string;
  saveFallback: () => Promise<boolean>;
  openUrl?: (url: string) => Promise<void>;
  copyBlob?: (blob: Blob) => Promise<boolean>;
}

export async function shareImageToSocial({
  target,
  blob,
  text,
  title,
  saveFallback,
  openUrl = openExternal,
  copyBlob = copyPngBlobToClipboard,
}: ShareImageOptions): Promise<{ copied: boolean; saved: boolean; notice: string }> {
  const url = target === 'x' ? buildXShareUrl(text) : buildRedditShareUrl(title);
  const copied = await copyBlob(blob);
  if (copied) {
    await openUrl(url).catch(() => undefined);
    return {
      copied: true,
      saved: false,
      notice: target === 'x'
        ? tr('Image copied — press Ctrl+V (⌘V on Mac) to attach it in X')
        : tr('Image copied — press Ctrl+V (⌘V on Mac) to attach it in Reddit'),
    };
  }
  let saved = false;
  try {
    saved = await saveFallback();
  } catch {
    saved = false;
  }
  await openUrl(url).catch(() => undefined);
  if (saved) {
    return {
      copied: false,
      saved: true,
      notice: target === 'x'
        ? tr('Image saved — attach it in X')
        : tr('Image saved — attach it in Reddit'),
    };
  }
  return {
    copied: false,
    saved: false,
    notice: target === 'x'
      ? tr('Could not copy the image. Save it first and attach it in X.')
      : tr('Could not copy the image. Save it first and attach it in Reddit.'),
  };
}

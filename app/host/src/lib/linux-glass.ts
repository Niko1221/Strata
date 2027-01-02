/**
 * Linux: the glass material (backdrop blur) is off unless the person turned it on (#7670, #7668, #8185).
 *
 * WebKitGTK draws `backdrop-filter` on the CPU where the hardware renderer is not used, which kept a core at 100% at idle and made typing lag, and where
 * it cannot sample the backdrop it leaves popups see-through. The Transparency setting already has an opaque mode that turns the whole effect off, so on Linux
 * that is the default: it applies until the person picks Translucent in Settings. Windows and macOS are not touched.
 */
export const TRANSPARENCY_CHOSEN_KEY = 'strata.transparency.chosen';

/** The Linux desktop browser engine (the AppImage's WebKitGTK, or a browser on Linux): not Android, which also says "Linux". */
export function isLinuxDesktop(userAgent: string | undefined): boolean {
  const ua = String(userAgent ?? '');
  return /\bLinux\b/.test(ua) && !/Android/i.test(ua);
}

/** The transparency the page shows: the saved one, except that on Linux an unchosen Translucent is Opaque. */
export function effectiveTransparency(saved: 'translucent' | 'opaque', linux: boolean, chosen: boolean): 'translucent' | 'opaque' {
  return saved === 'opaque' ? 'opaque' : linux && !chosen ? 'opaque' : 'translucent';
}

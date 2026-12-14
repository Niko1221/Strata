function majorMinor(version: unknown): string | null {
  if (typeof version !== 'string') return null;
  const m = version.match(/^(\d+\.\d+)\./);
  return m ? m[1] : null;
}

/** A shell, Host and renderer from different releases must not run together. */
export function buildMismatch(renderer: string, identity: unknown): string | null {
  if (!identity || typeof identity !== 'object') return 'The app could not verify its installed files.';
  const { host, shell } = identity as { host?: unknown; shell?: unknown };
  if (typeof host !== 'string' || host !== renderer)
    return `The screen (${renderer}) and app service (${String(host ?? 'unknown')}) are from different releases.`;
  if (shell !== null && shell !== renderer) {
    // Allow same major.minor desktop shell (e.g. 0.11.19) to host patched 0.11.x screen+service releases.
    const shellLine = majorMinor(shell);
    const rendererLine = majorMinor(renderer);
    if (!shellLine || shellLine !== rendererLine) {
      return `The desktop (${String(shell ?? 'unknown')}) and screen (${renderer}) are from different releases.`;
    }
  }
  return null;
}

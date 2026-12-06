import { get, send } from './client';

export type SetupLinkMode = 'import' | 'separate';

export interface SetupLinkState {
  state: string;
  clean: boolean;
  hasExisting: boolean;
  hasTerminalConfig: boolean;
  hasStrataConfig?: boolean;
  dataFolder?: string;
  modelsDir: string;
}

/**
 * Read-only first-setup assessment. `null` when the host is unreachable, the
 * browser-build proxy answers `null`, or the reply is not a link-state at
 * all: like `hostHealth`, being offline is a normal state here, not an error.
 */
export async function setupLinkState(): Promise<SetupLinkState | null> {
  try {
    const value = await get<SetupLinkState>('/api/setup/link-state', 4000);
    return value && typeof value === 'object' && typeof value.hasExisting === 'boolean' ? value : null;
  } catch {
    return null;
  }
}

/** Record the first-setup choice. Throws `HostError` with the host's message on failure. */
export async function chooseSetupLink(mode: SetupLinkMode): Promise<unknown> {
  return send<unknown>('POST', '/api/setup/link-choice', { mode }, 20_000);
}

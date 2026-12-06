import { get, send } from './client';

/**
 * Qwen4-35B-A3B custom-engine status. Qwen4 is not a Strata Control family,
 * so the host reports the local pack/shards/engine directly: `present`
 * when the files are on disk, `running` when the q4_lite engine process
 * is alive, and `command` is the exact measured run command (32k context,
 * 7.0 GB arena) the user can copy into a terminal.
 */
export interface Qwen4Status {
  present: boolean;
  pack: boolean;
  shards: string[];
  profile: boolean;
  engine: boolean;
  enginePath?: string;
  running: { pid: number; contextMax: number | null } | null;
  command: string;
}

/** `null` when the host is offline or the status read fails. */
export async function qwen4Status(): Promise<Qwen4Status | null> {
  try {
    const value = await get<Qwen4Status>('/api/qwen4/status', 8000);
    return value && typeof value.present === 'boolean' ? value : null;
  } catch {
    return null;
  }
}

/** Stop the matched custom-engine process (re-verified host-side by PID + command line). */
export async function stopQwen4(pid: number): Promise<unknown> {
  return send('POST', '/api/qwen4/stop', { pid }, 10_000);
}

export interface Qwen4Launch {
  pid: number;
  alreadyRunning: boolean;
}

/** Launch the custom engine from the GUI (host spawns it in serve mode with fixed args). */
export async function launchQwen4(): Promise<Qwen4Launch> {
  return send<Qwen4Launch>('POST', '/api/qwen4/launch', {}, 15_000);
}

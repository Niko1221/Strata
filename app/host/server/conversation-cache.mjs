import { execFile } from 'node:child_process';
import { promisify } from 'node:util';
import { existsSync } from 'node:fs';
import { join } from 'node:path';

const run = promisify(execFile);

// The caller resolves the installed config. Never accept a cache path from
// the webview. Control owns layout, managed files and the engine writer lock.
export async function inspectConversationCache({cwd, env, python, path, expected, clear = false}) {
  if (!existsSync(join(cwd, 'strata_control', 'conversation_cache.py'))) {
    throw new Error('Update Strata Control to manage saved cache.');
  }
  if (!/^[0-9a-f]{64}$/.test(expected)) throw new Error('Missing model configuration digest.');
  let raw;
  try {
    ({stdout:raw} = await run(python.command, [...python.args, '-m', 'strata_control.conversation_cache',
      clear ? 'clear' : 'inspect', path, '--expected-sha256', expected], { cwd, env, timeout: 15000, windowsHide: true, maxBuffer: 65536 }));
  } catch (error) {
    throw new Error(error.stderr?.trim().slice(-320) || 'Cache storage is unavailable. Check the drive and retry.');
  }
  const value = JSON.parse(raw);
  if (!value || typeof value.location !== 'string' || !['busy','enabled','eligible'].every(k => typeof value[k] === 'boolean')
    || !['bytes','files','limitBytes','clearedBytes'].every(k => Number.isSafeInteger(value[k]) && value[k] >= 0))
    throw new Error('Could not read the conversation cache.');
  return value;
}

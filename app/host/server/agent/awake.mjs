/**
 * Windows does not go to sleep while goals work. The screen may go dark. The request belongs to this process: Windows drops it when the process ends, however it
 * ends. It is not held on battery, and it does not help against a closed lid, the Sleep button or a restart for an update.
 * koffi comes with the Harness. Without it nothing happens, and the log says so once.
 */
import { createRequire } from 'node:module';
import { join } from 'node:path';

const KEEP = 0x80000001, RELEASE = 0x80000000, TOUCH = 0x00000001;      // from now on and the system; from now on, nothing; the idle clock starts anew, so that the PC does not sleep in the same second

/** `api`: { set(flags), onMains() }, a stand-in for tests. The answer is called again and again with what is wanted now, so a pulled plug is seen at the next call. */
export function createAwake({ harnessDir = () => null, log = () => {}, api = null }) {
  let held = false;
  function load() {
    try {
      const koffi = createRequire(join(harnessDir(), 'package.json'))('koffi'), dll = koffi.load('kernel32.dll'), power = dll.func('int __stdcall GetSystemPowerStatus(_Out_ uint8_t *status)');
      return { set: dll.func('uint32 __stdcall SetThreadExecutionState(uint32)'), onMains: () => { const b = Buffer.alloc(12); return !power(b) || b[0] !== 0; } };      // 0 = battery, 1 = mains, 255 = unknown
    } catch (e) { log(`awake · the computer may go to sleep while goals work: ${e.message}`); return { set() {}, onMains: () => false }; }
  }
  return yes => {
    if (!yes && !held) return held; api ??= load(); const now = yes && api.onMains(); if (now === held) return held;
    if (now) api.set(KEEP); else { api.set(RELEASE); api.set(TOUCH); } log(`awake · ${now ? 'the computer stays awake' : 'the computer may sleep again'}`); return held = now;
  };
}

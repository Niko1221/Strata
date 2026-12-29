// Loaded into the app before anything else (NODE_OPTIONS --import): the clock can jump, as after a sleep of the computer, and the disk can be full. NIGHT_FILE says { jump: ms, full: true }.
import fs from 'node:fs';
import { syncBuiltinESMExports } from 'node:module';
const Real = Date, now = Real.now, disk = fs.statfsSync; let at = -1e9, x = {};
const said = () => { if (performance.now() - at > 100) { at = performance.now(); try { x = JSON.parse(fs.readFileSync(process.env.NIGHT_FILE, 'utf8')); } catch { /* being written */ } } return x; };
globalThis.Date = class Date extends Real { constructor(...a) { super(...(a.length ? a : [Date.now()])); } static now() { return now() + (said().jump ?? 0); } };
fs.statfsSync = (...a) => { const f = disk(...a); return said().full ? Object.assign(f, { bavail: 1 }) : f; };
syncBuiltinESMExports();

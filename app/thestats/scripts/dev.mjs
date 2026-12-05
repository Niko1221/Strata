#!/usr/bin/env node
/**
 * One command for development: the thermal helper, the Strata host when it is
 * present, and Vite. Each piece is optional; a port that is already open is
 * left alone, so this can be run next to an existing host.
 */
import { spawn } from 'node:child_process';
import { existsSync } from 'node:fs';
import net from 'node:net';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = resolve(fileURLToPath(new URL('..', import.meta.url)));
const HOST_DIR = resolve(ROOT, '..', 'host');
const HOST_SERVER = join(HOST_DIR, 'server', 'index.mjs');
const VITE = join(ROOT, 'node_modules', 'vite', 'bin', 'vite.js');
const children = [];
let stopping = false;

function portOpen(port) {
  return new Promise((resolvePort) => {
    const socket = net.connect({ port, host: '127.0.0.1' });
    const done = (open) => { socket.destroy(); resolvePort(open); };
    socket.once('connect', () => done(true));
    socket.once('error', () => done(false));
    socket.setTimeout(600, () => done(false));
  });
}

function start(name, command, args, options = {}) {
  const child = spawn(command, args, { stdio: 'inherit', ...options });
  child.on('exit', (code, signal) => {
    if (!stopping && code && code !== 0) console.error(`[thestats] ${name} exited (${signal || code})`);
  });
  children.push({ name, child });
  return child;
}

function stop() {
  if (stopping) return;
  stopping = true;
  for (const { child } of children) {
    if (!child.killed) child.kill('SIGTERM');
  }
  setTimeout(() => process.exit(0), 300).unref();
}

process.on('SIGINT', stop);
process.on('SIGTERM', stop);

const thermalPort = Number(process.env.THERMAL_PORT || 8792);
if (await portOpen(thermalPort)) console.log(`[thestats] thermal helper already on ${thermalPort}`);
else start('thermal', process.execPath, [join(ROOT, 'server', 'thermal.mjs')]);

const hostPort = Number(process.env.STRATA_PORT || 8791);
if (!existsSync(HOST_SERVER)) {
  console.log('[thestats] app/host not found; the shell starts in demo mode');
} else if (await portOpen(hostPort)) {
  console.log(`[thestats] Strata host already on ${hostPort}`);
} else {
  start('host', process.execPath, [HOST_SERVER], {
    cwd: HOST_DIR,
    env: { ...process.env, STRATA_PORT: String(hostPort) },
  });
}

if (!existsSync(VITE)) {
  console.error('[thestats] Vite is missing. Run `npm install` in app/host or link node_modules.');
  stop();
} else {
  start('web', process.execPath, [VITE, '--host', '127.0.0.1'], { cwd: ROOT });
}

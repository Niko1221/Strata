#!/usr/bin/env node
/**
 * Build The Strats and place it where the Tauri shell serves it.
 *
 * The desktop app is the same product as the terminal, so it carries the same
 * App Host. Only the front end is swapped: `host/dist` is the built The Strats
 * UI, and `host/server` stays the one API/engine owner.
 */
import { execFileSync } from 'node:child_process';
import { cpSync, existsSync, rmSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';

const app = fileURLToPath(new URL('../..', import.meta.url));
const stats = join(app, 'thestats');
const host = join(app, 'host');
const source = join(stats, 'dist');
const target = join(host, 'dist');

if (!existsSync(join(stats, 'package.json'))) {
  throw new Error(`The Strats app is missing at ${stats}`);
}

console.log('Building The Strats…');
execFileSync('npm', ['--prefix', stats, 'run', 'build'], { stdio: 'inherit' });

if (!existsSync(join(source, 'index.html'))) {
  throw new Error(`The Strats build did not produce ${source}/index.html`);
}

rmSync(target, { recursive: true, force: true });
cpSync(source, target, { recursive: true });
console.log(`The Strats UI is at ${target}`);

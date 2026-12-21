#!/usr/bin/env node
/** Stage the official Windows executable, notices and exact corresponding source. */
import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, readFileSync, renameSync, writeFileSync } from 'node:fs';
import { resolve, join } from 'node:path';
import { RUSTXNG_VERSION, RUSTXNG_SHA256, RUSTXNG_COMMIT } from '../../host/server/rustxng-runtime.mjs';

const destination = resolve(import.meta.dirname, '../src-tauri/resources/harness/rustxng');
const repo = 'RustXNG/RustXNG';
const exe = 'rustxng-v' + RUSTXNG_VERSION + '-x86_64-pc-windows-msvc.exe';
const archive = 'corresponding-source.tar.gz';
const inputs = [
  { name: 'rustxng.exe', url: 'https://github.com/' + repo + '/releases/download/v' + RUSTXNG_VERSION + '/' + exe, sha256: RUSTXNG_SHA256 },
  { name: archive, url: 'https://codeload.github.com/' + repo + '/tar.gz/' + RUSTXNG_COMMIT, sha256: 'f1e6a84518e4b432508c414313c38d7b291f0b9941b43838f003e94eadb60ca2' },
  ...Object.entries({
    LICENSE: '57c8ff33c9c0cfc3ef00e650a1cc910d7ee479a8bc509f6c9209a7c2a11399d6',
    NOTICE: 'b12b4897b53cdc5e8a47a95fe99528e02f37afa9af1c43052b1ef62ada98637a',
  }).map(([name, sha256]) => ({ name, sha256, url: 'https://raw.githubusercontent.com/' + repo + '/' + RUSTXNG_COMMIT + '/' + name })),
];
const sha = bytes => createHash('sha256').update(bytes).digest('hex');
if (!process.argv.includes('--execute')) {
  console.log(JSON.stringify({ execute: false, destination, profile: 'full', inputs }, null, 2));
} else {
  const source = process.env.STRATA_RUSTXNG_SOURCE;
  if (process.argv.includes('--build')) throw new Error('The public package requires the pinned official Windows release.');
  const files = {};
  const verified = [];
  for (const input of inputs) {
    const path = join(destination, input.name);
    let bytes = existsSync(path) ? readFileSync(path) : null;
    if (!bytes || sha(bytes) !== input.sha256) {
      const localFile = input.name === 'rustxng.exe' ? process.env.STRATA_RUSTXNG_BINARY : null;
      bytes = localFile || source ? readFileSync(localFile || join(source, input.name)) :
        execFileSync('curl.exe', ['--fail','--silent','--show-error','--location','--proto','=https','--proto-redir','=https',
          '--retry','3','--max-time','180',input.url], { maxBuffer: 64 * 1024 * 1024, windowsHide: true });
    }
    if (sha(bytes) !== input.sha256) throw new Error('RustXNG checksum mismatch: ' + input.name);
    verified.push([path, bytes]);
    files[input.name] = { url: input.url, sha256: input.sha256, bytes: bytes.length };
  }
  mkdirSync(destination, { recursive: true });
  const record = { version: RUSTXNG_VERSION, profile: 'full', sourceCommit: RUSTXNG_COMMIT,
    license: 'AGPL-3.0-or-later', unmodifiedOfficialBinary: true, files };
  verified.push([join(destination,'SOURCE.json'), Buffer.from(JSON.stringify(record,null,2)+'\n')]);
  for (const [path,bytes] of verified) {
    if (existsSync(path) && sha(readFileSync(path)) === sha(bytes)) continue;
    const tmp = path + '.stage-' + process.pid;
    writeFileSync(tmp,bytes,{flag:'wx'});
    renameSync(tmp,path);
  }
  console.log('Staged RustXNG ' + RUSTXNG_VERSION + ' with verified sources and notices.');
}

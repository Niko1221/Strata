#!/usr/bin/env node
/** Pin the locally built RustXNG fork and ship its notices plus the exact corresponding source. */
import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, readFileSync, rmSync, writeFileSync, renameSync } from 'node:fs';
import { resolve, join } from 'node:path';
import { RUSTXNG_VERSION, RUSTXNG_SHA256 } from '../../host/server/rustxng-runtime.mjs';

// zapabob/RustXNG main after merging upstream v0.70.1 and the fork's arxiv Atom fix.
// Nothing is pushed: this merge commit exists only in the local fork checkout.
const commit = '883a3c6e7d8c4286de65f249738b3e821ff3d5fb';
const root = resolve(import.meta.dirname, '../../..');
const destination = join(root, 'app/desktop/src-tauri/resources/harness/rustxng');
const fork = 'https://github.com/zapabob/RustXNG';
const release = fork + '/tree/' + commit + '/';
const inputs = [
  { name: 'rustxng.exe', url: release, sha256: RUSTXNG_SHA256 },
  { name: 'LICENSE', url: release + 'LICENSE', sha256: '57c8ff33c9c0cfc3ef00e650a1cc910d7ee479a8bc509f6c9209a7c2a11399d6' },
  { name: 'NOTICE', url: release + 'NOTICE', sha256: 'bbf005170c1afbb378a2838780621032df4d2b25b3b1b9ae91115142958ad09b' },
  { name: 'corresponding-source.tar.gz', url: release, sha256: 'd1608759174d1dc3fddae29df7a764aa0cc2f9e89db6104a6c9d654454a255c2' },
];
const sha = bytes => createHash('sha256').update(bytes).digest('hex');
if (!process.argv.includes('--execute')) {
  console.log(JSON.stringify({ execute: false, destination, profile: 'full', commit, inputs }, null, 2));
} else {
  mkdirSync(destination, { recursive: true });
  const dir = process.env.STRATA_RUSTXNG_SOURCE;
  if (!dir) throw new Error('Set STRATA_RUSTXNG_SOURCE to the zapabob/RustXNG checkout');
  const git = (...args) => execFileSync('git', ['-C',dir,...args], {encoding:'utf8'}).trim();
  if (git('rev-parse','HEAD') !== commit || git('status','--porcelain')) throw new Error('RustXNG source must match the pinned commit');
  if (process.argv.includes('--build')) execFileSync('cargo',['build','--release','--locked','--bin','rustxng','-j','5'],{cwd:dir,stdio:'inherit'});
  const binary = process.env.STRATA_RUSTXNG_BINARY ?? join(process.env.CARGO_TARGET_DIR ?? join(dir,'target'),'release/rustxng.exe');
  const files = {};
  const verified = [];
  for (const input of inputs) {
    const path = join(destination, input.name);
    let bytes;
    if (input.name === 'rustxng.exe') bytes = readFileSync(binary);
    else if (input.name === 'corresponding-source.tar.gz') {
      const archive = join(destination, '.corresponding-source-' + process.pid + '.tar.gz');
      execFileSync('git', ['-C',dir,'archive','--format=tar.gz','--prefix=rustxng-' + commit.slice(0,12) + '/','-o',archive,commit]);
      bytes = readFileSync(archive);
      rmSync(archive);
    }
    else bytes = readFileSync(join(dir, input.name));
    const digest = sha(bytes);
    if (input.sha256 && input.sha256 !== digest) throw new Error(`RustXNG checksum mismatch: ${input.name}`);
    verified.push([path,bytes]);
    files[input.name] = { url: input.url, sha256: digest, bytes: bytes.length };
  }
  const record = { version: RUSTXNG_VERSION, profile: 'full', sourceCommit: commit, license: 'AGPL-3.0-or-later', unmodifiedOfficialBinary: false, builtFromFork: fork, files };
  const manifest = join(destination, 'SOURCE.json');
  for(const [path,bytes] of verified) {
    if(existsSync(path) && sha(readFileSync(path))===sha(bytes)) continue;
    const tmp=path+'.stage-'+process.pid;
    writeFileSync(tmp,bytes,{flag:'wx'});
    renameSync(tmp,path);
  }
  writeFileSync(manifest, JSON.stringify(record, null, 2) + '\n');
  console.log(JSON.stringify(record, null, 2));
}

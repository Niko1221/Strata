// Windows release: node app/desktop/scripts/stage-speech.mjs --execute
// Offline: add --release DIR containing the two archives, SHA256SUMS,
// source/ (the four license paths) and runtime/ (the extracted Windows ZIP).
import {execFileSync} from 'node:child_process';
import {createHash} from 'node:crypto';
import {createReadStream, createWriteStream} from 'node:fs';
import {copyFile, lstat, mkdir, mkdtemp, readFile, readdir, rm, writeFile} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {dirname, join, resolve} from 'node:path';
import {pipeline} from 'node:stream/promises';
import {parseArgs} from 'node:util';

const spec = JSON.parse(await readFile(join(import.meta.dirname, 'speech-source.json'), 'utf8'));
const {values, positionals} = parseArgs({
  options: {
    execute: {type: 'boolean'}, release: {type: 'string'}, dest: {type: 'string'},
    check: {type: 'boolean'}, build: {type: 'boolean'},
  },
  allowPositionals: true,
});
const dest = resolve(values.dest ?? join(import.meta.dirname, '../src-tauri/resources/harness/speech'));
const runtimeFiles = {'speech.exe': spec.sha256, ...spec.libraries, ...spec.support};
const sourceArchive = 'speech.cpp-' + spec.commit + '.tar.gz';
const release = spec.source + '/releases/download/v' + spec.version;

async function verify(path, expected) {
  if (!(await lstat(path)).isFile()) throw new Error('Expected a regular file: ' + path);
  const digest = createHash('sha256');
  for await (const chunk of createReadStream(path)) digest.update(chunk);
  if (digest.digest('hex') !== expected) throw new Error('Unexpected speech.cpp digest: ' + path);
}

async function fetchTo(url, path, expected) {
  await mkdir(dirname(path), {recursive: true});
  const response = await fetch(url, {signal: AbortSignal.timeout(120000)});
  if (!response.ok || !response.body) throw new Error('speech.cpp download failed: HTTP ' + response.status);
  await pipeline(response.body, createWriteStream(path, {flags: 'wx'}));
  await verify(path, expected);
}

async function releaseFiles(dir, online) {
  const source = join(dir, 'source'), runtime = join(dir, 'runtime');
  const archives = [
    [sourceArchive, 'https://codeload.github.com/nyosegawa/speech.cpp/tar.gz/' + spec.commit, spec.sourceArchiveSHA256],
    ['SHA256SUMS', release + '/SHA256SUMS', spec.checksumsSHA256],
    [spec.asset, release + '/' + spec.asset, spec.assetSHA256],
  ];
  for (const [name, url, expected] of archives) {
    const path = join(dir, name);
    if (online) await fetchTo(url, path, expected);
    else await verify(path, expected);
  }
  const sums = await readFile(join(dir, 'SHA256SUMS'), 'utf8');
  if (!sums.split(/\r?\n/).includes(spec.assetSHA256 + '  ' + spec.asset))
    throw new Error('The speech.cpp archive is missing from the official SHA256SUMS.');
  if (online) {
    for (const [file, digest] of Object.entries(spec.licenses)) {
      const path = file === 'ggml/LICENSE' ? 'ggml/' + spec.ggml + '/LICENSE' : 'speech.cpp/' + spec.commit + '/' + file;
      await fetchTo('https://raw.githubusercontent.com/nyosegawa/' + path, join(source, file), digest);
    }
    await mkdir(runtime);
    const tar = join(process.env.SystemRoot ?? 'C:/Windows', 'System32', 'tar.exe');
    execFileSync(tar, ['-xf', join(dir, spec.asset), '-C', runtime], {windowsHide: true});
  }
  return {source, runtime};
}

function checkoutFiles(source, build) {
  const git = (cwd, ...args) => execFileSync('git', args, {cwd, encoding: 'utf8', windowsHide: true}).trim();
  for (const [dir, head] of [[source, spec.commit], [join(source, 'ggml'), spec.ggml]]) {
    if (git(dir, 'rev-parse', 'HEAD') !== head || git(dir, 'status', '--porcelain'))
      throw new Error('Unexpected speech.cpp source');
  }
  // Local builds still have to match the reviewed Windows distribution.
  if (values.build) {
    execFileSync('cmake', ['-S', source, '-B', build, '-G', 'Visual Studio 17 2022', '-A', 'x64',
      '-DGGML_NATIVE=OFF', '-DGGML_OPENMP=OFF', '-DGGML_CUDA=OFF', '-DGGML_VULKAN=OFF',
      '-DBUILD_SHARED_LIBS=OFF'], {stdio: 'inherit'});
    execFileSync('cmake', ['--build', build, '--config', 'Release', '--target', 'speech-cli', '--parallel', '5'], {stdio: 'inherit'});
  }
  return {source, runtime: join(build, 'Release')};
}

async function stage({source, runtime}) {
  const files = [];
  for (const [file, digest] of Object.entries(spec.licenses))
    files.push([join(source, file), file.replaceAll('/', '-') + '.txt', digest]);
  for (const [file, digest] of Object.entries(runtimeFiles)) files.push([join(runtime, file), file, digest]);
  // Check the entire input before modifying any staged file.
  for (const [path, , expected] of files) await verify(path, expected);
  if (!values.check) {
    await mkdir(dest, {recursive: true});
    if (!(await lstat(dest)).isDirectory()) throw new Error('Invalid speech.cpp destination');
    const names = new Set([...files.map(([, name]) => name), 'SOURCE.json']);
    for (const member of await readdir(dest, {withFileTypes: true})) {
      if (!member.isFile() || !names.has(member.name)) throw new Error('Unexpected speech.cpp file: ' + member.name);
    }
    for (const [path, name, expected] of files) {
      const target = join(dest, name);
      if (resolve(path) === target) continue;
      await copyFile(path, target);
      await verify(target, expected);
    }
    await writeFile(join(dest, 'SOURCE.json'), JSON.stringify(spec, null, 2) + '\n');
  }
  console.log('Verified speech.cpp ' + spec.version + ' with ' + files.length + ' files.');
}

if (positionals.length === 2 && !values.release && !values.execute) {
  await stage(checkoutFiles(...positionals));
} else {
  if (positionals.length || values.build || (!values.execute && !values.check))
    throw new Error('Use --execute [--release DIR] or pass the speech.cpp checkout and CMake build directory.');
  if (values.release) {
    await stage(await releaseFiles(resolve(values.release), false));
  } else {
    if (process.platform !== 'win32' || process.arch !== 'x64') throw new Error('Expected Windows x64.');
    const dir = await mkdtemp(join(tmpdir(), 'strata-speech-'));
    try {
      await stage(await releaseFiles(dir, true));
    } finally {
      await rm(dir, {recursive: true, force: true, maxRetries: 3});
    }
  }
}

// Runtime v1. Keep the existing gateway protocol and one supervised process.
// Only a matching Strata build may perform offline storage operations.
import { readFileSync, existsSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';

const upstream = '571902028a75c64c1d767f4ae5fd099485f0ddf0';
// Pin independently of the component's self-reported manifest. Read the
// small files at process startup and before maintenance, never on a status poll.
const sharedFiles = {
  "lease.mjs": "05f0fd28df3bf482f762bdbaffbbeabb9c8f7c9a64660a56cfbb8e66a42ae339",
  "win32.mjs": "f886b8168ab9b8c270cc657de2ea6231c90a16f399bf39e21b87b478e8d9b87a",
  "maintenance.mjs": "8aecbc7db52dc59f88c9c0df366a9afeb689e86dbf56576f6b88d953b393961d",
};
const releases = new Map([
  ['0.1.0', {
    ...sharedFiles,
    "package.json": "d0db952a29d5c751e6a97647bd6b711bef8a65a9cf9f98b1ff849ffe2d356132",
    "workspace.mjs": "c5358d45cb733d3cb4c6c7853036af8b0704121924b6f8def2b8e3118660bdbd",
  }],
  ['0.2.0', {
    ...sharedFiles,
    "package.json": "53b053f7c92f5072021f4ad71e676c6cbb8a659874639079e38e586e5ac001e2",
    "workspace.mjs": "4cfda6bc0b867038f044c163b68223f7a096e65190d6be95933e29b971631153",
    "efficiency.mjs": "bd9459d684072be647e005f594b9595020b00e6a4c878961ca4728b0ed2be3b8",
  }],
  ['0.2.1', {
    ...sharedFiles,
    "package.json": "f551e1c65c8ae6077201086d828dbfbea07001803cf16a7f825f381129a4ca70",
    "workspace.mjs": "5e92403507030d0711b23fe9ba42654d4419420ed3d2ab34222882ecbdfd6133",
    "efficiency.mjs": "5372fd05172f22e8e82d283b53bbddf28cf0f96d456dd34d5faf8106f179faad",
  }],
  ['0.4.0', {
    ...sharedFiles,
    "maintenance.mjs": "626f372e951f09b3d5e13f66052e5f0d7a7d1171b3ff0d2b957ad1dfe7102303",
    "workspace.mjs": "4239c6f4a7c47ee837e26e712b3646f92ee38751a349718e144443f8693384ec",
    "efficiency.mjs": "ec5b206d7db52720a980bbbcb45a43ba919f3a991d0957d4a19cad8b968a8b34",
    "package.json": "5c8e049e0a522b2cf5f25fdd59758e07106c251ded8eb8afb55175fcfd5fb620",
  }],
]);
export function verifyComponent(dir) {
  const info = identifyHarness(dir);
  if (!info) throw Error('Install Strata Harness to complete session cleanup.');
  const files = releases.get(info.version);
  for (const [file, expected] of Object.entries(files)) {
    const hash = createHash('sha256').update(readFileSync(join(dir, 'strata', file))).digest('hex');
    if (hash !== expected || info.sha256?.[file] !== expected) throw Error('The Strata Harness component needs repair.');
  }
  return info;
}

export function identifyHarness(dir) {
  const path = join(dir, 'BUNDLE.json');
  if (!existsSync(path)) return null;
  const { commit, strata, platform } = JSON.parse(readFileSync(path, 'utf8'));
  if (!strata) return null;
  if (strata.name !== 'strata-harness' || !releases.has(strata.version) || strata.protocol !== 1 ||
      !Array.isArray(strata.capabilities) || !['workspace-ipc', 'session-write-lease', 'offline-purge', 'workspace-archive'].every(c => strata.capabilities.includes(c)) ||
      platform !== process.platform || commit !== upstream || strata.upstream !== commit || strata.sessionFormat !== 4)
    throw Error('This Strata Harness build is incompatible. Install the matching component.');
  if (strata.capabilities.includes('local-efficiency') !== (strata.version !== '0.1.0')) throw Error('This Strata Harness capability list is inconsistent.');
  return strata;
}

export async function maintainHarness(dir, home, ids) {
  if (!ids.length) return;
  if (!dir) throw Error('Install Strata Harness to complete session cleanup.');
  verifyComponent(dir);
  const folder = join(dir, 'strata');
  const { purgeSessions } = await import(pathToFileURL(join(folder, 'maintenance.mjs')));
  await purgeSessions(home, ids);
}

export async function setArchived(rpc, sessionId, archived) {
  const method = archived ? 'workspace/archiveSession' : 'workspace/unarchiveSession';
  const request = archived ? { sessionId, stopActivity: true } : { sessionId };
  try {
    const { archivedSessionIds } = await rpc(method, { request });
    if (archivedSessionIds.includes(sessionId) !== archived) throw Error('Unable to verify archive state.');
  } catch (e) {
    // A reserved session may never have reached its first durable write.
    if (archived && e.code === 'session/not-found') return;
    throw e;
  }
}

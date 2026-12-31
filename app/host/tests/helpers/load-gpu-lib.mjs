import { build } from 'esbuild';
import { fileURLToPath } from 'node:url';

// Bundle the same shared device policy that the GUI imports from the host.
export async function loadGpuLib(name) {
  const { outputFiles } = await build({
    entryPoints: [fileURLToPath(new URL('../../src/lib/' + name + '.ts', import.meta.url))],
    bundle: true, write: false, format: 'esm', platform: 'node',
  });
  return import('data:text/javascript;base64,' + Buffer.from(outputFiles[0].contents).toString('base64'));
}

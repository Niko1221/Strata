import { EventEmitter } from 'node:events';

/** Packaged launches use the installer's strata_status, not the fallback hardware probe.
 * Only mock the read-only installer queries. Record and reject any other process. */
export function packagedGpu({ gpus = [{ index: 0, vram_gb: 12 }], unexpected } = {}) {
  const hardware = {
    ram_gb: 63, cpu: { cores: 12 }, engine_vendor: 'nvidia',
    gpus: gpus.map(card => ({ name: 'NVIDIA test GPU', vendor: 'nvidia', usable: true, ...card })),
  };
  return {
    hardwareProbe: () => hardware.gpus,
    spawnProcess(command, args, options) {
      if (!args[0]?.endsWith('strata_mcp.py')) {
        unexpected?.push([command, args, options]);
        throw new Error('Only the mock installer can be started');
      }
      const child = new EventEmitter();
      child.stdout = new EventEmitter();
      child.stderr = new EventEmitter();
      child.exitCode = null;
      child.kill = () => { child.exitCode = 0; queueMicrotask(() => child.emit('exit', 0)); return true; };
      child.stdin = { write(line) {
        const { id, method, params } = JSON.parse(line);
        if (!id) return;
        let result;
        if (method === 'initialize') result = { protocolVersion: '2024-11-05' };
        else if (method === 'tools/list') result = { tools: [{ name: 'strata_status' }, { name: 'strata_models' }] };
        else if (params.name === 'strata_status') result = { structuredContent: { hardware } };
        else if (params.name === 'strata_models') result = { structuredContent: { families: [] } };
        else throw new Error('Unexpected installer call ' + method);
        queueMicrotask(() => child.stdout.emit('data', JSON.stringify({ jsonrpc: '2.0', id, result }) + '\n'));
      }};
      return child;
    },
  };
}

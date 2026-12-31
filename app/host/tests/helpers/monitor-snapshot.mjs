import { build } from 'esbuild';
import { fileURLToPath } from 'node:url';

const { outputFiles } = await build({
    stdin: {
        resolveDir: fileURLToPath(new URL('../../src/lib/', import.meta.url)),
        contents: "export * from './snapshot'; export * from './snapshot-card'; export * from './snapshot-image';",
    },
    bundle: true, write: false, platform: 'node', format: 'esm', external: ['./catalog-*'],
});
export const { captureSnapshot, snapshotCard, diagnosticsText, renderSnapshot } =
    await import('data:text/javascript;base64,' + Buffer.from(outputFiles[0].contents).toString('base64'));

export function fixture() {
    return {
        model: { id: 'secret-id', variantId: 'q2', family: 'secret-alias' }, modelCount: 2,
        gpuName: 'NVIDIA RTX 4090', simulated: true, stale: false,
        catalog: [{ title: 'Qwen3.8-Flash-Next', sizes: [{ id: 'q2', model: 'Q2_0' }] }],
        data: {
            phase: 'generating', phaseLabel: 'secret-state', outputTps: 24.8, promptTps: 642, generation: { done: 128 },
            queue: { running: 1, waiting: 0 }, hardware: { cpuLoad: 57 }, context: { maxTokens: 32768, sessionId: 'secret-session' },
            history: [{ t: 1, outputTps: 20 }, { t: 2, outputTps: null }, { t: 3, outputTps: 24.8 }],
            requests: [
                { instanceId: 'other', state: 'done', tps: 998, tokensOut: 999 },
                { instanceId: 'secret-id', state: 'done', tps: 21, at: 'secret-time', error: 'secret-error', tokensOut: 300 },
            ],
            mcp: { servers: [{ name: 'secret-server' }] }, conversationCache: { lastEvent: 'secret-cache' },
        },
    };
}

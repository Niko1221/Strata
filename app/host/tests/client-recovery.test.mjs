import test from 'node:test';
import assert from 'node:assert/strict';
import { build } from 'esbuild';
import { join } from 'node:path';

const { outputFiles } = await build({
    entryPoints: [join(import.meta.dirname, '../src/lib/client.ts')],
    bundle: true, write: false, format: 'esm',
});
const { api, ApiError } = await import('data:text/javascript;base64,' + Buffer.from(outputFiles[0].contents).toString('base64'));

test('download checks do not expose proxy markup, empty replies or JSON parser messages', async t => {
    for (const [status, text] of [[503, '<!doctype html>'], [200, '<html>'], [200, '']]) {
        const request = t.mock.method(globalThis, 'fetch', async () => new Response(text, {status}));
        await assert.rejects(api.post('/api/native/plan', {}), error =>
            error instanceof ApiError && error.status === status && /check the download/.test(error.message) && !/JSON|html/.test(error.message));
        request.mock.restore();
    }
});

test('mutations preserve structured refusal details and never replay uncertain requests', async t => {
    const body = {error:'The folder was moved.', code:'changed'};
    const request = t.mock.method(globalThis, 'fetch', async () => Response.json(body, {status:409}));
    await assert.rejects(api.patch('/api/tasks/example', {}), error =>
        error instanceof ApiError && error.status === 409 && error.body.code === 'changed' && error.message === body.error);
    request.mock.mockImplementation(async () => { throw new TypeError('Failed to fetch'); });
    await assert.rejects(api.put('/api/agent/tools', {}), /confirm the change/);
    assert.equal(request.mock.callCount(), 2);
    request.mock.mockImplementation(async () => new Response(null, {status:204}));
    assert.equal(await api.del('/api/skills/example'), undefined);
});

test('POST forwards cancellation without disguising intentional dismissal as an error', async t => {
    const request = new AbortController();
    t.mock.method(globalThis, 'fetch', async (_, {signal}) => {
        assert.equal(signal, request.signal);
        request.abort();
        signal.throwIfAborted();
    });
    await assert.rejects(api.post('/api/skills/preview', {}, request.signal), {name:'AbortError'});
});

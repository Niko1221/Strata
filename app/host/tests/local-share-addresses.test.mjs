import test from 'node:test';
import assert from 'node:assert/strict';
import os from 'node:os';
import { createLocalShare } from '../server/local-share.mjs';

const ipv4 = (address, internal = false) => ({ address, family: 'IPv4', internal });

test('LAN sharing advertises each interface even when a virtual interface is first', async t => {
  t.mock.method(os, 'networkInterfaces', () => ({
    virtual: [ipv4('172.17.0.1')],
    ethernet: [ipv4('192.168.1.4'), ipv4('172.17.0.1')],
    loopback: [ipv4('127.0.0.1', true)],
  }));
  const share = createLocalShare({ port: 0, handle() {}, hasKey: () => true });
  t.after(() => share.stop());

  const started = await share.start();
  const { port } = new URL(started.url);
  assert.equal(started.url, `http://172.17.0.1:${port}/v1`);
  assert.deepEqual(started.urls, [
    { interfaceName: 'virtual', url: `http://172.17.0.1:${port}/v1` },
    { interfaceName: 'ethernet', url: `http://192.168.1.4:${port}/v1` },
  ]);
  assert.deepEqual((await share.stop()).urls, []);
});

test('the loopback-only origin does not advertise other interfaces', async t => {
  t.mock.method(os, 'networkInterfaces', () => ({ ethernet: [ipv4('192.168.1.4')] }));
  const share = createLocalShare({ host: '127.0.0.1', port: 0, handle() {}, hasKey: () => true });
  t.after(() => share.stop());

  const started = await share.start();
  assert.equal(new URL(started.url).hostname, '127.0.0.1');
  assert.deepEqual(started.urls, []);
});

import test from 'node:test';
import assert from 'node:assert/strict';
import { servingReach } from '../src/lib/serving-reach.ts';

const local = { running: true, baseUrl: 'http://127.0.0.1:8080/v1', access: { otherDevices: false } };
const network = { otherDevices: true };
const sharing = { active: true, url: 'http://192.168.1.30:8792/v1' };

test('only a running, loopback-only API is presented as local', () => {
  for (const host of ['127.0.0.1', 'localhost', '[::1]']) {
    assert.equal(servingReach({ ...local, baseUrl: 'http://' + host + ':8080/v1' }).label, 'Only this computer');
  }
  assert.equal(servingReach({ ...local, running: false }).label, 'API stopped');
  for (const state of [
    { access: network }, // non-loopback bind with no IP available on this machine
    { localUrl: 'http://0.0.0.0:8080/v1' },
    { baseUrl: 'http://192.168.1.20:8080/v1' },
    { sharing },
    { tunnel: { status: 'idle', external: { own: [101] } } },
  ]) {
    const reach = servingReach({ ...local, ...state });
    assert.equal(reach.label, 'Other devices can connect');
    assert.equal(reach.external, true);
  }
});

test('connection state reflects tunnel transitions without obscuring simultaneous LAN access', () => {
  for (const [status, label] of [['starting', 'Connecting to Cloudflare…'], ['connected', 'Other devices can connect'], ['stopping', 'Stopping the tunnel…']]) {
    const active = { ...local, access: network, tunnel: { status } };
    assert.deepEqual(servingReach(active), { label, external: true, tunnelActive: true });
    assert.equal(servingReach({ ...active, sharing }).label, 'Other devices can connect');
    assert.equal(servingReach({ ...active, localUrl: sharing.url }).label, 'Other devices can connect');
  }
  for (const status of ['error', 'idle']) {
    const reach = servingReach({ ...local, tunnel: { status } });
    assert.equal(reach.label, 'Only this computer');
    assert.equal(reach.tunnelActive, false);
  }
});

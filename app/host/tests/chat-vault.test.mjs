import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createChatVault, deriveKey, openJson, sealJson } from '../server/chat-vault.mjs';

test('sealJson and openJson round-trip AES-256-GCM and reject tampered ciphertext/tag', () => {
  const key = deriveKey('1234', Buffer.from('0123456789abcdef'));
  const wrongKey = deriveKey('9999', Buffer.from('0123456789abcdef'));
  const env = sealJson({ secret: 'hello world' }, key);
  assert.equal(env.alg, 'aes-256-gcm');
  assert.deepEqual(openJson(env, key), { secret: 'hello world' });
  assert.throws(() => openJson(env, wrongKey), err => err.status === 401);

  const tampered = { ...env, tag: Buffer.alloc(16, 1).toString('base64') };
  assert.throws(() => openJson(tampered, key), err => err.status === 401);
});

test('chatVault encrypts private chats, enforces idle lock, and rekeys on PIN change', () => {
  const dataDir = mkdtempSync(join(tmpdir(), 'strata-vault-test-'));
  let clock = 1_000_000;
  try {
    const vault = createChatVault({ dataDir, now: () => clock });
    assert.equal(vault.status().enabled, false);
    assert.equal(vault.status().unlocked, false);

    vault.enable('4242', { autoLockMin: 5, maxFailedAttempts: 0 });
    assert.equal(vault.status().enabled, true);
    assert.equal(vault.status().unlocked, true);

    vault.savePrivateChat('chat-secret', { messages: [{ role: 'user', text: 'top secret phrase' }] });
    const rawOnDisk = readFileSync(join(dataDir, 'chats', 'vault', 'chat-secret.vault.json'), 'utf8');
    assert.doesNotMatch(rawOnDisk, /top secret phrase/);
    assert.deepEqual(vault.listPrivateChats(), ['chat-secret']);
    assert.deepEqual(vault.loadPrivateChat('chat-secret'), { messages: [{ role: 'user', text: 'top secret phrase' }] });

    // Idle lock triggers after 5 minutes.
    clock += 5 * 60_000 + 1;
    assert.equal(vault.status().unlocked, false);
    assert.throws(() => vault.loadPrivateChat('chat-secret'), err => err.status === 423);

    // Unlock with wrong PIN fails cleanly without wiping (maxFailedAttempts=0).
    const bad = vault.unlock('0000');
    assert.equal(bad.ok, false);
    assert.equal(bad.wiped, false);

    // Unlock with correct PIN, rekey, verify old PIN fails and data stays intact.
    assert.equal(vault.unlock('4242').ok, true);
    const rekey = vault.changePin('4242', '8888');
    assert.equal(rekey.ok, true);
    assert.equal(rekey.reencryptedCount, 1);

    vault.lock();
    assert.equal(vault.unlock('4242').ok, false);
    assert.equal(vault.unlock('8888').ok, true);
    assert.deepEqual(vault.loadPrivateChat('chat-secret'), { messages: [{ role: 'user', text: 'top secret phrase' }] });

    // Disable with correct PIN removes vault header.
    assert.equal(vault.disable('8888').ok, true);
    assert.equal(vault.status().enabled, false);
  } finally {
    rmSync(dataDir, { recursive: true, force: true });
  }
});

test('chatVault opt-in panic wipe deletes encrypted vault after maxFailedAttempts', () => {
  const dataDir = mkdtempSync(join(tmpdir(), 'strata-vault-wipe-'));
  try {
    const vault = createChatVault({ dataDir });
    vault.enable('7777', { autoLockMin: 15, maxFailedAttempts: 3 });
    vault.savePrivateChat('private-1', { text: 'sensitive' });
    vault.lock();

    const r1 = vault.unlock('1111');
    assert.equal(r1.ok, false);
    assert.equal(r1.wiped, false);
    assert.equal(r1.remainingAttempts, 2);

    const r2 = vault.unlock('2222');
    assert.equal(r2.remainingAttempts, 1);

    const r3 = vault.unlock('3333');
    assert.equal(r3.ok, false);
    assert.equal(r3.wiped, true);
    assert.equal(vault.status().enabled, false);
    assert.equal(existsSync(join(dataDir, 'chats', 'vault')), false);
  } finally {
    rmSync(dataDir, { recursive: true, force: true });
  }
});

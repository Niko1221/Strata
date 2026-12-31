/**
 * Cleanroom MIT opt-in AES-256-GCM + scrypt private chat vault.
 *
 * Uses only Node built-in `node:crypto` — zero external dependencies.
 * Never enabled by default; existing plaintext/SQLite chats stay untouched.
 * Keys live strictly in memory and are zeroed on lock or shutdown.
 */
import { createCipheriv, createDecipheriv, randomBytes, scryptSync } from 'node:crypto';
import {
  existsSync,
  mkdirSync,
  readdirSync,
  readFileSync,
  renameSync,
  rmSync,
  unlinkSync,
  writeFileSync,
} from 'node:fs';
import { dirname, join, resolve, sep } from 'node:path';

export const VAULT_VERSION = 1;
export const SCRYPT_PARAMS = Object.freeze({ N: 16384, r: 8, p: 1 });
export const KEY_BYTES = 32;
export const SALT_BYTES = 16;
export const IV_BYTES = 12;
export const AUTO_LOCK_CHOICES = Object.freeze([0, 5, 15, 60]);
export const SAFE_CHAT_ID_RE = /^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$/;
const VERIFIER_TEXT = 'strata-vault-v1';

function httpError(message, status) {
  return Object.assign(new Error(message), { status });
}

function writeAtomic(targetPath, text) {
  const dir = dirname(targetPath);
  mkdirSync(dir, { recursive: true });
  const tmpPath = join(dir, `.strata-vault-${process.pid}-${Date.now()}-${Math.random().toString(16).slice(2)}.tmp`);
  try {
    writeFileSync(tmpPath, text, { encoding: 'utf8', mode: 0o600 });
    renameSync(tmpPath, targetPath);
  } catch (err) {
    try { unlinkSync(tmpPath); } catch { /* ignore */ }
    if (err?.code === 'EXDEV') {
      writeFileSync(targetPath, text, { encoding: 'utf8', mode: 0o600 });
      return;
    }
    throw err;
  }
}

function validatePin(pin, label = 'PIN') {
  if (typeof pin !== 'string' || pin.length < 4 || pin.length > 128) {
    throw httpError(`${label} must be 4–128 characters.`, 400);
  }
  return pin;
}

/**
 * Derive a 256-bit key from a user PIN and random salt via scrypt.
 */
export function deriveKey(pin, saltBuf) {
  return scryptSync(String(pin), saltBuf, KEY_BYTES, SCRYPT_PARAMS);
}

/**
 * Encrypt a JSON-serializable object using AES-256-GCM with a fresh 12-byte IV.
 */
export function sealJson(obj, keyBuf) {
  const iv = randomBytes(IV_BYTES);
  const cipher = createCipheriv('aes-256-gcm', keyBuf, iv);
  const plaintext = Buffer.from(JSON.stringify(obj), 'utf8');
  const ct = Buffer.concat([cipher.update(plaintext), cipher.final()]);
  const tag = cipher.getAuthTag();
  return {
    v: VAULT_VERSION,
    alg: 'aes-256-gcm',
    kdf: 'scrypt',
    iv: iv.toString('base64'),
    tag: tag.toString('base64'),
    ciphertext: ct.toString('base64'),
  };
}

/**
 * Decrypt and authenticate an AES-256-GCM JSON envelope.
 * Throws status 401 if the key is wrong or ciphertext/tag/IV were tampered with.
 */
export function openJson(envelope, keyBuf) {
  if (
    !envelope ||
    envelope.v !== VAULT_VERSION ||
    envelope.alg !== 'aes-256-gcm' ||
    typeof envelope.iv !== 'string' ||
    typeof envelope.tag !== 'string' ||
    typeof envelope.ciphertext !== 'string'
  ) {
    throw httpError('Invalid vault envelope.', 401);
  }
  try {
    const iv = Buffer.from(envelope.iv, 'base64');
    const tag = Buffer.from(envelope.tag, 'base64');
    const ct = Buffer.from(envelope.ciphertext, 'base64');
    if (iv.length !== IV_BYTES || tag.length !== 16) {
      throw new Error('bad lengths');
    }
    const decipher = createDecipheriv('aes-256-gcm', keyBuf, iv);
    decipher.setAuthTag(tag);
    const plain = Buffer.concat([decipher.update(ct), decipher.final()]).toString('utf8');
    return JSON.parse(plain);
  } catch {
    throw httpError('Wrong PIN or damaged encrypted data.', 401);
  }
}

export function createChatVault({ dataDir, chatsDir = join(dataDir, 'chats'), now = Date.now }) {
  const vaultFile = join(dataDir, 'vault.json');
  const vaultChatsDir = join(chatsDir, 'vault');

  let state = null;
  let keyBuf = null;
  let lockedAt = null;
  let lastActivityAt = null;

  const readState = () => {
    if (!existsSync(vaultFile)) return null;
    try {
      const parsed = JSON.parse(readFileSync(vaultFile, 'utf8'));
      if (parsed && parsed.v === VAULT_VERSION && parsed.enabled === true && parsed.salt && parsed.verifier) {
        return parsed;
      }
    } catch {
      // Treat corrupt/unreadable file as absent rather than silently overwriting.
    }
    return null;
  };
  state = readState();

  const saveState = () => {
    if (!state) return;
    writeAtomic(vaultFile, JSON.stringify(state, null, 2));
  };

  const zeroKey = () => {
    if (keyBuf) {
      keyBuf.fill(0);
      keyBuf = null;
    }
  };

  const checkIdleLock = () => {
    if (!keyBuf || !state) return;
    const autoLockMin = Number(state.autoLockMin ?? 15);
    if (autoLockMin > 0 && lastActivityAt !== null && now() - lastActivityAt >= autoLockMin * 60_000) {
      zeroKey();
      lockedAt = now();
    }
  };

  const status = () => {
    checkIdleLock();
    return {
      enabled: Boolean(state?.enabled),
      unlocked: Boolean(keyBuf),
      autoLockMin: state?.autoLockMin ?? 15,
      maxFailedAttempts: state?.maxFailedAttempts ?? 0,
      failedAttempts: state?.failedAttempts ?? 0,
      lockedAt,
      lastActivityAt,
    };
  };

  const requireUnlocked = () => {
    checkIdleLock();
    if (!state?.enabled || !keyBuf) {
      throw httpError('Private chat vault is locked.', 423);
    }
    lastActivityAt = now();
  };

  const chatPathFor = (chatId) => {
    if (typeof chatId !== 'string' || !SAFE_CHAT_ID_RE.test(chatId)) {
      throw httpError('Invalid private chat id.', 400);
    }
    const base = resolve(vaultChatsDir);
    const full = resolve(join(vaultChatsDir, `${chatId}.vault.json`));
    const ok = process.platform === 'win32'
      ? full.toLowerCase().startsWith((base.endsWith(sep) ? base : base + sep).toLowerCase())
      : full.startsWith(base.endsWith(sep) ? base : base + sep);
    if (!ok) throw httpError('Invalid private chat path.', 400);
    return full;
  };

  const verifyPinKey = (pin) => {
    if (!state?.enabled) throw httpError('Private chat vault is not enabled.', 400);
    const salt = Buffer.from(state.salt, 'base64');
    const candidate = deriveKey(pin, salt);
    try {
      const check = openJson(state.verifier, candidate);
      if (check?.check !== VERIFIER_TEXT) throw httpError('Wrong PIN.', 401);
      return candidate;
    } catch {
      candidate.fill(0);
      return null;
    }
  };

  const enable = (pin, { autoLockMin = 15, maxFailedAttempts = 0 } = {}) => {
    validatePin(pin);
    if (state?.enabled) {
      throw httpError('Private chat vault is already enabled.', 409);
    }
    const lockMin = Number(autoLockMin);
    if (!AUTO_LOCK_CHOICES.includes(lockMin)) {
      throw httpError('Choose a valid auto-lock timeout.', 400);
    }
    const maxFails = Number(maxFailedAttempts);
    if (!Number.isInteger(maxFails) || (maxFails !== 0 && (maxFails < 3 || maxFails > 20))) {
      throw httpError('Max failed attempts must be 0 (off) or between 3 and 20.', 400);
    }

    const salt = randomBytes(SALT_BYTES);
    const nextKey = deriveKey(pin, salt);
    state = {
      v: VAULT_VERSION,
      enabled: true,
      salt: salt.toString('base64'),
      verifier: sealJson({ check: VERIFIER_TEXT }, nextKey),
      autoLockMin: lockMin,
      maxFailedAttempts: maxFails,
      failedAttempts: 0,
      createdAt: now(),
    };
    saveState();
    zeroKey();
    keyBuf = nextKey;
    lockedAt = null;
    lastActivityAt = now();
    return status();
  };

  const unlock = (pin) => {
    if (!state?.enabled) throw httpError('Private chat vault is not enabled.', 400);
    const candidate = verifyPinKey(String(pin ?? ''));
    if (candidate) {
      zeroKey();
      keyBuf = candidate;
      state.failedAttempts = 0;
      saveState();
      lockedAt = null;
      lastActivityAt = now();
      return { ok: true, ...status() };
    }

    state.failedAttempts = Number(state.failedAttempts ?? 0) + 1;
    const maxFails = Number(state.maxFailedAttempts ?? 0);
    if (maxFails > 0 && state.failedAttempts >= maxFails) {
      // Opt-in panic wipe: remove encrypted vault files and header.
      if (existsSync(vaultChatsDir)) {
        rmSync(vaultChatsDir, { recursive: true, force: true });
      }
      try { unlinkSync(vaultFile); } catch { /* ignore */ }
      state = null;
      zeroKey();
      lockedAt = null;
      lastActivityAt = null;
      return { ok: false, wiped: true, ...status() };
    }

    saveState();
    const remainingAttempts = maxFails > 0 ? Math.max(0, maxFails - state.failedAttempts) : null;
    return { ok: false, wiped: false, remainingAttempts, ...status() };
  };

  const lock = () => {
    zeroKey();
    lockedAt = now();
    return status();
  };

  const changePin = (oldPin, newPin) => {
    validatePin(newPin, 'New PIN');
    if (!state?.enabled) throw httpError('Private chat vault is not enabled.', 400);
    const oldKey = verifyPinKey(String(oldPin ?? ''));
    if (!oldKey) throw httpError('Current PIN is incorrect.', 401);

    const newSalt = randomBytes(SALT_BYTES);
    const newKey = deriveKey(newPin, newSalt);
    let reencryptedCount = 0;
    try {
      if (existsSync(vaultChatsDir)) {
        const files = readdirSync(vaultChatsDir).filter(f => f.endsWith('.vault.json'));
        const decrypted = [];
        for (const f of files) {
          const full = join(vaultChatsDir, f);
          const env = JSON.parse(readFileSync(full, 'utf8'));
          decrypted.push([full, openJson(env, oldKey)]);
        }
        for (const [full, payload] of decrypted) {
          writeAtomic(full, JSON.stringify(sealJson(payload, newKey)));
          reencryptedCount++;
        }
      }
      state = {
        ...state,
        salt: newSalt.toString('base64'),
        verifier: sealJson({ check: VERIFIER_TEXT }, newKey),
        failedAttempts: 0,
      };
      saveState();
      zeroKey();
      keyBuf = newKey;
      lockedAt = null;
      lastActivityAt = now();
      return { ok: true, reencryptedCount, ...status() };
    } catch (err) {
      newKey.fill(0);
      throw err;
    } finally {
      oldKey.fill(0);
    }
  };

  const disable = (pin) => {
    if (!state?.enabled) throw httpError('Private chat vault is not enabled.', 400);
    const checkKey = verifyPinKey(String(pin ?? ''));
    if (!checkKey) throw httpError('PIN is incorrect.', 401);
    checkKey.fill(0);
    try { unlinkSync(vaultFile); } catch { /* ignore */ }
    state = null;
    zeroKey();
    lockedAt = null;
    lastActivityAt = null;
    return { ok: true, ...status() };
  };

  const savePrivateChat = (chatId, payload) => {
    requireUnlocked();
    const target = chatPathFor(chatId);
    writeAtomic(target, JSON.stringify(sealJson(payload, keyBuf)));
    return { ok: true, chatId };
  };

  const loadPrivateChat = (chatId) => {
    requireUnlocked();
    const target = chatPathFor(chatId);
    if (!existsSync(target)) throw httpError(`Private chat "${chatId}" was not found.`, 404);
    const env = JSON.parse(readFileSync(target, 'utf8'));
    return openJson(env, keyBuf);
  };

  const listPrivateChats = () => {
    requireUnlocked();
    if (!existsSync(vaultChatsDir)) return [];
    return readdirSync(vaultChatsDir)
      .filter(f => f.endsWith('.vault.json'))
      .map(f => f.slice(0, -'.vault.json'.length))
      .filter(id => SAFE_CHAT_ID_RE.test(id))
      .sort();
  };

  return {
    status,
    enable,
    unlock,
    lock,
    changePin,
    disable,
    savePrivateChat,
    loadPrivateChat,
    listPrivateChats,
  };
}

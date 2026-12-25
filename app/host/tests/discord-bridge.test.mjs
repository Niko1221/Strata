import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, mkdirSync, mkdtempSync, readdirSync, rmSync, statSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import {
  DiscordBridge,
  loadDiscordConfig,
  mergeDiscordConfig,
  saveDiscordConfig,
} from '../server/discord-bridge.mjs';

const USER = '123456789012345678';
const OTHER_USER = '234567890123456789';
const TOKEN = 'discord-token-1234567890';
const WEBHOOK = 'https://discord.com/api/webhooks/123456789012345678/private-secret';

const scratch = () => mkdtempSync(join(tmpdir(), 'strata-discord-'));
const fixture = () => ({
  enabled: true,
  botToken: TOKEN,
  applicationId: '123456789012345678',
  guildId: '234567890123456789',
  accessMode: 'allowlist',
  allowedUsers: [USER],
  webhookUrl: WEBHOOK,
  systemPrompt: 'Discord isolated prompt',
});
const makeBridge = (dir, config = fixture(), chat = async () => 'reply', audits = []) => {
  const bridge = new DiscordBridge(
    {
      chat,
      logAudit: (action, detail) => audits.push({ action, detail }),
      workspaceDir: join(dir, 'discord-workspace'),
    },
    join(dir, 'discord.config.json'),
    config
  );
  return bridge;
};

test('Discord credentials stay private, atomic, and absent from public state and audit logs', () => {
  const dir = scratch();
  try {
    const configFile = join(dir, 'discord.config.json');
    const cfg = fixture();
    saveDiscordConfig(configFile, cfg);
    assert.deepEqual(loadDiscordConfig(configFile), cfg);
    if (process.platform !== 'win32') {
      assert.equal(statSync(configFile).mode & 0o777, 0o600);
    }
    assert.deepEqual(readdirSync(dir), ['discord.config.json'], 'no temporary file remains');

    const audits = [];
    const bridge = makeBridge(dir, cfg, async () => 'reply', audits);
    bridge.lastError = `failure ${TOKEN} ${WEBHOOK}`;
    bridge.audit('discord.test', `credentials ${TOKEN} ${WEBHOOK}`);
    assert.equal(audits.length, 1);
    assert.ok(!audits[0].detail.includes(TOKEN));
    assert.ok(!audits[0].detail.includes(WEBHOOK));

    const state = bridge.getPublicState();
    const serialized = JSON.stringify(state);
    assert.ok(!serialized.includes(TOKEN));
    assert.ok(!serialized.includes(WEBHOOK));
    assert.equal(state.config.webhookUrl, undefined);
    assert.equal(state.config.botToken, undefined);
    assert.equal(state.config.webhookConfigured, true);
    assert.equal(state.config.webhookUrlMasked, '••••••••');
    assert.ok(!state.status.lastError.includes(TOKEN));
    assert.ok(!state.status.lastError.includes(WEBHOOK));
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('a masked webhook keeps its saved value, while replacement and explicit clearing work', () => {
  const cfg = fixture();
  assert.equal(mergeDiscordConfig(cfg, { webhookUrl: '••••••••' }).webhookUrl, WEBHOOK);
  assert.equal(mergeDiscordConfig(cfg, { botToken: '••••••••' }).botToken, TOKEN);

  const replacement = 'https://discord.com/api/webhooks/999999999999999999/replacement';
  assert.equal(mergeDiscordConfig(cfg, { webhookUrl: replacement }).webhookUrl, replacement);
  assert.equal(mergeDiscordConfig(cfg, { webhookUrl: '' }).webhookUrl, '');
  assert.equal(mergeDiscordConfig(cfg, { webhookUrl: 'https://example.com/not-discord' }).webhookUrl, '');
});

test('the allowlist and the narrow statistics response preserve access controls without exposing user data', () => {
  const dir = scratch();
  try {
    const bridge = makeBridge(dir);
    assert.equal(bridge.isUserAllowed(USER), true);
    assert.equal(bridge.isUserAllowed(OTHER_USER), false);
    bridge.config.accessMode = 'open';
    assert.equal(bridge.isUserAllowed(OTHER_USER), true);

    bridge.noteUsage(10, 25, 800);
    const stats = bridge.getStats();
    assert.equal(stats.stats.tokensIn, 10);
    assert.equal(stats.stats.tokensOut, 25);
    assert.equal(stats.stats.lastReplyMs, 800);
    assert.deepEqual(Object.keys(stats).sort(), ['activeConversations', 'connected', 'running', 'stats']);
    assert.ok(!JSON.stringify(stats).includes(USER));
    assert.ok(!JSON.stringify(stats).includes(TOKEN));
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('Discord history survives a restart and reset removes both memory and disk', async () => {
  const dir = scratch();
  try {
    let replies = 0;
    const chat = async () => `reply ${++replies}`;
    const first = makeBridge(dir, fixture(), chat);
    await first.askStrata(USER, 'first question');
    const historyFile = join(dir, 'discord-workspace', 'history', `${USER}.json`);
    assert.ok(existsSync(historyFile));
    if (process.platform !== 'win32') {
      assert.equal(statSync(historyFile).mode & 0o777, 0o600);
      assert.equal(statSync(join(dir, 'discord-workspace', 'history')).mode & 0o777, 0o700);
    }

    const second = makeBridge(dir, fixture(), chat);
    assert.equal(second.histories.get(USER).messages.length, 2);
    await second.askStrata(USER, 'second question');
    assert.equal(second.histories.get(USER).messages.length, 4);

    second.resetHistory(USER);
    assert.equal(second.histories.has(USER), false);
    assert.ok(!existsSync(historyFile));
    const afterRestart = makeBridge(dir, fixture(), chat);
    assert.equal(afterRestart.histories.has(USER), false);
    assert.deepEqual(readdirSync(join(dir, 'discord-workspace', 'history')), []);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('a refused history deletion keeps the in-memory conversation retryable', async () => {
  const dir = scratch();
  try {
    const bridge = makeBridge(dir);
    await bridge.askStrata(USER, 'question');
    const historyFile = join(dir, 'discord-workspace', 'history', `${USER}.json`);
    rmSync(historyFile);
    mkdirSync(historyFile); // unlink fails: a directory cannot be removed as a file
    assert.equal(bridge.resetHistory(USER), false);
    assert.equal(bridge.histories.has(USER), true);
    rmSync(historyFile, { recursive: true });
    assert.equal(bridge.resetHistory(USER), true);
    assert.equal(bridge.histories.has(USER), false);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('a replaced socket close does not kill the new heartbeat or schedule a ghost reconnect', () => {
  const dir = scratch();
  const bridge = makeBridge(dir);
  try {
    bridge.running = true;
    bridge.stopping = false;
    // Socket A est en place avec son heartbeat ; connect() le remplace par B.
    const socketA = { close() {} };
    const socketB = { close() {} };
    bridge.ws = socketA;
    bridge.currentWs = socketA;
    bridge.connected = true;
    bridge.heartbeatTimer = setInterval(() => {}, 60_000);
    // Remplacement : A est fermé, B devient le socket courant.
    bridge.ws = socketB;
    bridge.currentWs = socketB;
    bridge.connected = true;
    // Le close tardif de A ne doit rien toucher.
    bridge.handleSocketClose(socketA, 1000);
    assert.equal(bridge.currentWs, socketB, 'the new socket stays current');
    assert.ok(bridge.heartbeatTimer, 'the new heartbeat survives a stale close');
    assert.equal(bridge.reconnectTimer, null, 'no ghost reconnect from a stale close');
    assert.equal(bridge.connected, true);
    // Le close réel de B (code réseau) déclenche bien une reconnexion.
    bridge.handleSocketClose(socketB, 1006);
    assert.equal(bridge.currentWs, null);
    assert.ok(bridge.reconnectTimer, 'the live socket close schedules a reconnect');
    assert.equal(bridge.connected, false);
    // Un close fatal sur le socket courant arrête le pont.
    bridge.running = true;
    bridge.currentWs = socketB;
    bridge.handleSocketClose(socketB, 4004);
    assert.equal(bridge.running, false);
  } finally {
    bridge.stop();
    rmSync(dir, { recursive: true, force: true });
  }
});

test('the connect guard stops the bridge after more than 15 connections in 10 minutes', () => {
  const dir = scratch();
  const bridge = makeBridge(dir);
  try {
    bridge.running = true;
    bridge.stopping = false;
    const now = Date.now();
    // 15 tentatives récentes : la 16e doit déclencher l'arrêt.
    bridge.connectTimestamps = Array.from({ length: 15 }, () => now);
    const ws = { close() {} };
    bridge.ws = ws;
    bridge.currentWs = ws;
    void bridge.connect();
    assert.equal(bridge.running, false);
    assert.equal(bridge.stopping, true);
    assert.equal(bridge.ws, null);
    assert.match(bridge.lastError, /Tempête de connexions/);
    // Des tentatives vieilles de plus de 10 minutes ne comptent plus.
    bridge.connectTimestamps = Array.from({ length: 15 }, () => now - 601_000);
    assert.equal(bridge.noteConnectAttempt(), 1);
  } finally {
    bridge.stop();
    rmSync(dir, { recursive: true, force: true });
  }
});

test('a duplicate MESSAGE_CREATE from two sockets is answered only once', async () => {
  const dir = scratch();
  const chat = async () => 'réponse';
  const bridge = makeBridge(dir, fixture(), chat);
  const sent = [];
  bridge.sendPrivateOrChannel = async (_channel, _user, content) => sent.push(content);
  const message = {
    id: '345678901234567890',
    channel_id: '456789012345678901',
    content: 'salut',
    author: { id: USER, username: 'glicky', bot: false },
  };
  await bridge.handleMessageCreate(message);
  await bridge.handleMessageCreate(message); // même message livré par deux sockets
  assert.equal(sent.length, 1, 'one question, one reply');
  assert.equal(bridge.stats.messagesReceived, 1);
  assert.equal(bridge.requestsHandled, 1);
  // Un autre message passe normalement.
  await bridge.handleMessageCreate({ ...message, id: '456789012345678902', content: 'encore' });
  assert.equal(sent.length, 2);
});

test('reconnect backoff is scheduled and stopping cancels the pending reconnect', async () => {
  const dir = scratch();
  const bridge = makeBridge(dir);
  try {
    bridge.running = true;
    bridge.stopping = false;
    bridge.backoffMs = 5;
    let reconnects = 0;
    bridge.connect = async () => { reconnects += 1; };
    bridge.scheduleReconnect('test reconnect');
    assert.ok(bridge.reconnectTimer);
    await new Promise((resolve) => setTimeout(resolve, 30));
    assert.equal(reconnects, 1);
    assert.equal(bridge.backoffMs, 10);

    bridge.scheduleReconnect('another reconnect');
    bridge.stop();
    assert.equal(bridge.reconnectTimer, null);
  } finally {
    bridge.stop();
    rmSync(dir, { recursive: true, force: true });
  }
});

// ---------------------------------------------------------------------------
// Pont Discord pour Strata (porté depuis strata-relay/server/discordBridge.ts)
//
// Bot Discord "maison" (gateway WebSocket v10, sans dépendance externe :
// uniquement le paquet `ws`). Les réponses aux commandes slash sont éphémères
// (flags 64). Les messages normaux sont répondus en DM quand possible.
//
// Deux modes d'accès :
//   - allowlist : seuls les IDs Discord autorisés peuvent discuter
//   - open       : tout membre du serveur peut discuter (réponses quand même
//                  visibles uniquement par l'auteur)
//
// Commandes slash exposées :
//   /strata ask <question>  — poser une question à Strata
//   /strata reset           — effacer l'historique de conversation du compte
//   /strata pair            — obtenir son ID Discord pour l'appairage
// ---------------------------------------------------------------------------

import fs from 'node:fs';
import { randomUUID } from 'node:crypto';
import { dirname, join } from 'node:path';
import { WebSocket } from 'ws';
import { makePrivate, makePrivateDir } from './private-file.mjs';

const DISCORD_API = 'https://discord.com/api/v10';
const DISCORD_GATEWAY = 'wss://gateway.discord.gg/?v=10&encoding=json';

// Intents : GUILDS + GUILD_MESSAGES + DIRECT_MESSAGES pour les messages normaux.
// MESSAGE_CONTENT est optionnel pour les messages de salon (intent privilégié Discord).
const MESSAGE_CONTENT_INTENT =
  process.env.DISCORD_MESSAGE_CONTENT_INTENT === 'true' ? (1 << 15) : 0;
const INTENTS = (1 << 0) | (1 << 9) | (1 << 12) | MESSAGE_CONTENT_INTENT;

const EPHEMERAL_FLAG = 1 << 6; // 64
const MAX_CONTENT_LENGTH = 2000;
const HISTORY_TTL_MS = 30 * 60 * 1000; // 30 min d'inactivité => oubli
const HISTORY_MAX_MESSAGES = 12; // 6 échanges aller/retour

/**
 * @typedef {Object} DiscordBridgeConfig
 * @property {boolean} enabled
 * @property {string} botToken
 * @property {string} applicationId
 * @property {string} guildId
 * @property {'allowlist'|'open'} accessMode
 * @property {string[]} allowedUsers
 * @property {string} webhookUrl
 * @property {string} systemPrompt
 */

/**
 * @typedef {Object} DiscordBridgeDeps
 * @property {(messages: Array<{role: string, content: string}>) => Promise<string>} chat
 *   Appel Strata : renvoie le texte de la réponse du modèle.
 * @property {(action: string, detail: string) => void} logAudit
 *   Journal d'audit local.
 */

function sanitizeId(raw) {
  const s = typeof raw === 'string' ? raw.trim() : '';
  return /^\d{17,20}$/.test(s) ? s : '';
}

function sanitizeToken(raw) {
  const s = typeof raw === 'string' ? raw.trim() : '';
  // Les tokens Discord actuels sont longs ; on accepte tout ce qui paraît
  // plausible sans jamais journaliser la valeur.
  return s.length >= 20 && !/\s/.test(s) ? s : '';
}

function sanitizeUrl(raw) {
  const s = typeof raw === 'string' ? raw.trim() : '';
  if (!s) return '';
  try {
    const u = new URL(s);
    if (u.protocol !== 'https:' || !u.hostname.endsWith('discord.com')) return '';
    if (!u.pathname.startsWith('/api/webhooks/')) return '';
    return s;
  } catch {
    return '';
  }
}

function sanitizeUsers(raw) {
  const list = Array.isArray(raw) ? raw : String(raw ?? '').split(/[,;\s]+/);
  return Array.from(
    new Set(
      list
        .map((s) => String(s ?? '').trim())
        .filter(Boolean)
        .map(sanitizeId)
        .filter(Boolean)
    )
  );
}

/** Remove Discord credentials from errors before they reach the API or audit log. */
function redactSecrets(value, cfg) {
  let text = String(value ?? '');
  for (const secret of [cfg.botToken, cfg.webhookUrl]) {
    if (secret) text = text.split(secret).join('••••••••');
  }
  return text;
}

/** Write a complete JSON file without exposing a partial write or a public file. */
function writePrivateJson(file, value, { privateDirectory = false } = {}) {
  fs.mkdirSync(dirname(file), { recursive: true, mode: 0o700 });
  if (privateDirectory) makePrivateDir(dirname(file));
  const temp = `${file}.${randomUUID()}.tmp`;
  try {
    fs.writeFileSync(temp, JSON.stringify(value, null, 2) + '\n', { encoding: 'utf8', mode: 0o600 });
    makePrivate(temp);
    fs.renameSync(temp, file);
  } catch (error) {
    try { fs.unlinkSync(temp); } catch { /* the temporary file may already be gone */ }
    throw error;
  }
}

/** Never return even a fragment of a Discord token to the browser. */
export function maskToken(token) {
  return token ? '••••••••' : '';
}

export function loadDiscordConfig(configFile, env = process.env) {
  /** @type {Partial<DiscordBridgeConfig>} */
  let fileCfg = {};
  try {
    if (fs.existsSync(configFile)) {
      fileCfg = JSON.parse(fs.readFileSync(configFile, 'utf8'));
    }
  } catch {
    /* JSON invalide : on ignore et on retombe sur l'environnement */
  }
  // Répare aussi les permissions d'un fichier créé par une ancienne version.
  try { if (fs.existsSync(configFile)) makePrivate(configFile); } catch { /* best effort at startup */ }

  const modeRaw = String(fileCfg.accessMode || env.DISCORD_ACCESS_MODE || 'allowlist')
    .trim()
    .toLowerCase();

  return {
    enabled:
      fileCfg.enabled !== undefined
        ? Boolean(fileCfg.enabled)
        : String(env.DISCORD_ENABLED || '').toLowerCase() === 'true',
    botToken: sanitizeToken(fileCfg.botToken || env.DISCORD_BOT_TOKEN),
    applicationId: sanitizeId(fileCfg.applicationId || env.DISCORD_CLIENT_ID),
    guildId: sanitizeId(fileCfg.guildId || env.DISCORD_GUILD_ID),
    accessMode: modeRaw === 'open' ? 'open' : 'allowlist',
    allowedUsers: sanitizeUsers(
      (Array.isArray(fileCfg.allowedUsers) ? fileCfg.allowedUsers.join(',') : '') ||
        env.DISCORD_ALLOWED_USERS ||
        ''
    ),
    webhookUrl: sanitizeUrl(fileCfg.webhookUrl || env.DISCORD_WEBHOOK_URL),
    systemPrompt: String(fileCfg.systemPrompt || env.DISCORD_SYSTEM_PROMPT || '')
      .slice(0, 4000)
      .trim(),
  };
}

export function saveDiscordConfig(configFile, cfg) {
  writePrivateJson(configFile, {
    enabled: cfg.enabled,
    botToken: cfg.botToken,
    applicationId: cfg.applicationId,
    guildId: cfg.guildId,
    accessMode: cfg.accessMode,
    allowedUsers: cfg.allowedUsers,
    webhookUrl: cfg.webhookUrl,
    systemPrompt: cfg.systemPrompt,
  });
}

/**
 * Fusionne un patch reçu de l'interface dans la configuration courante, avec
 * les mêmes assainissements que le chargement. Un token masqué (contenant
 * « • ») est ignoré : l'interface renvoie la configuration telle quelle sans
 * jamais connaître le token en clair une fois enregistré.
 * @param {DiscordBridgeConfig} current
 * @param {Record<string, unknown>} patch
 * @returns {DiscordBridgeConfig}
 */
export function mergeDiscordConfig(current, patch = {}) {
  const next = { ...current };
  if (patch.enabled !== undefined) next.enabled = Boolean(patch.enabled);
  if (typeof patch.botToken === 'string' && patch.botToken.trim() && !patch.botToken.includes('•')) {
    next.botToken = sanitizeToken(patch.botToken);
  }
  if (patch.applicationId !== undefined) next.applicationId = sanitizeId(patch.applicationId);
  if (patch.guildId !== undefined) next.guildId = sanitizeId(patch.guildId);
  if (patch.accessMode !== undefined) {
    next.accessMode = String(patch.accessMode).trim().toLowerCase() === 'open' ? 'open' : 'allowlist';
  }
  if (patch.allowedUsers !== undefined) next.allowedUsers = sanitizeUsers(patch.allowedUsers);
  if (patch.webhookUrl !== undefined) {
    const value = String(patch.webhookUrl).trim();
    // The settings dialog sends a masked placeholder to keep the saved URL.
    if (!value.includes('•')) next.webhookUrl = sanitizeUrl(value);
  }
  if (typeof patch.systemPrompt === 'string') next.systemPrompt = patch.systemPrompt.slice(0, 4000).trim();
  return next;
}

// ---------------------------------------------------------------------------
// Petit helper REST (fetch natif)
// ---------------------------------------------------------------------------

async function discordRest(method, urlPath, token, body) {
  try {
    const headers = {
      'Content-Type': 'application/json',
      'User-Agent': 'DiscordBot (strata, 1.0.0)',
    };
    // Les endpoints /webhooks/{app}/{interactionToken} s'authentifient via
    // l'URL : aucun en-tête Authorization n'est envoyé dans ce cas.
    if (token) headers.Authorization = `Bot ${token}`;
    const res = await fetch(`${DISCORD_API}${urlPath}`, {
      method,
      headers,
      body: body !== undefined ? JSON.stringify(body) : undefined,
      signal: AbortSignal.timeout(15_000),
    });
    const text = await res.text().catch(() => '');
    let json = null;
    try {
      json = text ? JSON.parse(text) : null;
    } catch {
      json = null;
    }
    return { ok: res.ok, status: res.status, json };
  } catch (err) {
    return {
      ok: false,
      status: 0,
      json: { message: err instanceof Error ? err.message : 'Erreur réseau' },
    };
  }
}

function splitContent(content) {
  const chunks = [];
  let rest = content;
  while (rest.length > MAX_CONTENT_LENGTH) {
    // Couper sur une limite propre si possible (saut de ligne / espace).
    let cut = MAX_CONTENT_LENGTH;
    const nl = rest.lastIndexOf('\n', MAX_CONTENT_LENGTH);
    if (nl > MAX_CONTENT_LENGTH * 0.5) cut = nl;
    chunks.push(rest.slice(0, cut));
    rest = rest.slice(cut).trimStart();
  }
  if (rest) chunks.push(rest);
  return chunks.length ? chunks : ['(réponse vide)'];
}

// ---------------------------------------------------------------------------
// Le pont lui-même
// ---------------------------------------------------------------------------

export class DiscordBridge {
  /** @type {DiscordBridgeDeps} */
  deps;
  /** @type {string} */
  configFile;
  /** @type {DiscordBridgeConfig} */
  config;

  ws = null;
  /** Le socket que connect() vient de créer : son « close » tardif ne doit rien déclencher. */
  currentWs = null;
  heartbeatTimer = null;
  reconnectTimer = null;
  seq = null;
  backoffMs = 3000;
  stopping = false;
  /** Horodatages des connexions récentes, pour le garde-fou anti-tempête. */
  connectTimestamps = [];
  /** IDs des messages déjà traités, pour survivre aux doubles sockets
   *  (Deux connexions gateway ouvertes en même temps reçoivent toutes deux le
   *  même MESSAGE_CREATE, et chacune répondait : réponses en double ou triple). */
  processedMessages = new Map();

  running = false;
  connected = false;
  botUsername = null;
  commandsRegistered = false;
  lastError = null;
  lastConnectedAt = null;
  requestsHandled = 0;
  // Compteurs d'activité depuis le démarrage de l'hôte, affichés dans le Monitor.
  stats = {
    messagesReceived: 0,
    repliesSent: 0,
    errors: 0,
    tokensIn: 0,
    tokensOut: 0,
    startedAt: null,
    lastMessageAt: null,
    lastReplyMs: null,
  };
  // Espace de travail isolé des conversations Discord (historique sur disque,
  // séparé des chats principaux de Strata).
  workspaceDir = null;

  histories = new Map();
  botUserId = null;

  /** @param {DiscordBridgeDeps} deps @param {string} configFile @param {DiscordBridgeConfig} config */
  constructor(deps, configFile, config) {
    this.deps = deps;
    this.configFile = configFile;
    this.config = config;
    this.usernameCache = new Map();
    this.workspaceDir = deps.workspaceDir ?? null;
    this.loadHistories();
  }

  getConfig() {
    return { ...this.config };
  }

  /** Résout un ID Discord en pseudo lisible (nom affiché, sinon identifiant). Mis en cache ;
   *  renvoie null si Discord est injoignable ou l'ID invalide — l'interface affiche alors l'ID seul. */
  async lookupUsername(userId) {
    const id = String(userId ?? '').trim();
    if (!/^\d{5,25}$/.test(id)) return null;
    if (this.usernameCache.has(id)) return this.usernameCache.get(id);
    if (!this.config.botToken) return null;
    const res = await discordRest('GET', `/users/${id}`, this.config.botToken);
    const name = res.ok && res.json ? (res.json.global_name || res.json.username || null) : null;
    if (name) this.usernameCache.set(id, name);
    return name;
  }

  updateConfig(next) {
    // Do not change the running configuration if the private file cannot be saved.
    saveDiscordConfig(this.configFile, next);
    this.config = next;
  }

  audit(action, detail) {
    this.deps.logAudit(action, redactSecrets(detail, this.config));
  }

  getStatus() {
    this.pruneHistories();
    return {
      running: this.running,
      connected: this.connected,
      botUsername: this.botUsername,
      applicationId: this.config.applicationId,
      guildId: this.config.guildId,
      accessMode: this.config.accessMode,
      allowedUsers: this.config.allowedUsers,
      webhookConfigured: Boolean(this.config.webhookUrl),
      systemPromptSet: Boolean(this.config.systemPrompt),
      commandsRegistered: this.commandsRegistered,
      lastError: this.lastError == null ? null : redactSecrets(this.lastError, this.config),
      lastConnectedAt: this.lastConnectedAt,
      requestsHandled: this.requestsHandled,
      activeConversations: this.histories.size,
      stats: { ...this.stats },
    };
  }

  /** The only Discord configuration shape exposed to the UI. */
  getPublicState() {
    const cfg = this.config;
    return {
      status: this.getStatus(),
      config: {
        enabled: cfg.enabled,
        botTokenSet: Boolean(cfg.botToken),
        botTokenMasked: maskToken(cfg.botToken),
        applicationId: cfg.applicationId,
        guildId: cfg.guildId,
        accessMode: cfg.accessMode,
        allowedUsers: cfg.allowedUsers,
        webhookConfigured: Boolean(cfg.webhookUrl),
        webhookUrlMasked: cfg.webhookUrl ? '••••••••' : '',
        systemPrompt: cfg.systemPrompt,
      },
    };
  }

  /** A deliberately narrow response: no user list, IDs, prompts or credentials. */
  getStats() {
    this.pruneHistories();
    return {
      running: this.running,
      connected: this.connected,
      activeConversations: this.histories.size,
      stats: { ...this.stats },
    };
  }

  // -- Cycle de vie ---------------------------------------------------------

  start() {
    if (this.running) return { started: true };
    if (!this.config.enabled) return { started: false, error: 'Pont désactivé.' };
    if (!this.config.botToken) return { started: false, error: 'Token du bot manquant.' };
    if (!this.config.applicationId) {
      return { started: false, error: 'ID de application (Client ID) manquant.' };
    }
    this.stopping = false;
    this.running = true;
    this.backoffMs = 3000;
    this.lastError = null;
    this.connectTimestamps = [];
    this.stats.startedAt = Date.now();
    void this.connect();
    return { started: true };
  }

  stop() {
    this.stopping = true;
    this.running = false;
    this.clearTimers();
    this.connected = false;
    const ws = this.ws;
    this.ws = null;
    this.currentWs = null;
    if (ws) {
      try {
        ws.close(1000, 'Arrêt');
      } catch {
        /* ignore */
      }
    }
  }

  clearTimers() {
    if (this.heartbeatTimer) {
      clearInterval(this.heartbeatTimer);
      this.heartbeatTimer = null;
    }
    if (this.reconnectTimer) {
      clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
  }

  /** Garde-fou : plus de 15 connexions en 10 minutes = tempête de reconnexion
   *  (souvent deux instances avec le même token qui s'invalident mutuellement,
   *  ou un close fantôme). On s'arrête et on alerte au lieu de faire bannir le
   *  token par Discord, qui le réinitialise après 1000 connexions. */
  noteConnectAttempt() {
    const now = Date.now();
    this.connectTimestamps = this.connectTimestamps.filter((t) => now - t < 600_000);
    this.connectTimestamps.push(now);
    return this.connectTimestamps.length;
  }

  scheduleReconnect(reason) {
    if (!this.running || this.stopping) return;
    if (this.reconnectTimer) return;
    const delay = this.backoffMs;
    this.backoffMs = Math.min(this.backoffMs * 2, 60_000);
    this.reconnectTimer = setTimeout(() => {
      this.reconnectTimer = null;
      void this.connect();
    }, delay);
    if (!this.lastError || !this.lastError.includes(reason)) {
      this.lastError = reason;
    }
  }

  async connect() {
    if (!this.running || this.stopping) return;
    const attempts = this.noteConnectAttempt();
    if (attempts > 15) {
      this.stopping = true;
      this.running = false;
      this.connected = false;
      this.clearTimers();
      const ws = this.ws;
      this.ws = null;
      this.currentWs = null;
      if (ws) {
        try {
          ws.close(1000, 'Tempête de connexions');
        } catch {
          /* ignore */
        }
      }
      this.lastError =
        'Tempête de connexions : plus de 15 connexions en 10 minutes. ' +
        "Arrêt du pont pour protéger le token (deux instances Discord avec le même token ?).";
      this.audit('discord.connect_storm', this.lastError);
      void this.notifyWebhook('⚠️ Strata : pont Discord arrêté après plus de 15 connexions en 10 minutes (probable double instance avec le même token).');
      return;
    }
    if (this.ws) {
      const old = this.ws;
      this.ws = null;
      // L'ancien socket va émettre son « close » : on le sait déjà, son handler
      // ne doit ni tuer le heartbeat du nouveau socket ni planifier une
      // reconnexion (sinon chaque reconnexion en déclenche une autre, et Discord
      // finit par réinitialiser le token après 1000 connexions).
      this.currentWs = null;
      try {
        old.close(1000, 'Reconnexion');
      } catch {
        /* ignore */
      }
    }

    let ws;
    try {
      ws = new WebSocket(DISCORD_GATEWAY);
    } catch (err) {
      this.lastError = `Gateway inaccessible : ${err instanceof Error ? err.message : err}`;
      this.scheduleReconnect('Gateway inaccessible');
      return;
    }
    this.ws = ws;
    this.currentWs = ws;

    ws.on('message', (raw) => {
      let payload;
      try {
        payload = JSON.parse(String(raw));
      } catch {
        return;
      }
      if (typeof payload.s === 'number') this.seq = payload.s;
      void this.handleGatewayEvent(payload.op ?? -1, payload.t ?? null, payload.d);
    });

    ws.on('error', (err) => {
      this.lastError = `Erreur WebSocket : ${err.message}`;
    });

    ws.on('close', (code) => this.handleSocketClose(ws, code));
  }

  /**
   * Fermeture d'un socket gateway.
   * Close d'un socket périmé (remplacé par connect() ou par stop()) : le
   * socket courant a déjà la main. On ignore, sinon le heartbeat du nouveau
   * socket est tué et une reconnexion fantôme part en boucle — c'est ce qui
   * poussait Discord à réinitialiser le token après 1000 connexions.
   */
  handleSocketClose(ws, code) {
    if (this.currentWs !== ws) return;
    this.currentWs = null;
    this.connected = false;
    if (this.heartbeatTimer) {
      clearInterval(this.heartbeatTimer);
      this.heartbeatTimer = null;
    }
    if (this.ws === ws) this.ws = null;
    // 4004 : token invalide, 4013 : token absent/invalide => fatal.
    if (code === 4004 || code === 4013) {
      this.running = false;
      this.lastError = 'Token du bot refusé par Discord (4004/4013). Vérifiez le token.';
      this.audit('discord.auth_failed', this.lastError);
      void this.notifyWebhook(`⚠️ Strata : token Discord refusé par Discord (${code}).`);
      return;
    }
    if (this.running && !this.stopping) {
      this.scheduleReconnect(`Déconnecté (code ${code}), reconnexion…`);
    }
  }

  async handleGatewayEvent(op, type, d) {
    switch (op) {
      case 10: {
        // HELLO : démarrer le battement de cœur puis s'identifier.
        const interval =
          typeof d?.heartbeat_interval === 'number' ? d.heartbeat_interval : 45_000;
        this.send({ op: 1, d: this.seq });
        if (this.heartbeatTimer) clearInterval(this.heartbeatTimer);
        this.heartbeatTimer = setInterval(() => {
          this.send({ op: 1, d: this.seq });
        }, Math.max(10_000, interval));
        this.send({
          op: 2,
          d: {
            token: this.config.botToken,
            intents: INTENTS,
            properties: {
              os: process.platform,
              browser: 'strata',
              device: 'strata',
            },
          },
        });
        return;
      }
      case 11:
        // Heartbeat ACK : rien à faire.
        return;
      case 7:
        // Discord demande une reconnexion immédiate.
        this.scheduleReconnect('Reconnexion demandée par Discord');
        return;
      case 9:
        // Session invalide.
        this.scheduleReconnect('Session Discord invalide');
        return;
      case 0:
        if (type === 'READY') {
          this.connected = true;
          this.backoffMs = 3000;
          this.botUsername = d?.user?.username || null;
          this.botUserId = typeof d?.user?.id === 'string' ? d.user.id : null;
          this.lastConnectedAt = Date.now();
          this.lastError = null;
          this.audit('discord.connected', `Bot Discord connecté${this.botUsername ? ` (${this.botUsername})` : ''}`);
          await this.registerSlashCommands();
          void this.notifyWebhook('✅ Strata : bot Discord connecté.');
          return;
        }
        if (type === 'INTERACTION_CREATE') {
          await this.handleInteraction(d);
          return;
        }
        if (type === 'MESSAGE_CREATE') {
          await this.handleMessageCreate(d);
          return;
        }
        return;
      default:
        return;
    }
  }

  send(payload) {
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      this.ws.send(JSON.stringify(payload));
    }
  }

  // -- Commandes slash ------------------------------------------------------

  async registerSlashCommands() {
    if (this.commandsRegistered || !this.config.applicationId) return;
    const commands = [
      {
        name: 'strata',
        description: 'Discuter avec votre instance Strata locale',
        options: [
          {
            type: 1,
            name: 'ask',
            description: 'Poser une question à Strata (réponse privée)',
            options: [
              {
                type: 3,
                name: 'question',
                description: 'Votre message',
                required: true,
              },
            ],
          },
          {
            type: 1,
            name: 'reset',
            description: 'Effacer la conversation pour votre compte',
          },
          {
            type: 1,
            name: 'pair',
            description: 'Obtenir votre ID Discord pour l appairage',
          },
        ],
      },
    ];

    const urlPath = this.config.guildId
      ? `/applications/${this.config.applicationId}/guilds/${this.config.guildId}/commands`
      : `/applications/${this.config.applicationId}/commands`;

    const res = await discordRest('PUT', urlPath, this.config.botToken, commands);
    if (res.ok) {
      this.commandsRegistered = true;
      this.audit(
        'discord.commands_registered',
        this.config.guildId
          ? `Commandes /strata enregistrées sur le serveur ${this.config.guildId}`
          : 'Commandes /strata enregistrées (globales, propagation possible jusqu à 1 h)'
      );
    } else {
      this.commandsRegistered = false;
      const message = res.json?.message || `HTTP ${res.status}`;
      this.lastError = `Enregistrement des commandes impossible : ${message}`;
      this.audit('discord.commands_failed', this.lastError);
    }
  }

  // -- Interactions ---------------------------------------------------------

  async handleInteraction(d) {
    const interaction = d;

    if (!interaction.token || !interaction.id || interaction.type !== 2) return;
    const user = interaction.member?.user || interaction.user;
    const userId = String(user?.id || '');
    const userName = user?.username || userId;
    if (!userId) return;

    const sub = interaction.data?.options?.[0];
    const subName = String(sub?.name || '');
    const token = interaction.token;
    const appId = interaction.application_id || this.config.applicationId;

    const respondEphemeral = async (content) => {
      const chunks = splitContent(content);
      const res = await discordRest('POST', `/interactions/${interaction.id}/${token}/callback`, '', {
        type: 4, // CHANNEL_MESSAGE_WITH_SOURCE
        data: { content: chunks[0], flags: EPHEMERAL_FLAG },
      });
      for (const chunk of chunks.slice(1)) {
        await this.followUp(appId, token, chunk);
      }
      if (!res.ok) {
        this.lastError = `Réponse interaction refusée : ${res.json?.message || res.status}`;
      }
    };

    const deferThenRespond = async () => {
      const res = await discordRest('POST', `/interactions/${interaction.id}/${token}/callback`, '', {
        type: 5, // DEFERRED_CHANNEL_MESSAGE_WITH_SOURCE
        data: { flags: EPHEMERAL_FLAG },
      });
      if (!res.ok) {
        this.lastError = `Defer interaction refusé : ${res.json?.message || res.status}`;
      }
    };

    try {
      // -- Commande /strata pair : donne son ID à l'utilisateur -------------
      if (subName === 'pair') {
        const modeNote =
          this.config.accessMode === 'allowlist'
            ? "L'administrateur doit ajouter cet ID dans la liste d'autorisation (onglet Discord de Strata)."
            : 'Le mode « ouvert » est actif : vous pouvez déjà discuter avec /strata ask.';
        await respondEphemeral(
          `🔑 Votre ID Discord : \`${userId}\`\n\n${modeNote}\n\nCet ID n'est visible que vous.`
        );
        return;
      }

      // -- Commande /strata reset -------------------------------------------
      if (subName === 'reset') {
        if (!this.resetHistory(userId)) {
          await respondEphemeral('⚠️ Impossible d’effacer le fichier de conversation. Réessayez dans quelques instants.');
          return;
        }
        await respondEphemeral('🧹 Conversation effacée. Le contexte repart de zéro.');
        return;
      }

      // -- Commande /strata ask ---------------------------------------------
      if (subName === 'ask') {
        if (!this.isUserAllowed(userId)) {
          await respondEphemeral(
            '⛔ Vous n\u2019êtes pas autorisé à utiliser ce bot.\n\n' +
              'Utilisez `/strata pair` pour obtenir votre ID Discord, puis demandez à ' +
              "l'administrateur de Strata de l'ajouter à la liste d'autorisation."
          );
          this.audit('discord.denied', `Utilisateur refusé : ${userName} (${userId})`);
          return;
        }

        const question = String(
          (sub?.options || []).find((o) => o.name === 'question')?.value ?? ''
        ).trim();
        if (!question) {
          await respondEphemeral('Merci de saisir une question avec `/strata ask`.');
          return;
        }
        if (question.length > 8000) {
          await respondEphemeral('Message trop long (8000 caractères maximum).');
          return;
        }

        this.requestsHandled += 1;
        this.stats.messagesReceived += 1;
        this.stats.lastMessageAt = Date.now();
        await deferThenRespond();

        const t0 = Date.now();
        try {
          const reply = await this.askStrata(userId, question);
          const elapsed = ((Date.now() - t0) / 1000).toFixed(1);
          await this.followUp(appId, token, reply, true);
          this.stats.repliesSent += 1;
          this.audit(
            'discord.request',
            `${userName} (${userId}) a questionné Strata via Discord (${elapsed}s)`
          );
        } catch (err) {
          this.stats.errors += 1;
          const message = err instanceof Error ? err.message : 'erreur inconnue';
          await this.followUp(
            appId,
            token,
            `⚠️ Strata n'a pas pu répondre : ${message}\n\nVérifiez que le modèle est chargé dans Strata.`,
            true
          );
          this.audit('discord.error', `Erreur Strata via Discord : ${message}`);
        }
        return;
      }

      // Sous-commande inconnue.
      await respondEphemeral('Commande inconnue. Essayez `/strata ask`, `/strata reset` ou `/strata pair`.');
    } catch (err) {
      this.lastError = `Erreur interaction : ${err instanceof Error ? err.message : err}`;
    }
  }

  async handleMessageCreate(d) {
    const message = d;
    const author = message.author;
    const userId = String(author?.id || '');
    const channelId = String(message.channel_id || '');
    if (!userId || !channelId || author?.bot || author?.id === this.botUserId) return;
    if (!this.isUserAllowed(userId)) return;

    const userName = String(author?.username || userId);
    const rawContent = String(message.content || '');
    const isDM = !message.guild_id;
    const botId = this.botUserId || '';
    const mentioned =
      Boolean(botId) &&
      ((message.mentions || []).some((m) => String(m.id || '') === botId) ||
        rawContent.includes(`<@${botId}>`) ||
        rawContent.includes(`<@!${botId}>`));
    if (!isDM && !mentioned) return;
    const content = rawContent.replace(/<@!?\d+>/g, '').trim();
    if (!content) return;
    if (!this.markMessageSeen(String(message.id || ''))) return;

    this.lastError = null;
    this.requestsHandled += 1;
    this.stats.messagesReceived += 1;
    this.stats.lastMessageAt = Date.now();
    const started = Date.now();
    try {
      const reply = await this.askStrata(userId, content);
      await this.sendPrivateOrChannel(channelId, userId, reply);
      this.stats.repliesSent += 1;
      const elapsed = ((Date.now() - started) / 1000).toFixed(1);
      this.audit(
        'discord.message',
        `${userName} (${userId}) a échangé avec Strata via message (${elapsed}s)`
      );
    } catch (err) {
      this.stats.errors += 1;
      const messageError = err instanceof Error ? err.message : 'erreur inconnue';
      this.lastError = `Message Discord : ${messageError}`;
      await this.sendPrivateOrChannel(
        channelId,
        userId,
        `⚠️ Strata n'a pas pu répondre : ${messageError}`
      );
      this.audit('discord.error', `Message ${userName} (${userId}) : ${messageError}`);
    }
  }

  async sendPrivateOrChannel(channelId, userId, content) {
    const chunks = splitContent(content);
    for (const chunk of chunks) {
      let targetChannelId = channelId;
      try {
        const dm = await discordRest('POST', '/users/@me/channels', this.config.botToken, {
          recipient_id: userId,
        });
        const dmChannelId = dm.json?.id;
        if (dm.ok && typeof dmChannelId === 'string' && dmChannelId) {
          targetChannelId = dmChannelId;
        }
      } catch {
        // Repli sur le salon d'origine si le DM est indisponible.
      }
      const send = (target) =>
        discordRest('POST', `/channels/${target}/messages`, this.config.botToken, {
          content: chunk,
        });
      let res = await send(targetChannelId);
      if (!res.ok && targetChannelId !== channelId) res = await send(channelId);
      if (!res.ok) {
        this.lastError = `Message Discord refusé : ${res.json?.message || res.status}`;
      }
    }
  }

  isUserAllowed(userId) {
    if (this.config.accessMode === 'open') return true;
    return this.config.allowedUsers.includes(userId);
  }

  /** Un message ne doit être traité qu'une fois, même si deux sockets gateway
   *  le reçoivent tous les deux (réseaux doubles pendant une reconnexion). */
  markMessageSeen(messageId) {
    if (!messageId) return true; // pas d'ID : on traite, comme avant
    const now = Date.now();
    for (const [id, at] of this.processedMessages) {
      if (now - at > 600_000) this.processedMessages.delete(id);
    }
    if (this.processedMessages.has(messageId)) return false;
    this.processedMessages.set(messageId, now);
    if (this.processedMessages.size > 500) {
      const oldest = this.processedMessages.keys().next().value;
      this.processedMessages.delete(oldest);
    }
    return true;
  }

  async followUp(appId, token, content, editOriginal = false) {
    const chunks = splitContent(content);
    for (let index = 0; index < chunks.length; index += 1) {
      const editOriginalResponse = editOriginal && index === 0;
      const res = await discordRest(
        editOriginalResponse ? 'PATCH' : 'POST',
        editOriginalResponse
          ? `/webhooks/${appId}/${token}/messages/@original`
          : `/webhooks/${appId}/${token}`,
        '',
        editOriginalResponse
          ? { content: chunks[index] }
          : { content: chunks[index], flags: EPHEMERAL_FLAG }
      );
      if (!res.ok) {
        this.lastError = `Follow-up refusé : ${res.json?.message || res.status}`;
      }
    }
  }

  // -- Mémoire de conversation par utilisateur -------------------------------

  pruneHistories() {
    const now = Date.now();
    for (const [key, entry] of this.histories) {
      if (now - entry.updatedAt > HISTORY_TTL_MS && this.removeHistoryFile(key)) {
        this.histories.delete(key);
      }
    }
  }

  // -- Historique persistant dans l'espace de travail isolé Discord -----------

  historyDir() {
    return this.workspaceDir ? join(this.workspaceDir, 'history') : null;
  }

  // Nom de fichier sûr pour un ID Discord (les IDs réels font 17-20 chiffres ;
  // repli propre pour tout autre identifiant, afin d'éviter les collisions).
  historyFileName(userId) {
    const safe = sanitizeId(userId) || String(userId ?? '').replace(/[^0-9A-Za-z_-]/g, '').slice(0, 32);
    return `${safe || 'user'}.json`;
  }

  resetHistory(userId) {
    if (!this.removeHistoryFile(userId)) return false;
    this.histories.delete(userId);
    return true;
  }

  loadHistories() {
    const dir = this.historyDir();
    if (!dir || !fs.existsSync(dir)) return;
    try { makePrivateDir(dir); } catch { /* best effort when repairing an old workspace */ }
    for (const name of fs.readdirSync(dir)) {
      if (!name.endsWith('.json')) continue;
      const file = join(dir, name);
      try { makePrivate(file); } catch { /* best effort when repairing an old workspace */ }
      try {
        const entry = JSON.parse(fs.readFileSync(file, 'utf8'));
        if (entry && Array.isArray(entry.messages) && typeof entry.updatedAt === 'number') {
          this.histories.set(String(entry.userId ?? name.slice(0, -5)), entry);
        }
      } catch { /* fichier illisible : la conversation repart de zéro */ }
    }
  }

  saveHistory(userId, entry) {
    const dir = this.historyDir();
    if (!dir) return;
    entry.userId = String(userId);
    try {
      writePrivateJson(join(dir, this.historyFileName(userId)), entry, { privateDirectory: true });
    } catch { /* le disque est best-effort : la mémoire reste la source de vérité */ }
  }

  removeHistoryFile(userId) {
    const dir = this.historyDir();
    if (!dir) return true;
    try {
      fs.unlinkSync(join(dir, this.historyFileName(userId)));
      return true;
    } catch (error) {
      return Boolean(error && error.code === 'ENOENT');
    }
  }

  noteUsage(tokensIn, tokensOut, replyMs) {
    const s = this.stats;
    if (typeof tokensIn === 'number') s.tokensIn += tokensIn;
    if (typeof tokensOut === 'number') s.tokensOut += tokensOut;
    if (typeof replyMs === 'number') s.lastReplyMs = replyMs;
  }

  async askStrata(userId, question) {
    this.pruneHistories();
    const entry = this.histories.get(userId) || { messages: [], updatedAt: Date.now() };

    const messages = [];
    if (this.config.systemPrompt) {
      messages.push({ role: 'system', content: this.config.systemPrompt });
    }
    messages.push(...entry.messages);
    messages.push({ role: 'user', content: question });

    const reply = await this.deps.chat(messages);

    entry.messages.push({ role: 'user', content: question });
    entry.messages.push({ role: 'assistant', content: reply });
    if (entry.messages.length > HISTORY_MAX_MESSAGES) {
      entry.messages = entry.messages.slice(-HISTORY_MAX_MESSAGES);
    }
    entry.updatedAt = Date.now();
    this.histories.set(userId, entry);
    this.saveHistory(userId, entry);
    this.stats.lastMessageAt = entry.updatedAt;

    return reply;
  }

  // -- Webhook de notification ------------------------------------------------

  async sendWebhook(text) {
    const url = this.config.webhookUrl;
    if (!url) return { ok: false, error: 'Aucun webhook configuré.' };
    try {
      const res = await fetch(url, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ username: 'Strata', content: text.slice(0, 2000) }),
        signal: AbortSignal.timeout(10_000),
      });
      if (!res.ok) return { ok: false, error: `Webhook a renvoyé HTTP ${res.status}` };
      return { ok: true };
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Erreur webhook';
      return { ok: false, error: redactSecrets(message, this.config) };
    }
  }

  async notifyWebhook(text) {
    const result = await this.sendWebhook(text);
    if (!result.ok && this.config.webhookUrl) {
      this.lastError = `Webhook : ${result.error}`;
    }
  }
}
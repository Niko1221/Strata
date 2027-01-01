#!/usr/bin/env node
import './safe-rm.mjs';          // rmSync of this Node does nothing on a path like C:\Users\Jörg
import './sandbox-start.mjs';    // first: a relocated profile (a sandbox) takes every folder from there or does not start
import { engineProgressMark } from './agent/engine-progress.mjs';
import { helperLimitMin } from './agent/children.mjs';
import './system-ca.mjs';        // the certificates of the system, before any HTTPS request
import { createCloudflare } from './cloudflare.mjs';
import { createConnectorInstaller } from './cloudflared-install.mjs';
import { findRunningConnector } from './cloudflared-find.mjs';
import { openArtifact, sweepIncomingEngines, sweepPreviews, sweepShellOutputs } from './artifacts.mjs';
import { saveSnapshot } from './snapshot.mjs';
import { renderBenchmarkCard, findCardsBinary } from './benchmark-cards.mjs';
import { benchmarkFilename } from './benchmark.mjs';
import { resolvePython } from './python-resolver.mjs';
import { chooseFolder, chooserUnavailable, typedFolder } from './folder-dialog.mjs';
import { createLocalShare } from './local-share.mjs';
import { workspaceBases } from './model-directory-default.mjs';
import { createTaskService, nextRun, normalizeDefaultTaskTimeout, TASK_DEFAULT_LIMIT_CHOICES_MS, TASK_LIMIT_MS, validateTask } from './tasks.mjs';
import { createAgentTaskRunner } from './agent/task-run.mjs';
import { askModel, createGoalRunner } from './agent/goal-turn.mjs';
import { sameGoal } from './agent/goal-view.mjs';
import { createAwake } from './agent/awake.mjs';
import { createPoints, keysBack } from './agent/goal-points.mjs';
import { createGoalChain, inside, NO_MODEL } from './agent/goal-chain.mjs';
import { createGoalCard, OPEN } from './agent/goal-card.mjs';
import { TEXT } from './agent/goal-texts.mjs';
import { planAsGoals } from './agent/plan.mjs';
import { migrateSetup } from './setup.mjs';
import { skillEdit } from './skill-edits.mjs';
import { SKILLS_REMOVED, archiveSkillFolder, folderSkill, materializeSkills, safeWorkspaceDirName, skillSlug, syncScopedSkills, writeCreatedSkill } from './skill-files.mjs';
import { resolveTurnContext } from './turn-context.mjs';
import { skillImports } from './skill-import.mjs';
import { systemFonts } from './fonts.mjs';
import { tuningDir } from './platform-paths.mjs';
import { chatLifecycle } from './agent/chat-lifecycle.mjs';
import { jsonFile, onFileNotice, takeFileNotices } from './atomic-file.mjs';
import { createAgentBridge, goalVerb, plainTurnFailure } from './agent/agent-bridge.mjs';
import { contextOptimizerSettings, probeContextOptimizer, savedContextOptimizer } from './agent/context-optimizer.mjs';
import { agentWindowVerdict, agentWindowNote } from './agent/agent-window.mjs';
import { skipAutoTitle } from './title-policy.mjs';
import { ASSUMED_API_CONTEXT, chatModeOf, narrower, connectionReasoningEfforts, mcpSkippedNotices, setCompactionChoice, compactionNumber, compactionThreshold, compactionView, localOutputBudget, MIN_THRESHOLD_RATIO } from './agent/profile.mjs';
import { createAgentTools, namedServers } from './agent/tools-settings.mjs';
import { createChatMcpTogglesStore, createMcpToolsDiscovery, summarizeChatMcpServers } from './agent/mcp-chat-toggles.mjs';
import { withPlainStatus } from './agent/status.mjs';
import { findBrowser, findPlaywrightMcp } from './agent/browser-probe.mjs';
import { createVisualBrowserManager } from './visual-browser.mjs';
import { executeVisualBrowserTool, shouldUseVisualBrowser } from './visual-browser-tools.mjs';
import { runVisualBrowserTurn } from './visual-agent-loop.mjs';
import { agentHistory } from './agent/handoff.mjs';
import { createCognitiveMemoryStore, memoryToolResult } from './cognitive-memory.mjs';
import { projectSearch, searchText } from './project-search.mjs';
import { buildTitleMessages, cleanGeneratedTitle } from './chat-title.mjs';
/** The host of Strata: hardware, models, chats, the agent, serving, all behind one port.
 *  node server/index.mjs [--dist dist]      without --dist it serves ../dist */
import http from 'node:http';
import { homedir, tmpdir } from 'node:os';
import { statfsSync, lstatSync, createReadStream, createWriteStream, existsSync, mkdirSync, readFileSync, readdirSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { pipeline } from 'node:stream/promises';
import { spawn } from 'node:child_process';
import { basename, dirname, extname, isAbsolute, join, normalize, relative, resolve, sep } from 'node:path';
import { fileURLToPath } from 'node:url';

import * as hardware from './hardware.mjs';
import * as models from './models.mjs';
import * as engine from './engine.mjs';
import * as monitor from './monitor.mjs';
import * as serving from './serving.mjs';
import { createRequestGuard, writeApiTokenFile } from './request-guard.mjs';
import * as store from './store.mjs';
import { createChatRecovery } from './chat-recovery.mjs';
import { libraryStartup } from './chat-startup.mjs';
import { openChatStore } from './chat-library.mjs';
import { drainChatStore, storeFailure, validChatId } from './chat-store.mjs';
import { busyHelper, createHelperRecords, recordFor, validHelperId } from './chat-helper-records.mjs';
import { makePrivateDir } from './private-file.mjs';
import * as supervisor from './supervisor.mjs';
import { detectBackend, currentBackend, proxyCompletion, streamChat, inferenceLine } from './inference.mjs';
import { CONTEXT_TOKENS, VARIANTS, localModels, variant } from './catalog.mjs';
import { browseLocalModels, inspectLocalModel } from './local-models.mjs';
import { keepStreamAlive } from './stream-beat.mjs';
import { CHANNEL_HEADER, createChatChannels } from './chat-channel.mjs';
import { BodyTooLargeError, EventHub, InvalidJsonError, badRequest, error, inferenceBodyLimit, json, readBody, readRaw, requestUrl, sameSecret, uid, writeFrame } from './util.mjs';
import { createUploads } from './chat-uploads.mjs';
import { createNativeDrops } from './native-drop.mjs';
import { createVisionProbe, effectiveContext, readsPicturesByDefault } from './vision-probe.mjs';
import { RequestQueue } from './request-queue.mjs';
import { selectSkills, withSkills, historyWithSkills } from './skill-selection.mjs';
import { createModelProviders } from './model-providers.mjs';
import { createForkTimeskip, folderTest, realPath } from './timeskip-fork.mjs';
import { prepareOversized } from './oversize.mjs';
import { createChatFolders, openFile, resolveChatFile, previewFile, rawFile, fileResponseHeaders, createAttachments, stagedPdfs, withAttachments } from './chat-files.mjs';
import { createUserRules, rulesBack, rulesFile } from './user-rules.mjs';
import { createLlmProxy, samplingFromExpert } from './agent/llm-shape.mjs';
import { effortWord } from './effort-word.mjs';
import { isLing32Instance } from './ling32.mjs';
import { isGlimmerInstance } from './glimmer.mjs';
import { checkUpdates, checkComponentUpdates, engineFirstRun } from './updates.mjs';
import { plainNoModel } from './no-model-text.mjs';
import { createAppUi } from './app-ui.mjs';
import { appVersionFrom, appVersionToShow } from './app-version.mjs';
import { createImageModels } from './image-models.mjs';
import { createRuntimeModels } from './runtime-models.mjs';
import { createNativeControl } from './native-control.mjs';
import { createUpdateReview, updateBusy } from './update-review.mjs';
import { createDownloads } from './downloads.mjs';
import { createCatalogDownloadQueue } from './catalog-download-queue.mjs';
import { nativeUnloadPlan, sameInstances, instancesChanged } from './storage-check.mjs';
import { installBundledEngine, cleanupAfterInstall } from './bundled-engine.mjs';
import { systemLocale } from './region.mjs';
import { createShellNotifier, DEFAULT_PORT, parsePortNotice, readShellPrefs, writeShellPrefs } from './shell-prefs.mjs';
import { findControl, createControl, componentsDirectory } from './control-runtime.mjs';
import { createEngineLibrary } from './engine-library.mjs';
import { forbidden as acquisitionForbidden } from './acquisition.mjs';
import { randomBytes, randomUUID } from 'node:crypto';
import { nativeGateway } from './native-gateway.mjs';
import { nativeModelEntries, lazyModelEntries, installedModelEntries } from './native-models.mjs';
import { createHotSwitcher, readyInstalledModels } from './hot-switch.mjs';
import { apiPath } from './api-paths.mjs';
import { appHostAnswers, findFreePort, listenProblem } from './ports.mjs';
import { validateChatImages } from './chat-images.mjs';
import { createChatNow } from './agent/chat-now.mjs';
import { createTimeSkip, measureFolder, timeskipRevisionMessage, imageTypeOf, forgetTrial } from './timeskip.mjs';

const HERE = fileURLToPath(new URL('.', import.meta.url));
const ROOT = resolve(HERE, '..');
const argv = process.argv.slice(2);
const distFlag = argv.indexOf('--dist');
// A carrier that loads this module itself has no --dist: argv is its own there.
const DIST = process.env.STRATA_DIST
  ? resolve(process.env.STRATA_DIST)
  : distFlag >= 0
    ? resolve(argv[distFlag + 1] ?? join(ROOT, 'dist'))
    : join(ROOT, 'dist');
const PORT = Number(process.env.STRATA_PORT ?? 8791);
const HOST = process.env.STRATA_BIND ?? '127.0.0.1';
const guard = createRequestGuard({ port: PORT, bind: HOST, allowV1Auth: req => !!store.get().serving?.apiKey && serving.authorized(req) });
const cleanupApiTokenFile = (() => {
  try { return writeApiTokenFile(process.env.STRATA_API_TOKEN_FILE, guard.token); } catch { return () => {}; }
})();
process.once('exit', cleanupApiTokenFile);
const SHELL_SECRET = process.env.STRATA_SHUTDOWN_TOKEN ?? '';
for (const name of ['STRATA_WINDOW_TOKEN', 'STRATA_SHUTDOWN_TOKEN', 'STRATA_ALLOW_LOCAL_SCRIPTS', 'STRATA_BROWSER_UI', 'STRATA_API_TOKEN_FILE']) delete process.env[name];   // held here only. Before anything copies the environment or starts a program
/* The folder for chats that chose none: Documents\Strata\Workspace, made on first use, or STRATA_WORKSPACE. Never the app's own folder (the working directory
 *  of an installed app): the agent could write into the app. */
function defaultWorkspace() {
  if (process.env.STRATA_WORKSPACE) return resolve(process.env.STRATA_WORKSPACE);
  const user = process.env.USERPROFILE ?? process.env.HOME ?? homedir();
  for (const base of workspaceBases(user)) {                // the Documents folder that the models folder uses
    const dir = join(base, 'Strata', 'Workspace');
    try { mkdirSync(dir, { recursive: true }); return dir; } catch { }
  }
  return user;
}
const WORKSPACE = defaultWorkspace();
const WORKSPACE_NAME = process.env.STRATA_WORKSPACE ? basename(WORKSPACE) : 'Strata';
const insideApp = folderTest(ROOT);

const hub = new EventHub();
/* --- workspaces: the first one cannot be removed, chats and paths point at it. Read before the library: its list names the workspace of each chat. */
const WORKSPACES_FILE = join(store.DATA_DIR, 'workspaces.json');
const savedWorkspaces = jsonFile(WORKSPACES_FILE, {
  empty: () => [], valid: Array.isArray, held: 'Another program is using the list of workspaces.',
  // Read after all: what was chosen meanwhile is added.
  onRead() {
    const saved = loadWorkspaces(), chosen = workspaces.filter(w => !saved.some(s => s.id === w.id || s.path === w.path));
    workspaces = [...saved, ...chosen];
    if (chosen.length) saveWorkspaces(); else workspacesChanged();
  },
});
function loadWorkspaces() {
  const [first, ...rest] = savedWorkspaces.known();
  if (!first) return [{ id: 'root', name: WORKSPACE_NAME, path: WORKSPACE }];
  // 0.2.0 saved the app's own folder here. The entry keeps its id, chats point at it.
  if (first.id === 'root' && typeof first.path === 'string' && insideApp(first.path)) return [{ ...first, aliases: [...new Set([...(first.aliases ?? []), first.path])], path: WORKSPACE, name: WORKSPACE_NAME }, ...rest];
  return [first, ...rest];
}
let workspaces = loadWorkspaces();
const resolveWorkspaceId = ws => {
  if (typeof ws !== 'string' || !ws.trim() || !Array.isArray(workspaces)) return null;
  const hit = workspaces.find(w => w.id === ws || w.path === ws || (Array.isArray(w.aliases) && w.aliases.includes(ws)));
  return hit?.id ?? null;
};
onFileNotice(notice => { hub.send('file-notice', notice); return hub.size > 0; });   // no page is open yet: the first one asks (/api/file-notices)
const server = http.createServer();
let listenRetries = 0;
const MAX_LISTEN_RETRIES = 8;
server.on('error', error => {
  if (server.listening) { console.error(`[strata] ${error.message}`); return; }
  if (error?.code === 'EADDRINUSE') {
    // A host that an earlier session left behind answers on this port: leave it running and exit with 0, then the shell attaches to it (desktop start_host).
    // If no Strata host answers, retry listen briefly to ride out transient OS socket/probe races (#12475).
    void appHostAnswers(PORT, HOST).then(answers => {
      if (answers === 'own-window' && guard.strict) {   // its window has another secret, so a second window could change nothing
        console.error(`[strata] Strata is still running from before on port ${PORT}. Wait until it has stopped, or end it, then start Strata again.`);
        process.exit(1);
      }
      if (answers) {
        console.error(`[strata] ${listenProblem(error, PORT, HOST)}`);
        console.error(`[strata] A Strata host already answers on port ${PORT}: not starting a second one, the app attaches to it.`);
        process.exit(0);
      }
      if (listenRetries < MAX_LISTEN_RETRIES) {
        listenRetries += 1;
        const delayMs = 20 + Math.floor(Math.random() * 40) + listenRetries * 20;
        console.warn(`[strata] Port ${PORT} transiently busy (attempt ${listenRetries}/${MAX_LISTEN_RETRIES}); retrying in ${delayMs}ms.`);
        setTimeout(() => { if (!server.listening) server.listen(PORT, HOST); }, delayMs);
        return;
      }
      console.error(`[strata] ${listenProblem(error, PORT, HOST)}`);
      process.exit(1);
    });
    return;
  }
  console.error(`[strata] ${listenProblem(error, PORT, HOST)}`);
  process.exit(1);
});
const startup = libraryStartup(server, { port: PORT, host: HOST, packaged: process.env.STRATA_PACKAGED === '1' });
async function openLibrary() {
  const until = Date.now() + 60_000;   // the old host may still be stopping, or a backup program reads the chats
  for (;;) {
    try {
      return await openChatStore({
        dir: store.DATA_DIR, privateDir: makePrivateDir,
        progress: status => startup.progress(status),
        onSaved: (id, session) => chatRecovery.saved(id, session),
      });
    } catch (e) {
      if (e.code === 'chat-busy' && await appHostAnswers(PORT, HOST)) {
        console.info('[strata] A Strata host already answers on port ' + PORT + '.');
        process.exit(0);
      }
      if (['chat-busy', 'EBUSY'].includes(e.code) && Date.now() < until) { await new Promise(r => setTimeout(r, 500)); continue; }
      await startup.retry(e);
    }
  }
}
const looking = hardware.detect({ force: true });   // 3 s on Windows: beside the opening of the chats, not behind it
const chatStore = await openLibrary();
const chatRecovery = createChatRecovery(chatStore.root);
const inFlightChatSaves = new Set();
const trackChatSave = fn => {
  const p = Promise.resolve().then(fn);
  const done = p.then(() => {}, () => {});
  inFlightChatSaves.add(done);
  done.finally(() => inFlightChatSaves.delete(done));
  return p;
};
const helperRecords = createHelperRecords(chatStore.root);
const modelProviders = createModelProviders({ directory: store.DATA_DIR, reads: (connection, model) => readsPicturesByDefault(model, visionProbe.known(connection, model.id)), knownThinks: (connection, modelId) => visionProbe.knownThinks(connection, modelId), knownOutput: (connection, modelId) => visionProbe.knownOutput(connection, modelId), knownContext: (connection, modelId) => visionProbe.knownContext(connection, modelId), changed: value => hub.send('providers', withPictureAnswers(value)) });
const imageModels = createImageModels({ dataDir: store.DATA_DIR, modelsDir: () => store.MODELS_DIR, real: models.REAL, changed: value => hub.send('image-models', value) });
/* The installed app ships Strata Control next to the host; a source checkout has none. */
const CONTROL = findControl();
const control = createControl({ control: CONTROL, log: line => console.log(line) });
// What a run as administrator made in Strata's own folders is given back to the user.
if (control && process.platform === 'win32' && !process.env.STRATA_NO_REPAIR_ACCESS) void control.repairAccess().catch(() => {});
/* The app window, or a browser tab where that cannot run: app-ui.mjs. */
const appUi = createAppUi({ shutdown: () => shutdown() });
function appVersion() { return appVersionFrom({ env: process.env, here: HERE }); }
const appUpdater = appUi.updater;
const shellNotifier = createShellNotifier();
/** What the page needs for the desktop settings: whether this is the desktop app, the port in use, the saved choices and a busy-port notice. */
async function shellState() {
  const saved = readShellPrefs();
  const desktop = !!shellNotifier || appUi.mode === 'window';
  const tray = desktop && (await appUi.tray()).available === true;
  return {
    desktop,
    tray, menuBar: process.platform === 'darwin', minimize: saved.minimize ?? true,
    platform: process.platform,
    port: PORT, defaultPort: DEFAULT_PORT,
    pinnedPort: saved.port || null, minimizeToTray: saved.tray,
    autoStart: saved.autoStart === true,
    startMinimized: saved.startMinimized === true,
    windowDrawing: saved.windowDrawing ?? 'auto',
    ...(saved.windowDrawingFallback ? { windowDrawingFallback: true } : {}),
    portNotice: parsePortNotice(process.env.STRATA_PORT_NOTICE),
  };
}
/* The engine of the installer goes into the components folder when this PC has none or an older one. No network, hashes checked. The model list waits for it. */
const bringsEngine = control && !process.env.STRATA_NO_BUNDLED_ENGINE, engineBundleDir = process.env.STRATA_ENGINE_BUNDLE_DIR || resolve(HERE, '..', '..', 'engine-bundle');
const bundledEngine = bringsEngine
  ? installBundledEngine({ bundleDir: engineBundleDir, components: componentsDirectory(), log: line => console.log(line) })
  : Promise.resolve({ action: 'none' });
/* The engine-bundle of an earlier installer goes only when the same engine is whole in the store. */
cleanupAfterInstall(bundledEngine, { bundleDir: engineBundleDir, components: componentsDirectory() });
let bundledEngineSettled = !bringsEngine;
bundledEngine.then(() => { bundledEngineSettled = true; }, () => { bundledEngineSettled = true; });
/* Control's answer then carries the sentence with the right download. */
let bundledWrongMake = null;
bundledEngine.then(result => { if (result?.action === 'wrong-make') { bundledWrongMake = result.notice; console.log(result.notice); } }, () => {});
if (control) {
  const engineOf = control.engine.bind(control);
  control.engine = async (...args) => {
    const answer = await engineOf(...args);
    return answer && !answer.usable && bundledWrongMake ? { ...answer, notice: bundledWrongMake, wrongMake: true } : answer;
  };
}
const fileDownloads=createDownloads({control});
let catalogDownloads=null;
const native=createNativeControl({control,apiKey:()=>store.get().serving?.apiKey??null,beforeUpdate:()=>agent.prepareForUpdate(),afterUpdate:()=>agent.resumeAfterUpdate(),ready:bundledEngine,appUpdater,hardwareProbe:()=>(hardware.cachedHardware()?.gpus??[]).map((g,n)=>({index:g.index??n,vram_gb:g.vramGb})),directory:store.DATA_DIR,modelsDirectory:()=>store.MODELS_DIR,nativeDataDirectory:store.nativeDataDirectory,beforeLoad:async()=>{if(models.REAL&&models.library().loaded){if(serving.state().requests.some(r=>runtimeModels.state().instances.some(i=>i.id===r.instanceId)&&["queued","generating"].includes(r.state)))throw new Error("Finish requests before switching engines.");await models.unload();runtimeState();}},requests:()=>serving.state().requests,changed:value=>{catalogDownloads?.syncFromNative();hub.send('native',value);}});
catalogDownloads=createCatalogDownloadQueue({directory:store.DATA_DIR,native,log:msg=>{try{console.log(msg);}catch{}}});
const hotSwitcher = createHotSwitcher({ control: native, serving, log: msg => { try { console.log(msg); } catch {} } });
const engineLibrary = createEngineLibrary({ control, native, otherWork: () =>
  agent.runningTurns().length > 0 || serving.state().requests.some(r => ['queued', 'generating'].includes(r.state)) });
/* The Harness is a component of its own (STRATA_HARNESS_DIR). When it is missing the chat goes the direct way and says so, never to another model. */
const llmProxy = createLlmProxy({ targetOf: key => agent.llmTarget(key), samplingNow: () => samplingFromExpert(store.get().expert), onMarker: marker => agent.noteToolMarker(marker), onBytes: key => agent.noteModelBytes(key), onRefused: (key, text) => native.noteRefusal(agent.llmTarget(key), text) });
const agentTools = createAgentTools({ read: () => store.get().agentTools, write: value => store.update({ agentTools: value }), dataDir: store.DATA_DIR, browser: () => ({ ...findBrowser(), cli: findPlaywrightMcp(agent.harnessDir()) }), serverFaults: () => agent.toolServerFaults() });
agentTools.ensureFile();
const chatMcpToggles = createChatMcpTogglesStore({ filePath: join(store.DATA_DIR, 'agent', 'chat-mcp-toggles.json') });
chatMcpToggles.setFeatureEnabled(store.get().agentTools?.perChatMcpToggles === true);
const mcpToolsDiscovery = createMcpToolsDiscovery({ cacheFile: join(store.DATA_DIR, 'agent', 'mcp-tools-cache.json') });

async function collectChatMcpServers() {
  const out = [];
  const seen = new Set();
  const nativeSnap = native.state();
  const primary = nativeSnap.instances.find(i => i.id === nativeSnap.defaultId) ?? nativeSnap.instances[0];
  const engineMcp = primary?.metrics?.mcp;
  if (engineMcp && Array.isArray(engineMcp.servers)) {
    for (const s of engineMcp.servers) {
      if (!s || typeof s !== 'object' || !s.name) continue;
      const name = String(s.name).trim();
      const key = name.toLowerCase();
      if (!name || seen.has(key)) continue;
      seen.add(key);
      const rawTools = Array.isArray(s.tools) && s.tools.length > 0
        ? s.tools
        : (mcpToolsDiscovery.cachedHarnessTools(name) ?? []);
      out.push({
        name,
        displayName: name,
        state: String(s.state ?? s.status ?? 'ready').toLowerCase(),
        transport: s.transport ? String(s.transport) : undefined,
        tools: rawTools,
      });
    }
  }
  const toolsView = agentTools.view();
  const profileServers = agentTools.profileView().servers ?? {};
  const enabledCustom = (toolsView.custom ?? []).filter(c => c.kind === 'server' && c.enabled);
  const customMap = namedServers(enabledCustom);
  const customEntries = [];
  for (const [harnessName, custom] of customMap.entries()) {
    const key = harnessName.toLowerCase();
    if (seen.has(key) || seen.has(custom.name.toLowerCase())) continue;
    seen.add(key);
    customEntries.push({ harnessName, custom, spec: custom.fault ? null : (profileServers[harnessName] ?? null) });
  }
  const discoveredCustom = await Promise.all(
    customEntries.map(async entry => ({
      ...entry,
      tools: entry.custom.fault ? [] : await mcpToolsDiscovery.toolsFor(entry.harnessName, entry.spec),
    })),
  );
  for (const { harnessName, custom, tools } of discoveredCustom) {
    out.push({
      name: harnessName,
      displayName: custom.name,
      state: custom.fault ? 'failed' : 'ready',
      transport: /^https?:\/\//i.test(custom.address ?? '') ? 'http' : 'stdio',
      tools,
    });
  }
  return { servers: out, defaultContext: Number(primary?.metrics?.engine?.max_context ?? primary?.context ?? 0) || 0 };
}

async function chatMcpToolsView(chatId, requestedContext = 0) {
  const sessionId = agent.sessionOf?.(chatId);
  if (sessionId) chatMcpToggles.bindSession(chatId, sessionId);
  const { servers, defaultContext } = await collectChatMcpServers();
  const disabled = chatMcpToggles.disabledForChat(chatId);
  const enabled = agentTools.view().perChatMcpToggles === true;
  const ctx = Number(requestedContext) > 0 ? Number(requestedContext) : defaultContext;
  return { enabled, ...summarizeChatMcpServers(servers, disabled, ctx) };
}
const visionProbe = createVisionProbe();
/** The loaded model of this id, else the one that is chosen. Throws when there is none. */
const localModel = id => native.resolveInstance(id ?? native.state().defaultId);
/** These servers say in their model list what a model can do. */
const asksModel = connection => connection?.protocol === 'openai-chat' || connection?.protocol === 'anthropic';
/** Asks the server only when something the turn uses is not known: one whose model list hangs holds the message for 4 seconds. Only Anthropic tells the longest reply. */
const askBeforeTurn = async (connection, model, uses) => {
  if (asksModel(connection) && [...uses, 'contextMax', ...(connection.protocol === 'anthropic' ? ['maxOutput'] : [])].some(key => model[key] == null)) await visionProbe.check(connection, model.id);
};
/** The model APIs for the chat picker: whether each model reads pictures and thinks. Unanswered models are asked in the background. */
function withPictureAnswers(list) {
  const secrets = new Map(modelProviders.withSecrets().map(c => [c.id, c]));
  const connections = (list.connections ?? []).map(c => ({ ...c, models: c.models.map(m => {
    const asked = visionProbe.known(c, m.id);
    if ((m.vision == null || m.reasoning == null || m.contextMax == null) && asksModel(c) && secrets.has(c.id) && visionProbe.mayAsk(c, m.id)) void visionProbe.check(secrets.get(c.id), m.id).catch(() => {});
    return { ...m, reads: readsPicturesByDefault(m, asked), thinks: !!connectionReasoningEfforts(c, { reasoning: m.reasoning ?? visionProbe.knownThinks(c, m.id) }) };
  }) }));
  return { ...list, connections };
}
/** Why a picture cannot go to this API model and how to fix it, or null. Only an explicit no (the person's switch, the server's list) stops one. */
async function pictureRefusal(connection, model) {
  if (connection.protocol !== 'openai-chat') return `Pictures can only be sent to model APIs that use the OpenAI chat style. "${connection.name}" uses a different style, so the picture stays in the preview. Add the model through an OpenAI-compatible address (a /v1 address) to send pictures.`;
  if (readsPicturesByDefault(model, await visionProbe.check(connection, model.id))) return null;
  const fix = `open Settings → Models, edit "${connection.name}", turn on "Read pictures with this model" and save`;
  return `"${model.name}" is set not to read pictures (or its server says it cannot: a llama-server started without --mmproj, or a text-only model). If that is wrong, ${fix}. Otherwise choose a model that reads pictures.`;
}
const optimizerSettings = () => savedContextOptimizer(store.get().agentChat?.contextOptimizer);
const visualBrowserToken = randomBytes(32).toString('hex');
const shellBridgePort = (() => { try { return process.env.STRATA_SHELL_BRIDGE ? Number(new URL(process.env.STRATA_SHELL_BRIDGE).port) : null; } catch { return null; } })();
const activeVisualTurns = new Map();
const visualBrowser = createVisualBrowserManager({
  hostPort: () => PORT,
  forbiddenPorts: () => [
    ...native.reservedPorts().map(Number).filter(Number.isFinite),
    ...(shellBridgePort ? [shellBridgePort] : []),
  ],
  publish: view => hub.send('browser-view', view),
  isSessionActive: sid => activeVisualTurns.has(sid) || agent.isRunning(sid),
  closed: agentTools.closed,
});
const validTurnId = id => typeof id === 'string' && /^[A-Za-z0-9._:-]{1,160}$/.test(id);
const cognitiveMemoryToken = randomBytes(32).toString('hex');
const cognitiveMemoryStore = createCognitiveMemoryStore({ dataDir: store.DATA_DIR });
const workspaceIndexManager = projectSearch(store.DATA_DIR);

/**
 * The chat a call of the app's own tool servers belongs to. A call from the Harness names its exact tool event (strata-session-context.mjs) and is taken once, with the
 * arguments the person approved. A call that names no event is answered only when there is no doubt which chat it is (turn-context.mjs), and never changes a saved memory.
 */
async function toolTurn(body, tool) {
  if (body.origin) {
    const turn = await agent.claimTool(body.origin, tool);
    return turn ? { ok: true, ...turn } : { ok: false, code: 'stale-turn', error: 'This action no longer has a matching chat turn.' };
  }
  if (/^mcp__strata-memory__memory_(?:remember|forget)$/.test(tool)) return { ok: false, code: 'stale-turn', error: 'A saved memory changes only from the chat that asked for it.' };
  const memory = tool.startsWith('mcp__strata-memory__');
  const ctx = resolveTurnContext({
    activeTurns: activeVisualTurns,
    sessionId: body.sessionId,
    workspacePath: body.workspacePath,
    ...(memory ? { explicitWorkspace: body.args?.workspace_path } : {}),
    chatIdOfSession: sid => agent.chatIdOfSession(sid),
    workingFolderOf: cid => chatRoot(cid),
    fallbackWorkspace: WORKSPACE,
    allowWorkspaceOnly: memory,
  });
  return ctx.ok ? ctx : { ...ctx, code: 'ambiguous-chat' };
}

async function executeCognitiveMemoryTool(name, args = {}, wsPath, signal) {
  if (!wsPath || (args.workspace_path && resolve(String(args.workspace_path)) !== resolve(wsPath))) {
    throw new Error('Memory and search are limited to the folder of this chat.');
  }
  if (name === 'memory_remember') {
    if (args.scope && args.scope !== 'workspace') throw new Error('Only workspace rules can be saved here.');
    const out = cognitiveMemoryStore.remember({
      title: args.title, content: args.content, kind: args.kind ?? 'convention',
      workspacePath: wsPath, source: 'approved-tool',
    });
    return memoryToolResult(out);
  }
  if (name === 'memory_recall') {
    const hits = cognitiveMemoryStore.recall({ query: args.query ?? '', kind: args.kind ?? null, workspacePath: wsPath, limit: args.limit ?? 6 });
    if (!hits.length) return { text: 'No matching saved memories found.' };
    const lines = hits.map(m => `[${m.id}] (${m.kind}, ${m.scope}${m.stale ? `, verify: ${m.staleFiles.join(', ')}` : ''}) ${m.title}\n  ${m.content}`);
    return { text: lines.join('\n\n') };
  }
  if (name === 'memory_list') {
    const items = cognitiveMemoryStore.list({ workspacePath: wsPath, limit: args.limit ?? 20 });
    if (!items.length) return { text: 'No saved memories in this workspace or global scope.' };
    return { text: items.map(m => `[${m.id}] (${m.kind}, ${m.scope}, updated_at=${m.updatedAt}) ${m.title}: ${m.content}`).join('\n') };
  }
  if (name === 'memory_forget') {
    if (!args.id || !args.updated_at || !args.content) throw new Error('Review the exact workspace rule before removing it.');
    const res = cognitiveMemoryStore.forget({ id: args.id ?? null, expectedUpdate: args.updated_at, expectedContent: args.content, workspacePath: wsPath });
    // An error, not an answer: the card must not say that something was removed.
    if (!res.removed) throw new Error('No matching rule found to remove. Nothing was removed.');
    return { text: `Removed memory ${res.ids.join(', ')}.` };
  }
  if (name === 'workspace_search') {
    const found = await workspaceIndexManager.searchWorkspace({
      workspacePath: wsPath, query: args.query, pathFilter: args.path_filter ?? null, limit: args.limit ?? 6,
      blockedFolders: agentTools.profileView().blockedFolders ?? [],
    }, signal);
    return { text: searchText(found) };
  }
  throw new Error(`Unknown Strata memory tool: ${name}`);
}

/** The goal engine (agent/goal-chain.mjs): off until the person turns it on in Settings. STRATA_GOAL_ENGINE=1 or 0 decides instead. Read once: a change counts from the next start. */
const goalEnv = /^[01]$/.test(process.env.STRATA_GOAL_ENGINE ?? ''), goalSwitch = () => ({ on: store.get().agentChat?.goalEngine === true, running: GOAL_ENGINE, fixed: goalEnv });
const GOAL_ENGINE = goalEnv ? process.env.STRATA_GOAL_ENGINE === '1' : store.get().agentChat?.goalEngine === true;
let lifecycle, goals = null;
/** What each step tells the open pages, without the rows of the ended goals: they read none, and 200 of them are 53,000 characters. */
const goalBar = (chatId, goal = null) => { const v = goals?.view(chatId); return v ? { ...v, run: { ...v.run, rows: undefined } } : goal; };
const agent = createAgentBridge({
  goalNews: chatId => goals?.news(chatId) ?? null, goalOpen: chatId => !!goals?.isOpen(chatId), goalBar, goalFiles: (chat, dir) => goals?.wire(chat, dir) ?? null, goalEngine: GOAL_ENGINE,
  lifecycle: () => lifecycle,
  contextOptimizer: optimizerSettings,
  tools: () => agentTools.profileView(),
  skillsDir: () => AGENT_SKILLS,
  visualBrowser: () => (visualBrowser.available().found
    ? { api: `http://127.0.0.1:${PORT}/api/visual-browser`, token: visualBrowserToken }
    : null),
  cognitiveMemory: () => (process.env.STRATA_AGENT_MEMORY === '0'
    ? null
    : { api: `http://127.0.0.1:${PORT}/api/internal/memory`, token: cognitiveMemoryToken }),
  onGoal: (chatId, goal) => { goals?.giveWay(chatId, !goal || goal.phase === 'complete'); hub.send('goal', { chatId, goal: goalBar(chatId, goal) }); },
  // The person's thinking budget and sampling reach the agent's model through this endpoint.
  proxyBase: `http://127.0.0.1:${PORT}/api/internal/agent-llm`,
  expertSampling: () => samplingFromExpert(store.get().expert),
  // It moves while a long prompt is read, so the watchdog sees a slow engine as alive.
  engineProgress: instanceId => engineProgressMark(native.readyInstances().find(i => i.id === instanceId), { loadingCounts: true }),
  // Read when the watchdog looks: a change applies to helpers that run already.
  helperLimitMs: () => (helperLimitMin(store.get().agentChat?.helperLimitMin) ?? 0) * 60_000,
  onPlan: (chatId, event, plan) => hub.send('plan', { chatId, event, plan }),
  onQueue: (chatId, queue) => { goals?.queued(chatId, queue); hub.send('queue', { chatId, queue }); },
  onWake: (chatId, requestId) => hub.send('chat-wake', { chatId, requestId }),
  // Every new mode of a chat, before anything of it is in force: to what works without the page, and to all pages.
  onMode: (chatId, pick) => { chatNow.mode(chatId, pick.mode === 'chat' ? 'plan' : pick.mode); hub.send('chat-mode', { chatId, ...pick }); },
  onCard: (chatId, end) => hub.send('agent-card', { chatId, ...end }),
  onHelper: (sessionId, helper) => hub.send('agent', { sessionId, agent: helper }),
  onServe: ({ chatId, instanceId, cancel }) => {
    const instance = native.readyInstances().find(i => i.id === instanceId);
    const task = chatId.startsWith('task:') && (store.get().tasks ?? []).find(t => t.id === chatId.slice(5));
    return instance ? serving.openTurn({ client: task ? `Task: ${task.title}` : 'Strata chat', instance, cancel }) : null;
  },
  dataDir: store.DATA_DIR,
  componentsDir: componentsDirectory(),
  // <install>/host/server -> <install>/harness
  bundledDir: resolve(HERE, '..', '..', 'harness'),
  defaultLocalId: () => native.defaultInstanceId(),
  localInstances: () => native.readyInstances().map(i => ({
    id: i.id, label: i.label, baseUrl: `http://127.0.0.1:${i.port}/v1`, modelId: i.apiModelId, arch: i.arch ?? null,
    context: i.metrics?.engine?.max_context || i.servedContext || i.context || undefined, key: i.key, vision: i.vision,
    drafter: i.drafter ?? i.metrics?.engine?.drafter ?? null,
    reasoningEfforts: Array.isArray(i.metrics?.engine?.reasoning_efforts) ? i.metrics.engine.reasoning_efforts : null,
    reasoningLoopRecovery: i.reasoningLoopRecovery === true,
    // Helpers never outnumber the engine's request slots.
    slots: i.metrics?.live?.slots?.length || i.servedSlots || i.parallel || 1,
    // The agent connects to the tool servers of this model, and waits as long for them as the engine does.
    mcpServers: i.mcpServers,
    mcpTimeoutS: i.mcpTimeoutS ?? null,
  })),
  connections: () => modelProviders.withSecrets().map(c => ({ ...c, models: c.models.map(m => ({ ...m, contextMax: effectiveContext(m, visionProbe.knownContext(c, m.id)), maxOutput: m.maxOutput ?? (c.protocol === 'anthropic' ? visionProbe.knownOutput(c, m.id) : null) ?? null, vision: readsPicturesByDefault(m, visionProbe.known(c, m.id)), reasoning: m.reasoning ?? visionProbe.knownThinks(c, m.id) ?? null })) })),
  log: line => console.log(line),
});
// Before the first profile is written.
setCompactionChoice(store.get().agentChat);
/** For the Settings line that says in tokens where the summary starts. */
function compactionModelLine() {
  const list = native.readyInstances();
  const inst = list.find(i => i.id === native.defaultInstanceId()) ?? list[0] ?? null;
  const context = inst?.metrics?.engine?.max_context ?? inst?.context ?? 0;
  if (!inst || !(context > 0)) return null;
  const thresholdTokens = compactionThreshold(context, localOutputBudget(context));
  return { name: inst.label || inst.apiModelId, context, thresholdTokens, percent: Math.round((thresholdTokens / context) * 100) };
}
const saveAgentChat = patch => store.update({ agentChat: { ...store.get().agentChat, ...patch } });
let storageChanging = false;
let modelOperations = 0;   // while one works the models folder does not change, and none begins while it changes
const requestQueue = new RequestQueue(n => monitor.queueWaiting(n));
let runtimeModels;
const engineChoice = () => ({ beginner: store.get().beginner, expert: engine.params(), extra: store.get().configExtra ?? {} });
const rawSend = hub.send.bind(hub);
hub.send = (event, payload) => {
  if(event==='models' && runtimeModels){
    runtimeModels.adopt(payload.loaded,engineChoice());
    rawSend('runtime',runtimeModels.state());rawSend(event,runtimeModels.libraryState(payload));
  } else rawSend(event, payload);
};

/* --- boot */

const boot = await looking;
models.init(hub);
engine.init(hub);
monitor.init(hub, boot);
monitor.setLiveProbe(() => native.hasActiveWork());
serving.init(hub, { port: PORT, host: HOST });
runtimeModels=createRuntimeModels({hardware:()=>hardware.cachedHardware()??boot,library:()=>models.library(),requests:()=>serving.state().requests,real:models.REAL,changed:value=>{
  if(!models.REAL){const primary=value.instances.find(i=>i.id===value.defaultId);if(store.get().loaded!==(primary?.variantId??null))store.update({loaded:primary?.variantId??null});}
  rawSend('runtime',value);rawSend('models',runtimeModels.libraryState(models.library()));
}});
runtimeModels.adopt(models.library().loaded,engineChoice());
function runtimeState(){
  if(models.REAL)runtimeModels.adopt(models.library().loaded,engineChoice());
  return runtimeModels.state();
}

const backend = await detectBackend({ force: true });

console.log(`strata host  ·  http://${HOST}:${PORT}`);
console.log(`hardware     ·  ${boot.accelerator.label} / ${boot.accelerator.backend} / ${boot.cpu.cores} cores / ${Math.round(boot.memory.totalGb)} GB`);
const printInference = engine => console.log(`inference    ·  ${models.REAL ? inferenceLine({ backend, engine, settled: bundledEngineSettled }) : 'simulated (design iteration) — set STRATA_REAL_ENGINE=1 for a real engine'}`);
if (models.REAL && control && backend.kind === 'unavailable' && bundledEngineSettled) void control.engine().catch(() => null).then(printInference);
else printInference(null);
console.log(`models dir   ·  ${store.MODELS_DIR}`);
console.log(`workspace    ·  ${WORKSPACE}`);

/* --- data */

function setupState() {
  const s = store.get();
  return {
    complete: !!s.setup.complete,
    dismissed: !!s.setup.dismissed,
    choices: s.setup.choices ?? {},
    step: s.setup.step ?? 1,
    flowVersion: 2,
    completedAt: s.setup.completedAt,
    history: s.setup.history ?? [],
    app: { version: appVersion(), modelsDir: store.MODELS_DIR, dataDir: store.DATA_DIR, modelsDirNotice: store.MODELS_DIR_NOTICE },
  };
}

function saveSetup(patch) {
  store.update({ setup: { ...store.get().setup, flowVersion: 2, ...patch } });
  const next = setupState();
  hub.send('setup', next);
  return next;
}

/** Skills of the Skills page, a folder each. */
const CREATED_SKILLS = join(store.DATA_DIR, 'skills');
/** What the agent scans: global skills only, written by syncAgentSkills (never mutated per-turn so concurrent chats never clash). */
const AGENT_SKILLS = join(store.DATA_DIR, 'agent', 'skills-live');
/** Per-workspace isolated skill directories so workspace-scoped skills never overwrite each other on disk. */
const AGENT_WORKSPACE_SKILLS = join(store.DATA_DIR, 'agent', 'skills-workspaces');
/** Skill id -> the folder a written or added skill lives in, so the files beside its SKILL.md go to the agent too (#6245). Kept here, not on the
 *  skill, which the page receives. */
let skillFolders = new Map();
/** A skill could not be read and has no earlier text: the next message reads the folders again. */
let unreadSkills = false;
const workspaceImports = skillImports(WORKSPACE, requireUnusedSkillId);

function readSkillFolder(full, source) {
  const name = basename(full);
  const md = join(full, 'SKILL.md');
  const info = lstatSync(md, { throwIfNoEntry: false });
  if (!info?.isFile()) return null;
  return {
    id: (source === 'created' ? 'my-' : 'ws-') + name,
    ...folderSkill(name, readFileSync(md, 'utf8'), source),
    source,
    enabled: source === 'created', // a folder nobody has looked at is never on by itself
    sizeKb: Number(Math.max(0.1, info.size / 1024).toFixed(1)),
  };
}

function withSkillSettings(skill, preferences, edit, previous) {
  const original = skill.originalBody ?? skill.body;
  const row = {
    ...skill, ...edit,
    enabled: preferences?.enabled ?? skill.enabled,
    onlyIn: preferences?.onlyIn ?? null,
    useCount: previous?.useCount ?? 0,
    lastUsedAt: previous?.lastUsedAt ?? null,
  };
  if (row.source === 'workspace' && row.body !== original) row.originalBody = original;
  else delete row.originalBody;
  return row;
}

function skills(previous) {
  const bundled = [
    {
      id: 'commit-messages',
      body: `Write the commit message for the staged change.

Subject line: conventional commits, imperative mood, at most 72 characters.
Body: one paragraph explaining why the change was made, not what changed —
the diff already says what changed. Wrap at 72 columns.

If the diff contains more than one unrelated change, say so instead of
inventing a single narrative for it.`,
      name: 'Commit messages',
      description: 'Writes conventional-commit messages from a diff, with a scope line and a why-paragraph.',
      source: 'bundled',
      enabled: true,
      triggers: ['commit', 'git message', 'stage these changes'],
      sizeKb: 3.2,
    },
    {
      id: 'code-review',
      body: `Review the code that follows and report findings.

Correctness first: wrong results, unhandled cases, races, resource leaks.
Then security. Then clarity. Style last, and only where it hides a bug.

For each finding give the line, what is wrong, and what would fix it. If the
code is fine, say that plainly rather than inventing minor notes to seem
useful. Never restate what the code does.`,
      name: 'Code review',
      description: 'Reviews a file or diff for correctness first, style second, and reports findings with line numbers.',
      source: 'bundled',
      enabled: true,
      triggers: ['review this', 'find bugs', 'check my code'],
      sizeKb: 5.6,
    },
    {
      id: 'release-notes',
      body: `Turn the merged commits into release notes a user would understand.

Group by Feature, Fix, and Breaking change. Write for someone who uses the
product, not someone who wrote it: no commit hashes, no internal file names,
no "refactored X".

Omit anything with no user-visible effect. If nothing user-visible shipped,
say so in one line rather than padding.`,
      name: 'Release notes',
      description: 'Turns merged commits into user-facing release notes grouped by feature, fix and breaking change.',
      source: 'bundled',
      enabled: false,
      triggers: ['release notes', 'changelog', 'what shipped'],
      sizeKb: 2.8,
    },
    {
      id: 'hardware-report',
      body: `Explain what this machine can run, in plain language.

Lead with the verdict: which model classes will run comfortably, which will be
tight, which will not fit. Then the evidence — CPU, accelerator, memory — in
that order of importance to the reader.

Avoid jargon a non-technical person would not know: "unified memory", not
"UMA"; "graphics memory", not "VRAM". Give sizes in GB and say what they mean
for the choice being made.`,
      name: 'Hardware report',
      description: 'Explains what this machine can run, in plain language, from the detected CPU, GPU and memory.',
      source: 'bundled',
      enabled: true,
      triggers: ['can this run', 'my hardware', 'how fast'],
      sizeKb: 2.1,
    },
  ];

  // The app's own folder and the workspace's skills folder, both `<name>/SKILL.md`.
  const extra = [];
  const folders = new Map();
  for (const [dir, source] of [[CREATED_SKILLS, 'created'], [join(WORKSPACE, 'skills'), 'workspace']]) {
    try {
      if (!lstatSync(dir, { throwIfNoEntry: false })?.isDirectory()) continue;
      for (const entry of readdirSync(dir, { withFileTypes: true })) {
        if (!entry.isDirectory()) continue;
        const full = join(dir, entry.name);
        let skill;
        try { skill = readSkillFolder(full, source); }
        catch (e) {   // a file that a scanner holds must not take the others away; on a refresh it keeps its last text
          skill = previous?.find(s => s.id === (source === 'created' ? 'my-' : 'ws-') + entry.name) ?? null;
          if (!skill) unreadSkills = true;
          console.warn(`skills · could not read "${entry.name}":`, e.message);
        }
        if (!skill) continue;
        folders.set(skill.id, full);
        extra.push(skill);
      }
    } catch (e) {
      // At the start the others count; on a refresh the failure is told and the list stays.
      if (previous) throw e;
      console.warn('skills · could not read the skills folder:', e.message);
    }
  }
  skillFolders = folders;
  const saved = store.get();
  const known = new Map(previous?.map(s => [s.id, s]));
  const removed = new Set(Array.isArray(saved.removedSkills) ? saved.removedSkills : []);
  return [...bundled.filter(s => !removed.has(s.id)), ...extra].map(s =>
    withSkillSettings(s, saved.skillPreferences?.[s.id], saved.skillEdits?.[s.id], known.get(s.id)));
}

let skillState = skills();

function skillPreferences(body, current) {
  const enabled = body.enabled === undefined ? current.enabled : body.enabled;
  const onlyIn = body.onlyIn === undefined ? current.onlyIn ?? null : body.onlyIn;
  if (typeof enabled !== 'boolean') throw new Error('Choose whether to enable the skill.');
  if (onlyIn !== null && onlyIn !== current.onlyIn && !workspaces.some(w => w.id === onlyIn)) throw new Error('Choose an available workspace.');
  return { enabled, onlyIn };
}

function saveSkillSettings(id, preferences, edit) {
  const saved = store.get();
  const skillEdits = { ...saved.skillEdits };
  if (Object.keys(edit).length) skillEdits[id] = edit;
  else delete skillEdits[id];
  store.updatePersisted({ skillPreferences: { ...saved.skillPreferences, [id]: preferences }, skillEdits });
}

// A folder can be away for a while. Only a deliberate removal clears its edits and scope.
function requireUnusedSkillId(id) {
  const saved = store.get();
  if (!saved.skillPreferences?.[id] && !Object.keys(saved.skillEdits?.[id] ?? {}).length) return;
  const next = id.startsWith('ws-') ? 'Choose a different folder name' : 'Choose a different skill name';
  throw Object.assign(new Error(`Strata has saved changes for “${id.slice(3)}”. ${next} or restore the original folder.`),
    { code: 'skill-already-exists' });
}

// The caller has reserved the new folder and takes it back when this throws. No other folder is read: a failure there would invite a second add.
function saveNewSkill(id, preferences, edit) {
  const created = id.startsWith('my-');
  if (created) requireUnusedSkillId(id);
  const full = join(created ? CREATED_SKILLS : join(WORKSPACE, 'skills'), id.slice(3));
  const skill = readSkillFolder(full, created ? 'created' : 'workspace');
  if (!skill) throw new Error('Could not read the new SKILL.md.');
  const row = withSkillSettings(skill, preferences, edit);
  saveSkillSettings(id, preferences, edit);
  skillFolders.set(id, full);
  skillState = [...skillState.filter(s => s.id !== id), row];
}

function publishSkills() {
  syncAgentSkills();
  hub.send('skills', skillState);
}

/**
 * Write global skills into `AGENT_SKILLS` and workspace-scoped (`onlyIn`) skills into their own isolated
 * directories under `AGENT_WORKSPACE_SKILLS`. Called only at startup and when skills are edited — never
 * per turn — so concurrent chats in different workspaces cannot overwrite each other's skills on disk.
 */
function syncAgentSkills() {
  try {
    syncScopedSkills({ globalDir: AGENT_SKILLS, workspacesDir: AGENT_WORKSPACE_SKILLS, skills: skillState, folders: skillFolders });
  } catch (e) { console.warn('skills · could not write the agent skills folder:', e.message); }
}

/** Counts the skills whose triggers matched ("used in N conversations"). */
function noteSkillUse(selected) {
  const hit = new Set(selected.map(s => s.id));
  skillState = skillState.map((s) => {
    if (!hit.has(s.id)) return s;
    return { ...s, useCount: (s.useCount ?? 0) + 1, lastUsedAt: new Date().toISOString() };
  });
  if (hit.size) hub.send('skills', skillState);
}

/* --- prompt */
const SYSTEM_PROMPT = `You are Strata, a local inference assistant running entirely on this computer.
Answer plainly and briefly. Use only tools actually offered to you. Ask for file content when no file tool is available.
Say when you do not know. Never claim to have done something you have not done.`;

/** Files for the tool proposal of the demo: they exist. */
function readableCandidates(root = WORKSPACE, depth = 3) {
  const out = [];
  const walk = (dir, at) => {
    if (at > depth || out.length > 60) return;
    let entries;
    try {
      entries = readdirSync(dir, { withFileTypes: true });
    } catch {
      return;
    }
    for (const e of entries) {
      if (out.length > 60) return;
      if (e.name.startsWith('.') || e.name === 'node_modules') continue;
      const full = join(dir, e.name);
      const rel = full.slice(root.length + 1);
      if (e.isDirectory()) walk(full, at + 1);
      else if (/\.(md|txt|json|ts|tsx|mjs|js|css)$/.test(e.name)) out.push(rel);
    }
  };
  walk(root, 0);
  return out;
}

syncAgentSkills();
/* The folder each chat works in. */
const chatAttachments = createAttachments();
const nativeDrops = createNativeDrops();
const uploads = createUploads({ dir: join(store.DATA_DIR, 'uploads'), folderOf: chatId => chatRoot(chatId), attachments: chatAttachments });
const PREVIEWS_DIR = join(store.HOME, 'previews');
const INCOMING_ENGINE_DIR = join(store.DATA_DIR, 'incoming-engine');
function runHousekeeping() {
  try { uploads.sweep(); } catch { }
  try { sweepPreviews(PREVIEWS_DIR); } catch { }
  try { sweepIncomingEngines(INCOMING_ENGINE_DIR); } catch { }
  try { sweepShellOutputs(tmpdir()); } catch { }
}
runHousekeeping();
const housekeepingTimer = setInterval(runHousekeeping, 6 * 3600_000);
housekeepingTimer.unref?.();
const chatFolders = createChatFolders({ file: join(store.DATA_DIR, 'chat-folders.json') });
const chatNow = createChatNow({ saved: id => chatStore.summary(id)?.preferences, folder: chatRoot, localId: () => { try { return localModel().id; } catch { return null; } }, changed: (id, mode) => goals?.mode(id, mode) });
lifecycle = chatLifecycle({
  dataDir: store.DATA_DIR, library: chatStore, agent, over: chat => !!goals && !goals.knows(chat),
  async discard(id) {
    await chatRecovery.discard(id);
    chatFolders.clear(id);
    chatAttachments.take(id);
    helperRecords.forget(id);
    await goals?.discard(id); chatNow.forget(id);
  },
});
await lifecycle.drain();
/* The agent gets the rules from plugins/strata-rules.mjs, the plain chat in its prompt. */
const userRules = createUserRules({ file: rulesFile(store.DATA_DIR) });
/** Where a chat's files are: its chosen folder, else the one its agent worked in, else the default workspace. Every file route asks here. */
function chatRoot(chatId, workspaceId, ignoreOverride = false) {
  const saved = chatStore.summary(chatId);
  if (saved?.trashedAt || chatStore.deleted(chatId)) throw new Error('Restore this conversation before using files.');
  const chosen = !ignoreOverride && chatFolders.info(chatId);
  if (chosen) {
    if (!chosen.exists) throw new Error('The selected folder is missing. Choose another folder for this chat.');
    return chosen.path;
  }
  const key = saved?.workspace || workspaceId || 'root';
  const exact = workspaces.filter(w => w.path === key || w.id === key);
  const known = exact.length ? exact : workspaces.filter(w => w.aliases?.includes(key));
  const folder = known.length === 1 && known[0];
  if (!folder || (workspaceId && folder.id !== workspaceId) || !statSync(folder.path, { throwIfNoEntry: false })?.isDirectory())
    throw new Error('The workspace changed or is unavailable. Choose a folder for this chat. Your draft is kept.');
  return folder.path;
}

function saveWorkspaces() {
  try { savedWorkspaces.get(); savedWorkspaces.set(workspaces); } catch { /* still held: onRead saves it */ }
  workspacesChanged();
}
function workspacesChanged() {
  syncAgentSkills();   // a skill of one project names its folder
  hub.send('workspaces', { workspaces });
}

const SKIP_DIRS = new Set(['node_modules', '.git', '.npm-cache', '.strata', '.shots', 'dist', '.vite', '__pycache__', '.cache']);

function workspaceListing(root = WORKSPACE) {
  const entries = [];
  const walk = (dir, prefix = '', depth = 0) => {
    if (depth > 2) return;
    let names = [];
    try {
      names = readdirSync(dir);
    } catch {
      return;
    }
    for (const name of names.slice(0, 60)) {
      if (SKIP_DIRS.has(name) || name.startsWith('.DS')) continue;
      const full = join(dir, name);
      let st;
      try {
        st = statSync(full);
      } catch {
        continue;
      }
      const rel = prefix ? `${prefix}/${name}` : name;
      if (st.isDirectory()) {
        entries.push({ path: rel, kind: 'dir' });
        walk(full, rel, depth + 1);
      } else {
        entries.push({ path: rel, kind: 'file', sizeKb: st.size / 1024, updatedAt: st.mtime.toISOString() });
      }
    }
  };
  walk(root);
  entries.sort((a, b) =>
    a.kind === b.kind ? a.path.localeCompare(b.path) : a.kind === 'dir' ? -1 : 1,
  );
  return { path: root, entries };
}

/* --- chat */

function clientName(req) {
  const ua = req.headers['user-agent'] ?? '';
  const header = req.headers['x-strata-client'];
  if (typeof header === 'string' && header) return header;
  if (/curl/i.test(ua)) return 'curl';
  if (/python|httpx|requests/i.test(ua)) return 'Python client';
  if (/node|undici|axios/i.test(ua)) return 'Node client';
  if (/strata/i.test(ua)) return 'Strata chat';
  return 'Local client';
}

async function runRemoteTurn({ selection, clientRequestId, message, history, images = [], thinking, onFrame, signal, workspaceId }) {
  const controller = new AbortController();
  const requestSignal = signal ? AbortSignal.any([signal, controller.signal]) : controller.signal;
  let entry, bound = false;
  const started = Date.now();
  try {
    const { connection, model } = modelProviders.resolve(selection);
    await askBeforeTurn(connection, model, connection.protocol === 'openai-chat' ? ['reasoning'] : []);
    const appliedSkills = selectSkills(skillState, message, workspaceId);
    entry = serving.open({ client: 'Strata chat', endpoint: connection.protocol === 'anthropic' ? '/messages' : connection.protocol === 'openai-responses' ? '/responses' : '/chat/completions', model: `${connection.name} · ${model.name}`, cancel: () => controller.abort(new DOMException('Cancelled by the user', 'AbortError')) });
    serving.mark(entry.id, { state: 'generating' });
    const result = await modelProviders.stream({ selection, message: withSkills(skillState, message, workspaceId), history: historyWithSkills(skillState, history, workspaceId), images, thinking, signal: requestSignal, systemPrompt: ['You are Strata, a helpful assistant. Answer clearly. Do not claim to have read files or performed actions unless their results are included in the conversation.', userRules.promptBlock()].filter(Boolean).join('\n\n'), onFrame: frame => {
      if (frame.type === 'start') { bound = true; noteSkillUse(appliedSkills); }
      if (frame.type === 'done') serving.mark(entry.id, { tokensIn: frame.tokensIn, tokensOut: frame.tokensOut, usageSource: frame.usageSource });
      onFrame({ ...frame, requestId: entry.id, model: model.name, contextMax: effectiveContext(model, visionProbe.knownContext(connection, model.id)) ?? model.contextMax, remoteModel: true, ...(frame.type === 'start' ? { skills: appliedSkills.map(s => s.name) } : {}) });
    } });
    serving.mark(entry.id,{tps:result.tps??null});
    serving.finish(entry.id, { tokensOut: result.tokensOut, durationMs: Date.now() - started });
    return result;
  } catch (err) {
    const message = requestSignal.aborted ? 'Request cancelled. Partial output is preserved.' : err.name === 'TimeoutError' ? 'The model API timed out. Try again.' : err.message;
    if (entry) serving.finish(entry.id, { durationMs: Date.now() - started, error: message });
    // The renderer only adopts Serving's id on start. A refused connection
    // fails before that handshake and still belongs to the original request.
    const unavailable = !requestSignal.aborted && (err.code === 'remote-unavailable' || err.name === 'TimeoutError');
    onFrame({ type: 'error', message, requestId: bound ? entry.id : clientRequestId, interrupted: bound,
      ...(unavailable ? { code: 'remote-unavailable' } : {}) });
    return { error: message };
  }
}

/** What the agent asks about the page behind a writer: is it away, and that another page has taken the turn (chat-channel.mjs). */
const pageOf = (write, res) => Object.assign(write, { away: () => res().away === true, taken: () => res().taken?.() });

/** One agent turn, as the frames the chat shows. */
async function runAgentTurn({ res, controller, chatId, body, message, workspaceId, images = [], journal, admission, modeN }) {
  const requestId = body.requestId;
  const write = frame => {
    journal?.frame(frame);
    writeFrame(res, frame);
  };
  pageOf(write, () => res);
  const cwd = chatRoot(chatId, workspaceId);
  if (unreadSkills) { unreadSkills = false; try { skillState = skills(skillState); publishSkills(); } catch { unreadSkills = true; } }
  const effectiveWorkspaceId = workspaceId || 'root';
  const rawUserMessage = message;
  let choice;
  if (body.remoteModel) {
    choice = { connectionId: String(body.remoteModel.connectionId), modelId: String(body.remoteModel.modelId) };
    // Asked before the agent is built, so a picture never goes to a server that cannot read it.
    let own;
    try { own = modelProviders.resolve(choice); } catch (e) { if (e.code === 'file-held') { write({ type: 'error', message: e.message }); return; } }
    if (own) await askBeforeTurn(own.connection, own.model, ['vision', 'reasoning']);
  }
  else {
    try { choice = { instanceId: localModel(body.nativeModelId).id }; }
    catch (e) { write({ type: 'error', message: plainNoModel(e.message) }); return null; }
  }
  // A mode picked since the message was sent is newer. When it is wider the message still begins in the one it was sent in; a goal goes on in the mode of the chat and brings its own.
  const chatMode = agent.sayMode(chatId, { mode: body.mode, n: modeN }), narrow = narrower(body.mode, chatMode), brings = narrow !== chatMode && /^\/goal\s/i.test(message.trim());
  body.mode = brings ? agent.sayMode(chatId, { mode: narrow, n: agent.modeNumber(chatId) }) : narrow;
  chatNow.message(chatId, { choice, mode: brings ? narrow : chatMode, thinking: typeof body.thinking === 'string' ? body.thinking : null, thinkingBudget: Number.isFinite(body.thinkingBudget) ? body.thinkingBudget : 0, workspaceId });
  if (!admission.proceed()) {
    write({ type: 'done', requestId, finishReason: 'aborted', cancelled: true, usageSource: 'unavailable' });
    return;
  }
  try {
    const selected = body.stagedPdfs ? stagedPdfs(chatRoot(chatId), body.stagedPdfs) : [];
    // A new goal carries the attached files like a message; "/goal pause" and the others leave them for the next one.
    const command = /^\//.test(message.trim()), goalText = /^\/goal\s+(\S[\s\S]*)$/i.exec(message.trim())?.[1];
    // `words`: where the person's own words end and the attached files begin.
    const goalWords = /^\/goal\s+([\s\S]*)$/i.exec(String(body.message ?? '').trimStart().slice(0, body.words > 0 ? body.words : undefined))?.[1].trim() || undefined;
    const newGoal = !!goalText && goalVerb(goalWords ?? goalText) === 'new';
    const attached = command && !newGoal ? [] : [...new Set([...selected, ...chatAttachments.take(chatId)])];
    if (attached.length) message = newGoal ? '/goal ' + withAttachments(goalText, attached) : withAttachments(message, attached);
    // Per-chat workspace-scoped skills: injected for THIS chat only without mutating shared AGENT_SKILLS on disk.
    const wsScopedSkills = skillState.filter(s => s.enabled && s.onlyIn === effectiveWorkspaceId && typeof s.body === 'string' && s.body.trim());
    if (wsScopedSkills.length && !/^\//.test(message.trim()) && !message.startsWith('SCRIPT:')) {
      const matchedWsSkills = selectSkills(wsScopedSkills, rawUserMessage, effectiveWorkspaceId);
      if (matchedWsSkills.length) {
        message = withSkills(wsScopedSkills, message, effectiveWorkspaceId);
        noteSkillUse(matchedWsSkills);
      }
      if (!agent.sessionOf(chatId)) {
        const matchedIds = new Set(matchedWsSkills.map(s => s.id));
        const remaining = wsScopedSkills.filter(s => !matchedIds.has(s.id));
        if (remaining.length) {
          const wsDir = join(AGENT_WORKSPACE_SKILLS, safeWorkspaceDirName(effectiveWorkspaceId));
          const lines = remaining.map(s => `- ${s.name}: ${s.description || 'Workspace skill'} (${join(wsDir, skillSlug(s.id.replace(/^(?:ws|my)-/, '') || s.name), 'SKILL.md')})`);
          message = `${message}\n\n[Workspace-scoped skills available for this workspace]\n${lines.join('\n')}`;
        }
      }
    }
    // What was remembered goes to the first message of a new session, never into the system prompt: that keeps the cached beginning. The bridge asks when it knows that the session is new.
    const recallNote = process.env.STRATA_AGENT_MEMORY === '0' || message.startsWith('SCRIPT:') ? null : () => {
      try {
        const recalled = cognitiveMemoryStore.recallForFirstTurn({ message: rawUserMessage, workspacePath: cwd });
        return recalled.block ? recalled : null;   // the bridge says which rules went along
      } catch { return null; }
    };
    const goalLine = /^\/goal(?:\s+([\s\S]*))?$/i.exec(message.trim());
    const planLine = /^\/plan(?:\s+([\s\S]*))?$/i.exec(message.trim());
    const researchLine = /^\/research(?:\s+([\s\S]*))?$/i.exec(message.trim());
    const compactLine = /^\/compact\s*$/i.test(message.trim());
    const turnOptions = {
      chatId, requestId, message, workspacePath: cwd, choice, images, admission, recallNote,
      mode: body.mode,
      thinking: typeof body.thinking === 'string' ? body.thinking : null,
      thinkingBudget: Number.isFinite(body.thinkingBudget) ? body.thinkingBudget : 0,
      ...agentHistory(body),
      onFrame: write, onDetachedFrame: journal?.frame, signal: controller.signal,
    };
    const startPlan = typeof body.planId === 'string' && body.message === '/plan start';
    if (goals && startPlan && (goals.holds(cwd) || goals.isOpen(chatId))) throw new Error(OPEN);
    const planNow = startPlan ? agent.planState(chatId) : null;   // no plan: planGoal says why
    if (planNow && body.planRevision && body.planRevision !== planNow.updatedAt)
      throw new Error('This plan changed. Review the latest version in this chat.');
    const planGoals = goals && planNow && planNow.id === body.planId && ['proposed', 'approved'].includes(planNow.state);   // a plan that ran as a goal of the old kind goes on as one
    const goalReply = planGoals ? goals.answer(chatId, planAsGoals(planNow, TEXT.ofPlan), chatNow.of(chatId)) : goals && goalLine ? goals.answer(chatId, goalWords ?? (goalLine[1] ?? '').trim(), { ...chatNow.of(chatId), images, files: goalWords ? goalLine[1].replace(goalWords, () => '').trim() : '' }) : null;
    if (planGoals && goals.isOpen(chatId)) agent.planControl({ chatId, planId: body.planId, action: 'handed' });
    if (goalReply !== null) {
      for (const frame of [{ type: 'queued', requestId }, { type: 'start', requestId, model: '', contextMax: 0, demo: false, remoteModel: false, agent: true, mode: turnOptions.mode, skills: [] }, { type: 'delta', ...goalReply }, { type: 'done', finishReason: 'stop', tokensIn: null, tokensOut: null, usageSource: 'unavailable', durationMs: 0 }]) write(frame);
      admission?.finishCommand('completed'); return null;
    }
    const result = startPlan ? await agent.planGoal({ ...turnOptions, planId: body.planId })
      : compactLine ? await agent.compactCommand(turnOptions)
      : researchLine ? await agent.researchCommand({ ...turnOptions, line: researchLine[1] ?? '' })
      : planLine ? await agent.planCommand({ ...turnOptions, line: planLine[1] ?? '' })
      : goalLine ? await agent.goalCommand({ ...turnOptions, line: goalLine[1] ?? '', words: goalWords }) : await agent.runTurn(turnOptions);
    admission?.finishCommand(result?.error ? 'interrupted' : 'completed');
    return result;
  } catch (err) {
    const plain = plainTurnFailure(err);
    write({ type: 'error', message: plain.message, ...(plain.details ? { details: plain.details } : {}), code: plain.code });
    return null;
  }
}

/** Why the agent does not start on a local model with a small window, or null. */
function agentWindowNoteFor(body) {
  if (body?.remoteModel || !(native.hasLive() || body?.nativeModelId)) return null;
  let window = 0;
  try { window = Number(native.resolveInstance(body.nativeModelId ?? native.state().defaultId)?.context) || 0; } catch { return null; }
  const verdict = agentWindowVerdict(window);
  return verdict.ok ? null : agentWindowNote(verdict);
}
async function runTurn({ message, history = [], onFrame, signal, client, clientRequestId, workspaceId = null, sessionId = null, remoteModel = null, runtimeModelId = undefined, nativeModelId, images=[], useTools=false, thinking='medium', thinkingBudget=0 }) {
  if (remoteModel) return runRemoteTurn({ selection: remoteModel, clientRequestId, message, history, images, thinking, onFrame, signal, workspaceId });
  if (native.hasLive() || nativeModelId) {
    let instance;
    try { instance = localModel(nativeModelId); }
    catch (e) { const message = plainNoModel(e.message); onFrame({ type: 'error', message }); return { error: message }; }
    const started = Date.now(), cancel = new AbortController(), window = () => instance.metrics?.engine?.max_context ?? instance.context;
    const entry = serving.open({ client: client ?? 'Strata chat', endpoint: '/chat/completions', model: instance.apiModelId, instanceId: instance.id, gpuIds: instance.gpus.map(String), cancel: () => cancel.abort() });
    try {
      serving.mark(entry.id, { state: 'generating' });
      const applied = selectSkills(skillState, message, workspaceId);
      const result = await proxyCompletion({
        baseUrl: `http://127.0.0.1:${instance.port}/v1`, modelId: instance.apiModelId, window: window(), authorization: instance.key,
        message: withSkills(skillState, message, workspaceId), history: historyWithSkills(skillState, history, workspaceId), images,
        extra: { strata_mcp: useTools === true, ...(thinkingBudget > 0 && String(thinking).toLowerCase() !== 'off' ? { reasoning_budget_tokens: thinkingBudget } : {}), reasoning_effort: effortWord(instance, thinking) },
        systemPrompt: [SYSTEM_PROMPT, userRules.promptBlock()].filter(Boolean).join('\n\n'),
        signal: signal ? AbortSignal.any([signal, cancel.signal]) : cancel.signal,
        onFrame: frame => onFrame({ ...frame, requestId: entry.id, model: instance.label, contextMax: window(), skills: applied.map(s => s.name) }),
      });
      serving.mark(entry.id, { ...result });
      serving.finish(entry.id, { tokensOut: result.tokensOut, durationMs: Date.now() - started });
      return result;
    } catch (e) {
      native.noteRefusal(instance.id, e.message);
      serving.finish(entry.id, { durationMs: Date.now() - started, error: e.message });
      onFrame({ type: 'error', message: e.message, requestId: entry.id, interrupted: true, cancelled: cancel.signal.aborted || signal?.aborted || e.cancelled });
      return { error: e.message };
    }
  }
  runtimeState();
  let instance;
  try{instance=runtimeModels.resolve(runtimeModelId,{chatDefault:runtimeModelId===undefined});}
  catch(err){onFrame({type:'error',message:err.message});return {error:err.message};}
  const v = variant(instance.variantId);

  if (!v) {
    onFrame({ type: 'error', message: 'No model is loaded. Pick one in Models, then try again.' });
    return;
  }

  const controller = new AbortController();
  const requestSignal = signal ? AbortSignal.any([signal, controller.signal]) : controller.signal;
  const entry = serving.open({ client: client ?? 'Strata chat', endpoint: '/chat/completions', model: instance.apiModelId, instanceId:instance.id, gpuIds:instance.gpuIds, cancel: () => controller.abort(new DOMException('Cancelled by the user', 'AbortError')) });
  const started = Date.now();
  let result = { tokensIn: null, tokensOut: null };
  let firstTokenMs = null;

  try {
    onFrame({ type: 'queued', requestId: entry.id });
    await (models.REAL?requestQueue:runtimeModels.queue(instance.id)).run(requestSignal, async () => {
      requestSignal.throwIfAborted();
      if(!runtimeModels.state().instances.some(i=>i.id===instance.id))throw new Error('This model was unloaded before dispatch.');
      runtimeModels.update(instance.id,{phase:'reading'});
      // Asked again here: a skill can have been switched off while the request waited.
      const appliedSkills = selectSkills(skillState, message, workspaceId);
      const systemPrompt = [SYSTEM_PROMPT, userRules.promptBlock()].filter(Boolean).join('\n\n');   // the skills go with the message
      serving.mark(entry.id, { state: 'generating' });
      const contextMax = instance.memory.context;
      const modelMonitor=models.REAL?monitor:{
        progressOutput:()=>{},
        beginReading:(total)=>runtimeModels.update(instance.id,{phase:'reading',prompt:{done:0,total,pct:0}}),
        progressReading:(done)=>{const total=runtimeModels.state().instances.find(i=>i.id===instance.id)?.prompt.total??0;runtimeModels.update(instance.id,{prompt:{done,total,pct:total?done/total*100:0}});},
        beginGenerating:()=>runtimeModels.update(instance.id,{phase:'generating'}),
        beginThinking:()=>runtimeModels.update(instance.id,{phase:'thinking'}),
      };
      try {
        result = await streamChat({
          message: withSkills(skillState, message, workspaceId),
          history: historyWithSkills(skillState, history, workspaceId),
          systemPrompt,
          modelLabel: v.label,
          candidates: readableCandidates(),
          onFrame: (frame) => {
            if(frame.type==='stats'||frame.type==='done')modelMonitor.progressOutput(frame.tokensOut);
            // A `tool` frame is a proposal and comes before the prompt is read. The engine says its own time in the done frame.
            if (firstTokenMs === null && (frame.type === 'delta' || frame.type === 'reasoning')) {
              firstTokenMs = Date.now() - started;
            }
            if (frame.type === 'done' && typeof frame.ttftMs === 'number') firstTokenMs = frame.ttftMs;
            if (frame.type === 'start') {
              // The demo proves nothing about a skill.
              if (!frame.demo) noteSkillUse(appliedSkills);
              serving.mark(entry.id, { tokensIn: frame.promptTokens ?? null, usageSource: frame.demo ? 'demo' : 'unavailable' });
            }
            if (frame.type === 'done') {
              serving.mark(entry.id, { tokensIn: frame.tokensIn, tokensOut: frame.tokensOut, usageSource: frame.usageSource });
            }
            onFrame({ ...frame, ...(frame.type==='done'?{ttftMs:firstTokenMs}:{}), requestId: entry.id, model: v.label, contextMax, ...(frame.type === 'start' ? { skills: frame.demo ? [] : appliedSkills.map(s => s.name) } : {}) });
          },
          signal: requestSignal,
          engine: {
            variantId: v.id,
            beginReading: (tokens, id) => modelMonitor.beginReading(tokens, id),
            progressReading: (done) => modelMonitor.progressReading(done),
            beginGenerating: () => modelMonitor.beginGenerating(),
            beginThinking: () => modelMonitor.beginThinking(),
          },
        });
        requestSignal.throwIfAborted();
        serving.mark(entry.id,{cachedTokens:result.cachedTokens??null,tps:result.tps??null,promptTps:result.promptTps??null,hitRate:result.hitRate??null,pcieShare:result.pcieShare??null,finishReason:result.finishReason??null});
        serving.finish(entry.id, {
          tokensOut: result.tokensOut,
          durationMs: Date.now() - started,
        });
        runtimeModels.update(instance.id,{phase:'idle',outputTps:result.tps??0,promptTps:result.promptTps??0,context:{usedTokens:(result.tokensIn??0)+(result.tokensOut??0),maxTokens:contextMax,pct:((result.tokensIn??0)+(result.tokensOut??0))/contextMax*100}});
        if(models.REAL)monitor.record({
          tokensIn: result.tokensIn,
          tokensOut: result.tokensOut,
          durationMs: Date.now() - started,
          ttftMs: firstTokenMs ?? undefined,
          cachedTokens: result.cachedTokens,
          tps: result.tps,
          usageSource: result.usageSource,
        });
        if(models.REAL){monitor.setRecordedContext({ ...result, requestId: entry.id, sessionId });monitor.idle();}
      } catch (error) {
        runtimeModels.update(instance.id,{phase:'idle'});
        if(models.REAL)monitor.idle(requestSignal.aborted ? 'Request cancelled' : 'Last request failed');
        throw error;
      }
    });
    return result;
  } catch (err) {
    const message = requestSignal.aborted ? 'Request cancelled. Partial output is preserved.' : err.message;
    serving.finish(entry.id, { durationMs: Date.now() - started, error: message });
    onFrame({ type: 'error', message, requestId: entry.id, interrupted: true });
    return { error: message };
  }
}

// The installed Control, or terminal/ of the checkout.
const REPO_ROOT = CONTROL ? CONTROL.dir : resolve(HERE, '..', '..', '..', 'terminal');
const PYTHON = resolvePython({ repo: REPO_ROOT, control: CONTROL });
const TS_PYTHON = PYTHON.command;
// The revision step of the older job. From the environment only, never from a caller: that would run commands on this PC.
const REVISE_NODE_SCRIPT = resolve(HERE, 'timeskip-revise.mjs');
const TIMESKIP_REVISE = process.env.STRATA_TIMESKIP_REVISE
  ?? `"${process.execPath}" "${REVISE_NODE_SCRIPT}"`;
/** Proves that a revision request comes from a job of this host. */
const INTERNAL_SECRET = randomBytes(24).toString('hex');
/** Run id -> the saved API model of the chat that asked; else the loaded local one. */
const timeskipChoices = new Map();
/** As many as the request board and the list of runs show. */
const TIMESKIP_CHOICE_CAP = 60;
/** Run id -> { chatId, turnChat (the assistant's own chat), controller, step (its current status), lastSent, timer }. */
const trials = new Map();
const trialByChat = new Map();
/** What the job does, from its phase and the assistant's own step. */
function trialActivity(run) {
  const trial = trials.get(run.id);
  switch (run.phase) {
    case 'queued': case 'checkpointing': return { code: 'reading-files', text: 'Reading your files…' };
    case 'generating': return { code: 'trying-version', text: 'Trying an improved version…', ...(trial?.step ? { args: { step: trial.step.text, stepCode: trial.step.code, ...(trial.step.args ? { stepArgs: trial.step.args } : {}) } } : {}) };
    case 'checking': return { code: 'checking-result', text: 'Checking the result…' };
    case 'decision': return { code: 'comparing', text: 'Comparing the two versions…' };
    default: return null;
  }
}
/** The poll, the entry, the chat's pointer to it and its model go together, on every way out. */
function dropTrial(id, timer) {
  if (timer) clearInterval(timer);
  forgetTrial({ trials, trialByChat, choices: timeskipChoices }, id);
}
/** Tells the page a new phase or step, at most every 2 s. */
function watchTrial(id) {
  const trial = trials.get(id);
  if (!trial) return;
  const timer = setInterval(() => {
    const run = timeskip.status(id);
    // its folder was deleted
    if (!run) { dropTrial(id, timer); return; }
    const activity = trialActivity(run);
    const key = JSON.stringify([run.phase, activity]);
    if (key !== trial.lastSent) { trial.lastSent = key; hub.send('timeskip', { id, phase: run.phase, activity }); }
    if (['completed', 'cancelled', 'failed', 'interrupted'].includes(run.phase)) dropTrial(id, timer);
  }, 2000);
  timer.unref?.();
  trial.timer = timer;
}
/** The assistant's turn, the job with its processes, and the copies. */
async function stopTrial(id) {
  const trial = trials.get(id);
  if (trial) { trial.controller?.abort(); if (trial.turnChat) void agent.stop(trial.turnChat).catch(() => {}); }
  const stopped = await timeskip.stop(id);
  dropTrial(id, trial?.timer);
  if (stopped) hub.send('timeskip', { id, phase: 'cancelled', activity: null });
  return stopped;
}
/** `strata tune`: the plan depends on the flags of the chosen engine, so Control is asked; the reports are job.json files. No route runs a sweep. */
const tuneDir = () => tuningDir(process.env);
const readTuneJob = id => JSON.parse(readFileSync(join(tuneDir(), id, 'job.json'), 'utf8'));
async function tunePlan({ engine, backend, model, objective = 'generation', trials = 16, repeats = 3 }) {
  if (!engine || !backend) return { ok: false, code: 2, error: 'engine and backend are required' };
  const args = [...PYTHON.args, join(REPO_ROOT, 'strata.py'), 'tune', 'plan', '--engine', engine, '--backend', backend, '--model', model ?? 'unknown', '--objective', objective,
    '--trials', String(Math.max(0, Math.min(512, Number(trials) || 16))), '--repeats', String(Math.max(1, Math.min(10, Number(repeats) || 3))), '--output', 'json'];
  return new Promise(done => {
    const child = spawn(TS_PYTHON, args, {
      cwd: REPO_ROOT, windowsHide: true, env: { ...process.env, PYTHONUTF8: '1', PYTHONIOENCODING: 'utf-8', STRATA_TUNE_DIR: tuneDir() }, stdio: ['ignore', 'pipe', 'pipe'],
    });
    let out = '', err = '';
    child.stdout.on('data', b => { out += b.toString(); });
    child.stderr.on('data', b => { err += b.toString(); });
    child.on('error', e => done({ ok: false, error: e.message }));
    child.on('close', code => {
      let said = null;
      try { said = JSON.parse(out.trim().split('\n').filter(Boolean).pop() ?? ''); } catch { /* no JSON */ }
      done(!said ? { ok: false, code, error: err.trim() || out.trim() || `exit ${code}` } : said.ok ? { ok: true, plan: said.plan } : { ok: false, code });
    });
  });
}
function tuneJobs() {
  if (!existsSync(tuneDir())) return [];
  return readdirSync(tuneDir(), { withFileTypes: true }).filter(e => e.isDirectory()).flatMap(entry => {
    try { const data = readTuneJob(entry.name); return [{
      id: data.id, state: data.state, backend: data.plan?.backend ?? null, objective: data.plan?.objective ?? null, trials: data.report?.trials_run ?? null,
      recommendation: data.report?.recommendation_available === true, reason: data.report?.reason ?? null, startedAt: data.started_at ?? null, finishedAt: data.finished_at ?? null,
    }]; }
    catch { return []; }   // missing or half written: not shown
  });
}
function tuneJob(id) {
  if (!/^[0-9a-f]{8,64}$/.test(String(id ?? ''))) return null;
  try { return readTuneJob(id); } catch { return null; }
}

/* The run of timeskip-fork.mjs. The older job above answers to legacy:true, and its runs stay listed. */
const forkTs = createForkTimeskip({ agent, dir: join(store.DATA_DIR, 'timeskip-fork'), closed: agentTools.closed, closedIn: agentTools.closedIn, notify: (type, data) => hub.send(type, data) });
const timeskip = createTimeSkip({
  repoRoot: REPO_ROOT,
  python: TS_PYTHON,
  pythonArgs: PYTHON.args,
  env: { ...process.env, STRATA_TIMESKIP_DIR: process.env.STRATA_TIMESKIP_DIR ?? '' },
});

const runAgentTask = createAgentTaskRunner({
  agent, workspace: WORKSPACE,
  // STRATA_TASK_REMOTE_MODEL="<connection id>:<model id>" names a saved API model for a setup without a local one.
  choice: () => {
    try { return { instanceId: localModel().id }; } catch { /* no local model is ready */ }
    const [connectionId, ...rest] = String(process.env.STRATA_TASK_REMOTE_MODEL ?? '').split(':');
    return connectionId && rest.length ? { connectionId, modelId: rest.join(':') } : null;
  },
});
const defaultTaskTimeoutMs = () => normalizeDefaultTaskTimeout(store.get().tasksDefaultTimeoutMs);
const tasks = createTaskService({
  read: () => store.get().tasks ?? [],
  write: records => store.update({ tasks: records }),
  notify: notice => hub.send('task', notice),
  defaultTimeoutMs: defaultTaskTimeoutMs,
  run: async (task, signal) => {
    if (agent.status().state !== 'unavailable') { const agentResult = await runAgentTask(task, signal); if (agentResult) return agentResult; }
    let text = '', failure = null, demo = !models.REAL, modelLabel = null;
    await runTurn({ message: task.prompt, signal, client: `Task: ${task.title}`, onFrame: frame => {
      if (frame.type === 'delta') text += frame.text ?? '';
      if (frame.type === 'start') { demo = !!frame.demo; modelLabel = frame.model ?? null; }
      if (frame.type === 'error') failure = frame.message;
    }});
    if (failure) throw new Error(failure);
    signal.throwIfAborted();
    if (!text) throw new Error('The model returned no answer.');
    return { text, demo, modelLabel };
  },
});
let committingUpdate = false;
let activeWrites = 0;
async function updateBlocker() {
  const files = control?.downloadsList ? await fileDownloads.list() : null;
  const state = native.state();
  return updateBusy({
    files, chats: agent.runningTurns().length, saving: inFlightChatSaves.size,
    jobs: state.jobs, tasks: tasks.list(), requests: serving.state().requests,
    other: activeWrites || storageChanging || imageModels.busy() || models.directoryBusy() ||
      state.instances.some(i => i.status === 'loading' || i.status === 'unloading'),
  });
}
const updateReviews = createUpdateReview({
  updater: appUpdater, control, busy: updateBlocker,
  roster: () => JSON.stringify(native.state().instances.map(i => [i.id, i.model, i.loadedAt]).sort()),
});
/** The two switches in Settings: goals go on after a start of the app, and the computer stays awake for them (only Windows is asked for that). */
const goalNight = () => { const { goalsGoOn = true, goalsAwake = true } = store.get().agentChat ?? {}; return { goOn: goalsGoOn, ...(process.platform === 'win32' && { awake: goalsAwake }) }; };
const stayAwake = createAwake({ harnessDir: agent.harnessDir, log: line => console.log(line) });
const goalRunner = GOAL_ENGINE && createGoalRunner({ agent, log: line => console.warn(line) });
if (!GOAL_ENGINE) void keysBack(join(store.DATA_DIR, 'continuous-goals'), line => console.warn(line));   // the last start had them, and was killed
if (GOAL_ENGINE) goals = createGoalChain({
  root: join(store.DATA_DIR, 'continuous-goals'), points: createPoints, without: new Set((process.env.STRATA_GOAL_WITHOUT ?? '').split(',')), ...goalRunner,
  busy: (chat, folder) => (agent.oldGoals().some(o => o.chat === chat || (folder && o.folder && (inside(folder, o.folder) || inside(o.folder, folder)))) ? 'A goal of the old kind is still open in this chat or folder. Finish it or clear it first: /goal clear.' : null), log: line => console.warn(line),
  off: group => !!agentTools.profileView().off?.has(group), closed: agentTools.closed, dead: chat => chatStore.deleted(chat),
  settings: chatNow.of, rest: lifecycle.rest, goOn: () => goalNight().goOn,
  onCheck: on => guard.check(on), patience: Number(process.env.STRATA_GOALS_CARD_MS ?? 600_000),
  ready: run => {
    const now = agent.status(); if (now.state === 'unavailable') return 'The coding assistant is not ready';
    if (now.paused) return 'Strata is being updated';
    if (lifecycle.block(run.chat)) return 'This chat is put away';
    if (agent.isTalking(run.chat)) return 'Waiting for your message to be answered';
    if (!run.opts.choice?.connectionId) try { native.resolveInstance(run.opts.choice?.instanceId ?? native.state().defaultId); } catch { void native.refresh(false).then(() => native.loadLast()).catch(() => {}); return native.onlyByHand() ? NO_MODEL : 'Waiting for the model'; }      // nobody else loads it after a restart of the app, or when it died too often
    return null;
  },
  ask: askModel({ stream: modelProviders.stream, local: localModel }),
  tell: run => hub.send('goal', { chatId: run.chat, goal: goalBar(run.chat) }), holdWords: agent.holdQueue, keepWords: agent.keepQueue,
  // A page follows one turn of a chat. What came up beside the goal is offered again now.
  announce: (chatId, requestId) => { lifecycle.runEnded(); for (const id of [...[...agent.runningTurns().filter(t => !t.attached), ...agent.wokenTurns()].filter(t => t.chatId === chatId).map(t => t.requestId), ...(requestId ? [requestId] : [])]) hub.send('chat-wake', { chatId, requestId: id }); },
});
const goalCard = goals && createGoalCard(goals);
/** "/goal pause" typed while a goal runs is meant for it. A command that starts work of its own is no word for the model: the page keeps the line and sends it
 *  when the reply is over. */
function typedCommand(chat, text, idle) {
  const line = String(text ?? '').trim(), said = /^\/goal(?:\s+([\s\S]*))?$/i.exec(line), answer = goals && said ? goals.typed(chat, said[1] ?? '') : null;
  if (!answer && (said ? said[1] && goalVerb(said[1]) === 'new' : /^\/(?:plan|research|compact|time-skip|loop)(?:\s|$)/i.test(line))) throw Object.assign(new Error('The assistant is still answering.'), { code: idle });
  return answer && { ok: true, command: 'goal', ...answer, message: { id: `goal-${randomUUID()}`, text: line, at: new Date().toISOString() } };
}
const taskTimer = setInterval(() => { if (committingUpdate) return; tasks.tick(); void goals?.tick(); if (goals) stayAwake(!!goalNight().awake && goals.awake()); }, 15000);
taskTimer.unref();

// Free ports above the host's own: Docker, WSL or Hyper-V may hold a fixed one. Probed on the loopback address only: a probe on 0.0.0.0 makes the Windows Firewall ask.
const sharePort = await findFreePort(Number(process.env.STRATA_SHARE_PORT ?? PORT + 1), '127.0.0.1', { skip: [PORT] });
const localShare = createLocalShare({ handle: (req, res, path, method) => openai(req, res, path, method, 'share'), hasKey: () => !!store.get().serving?.apiKey, port: sharePort, allowResponses: true, changed: () => serving.setSharing(localShare.state()) });
const tunnelPort = await findFreePort(Number(process.env.STRATA_TUNNEL_PORT ?? PORT + 2), '127.0.0.1', { skip: [PORT, sharePort] });
const tunnelOrigin = createLocalShare({ handle: (req, res, path, method) => openai(req, res, path, method, 'tunnel'), hasKey: () => !!store.get().serving?.apiKey, host: '127.0.0.1', port: tunnelPort });
const connector = createConnectorInstaller({ directory: join(store.HOME, 'engine', 'cloudflare'), componentDirectory: join(componentsDirectory(), 'cloudflared') });
const cloudflare = createCloudflare({ origin: tunnelOrigin, originUrl: `http://127.0.0.1:${tunnelPort}`, hasKey: () => !!store.get().serving?.apiKey, changed: serving.setTunnel, locate: connector.locate, prepareConnector: connector.ensure, connectorInfo: connector.connector, findRunning: findRunningConnector });
void cloudflare.inspect().catch(() => {});   // the first screen does not wait for this search

/* --- routing */

const chatChannels = createChatChannels();
async function serveRequest(req, res) {
  const url = requestUrl(req);
  if (!url) return badRequest(res);
  const path = url.pathname;
  const method = req.method ?? 'GET';

  // Who may use this port from a browser: request-guard.mjs.
  for (const [name, value] of Object.entries(guard.cors(req, path))) res.setHeader(name, value);
  const refused = guard.refusal(req, path, method);
  if (refused) return error(res, refused.status, refused.message, { code: refused.code });
  if (method === 'OPTIONS') {
    res.writeHead(204);
    res.end();
    return;
  }

  try {
    if (path.startsWith('/api/')) {
      const modelOperation = !['GET', 'OPTIONS'].includes(method) && /^\/api\/(models|local-models|runtime|image-models|engine|native)(\/|$)/.test(path) && !['/api/runtime/plan', '/api/engine/validate', '/api/local-models/inspect'].includes(path);
      const work = !['GET','OPTIONS'].includes(method) && /^\/api\/(chats?|plan|agent|tasks|native|models|runtime|engines|image-models|local-models|engine|serving)(\/|$)/.test(path);
      if (work && committingUpdate) return error(res, 409, 'Strata is applying an update. Try again after it restarts.');
      if (work) activeWrites++;
      if (modelOperation) modelOperations++;
      try { return await api(req, res, path, method, url); }
      finally { if (modelOperation) modelOperations--; if (work) activeWrites--; res.carried?.end(); }
    }
    if (path.startsWith('/v1/')) {
      if (storageChanging && method !== 'GET') return error(res, 409, 'Wait for the model folder check to finish.');
      return await openai(req, res, apiPath(path), method, 'app');
    }
    return await staticFile(req, res, path);
  } catch (err) {
    if (!res.headersSent && (err instanceof InvalidJsonError || err?.code === 'too-big')) return error(res, err.status, err.message);
    console.error('[strata]', err);
    if (res.headersSent) { res.end(); return; }   // a second writeHead would throw out of this handler and end the process
    error(res, 500, err.message ?? 'Internal error');
  }
}

async function savedChat(sessionId) {
  const text = await chatStore.read(sessionId);
  return text ? JSON.parse(text).session : null;
}

function chatHelperRow(sessionId, helperId, saved) {
  if (Array.isArray(saved?.dismissedAgentIds) && saved.dismissedAgentIds.includes(helperId)) return null;
  const recent = agent.helperState(sessionId, helperId);
  const rows = Array.isArray(saved?.agents) ? saved.agents : [];
  const row = recent ?? rows.find(row => row?.id === helperId) ?? null;
  return busyHelper(row) && (!recent || !agent.isRunning(sessionId))
    ? { ...row, status: 'cancelled', description: 'This helper is no longer running.' }
    : row;
}

function untilClosed(res) {
  const request = new AbortController();
  res.once('close', () => request.abort());
  return request.signal;
}

/** What a list needs to know about a chat without opening it (#11424). */
function chatRow({ summary = {}, ...entry }) {
  const text = value => (typeof value === 'string' ? value : null);
  const workspace = text(summary.workspace) ?? '';
  return {
    ...entry, summary,
    archived: Boolean(summary.archived), archivedAt: text(summary.archivedAt), pinned: Boolean(summary.pinned), defaultTitle: summary.defaultTitle === true,
    lastReadAt: text(summary.lastReadAt), messageCount: summary.messageCount ?? 0, workspace, workspaceId: text(summary.workspaceId) || resolveWorkspaceId(workspace),
  };
}

/** GET /api/chats/search: names from the list in memory, words of the messages from the library's own search. */
async function searchChatRows({ query, limit, includeArchived, workspaceId, workspace }, signal) {
  const q = String(query ?? '').trim();
  if (!q || q.length > 4096) return { query: q.slice(0, 4096), ids: [], matches: [], total: 0, truncated: false };
  const needle = q.toLowerCase(), max = Math.max(1, Math.min(200, limit ?? 50));
  const hits = new Map((await chatStore.search(q, signal)).map(hit => [hit.id, hit]));
  const matches = chatStore.list().chats.map(chatRow)
    .filter(row => !row.summary.trashedAt && (includeArchived || !row.archived) && (!workspaceId || row.workspaceId === workspaceId) && (!workspace || row.workspace === workspace))
    .sort((a, b) => Number(b.pinned) - Number(a.pinned) || String(b.updatedAt ?? b.createdAt ?? '').localeCompare(String(a.updatedAt ?? a.createdAt ?? '')) || a.id.localeCompare(b.id))
    .flatMap(row => row.title.toLowerCase().includes(needle) ? [{ ...row, matchedIn: 'title', snippet: row.title }]
      : hits.has(row.id) ? [{ ...row, matchedIn: 'content', snippet: hits.get(row.id).excerpt, messageId: hits.get(row.id).messageId }] : []);
  const shown = matches.slice(0, max);
  return { query: q, ids: shown.map(m => m.id), matches: shown, total: shown.length, truncated: matches.length > max };
}

/** Aborts when the client goes before the answer is whole. */
function untilLeft(res) {
  const controller = new AbortController();
  res.on('close', () => { if (!res.writableEnded) controller.abort(); });
  return controller;
}

/** The status for an error by its code. */
const byCode = (codes, other = 400) => e => codes[e.code] ?? other;
const ofFile = byCode({ outside: 403 });
const NDJSON = { 'content-type': 'application/x-ndjson; charset=utf-8', 'cache-control': 'no-cache, no-transform', connection: 'keep-alive' };
const isLocal = req => ['127.0.0.1', '::1', '::ffff:127.0.0.1'].includes(req.socket.remoteAddress);
const bearer = req => String(req.headers.authorization ?? '').replace(/^Bearer\s+/i, '').trim();

async function api(req, res, path, method, url) {
  const is = (want, at) => method === want && path === at;
  const param = name => url.searchParams.get(name);
  const send = value => json(res, 200, value);
  const noHelper = (chat, helper) => !(validChatId(chat) && validHelperId(helper)) && (error(res, 400, 'That helper is not known.'), true);
  /** The answer of `work`, or its error in words. */
  const answer = async (work, status = e => e.status ?? 400) => {
    try { return send(await work()); } catch (e) { return error(res, typeof status === 'number' ? status : status(e), e.message); }
  };
  /** The folder or file that the person typed or picks now. null: there is none, and the answer has gone out. */
  const pick = async (typed, title, fileType) => {
    const given = await typedFolder(typed, { isAbsolute, fileType }), picked = given ? { path: given } : await chooseFolder(title);
    if (picked.unavailable) { const { message, code } = chooserUnavailable(picked); error(res, 501, message, { code }); return null; }
    if (picked.cancelled) { send({ cancelled: true }); return null; }
    return picked.path;
  };
  if(is('GET', '/api/fonts'))return send(await systemFonts());
  // --- chat library: not held back by a move of the models folder. The header is what a page of another site cannot send without asking the host first.
  if (path === '/api/ui-resume') {
    if (req.headers['x-strata-client'] !== 'ui') return error(res, 403, 'Not allowed.');
    if (method !== 'GET' && method !== 'PUT') return error(res, 405, 'Method not allowed.');
    try {
      const edit = method === 'PUT' ? await readBody(req, 400 * 1024) : undefined;
      const profile = req.headers['x-strata-window'];
      return json(res, 200, await chatStore.resume(profile, edit));
    } catch (e) {
      const failure = storeFailure(e);
      return error(res, failure.status, failure.message, { code: failure.code });
    }
  }
  const chatsRoute = /^\/api\/chats(?:\/([^/]+)(?:(\/conflicts(?:\/([^/]+))?)|\/(message))?)?$/.exec(path);
  if (chatsRoute) {
    if (!req.headers['x-strata-client']) return error(res, 403, 'Not allowed.');
    let id = null;
    try { id = chatsRoute[1] ? decodeURIComponent(chatsRoute[1]) : null; } catch { return error(res, 400, 'That is not a chat id.', { code: 'bad-id' }); }
    const subRoute = chatsRoute[4] ?? null;
    const from = typeof req.headers['x-strata-window'] === 'string' ? req.headers['x-strata-window'].slice(0, 64) : null;
    const base = req.headers['x-strata-base-rev'];
    const baseRev = typeof base === 'string' && /^\d+$/.test(base) ? Number(base) : 0;
    try {
      if (from && method !== 'GET' && req.headers['x-strata-library'] !== '2')
        return error(res, 409, 'Reload Strata to use this chat library.', { code: 'library-version' });
      if (id === 'trash' && method === 'POST') {
        const { sessionId, restore } = await readBody(req);
        if (!validChatId(sessionId) || typeof restore !== 'boolean') return error(res, 400, 'Invalid conversation.');
        if (agent.isRunning(sessionId) || agent.pendingFor(sessionId).length)
          return error(res, 409, 'Wait for this chat to finish.');
        const result = await trackChatSave(() => lifecycle.transition(sessionId,
          !restore || !!chatStore.summary(sessionId)?.archived,
          () => chatStore.trash(sessionId, { baseRev, restore })));
        hub.send('chats', { id: sessionId, rev: result.rev, from });
        return send(result);
      }
      if (id === 'search' && method === 'POST') {
        const { term } = await readBody(req);
        if (typeof term !== 'string' || !term.trim() || term.length > 4096) return error(res, 400, 'Enter a shorter search.');
        return send({ matches: await chatStore.search(term.trim(), untilClosed(res)) });
      }
      if (id === 'search' && method === 'GET') {
        const rawLimit = url.searchParams.get('limit'), rawArchived = url.searchParams.get('includeArchived');
        return json(res, 200, await searchChatRows({
          query: url.searchParams.get('q') ?? '',
          limit: rawLimit !== null && /^\d+$/.test(rawLimit) ? Number(rawLimit) : null,
          includeArchived: !(rawArchived === '0' || rawArchived === 'false'),
          workspaceId: url.searchParams.get('workspaceId') || null,
          workspace: url.searchParams.get('workspace') || null,
        }, untilClosed(res)));
      }
      if (chatsRoute[2]) {
        if (method !== 'GET') return error(res, 405, 'Saved versions are read-only.');
        if (!chatsRoute[3]) return send({ versions: await chatStore.listVersions(id) });
        const version = await chatStore.readVersion(id, chatsRoute[3]);
        return version ? json(res, 200, version) : error(res, 404, 'No such version.', { code: 'not-found' });
      }
      if (!id && method === 'GET') {
        const listed = chatStore.list(url.searchParams.get('recovery') === '1');
        listed.chats = listed.chats.map(chatRow);
        const rawLimit = url.searchParams.get('limit'), rawOffset = url.searchParams.get('offset');
        if (rawLimit === null || !/^\d+$/.test(rawLimit)) return json(res, 200, listed);
        const limit = Number(rawLimit), offset = rawOffset !== null && /^\d+$/.test(rawOffset) ? Number(rawOffset) : 0;
        return json(res, 200, { ...listed, total: listed.chats.length, offset, limit, chats: listed.chats.slice(offset, offset + limit) });
      }
      if (id === 'import' && method === 'POST') {
        const result = await trackChatSave(async () => {
          const body = JSON.parse((await readRaw(req, 512 * 1024 * 1024)).toString('utf8') || '{}');
          return chatStore.importMany(body.sessions);
        });
        for (const imported of result.imported) hub.send('chats', { id: imported, rev: chatStore.rev(imported), from });
        return send(result);
      }
      if (id && subRoute === 'message' && method === 'PATCH') {
        const saved = await trackChatSave(async () => {
          const body = JSON.parse((await readRaw(req, 64 * 1024 * 1024)).toString('utf8') || '{}');
          const baseHeader = req.headers['x-strata-base-rev'];
          const baseRev = body.baseRev ?? (typeof baseHeader === 'string' && /^\d+$/.test(baseHeader) ? Number(baseHeader) : null);
          return chatStore.saveMessageDelta(id, { ...body, baseRev });
        });
        hub.send('chats', { id, rev: saved.rev, from });
        return json(res, 200, saved);
      }
      if (id && !subRoute && method === 'GET') {
        const text = await chatStore.read(id);
        if (text === null) return error(res, 404, 'No such chat.', { code: 'not-found' });
        res.writeHead(200, { 'content-type': 'application/json; charset=utf-8', 'content-length': Buffer.byteLength(text), 'cache-control': 'no-store' });
        res.end(text);
        return;
      }
      if (id && !subRoute && method === 'PUT') {
        const saved = await trackChatSave(async () => {
          const text = (await readRaw(req, 256 * 1024 * 1024)).toString('utf8');
          const saveMode = req.headers['x-strata-save-mode'];
          const delta = req.headers['x-strata-delta'] === '1';
          const operationId = req.headers['x-strata-operation-id'];
          const write = () => chatStore.save(id, text, { baseRev, durable: saveMode !== 'checkpoint', delta, operationId });
          const prev = chatStore.summary(id);
          const live = agent.isRunning(id) || agent.pendingFor(id).length;
          if (live || prev?.archived || text.includes('"archived"') || text.includes('"trashedAt"') || text.includes('"workspace"')) {
            const data = JSON.parse(text);
            const meta = delta ? data.meta : data;
            if ((meta?.trashedAt || (meta?.archived && !prev?.archived) || (prev && meta?.workspace && prev.workspace !== meta.workspace)) && live)
              throw Object.assign(new Error('Stop this chat before moving it.'), { status: 409 });
            if (!!prev?.archived !== !!meta?.archived)
              return lifecycle.transition(id, !!meta?.archived, write);
          }
          return write();
        });
        hub.send('chats', { id, rev: saved.rev, from });
        return send(saved);
      }
      if (id && !subRoute && method === 'DELETE') {
        if (agent.isRunning(id) || agent.pendingFor(id).length) return error(res, 409, 'Stop this chat before deleting it.');
        const photos = chatStore.summary(id)?.photoIds ?? [];
        const removed = await trackChatSave(() => lifecycle.transition(id, true, () => chatStore.remove(id, { baseRev }), true));
        hub.send('chats', { id, deleted: true, from });
        if (photos.length && req.headers['x-strata-library'] === '2') {
          const retained = chatStore.photoIds();
          return send({ ...removed, orphans: photos.filter(pid => !retained.has(pid)) });
        }
        return send(removed);
      }
    } catch (e) {
      const failure = e instanceof SyntaxError ? { status: 400, message: 'The request must be JSON.', code: 'bad-json' } : storeFailure(e);
      return error(res, failure.status, failure.message, { code: failure.code });
    }
    return error(res, 405, 'Method not allowed.');
  }
  if (storageChanging && !['GET', 'OPTIONS'].includes(method)) return error(res, 409, 'Wait for the model folder check to finish.');
  // --- events
  if (path === '/api/events') {
    hub.add(res, { monitorDelta: param('monitor') === 'delta' });
    if (param('chat') === '1') chatChannels.join(res, req.headers['last-event-id'] ?? param('resume'));   // the browser's own retry sends the header
    return;
  }
  if (path.startsWith('/api/visual-browser')) {
    const stageMatch = /^\/api\/visual-browser\/stage\/([a-f0-9]{16,64})$/.exec(path);
    if (stageMatch && method === 'GET') {
      const page = visualBrowser.getStagePage(stageMatch[1]);
      if (!page) return error(res, 404, 'No staged preview page.');
      const htmlBuf = Buffer.from(page.html, 'utf8');
      res.writeHead(200, {
        'content-type': 'text/html; charset=utf-8',
        'content-length': htmlBuf.byteLength,
        'cache-control': 'no-store',
        'cross-origin-opener-policy': 'same-origin',
        'referrer-policy': 'no-referrer',
        'content-security-policy': 'sandbox allow-scripts allow-forms allow-modals allow-popups',
      });
      res.end(htmlBuf);
      return;
    }
    if (is('GET', '/api/visual-browser/state')) {
      const sid = param('sessionId') || '';
      return send({ state: sid ? visualBrowser.getState(sid) : null, available: visualBrowser.available() });
    }
    if (is('POST', '/api/visual-browser/viewport')) {
      const body = await readBody(req);
      const sid = String(body.sessionId ?? '').trim();
      if (!sid) return error(res, 400, 'Missing sessionId.');
      const out = await visualBrowser.setViewport(sid, { preset: body.preset ?? 'desktop' });
      return send({ state: visualBrowser.getState(sid), snapshot: out.snapshot });
    }
    if (is('POST', '/api/visual-browser/close')) {
      await visualBrowser.close(String((await readBody(req)).sessionId ?? '').trim() || null);
      return send({ closed: true });
    }
    if (is('POST', '/api/visual-browser/call')) {
      if (!sameSecret(bearer(req), visualBrowserToken)) return error(res, 401, 'Unauthorized visual browser call.');
      const body = await readBody(req);
      const ctx = await toolTurn(body, 'mcp__strata-visual-browser__' + body.name);
      if (!ctx.ok) return error(res, 409, ctx.error, { code: ctx.code });
      return answer(async () => {
        const out = await executeVisualBrowserTool(visualBrowser, {
          sessionId: ctx.sessionId || 'default', name: body.name, args: body.args ?? {}, workspacePath: ctx.workspacePath, mode: ctx.mode, history: ctx.history,
          owner: ctx.agentSession ?? ctx.sessionId, main: ctx.main ?? true, signal: untilClosed(res),
        });
        return { text: out?.text ?? 'Done.', frame: out?.llmFrame ?? out?.frame ?? null, includeImage: ctx.vision === true && body.name === 'browser_inspect_design' };
      }, 400);
    }
  }
  if (is('POST', '/api/internal/memory/call')) {
    if (!sameSecret(bearer(req), cognitiveMemoryToken)) return error(res, 401, 'Unauthorized memory call.');
    const body = await readBody(req);
    const ctx = await toolTurn(body, 'mcp__strata-memory__' + body.name);
    if (!ctx.ok) return error(res, 409, ctx.error, { code: ctx.code });
    return answer(() => executeCognitiveMemoryTool(String(body.name ?? ''), ctx.memoryArgs ?? body.args ?? {}, ctx.workspacePath, untilClosed(res)), 400);
  }
  /** null: the folder is none of the person's, and the answer has gone out. */
  const knownWorkspace = (wsId, wsPath) => {
    if (wsId) return workspaces.find(w => w.id === wsId)?.path ?? WORKSPACE;
    if (typeof wsPath === 'string' && wsPath.trim()) {
      const target = resolve(wsPath.trim());
      const allowed = [resolve(WORKSPACE), ...workspaces.map(w => resolve(w.path))];
      if (allowed.some(base => target === base || target.startsWith(base + sep))) return target;
      error(res, 403, 'That folder is not in your workspaces.'); return null;
    }
    return WORKSPACE;
  };
  // The host resolves chat overrides and saved workspace IDs. Never fall back
  // to the default folder for an unknown session or a stale workspace ID.
  const memoryFolder = ({ sessionId, workspaceId, workspacePath }) => {
    try {
      if (sessionId) {
        if (!validTurnId(sessionId) || !chatStore.summary(sessionId)) return null;
        return chatRoot(sessionId, workspaceId);
      }
      if (workspaceId) return workspaces.find(w => w.id === workspaceId)?.path;
      if (workspacePath) return workspaces.find(w => resolve(w.path) === resolve(workspacePath))?.path;
      return WORKSPACE;
    } catch { return null; }
  };
  if (path === '/api/memory' && method === 'GET') {
    const wsPath = memoryFolder(Object.fromEntries(url.searchParams));
    if (!wsPath) return error(res, 403, 'That folder is unavailable.');
    const query = url.searchParams.get('query') ?? '';
    const items = query.trim()
      ? cognitiveMemoryStore.recall({ query, workspacePath: wsPath, limit: Number(url.searchParams.get('limit') || 20), touch: false })
      : cognitiveMemoryStore.list({ workspacePath: wsPath, review: url.searchParams.get('review') === '1', limit: Number(url.searchParams.get('limit') || 50) });
    return json(res, 200, { workspacePath: wsPath, enabled: process.env.STRATA_AGENT_MEMORY !== '0', memories: items });
  }
  if (is('POST', '/api/memory')) {
    const body = await readBody(req);
    const wsPath = memoryFolder(body);
    if (!wsPath || (body.sessionId && wsPath !== body.expectedFolder)) return error(res, 409, 'The folder changed. Review the rules again.');
    if (body.confirmed !== true) return error(res, 400, 'Confirm the rule and its scope before saving.');
    try {
      const out = cognitiveMemoryStore.remember({
        title: body.title, content: body.content, kind: body.kind ?? 'convention',
        scope: body.scope ?? 'workspace', workspacePath: wsPath, source: 'user',
        replaceId: body.replaceId, expectedUpdate: body.expectedUpdate,
      });
      return json(res, 201, out);
    } catch (e) {
      return error(res, 400, e.message ?? 'Could not save memory.');
    }
  }
  if (path.startsWith('/api/memory/') && method === 'DELETE') {
    const id = decodeURIComponent(path.slice('/api/memory/'.length));
    const params = Object.fromEntries(url.searchParams);
    const workspacePath = memoryFolder(params);
    if (!workspacePath || (params.sessionId && params.expectedFolder !== workspacePath))
      return error(res, 409, 'The folder changed. Review the rules again.');
    const out = cognitiveMemoryStore.forget({ id, workspacePath, scope: params.scope, expectedUpdate: params.expectedUpdate });
    if (!out.removed) return error(res, 409, 'This rule changed. Reopen the workspace rules and review it again.');
    return json(res, 200, out);
  }
  if (path === '/api/library-storage' && method === 'GET') {
    return json(res, 200, await workspaceIndexManager.usage(workspaces.map(w => w.path)));
  }
  if (path === '/api/library-storage/indexes' && method === 'DELETE') {
    for (const w of workspaces) await workspaceIndexManager.removeWorkspace(w.path);
    return send(await workspaceIndexManager.usage(workspaces.map(w => w.path)));
  }
  if (is('POST', '/api/workspace-search')) {
    const body = await readBody(req);
    const wsPath = knownWorkspace(body.workspaceId, body.workspacePath);
    if (!wsPath) return;
    return answer(() => workspaceIndexManager.searchWorkspace({
      workspacePath: wsPath, query: body.query, pathFilter: body.pathFilter ?? null, limit: body.limit ?? 8, blockedFolders: agentTools.profileView().blockedFolders ?? [],
    }, untilClosed(res)), 400);
  }
  if(path.startsWith('/api/native')){try{
  if(path==='/api/native'&&method==='GET'&&url.searchParams.get('resume')==='1')return json(res,200,await native.resumeAfterSleep());
  if(path==='/api/native'&&method==='GET')return json(res,200,await native.refresh(url.searchParams.get('refresh')==='1'));
  if(path==='/api/native'&&method==='PATCH')return json(res,200,await native.configure(await readBody(req)));
  if(path==='/api/native/ram-reserve'&&method==='GET')return json(res,200,native.ramReserve());
  if(path==='/api/native/ram-reserve'&&method==='POST')return json(res,200,native.saveRamReserve((await readBody(req))?.gib));
  if(path==='/api/native/drafter-options'&&method==='POST')return json(res,200,await native.drafterOptions(await readBody(req)));
  if(path==='/api/native/download-source'&&method==='GET')return json(res,200,native.downloadSource());
  if(path==='/api/native/download-source'&&method==='POST')return json(res,200,native.saveDownloadSource(await readBody(req)));
  if(path==='/api/native/model-port'&&method==='GET')return json(res,200,native.modelPort());
  if(path==='/api/native/model-port'&&method==='POST')return json(res,200,native.saveModelPort((await readBody(req))?.port??null));
  if(path==='/api/native/prompt-cache-spread'&&method==='GET')return json(res,200,native.promptCacheSpread());
  if(path==='/api/native/prompt-cache-spread'&&method==='POST')return json(res,200,native.savePromptCacheSpread((await readBody(req))?.enabled??null));
  if(path==='/api/native/auto-load'&&method==='GET')return json(res,200,native.autoLoad());
  if(path==='/api/native/auto-load'&&method==='POST')return json(res,200,native.saveAutoLoad((await readBody(req))?.enabled===true));
  if(path==='/api/native/directory'&&method==='POST')return json(res,200,native.setDownloadDirectory((await readBody(req)).directory));
  /* Settings > Storage > Models folder: pick (or type) a folder, say what it means, then start the choice. Copying is Control's (strata models move). */
  if(path==='/api/native/models-folder/plan'&&method==='POST'){
   const typed=await typedFolder((await readBody(req)).path,{isAbsolute});
   const picked=typed?{path:typed}:await chooseFolder('Choose a folder for your models');
   if(picked.unavailable){const u=chooserUnavailable(picked);return error(res,501,u.message,{code:u.code});}
   if(picked.cancelled)return json(res,200,{cancelled:true});
   return json(res,200,{plan:await native.planModelsFolder(picked.path)});}
  if(path==='/api/native/models-folder/start'&&method==='POST'){const body=await readBody(req);const result=await native.startModelsFolder({folder:body.path,choice:body.choice,stopRunning:body.stopRunning===true,expectedInstances:body.expectedInstances});return json(res,result.id?202:200,result);}
  if(path==='/api/native/models-folder/interrupted'&&method==='GET')return json(res,200,{interrupted:await native.interruptedMove()});
  if(path==='/api/native/models-folder/resume'&&method==='POST'){const body=await readBody(req);return json(res,202,await native.finishInterruptedMove({stopRunning:body.stopRunning===true,expectedInstances:body.expectedInstances}));}
  if(path==='/api/native/models-folder/leave'&&method==='POST')return json(res,200,await native.leaveInterruptedMove());
  if(path==='/api/native/plan'&&method==='POST')return json(res,200,await native.plan(await readBody(req)));
  if(path==='/api/native/reset-plan'&&method==='POST')return json(res,200,await native.resetPlan(await readBody(req)));
  if(path==='/api/native/operations'&&method==='POST'){if(storageChanging)return error(res,409,'Wait for the model folder check to finish.');const body=await readBody(req);
    if (body.kind === 'update-strata' && control) {
      // The lock spans the final idle check, model drain and the installer handoff.
      if (committingUpdate || activeWrites > 1) return error(res,409,'Finish the current operation before updating.');
      let review;
      try { review = updateReviews.claim(body.args?.reviewId); }
      catch (e) { return error(res,409,e.message); }
      committingUpdate = true;
      const finish = () => { committingUpdate = false; updateReviews.finish(); };
      try {
        return json(res, 202, await native.operation('update-strata', { seamless: true, review,
          beforeApply: async () => {
            const reason = await updateBlocker();
            if (reason) throw new Error(reason);
          }, finish,
        }));
      } catch (e) { finish(); throw e; }
    }
    // Stage only via the reviewed inventory route. The internal preparation
    // path is not a public shortcut around the download confirmation.
    if (body.kind === 'prepare-load' || (body.kind === 'update-engine' && body.args?.stageEngine))
      return error(res,409,'Review this action in Models first.');
    if (body.kind === 'install' && body.args?.backgroundQueue !== true &&
        catalogDownloads?.hasActiveFor(body.args?.catalogId, body.args?.family, body.args?.model))
      return error(res,409,'This model is already in the download queue.');
    if (body.kind === 'install' && body.args?.loadAfter && !body.args?.moveOnly &&
        !body.args?.chatDownload && !body.args?.reviewDownload)
      return error(res,409,'Review the download before choosing Load when finished.');
    if (body.kind === 'load' || body.kind === 'install') {
      body.args ??= {};
      if (!Array.isArray(body.args.confirmedUnloads)) body.args.confirmedUnloads = [];
    }
    return json(res,202,await native.operation(body.kind,body.args));}
  if(path==='/api/native/engine-restart/dismiss'&&method==='POST')return json(res,200,native.dismissRestart());
  if(path==='/api/native/logs'&&method==='GET')return json(res,200,{logs:native.logs()});
  if(path==='/api/native/logs/save'&&method==='POST'){
   /* Diagnostics to a file: the engine messages the app kept, failed operations, and the tail of each model's server log under Control.
      Written to the user's Downloads folder (the window cannot save a download); the path is returned to show. */
   const NL=String.fromCharCode(10);
   const lines=[`Strata diagnostics ${new Date().toISOString()}`,`Version ${native.state().version??'unknown'}`,'','== Engine messages =='];
   for(const l of native.logs())lines.push(`${l.at} ${l.instanceId}: ${l.line}`);
   lines.push('','== Operations ==');for(const j of native.state().jobs)lines.push(`${j.startedAt} ${j.kind} ${j.state}${j.error?`: ${j.error}`:''}${j.details?`${NL}  ${j.details}`:''}`);
   try{const logs=join(dirname(componentsDirectory()),'logs');const names=readdirSync(logs).filter(n=>/^desktop-.*\.log$/.test(n)).sort();const crash=names.filter(n=>n.startsWith('desktop-crash-')).slice(-3).reverse();const runs=names.filter(n=>!n.startsWith('desktop-crash-')).slice(-2).reverse();lines.push('',`== Desktop shell: window crash logs (${crash.length} newest) ==`);for(const n of crash)lines.push('',`-- ${n}`,readFileSync(join(logs,n),'utf8'));lines.push('',`== Desktop shell: last lines of the newest ${runs.length} run logs ==`);for(const n of runs)lines.push('',`-- ${n}`,...readFileSync(join(logs,n),'utf8').split(NL).slice(-300));}catch{/* only the Linux app writes these */}
   try {
     const runtime = process.env.STRATA_RUNTIME_DIR ?? join(dirname(componentsDirectory()), 'runtime');
     for (const name of readdirSync(runtime).filter(n => n.endsWith('.server.log'))) {
       const log = readFileSync(join(runtime, name), 'utf8').split(NL);
       const tailStart = Math.max(0, log.length - 200);
       const loading = 'loading the model (the first start takes a minute or two) ...';
       const deferred = 'model unloaded; the first request loads it ...';
       const start = log.findLastIndex(raw => {
         const line = raw.trimEnd();
         return line === loading || line === deferred;
       });
       if (start >= 0 && start < tailStart && log[start].trimEnd() === loading) {
         // These server logs are appended across runs. Keep only the latest start and only operational lines
         // that would otherwise fall out of the export. Never add raw engine output from this older part.
         const startup = [log[start].trimEnd()];
         for (let i = start + 1; i < Math.min(tailStart, start + 128) && startup.length < 16; i++) {
           const line = log[i].trimEnd();
           if (line.startsWith('ready: ') || line.startsWith('[strata] stopping')) break;
           if (/^\[strata\] (?:running on GPU |cards in stage order: |starting the engine: reading the model's weights|experts loaded: |filling the GPU's expert cache \(|Monitor: watching GPU |this RX 6000 card runs the engine )/.test(line)) {
             startup.push(line.slice(0, 256));
           }
         }
         lines.push('', `== ${name} (last recorded startup) ==`, ...startup);
       }
       lines.push('', `== ${name} (last lines) ==`, ...log.slice(tailStart));
     }
   } catch { /* no server logs yet */ }
   const folder=join(process.env.USERPROFILE??process.env.HOME??homedir(),'Downloads');mkdirSync(folder,{recursive:true});
   const file=join(folder,`strata-diagnostics-${new Date().toISOString().replace(/[:.]/g,'-').slice(0,19)}.txt`);writeFileSync(file,lines.join(NL),'utf8');
   return send({path:file});}
  if(is('POST', '/api/native/local/preview')){
   /* "Use a local GGUF": what is in the folder or file. Nothing is copied or changed. */
   const folder=await pick((await readBody(req)).path,'Choose the folder that holds your GGUF files',/\.(gguf|strata)$/i);
   return folder===null?undefined:json(res,200,{path:folder,preview:await native.localPreview(folder)});}
  /* "Use model files I have" (read only) and the Downloads panel (a queue in the background). */
  if(is('POST', '/api/native/files/scan')){
   const body=await readBody(req);
   const typed=await typedFolder(body.path,{isAbsolute,fileType:/\.(gguf|strata)$/i});
   const picked=typed?{path:typed}:await chooseFolder('Choose the folder that holds your model files');
   if(picked.unavailable){const u=chooserUnavailable(picked);return error(res,501,u.message,{code:u.code});}
   if(picked.cancelled)return json(res,200,{cancelled:true});
   return json(res,200,{path:picked.path,scan:await fileDownloads.scan(picked.path,{dest:body.dest||null,pictures:body.pictures!==false,draft:body.draft!==false,loop:body.loop===true})});}
  if(path==='/api/native/files/verify'&&method==='POST')return json(res,202,fileDownloads.startVerify((await readBody(req)).path));
  if(path.startsWith('/api/native/files/verify/')&&method==='GET')return json(res,200,fileDownloads.verifyStatus(decodeURIComponent(path.slice('/api/native/files/verify/'.length))));
  if(path.startsWith('/api/native/files/verify/')&&method==='DELETE')return json(res,200,fileDownloads.cancelVerify(decodeURIComponent(path.slice('/api/native/files/verify/'.length))));
  if(path==='/api/native/downloads'&&method==='GET'){
   let base={items:[],active:0,worker:false};
   try{base=await fileDownloads.list();}catch(err){if(!catalogDownloads?.list().length)throw err;}
   const cat=catalogDownloads?.list()??[];
   const activeCat=cat.filter(i=>['queued','running','verifying'].includes(i.state)).length;
   return json(res,200,{items:[...cat,...(Array.isArray(base.items)?base.items:[])],active:(Number(base.active)||0)+activeCat,worker:Boolean(base.worker||activeCat>0)});}
  if(path==='/api/native/downloads/catalog'&&method==='POST')return json(res,202,{item:catalogDownloads.enqueue(await readBody(req))});
  if(path==='/api/native/downloads'&&method==='POST')return json(res,202,{item:await fileDownloads.add(await readBody(req))});
  if(path==='/api/native/downloads/clear'&&method==='POST'){catalogDownloads?.clear();try{return json(res,200,await fileDownloads.clear());}catch{return json(res,200,{ok:true});}}
  {const match=/^\/api\/native\/downloads\/([\w.-]+)\/locate$/.exec(path);
   if(match&&method==='POST')return json(res,200,await fileDownloads.locate(match[1],await readBody(req)));}
  {const m=/^\/api\/native\/downloads\/([\w.-]+)\/(pause|resume|cancel|source)$/.exec(path);
   if(m&&method==='POST'){const body=await readBody(req).catch(()=>({}));if(m[1].startsWith('catdl-')){if(m[2]==='source')return error(res,400,'Change source in Settings → Local models.');return json(res,200,{item:await catalogDownloads[m[2]](m[1])});}return json(res,200,{item:await fileDownloads[m[2]](m[1],m[2]==='source'?body?.source:body?.discard===true)});}}
  if(path==='/api/native/benchmark'&&method==='GET')return json(res,200,native.benchmarkReport());
  if(path==='/api/native/benchmark/status'&&method==='GET')return json(res,200,{rendererAvailable:!!findCardsBinary()});
  if(path==='/api/native/benchmark/render'&&method==='POST'){
   const body=await readBody(req);
   const target=body?.result&&typeof body.result==='object'?body.result:native.benchmarkReport();
   if(!target)return error(res,404,'No benchmark result is available yet.');
   try{
    const card=await renderBenchmarkCard(target,{
     style:body?.style==='rank'?'rank':'standard',
     showGpu:body?.showGpu!==false,
     showCpu:body?.showCpu!==false,
     showRam:body?.showRam!==false,
     ...(Number.isInteger(body?.seed)?{seed:body.seed}:{}),
     signal:untilClosed(res),
    });
    return json(res,200,{ok:true,png:card.dataUrl,filename:card.filename,width:card.width,height:card.height,seed:card.seed,style:card.style});
   }catch(err){
    if(err?.code==='renderer_unavailable'||err?.code==='renderer_failed'){
     return json(res,200,{ok:false,fallback:true,code:err.code,error:err.message,filename:benchmarkFilename(target)});
    }
    return error(res,err?.status??400,err?.message??'Could not render benchmark card.');
   }
  }
  if(path==='/api/native/benchmark/save'&&method==='POST'){
   const body=await readBody(req,25*1024*1024);
   return json(res,200,await saveSnapshot(body.data,{filename:body.filename||'Strata-Benchmark.png',title:'Save Benchmark card'}));
  }
  /* The auto-tuner's saved tunings (Strata Control's presets, shared with the Terminal). Starting a tune or a re-check is POST /api/native/operations with kind autotune / recheck. */
  if(path==='/api/native/tune/status'&&method==='GET')return json(res,200,await native.tuneStatus({model:url.searchParams.get('model'),resourceProfile:url.searchParams.get('resourceProfile')||undefined,vision:url.searchParams.get('vision')||undefined}));
  if(path==='/api/native/tune/effective'&&method==='GET')return json(res,200,await native.tuneEffective({model:url.searchParams.get('model'),resourceProfile:url.searchParams.get('resourceProfile')||undefined,vision:url.searchParams.get('vision')||undefined}));
  if(path==='/api/native/tune/off'&&method==='POST'){const body=await readBody(req);return json(res,200,await native.tuneOff({model:body.model,resourceProfile:body.resourceProfile,vision:body.vision}));}
  if(path==='/api/native/tune/presets'&&method==='GET')return json(res,200,await native.tunePresets.list());
  if(path==='/api/native/tune/undo'&&method==='POST'){const body=await readBody(req);return json(res,200,await native.tunePresets.undoFor({model:body.model,resourceProfile:body.resourceProfile,vision:body.vision}));}
  const tunePreset=/^\/api\/native\/tune\/presets\/([0-9a-f]{8,32})\/(apply|rename|delete|undo)$/.exec(path);
  if(tunePreset&&method==='POST')return send(await native.tunePresets.action(tunePreset[2],tunePreset[1],await readBody(req)));
  const nativeOperation=/^\/api\/native\/operations\/([a-z0-9-]+)\/cancel$/.exec(path);
  if(nativeOperation&&method==='POST')return send(await native.cancel(nativeOperation[1]));
  const nativeOperationDismiss=/^\/api\/native\/operations\/([a-z0-9-]+)\/dismiss$/.exec(path);
  if(nativeOperationDismiss&&method==='POST')return send(native.dismissJob(nativeOperationDismiss[1]));
  const nativeInstance=/^\/api\/native\/instances\/([a-z0-9-]+)\/(unload|default)$/.exec(path);
  if(nativeInstance&&method==='POST')return send(nativeInstance[2]==='unload'?await native.unload(nativeInstance[1]):native.setDefault(nativeInstance[1]));
  const nativeSettings=/^\/api\/native\/models\/([a-z0-9_.-]+)\/settings$/.exec(path);
  /* Expert mode shows what will actually run: the saved tuning's values come with the settings (null when none applies or unreadable). */
  if(nativeSettings&&method==='GET'){const settings=native.settings(nativeSettings[1]);let tuned=null;try{const t=await native.tuneEffective({model:nativeSettings[1],resourceProfile:url.searchParams.get('resourceProfile')||undefined,vision:url.searchParams.get('vision')||undefined});tuned=t.applied?t:null;}catch{tuned=null;}return json(res,200,{...settings,tuned,hints:await native.settingsHints?.(nativeSettings[1])});}
  if(nativeSettings&&method==='PATCH'){const saved=native.save(nativeSettings[1],await readBody(req));Promise.resolve(native.refresh?.(true)).catch(()=>{/* the next poll reads it */});return json(res,200,saved);}   /* the Models page reads the saved choices (Draft layer, Expert skip) from the installed list: read it again, or it shows the old choice until the next poll */
  const nativeRunSettings=/^\/api\/native\/models\/([a-z0-9_.-]+)\/run-settings$/.exec(path);
  if(nativeRunSettings&&method==='PATCH'){const saved=native.saveRunSettings(nativeRunSettings[1],await readBody(req));await Promise.resolve(native.refresh?.(true)).catch(()=>{});return json(res,200,{...saved,state:native.state()});}
  const cacheModel=/^\/api\/native\/models\/([a-z0-9_.-]+)\/conversation-cache$/.exec(path);
  if(cacheModel&&method==='GET')return json(res,200,await native.conversationCache(cacheModel[1]));
  if(cacheModel&&method==='POST')return json(res,200,await native.conversationCache(cacheModel[1],await readBody(req)));
  const nativeSettingsFile=/^\/api\/native\/models\/([a-z0-9_.-]+)\/settings-file$/.exec(path);
  if(nativeSettingsFile&&method==='GET')return send(native.settingsFile(nativeSettingsFile[1]));
  if(nativeSettingsFile&&method==='POST')return send(await native.openSettingsFile(nativeSettingsFile[1]));

  return error(res,404,'Unknown native control action.');}catch(e){return error(res,/Finish|Unload|running|current operation/.test(e.message)?409:e.status??400,e.message,{...(e.code&&typeof e.code==='string'?{code:e.code}:{}),...(e.details?{details:String(e.details)}:{})});}}

  if (is('GET', '/api/model-providers')) return send(withPictureAnswers(modelProviders.list()));
  if (is('POST', '/api/model-providers/discover')) {
    const body = await readBody(req);
    const controller = untilLeft(res);
    try { return send(await modelProviders.discover(body, controller.signal)); }
    catch (err) { return error(res, 400, err.name === 'TimeoutError' ? 'The model API timed out. Check the address and try again.' : err.message); }
  }
  if (is('POST', '/api/model-providers')) return answer(async () => withPictureAnswers(modelProviders.save(await readBody(req))));
  const providerMatch = /^\/api\/model-providers\/([a-zA-Z0-9-]+)$/.exec(path);
  if (providerMatch && method === 'DELETE') {
    return answer(() => { const left = modelProviders.remove(providerMatch[1]); agent.status(); return withPictureAnswers(left); });   // status: the running work loses it now
  }

  if(is('POST', '/api/artifacts/open')) {
    const body=await readBody(req, 30*1024*1024);
    try { return send(await openArtifact(body,{examplesDir:join(ROOT,'public','examples'),previewsDir:join(store.HOME,'previews')})); }
    catch (e) { if (e?.status === 400) return error(res, 400, e.message); throw e; }
  }

  // --- tuning
  if (is('POST', '/api/tune/plan')) {
    const body = await readBody(req);
    const result = await tunePlan({
      engine: String(body.engine ?? '').trim(),
      backend: String(body.backend ?? '').trim(),
      model: body.model ? String(body.model) : undefined,
      objective: body.objective, trials: body.trials, repeats: body.repeats,
    });
    if (!result.ok) return error(res, result.code === 2 ? 400 : 502, result.error);
    return send({ plan: result.plan });
  }
  if (is('GET', '/api/tune/engine')) {
    const status = supervisor.status();
    return send({ available: false, path: null, backend: status?.backend ?? null, running: Boolean(status?.running) });   // the host starts no engine binary of its own
  }
  if (is('GET', '/api/tune/jobs')) return send({ jobs: tuneJobs(), stateDir: tuneDir() });
  if (is('GET', '/api/tune/job')) {
    const job = tuneJob(param('id'));
    if (!job) return error(res, 404, 'No such tuning job.');
    return send({ job });
  }

  // --- Time-skip: the older job lives in Strata Control and is driven through its CLI; nothing here makes up a status or a score.
  if (is('GET', '/api/timeskip')) return send({ runs: [...forkTs.list(), ...timeskip.list()], stateDir: timeskip.stateDir() });
  if (is('GET', '/api/timeskip/status')) {
    const id = param('id');
    if (id && forkTs.has(id)) return send({ run: forkTs.status(id) });
    const run = id ? timeskip.status(id) : null;
    if (!run) return error(res, 404, 'No such Time-skip run.');
    return send({ run: { ...run, activity: trialActivity(run) } });
  }
  if (is('POST', '/api/timeskip/start')) {
    const body = await readBody(req);
    const workspaceId = typeof body.workspaceId === 'string' ? body.workspaceId : null;
    const workspace = String(body.workspace ?? '').trim() || ((workspaceId ? workspaces.find(w => w.id === workspaceId)?.path : null) ?? WORKSPACE);
    const prompt = String(body.prompt ?? '').trim();
    const chatId = typeof body.sessionId === 'string' && body.sessionId ? body.sessionId : null;
    const remote = body.remoteModel?.connectionId && body.remoteModel?.modelId ? { connectionId: String(body.remoteModel.connectionId), modelId: String(body.remoteModel.modelId) } : null;
    const ours = dir => insideApp(dir) || (existsSync(dir) && insideApp(realPath(dir))), oursText = 'Time-skip works on a folder of your own. Choose a workspace folder for this chat, then try again.';
    const tooBigText = 'This folder is too big to try a change on a copy. Open a smaller folder for this chat, then try again.';
    if (body.legacy !== true) {
      if (!prompt) return error(res, 400, 'Say what you want made or improved after /time-skip.');
      if (!existsSync(workspace)) return error(res, 400, 'Time-skip works on a folder of your own. Choose a folder for this chat, then try again.');
      let cwd;
      try { cwd = body.sessionId ? chatRoot(body.sessionId, workspaceId) : workspace; }
      catch (e) { return error(res, 409, e.message); }
      if (ours(cwd)) return error(res, 400, oursText);
      if (agentTools.closed(cwd)) return error(res, 400, 'This folder is blocked in Settings → Tools.');
      if (measureFolder(cwd).tooBig) return error(res, 400, tooBigText);
      let choice = remote, slots = 1;
      if (remote) {
        const own = modelProviders.withSecrets().find(c => c.id === remote.connectionId), model = own?.models.find(m => m.id === remote.modelId);
        if (model) await askBeforeTurn(own, model, ['vision', 'reasoning']);
        if (Number(body.slots) >= 1) slots = Math.floor(Number(body.slots));
      } else try {
        const inst = localModel();
        choice = { instanceId: inst.id }; slots = inst.metrics?.live?.slots?.length || inst.parallel || 1;
      } catch { return error(res, 503, 'Load a model first, then try Time-skip again.'); }
      if (res.destroyed) return;   // nobody would follow the run
      if (chatId && forkTs.byChat(chatId)) return error(res, 409, 'A Time-skip is already running in this chat.');
      const run = forkTs.start({ prompt, workspace: cwd, chatId, choice, thinking: typeof body.thinking === 'string' ? body.thinking : 'Low', slots, history: Array.isArray(body.history) ? body.history : [] });
      return send({ run, simulated: false });
    }
    // The older run hands the text over on a command line, which Windows ends at 32,767 characters.
    if (prompt.length > 20_000) return error(res, 400, 'This request is too long for this kind of Time-skip run. Shorten it to 20,000 characters.');
    if (ours(workspace)) return error(res, 400, oursText);   // "Keep the update" would write into the installation
    if (existsSync(workspace) && measureFolder(workspace).tooBig) return error(res, 400, tooBigText);
    const result = await timeskip.startDetached({
      workspace, prompt,
      attempts: body.attempts ?? 1,
      reviseCommand: body.useAgent === false ? null : TIMESKIP_REVISE,
      extraEnv: { STRATA_HOST_URL: `http://127.0.0.1:${PORT}`, STRATA_INTERNAL_SECRET: INTERNAL_SECRET },
    });
    if (!result.ok) return error(res, result.code === 2 ? 400 : 502, result.error);
    const { id } = result.run;
    trials.set(id, { chatId, turnChat: null, controller: null, step: null, lastSent: '' });
    if (chatId) trialByChat.set(chatId, id);
    watchTrial(id);
    if (remote) {
      timeskipChoices.set(id, remote);
      if (timeskipChoices.size > TIMESKIP_CHOICE_CAP) timeskipChoices.delete(timeskipChoices.keys().next().value);   // the oldest
    }
    return send({ run: { ...result.run, activity: trialActivity(result.run) }, simulated: false });
  }
  if (is('GET', '/api/timeskip/files')) {
    const id = param('id'), found = (forkTs.has(id) ? forkTs : timeskip).files(id);
    if (!found) return error(res, 404, 'No such Time-skip run.');
    return send(found);
  }
  /* One picture of a run for the Compare view, only from the run's own folders and as nothing but an image. */
  if (is('GET', '/api/timeskip/file')) {
    const [id, file, version] = ['id', 'path', 'version'].map(k => param(k)), fork = forkTs.has(id), own = fork && forkTs.image(id, file, version);
    const found = fork ? own && { path: own, type: imageTypeOf(own) } : timeskip.image(id, file, version);
    if (!found) return error(res, 404, 'No such picture in this Time-skip run.');
    res.writeHead(200, { 'content-type': found.type, 'cache-control': 'private, max-age=300', 'x-content-type-options': 'nosniff', 'content-security-policy': "sandbox; default-src 'none'; style-src 'unsafe-inline'; img-src data:" });
    pipeline(createReadStream(found.path), res).catch(() => res.destroy());
    return;
  }
  if (is('POST', '/api/timeskip/stop')) {
    const id = String((await readBody(req)).id ?? '');
    return send({ stopped: await (forkTs.has(id) ? forkTs.stop(id) : stopTrial(id)) });
  }
  // One revision for a job of this host: the assistant works inside the candidate folder.
  if (is('POST', '/api/internal/timeskip-revise')) {
    if (!sameSecret(req.headers['x-strata-internal'], INTERNAL_SECRET)) return error(res, 403, 'Not allowed.');
    const body = await readBody(req);
    const cwd = String(body.cwd ?? '');
    const root = resolve(timeskip.stateDir());
    if (!cwd || !resolve(cwd).startsWith(root + sep)) return error(res, 400, 'That folder is not part of a Time-skip run.');
    const runId = resolve(cwd).slice(root.length + 1).split(sep)[0];
    const chosen = timeskipChoices.get(runId) ?? (() => { try { return { instanceId: localModel().id }; } catch { return null; } })();
    if (!chosen) return error(res, 503, 'Load a model first, then try Time-skip again.');
    const chatId = `timeskip:${randomBytes(6).toString('hex')}`;
    // A beat every 15 s: a turn can be quiet for many minutes, and a caller that hears nothing for five gives up.
    res.writeHead(200, { 'content-type': 'application/x-ndjson; charset=utf-8', 'cache-control': 'no-cache, no-transform' });
    const write = frame => { if (!res.writableEnded && !res.destroyed) res.write(`${JSON.stringify(frame)}\n`); };
    write({ type: 'beat' });
    const beat = setInterval(() => write({ type: 'beat' }), 15_000);
    const controller = new AbortController();
    const trial = trials.get(runId);
    if (trial) { trial.turnChat = chatId; trial.controller = controller; }
    res.on('close', () => { clearInterval(beat); if (!res.writableEnded) { controller.abort(); void agent.stop(chatId).catch(() => {}); } });
    let text = '', failure = null;
    try {
      await agent.runTurn({ chatId, message: timeskipRevisionMessage(String(body.prompt ?? '')), workspacePath: cwd, choice: chosen, mode: 'unattended', thinking: 'low', history: [], signal: controller.signal, onFrame: frame => {
        if (frame.type === 'delta') text += frame.text ?? '';
        else if (frame.type === 'resync' && frame.replace) text = frame.content ?? '';
        else if (frame.type === 'error') failure = frame.message;
        else if (frame.type === 'status' && trial) {
          trial.step = frame.phase === 'idle' ? null : { code: frame.code, text: frame.text, args: frame.args };
        }
      } });
    } catch (e) { failure = failure ?? e.message; } finally { agent.forget(chatId); clearInterval(beat); if (trial) trial.step = null; }
    if (controller.signal.aborted) failure = failure ?? 'The trial was stopped.';
    write(failure ? { type: 'error', message: failure } : { type: 'result', text: text.slice(-600) });
    res.end();
    return;
  }
  if (is('POST', '/api/timeskip/apply')) {
    const body = await readBody(req);
    if (forkTs.has(String(body.id ?? '')) || !timeskip.status(body.id)) {
      return answer(() => ({ apply: forkTs.apply({ id: String(body.id), which: body.which === 'a' ? 'a' : 'b', restore: Boolean(body.restore) }) }), 400);
    }
    const result = await timeskip.apply({
      id: body.id, workspace: body.workspace ?? null,
      dryRun: Boolean(body.dryRun), restore: Boolean(body.restore), attempt: body.attempt ?? null,
    });
    if (!result.ok) {
      // The person changed a file meanwhile: a conflict, not an error to try again.
      return json(res, result.conflict ? 409 : 400, { error: result.error, conflict: Boolean(result.conflict) });
    }
    return send({ apply: result.apply });
  }
  if (is('GET', '/api/tasks')) return send({ tasks: tasks.list() });
  if (is('GET', '/api/tasks/limit')) return send({ defaultTimeoutMs: defaultTaskTimeoutMs() });
  if (is('POST', '/api/tasks/limit')) {
    const body = await readBody(req);
    const raw = body?.defaultTimeoutMs;
    const next = raw === null || raw === undefined ? TASK_LIMIT_MS : Number(raw);
    if (!TASK_DEFAULT_LIMIT_CHOICES_MS.includes(next)) {
      return error(res, 400, 'defaultTimeoutMs must be 0 (no limit) or one of the supported minute/hour durations.');
    }
    store.update({ tasksDefaultTimeoutMs: next });
    return send({ defaultTimeoutMs: next });
  }
  // With the time zone rules of a saved schedule.
  if (is('GET', '/api/tasks/next')) {
    return answer(() => ({ nextRunAt: nextRun(validateTask({ title: 'Preview', prompt: 'Preview', ...Object.fromEntries(['frequency', 'at', 'weekday', 'timeZone'].map(k => [k, param(k)])) })) }), 400);
  }
  if (is('POST', '/api/tasks/draft')) {
    const body = await readBody(req);
    const description = String(body.description ?? '').trim().slice(0, 12000);
    if (!description) return error(res, 400, 'Describe the task first.');
    const draft = { title: description.slice(0, 70), prompt: description, frequency: /week/i.test(description) ? 'weekly' : /hour/i.test(description) ? 'hourly' : 'daily', at: '09:00', weekday: 1, timeZone: body.timeZone ?? 'UTC', enabled: false, mode: 'plan' };
    if (models.REAL) {
      let text = '', failure = null;
      await runTurn({ message: 'Draft a recurring prompt task from the description below. Return only JSON with title (short), prompt (self-contained; text reasoning only, no file, web, email or external tools), frequency (hourly/daily/weekdays/weekly), at (HH:MM), weekday (0 Sunday to 6 Saturday). Do not claim to execute it. Description: ' + description, signal: AbortSignal.timeout(120000), client: 'Task drafting', onFrame: frame => { if (frame.type === 'delta') text += frame.text ?? ''; if (frame.type === 'error') failure = frame.message; } });
      if (failure) return error(res, 400, failure);
      try {
        // The model can suggest a time, never a permission, an id or a start.
        const suggestion = JSON.parse(text.replace(/^```(?:json)?\s*|\s*```$/g, '').trim());
        for (const key of ['title', 'prompt', 'frequency', 'at', 'weekday']) {
          if (Object.hasOwn(suggestion, key)) draft[key] = suggestion[key];
        }
      }
      catch { return error(res, 400, 'The model did not return a usable draft. Try again or set up manually.'); }
    }
    return answer(() => ({ draft: validateTask(draft), demo: !models.REAL }), 400);
  }
  if (is('POST', '/api/tasks')) {
    try { return json(res, 201, tasks.put(await readBody(req))); }
    catch(e) { return error(res, e.code === 'task-changed' ? 409 : e.status ?? 400, e.message); }
  }
  const taskRoute = path.match(/^\/api\/tasks\/([^/]+)(?:\/(run|stop))?$/);
  if (taskRoute) {
    const [, id, action] = taskRoute;
    try {
      const patch = method === 'PATCH' && !action ? await readBody(req) : null;
      const task = tasks.list().find(t => t.id === id);
      if (!task) return error(res, 404, 'Task not found.');
      // The task as the person saw it. Older clients leave these out.
      const version = param('version'), attempt = param('attempt');
      if ((version !== null && version !== String(task.version ?? 0)) ||
          (attempt !== null && attempt !== (task.lastRunAt ?? '')))
        return error(res, 409, 'This task changed. Check the latest details and try again.');
      if (patch) return send(tasks.put(patch, id));
      if (method === 'DELETE' && !action) return send(tasks.remove(id));
      if (method === 'POST' && action === 'run') { if (task.archived) return error(res, 400, 'Restore this task first.'); void tasks.execute(id); return json(res, 202, { accepted:true }); }
      if (method === 'POST' && action === 'stop') { tasks.stop(id); return send({ stopped:true }); }
    } catch (e) { return error(res, e.status ?? 400, e.message); }
  }

  // --- health / setup
  if (path === '/api/health') {
    return send({ ok: true, uptimeSec: Math.round(process.uptime()), backend: currentBackend(), engine: supervisor.status(), clients: hub.size, ...(guard.strict ? { ownWindow: true } : {}) });
  }

  // --- Strata Control: what the installed app runs on
  if (is('GET', '/api/control/status')) {
    const engine = control ? await control.engine({passive: process.platform === 'win32' && bundledEngineSettled}).catch(e => ({ usable: false, notice: e.message })) : null;
    // The first start copies the engine that came with the app, about a minute.
    if (engine && !engine.usable && !bundledEngineSettled) engine.notice = 'The engine that came with the app is being set up. This takes a minute the first time.';
    const shapeEngines = Array.isArray(engine?.shapes)
      ? engine.shapes.map(s => ({ shape: s.shape, component: s.component, usable: s.usable === true, version: s.engine?.version ?? null, backend: s.engine?.backend ?? null }))
      : [];
    const anyUsableEngine = Boolean(engine?.usable) || shapeEngines.some(s => s.usable);
    return send({
      packaged: process.env.STRATA_PACKAGED === '1',
      control: control ? { dir: control.control.dir, python: control.control.python, version: control.version, bundle: control.control.bundle } : null,   // control.control: the one in use now (a first-run update can switch it)
      engine,
      shapeEngines,
      anyUsableEngine,
      engineSetup: !bundledEngineSettled,
      componentsDir: componentsDirectory(),
      acquisition: { forbidden: acquisitionForbidden(), env: process.env.STRATA_NO_ACQUIRE ?? null },
    });
  }
  // Only the shell holds this secret.
  const fromShell = () => SHELL_SECRET.length >= 32 && sameSecret(req.headers['x-strata-shutdown'], SHELL_SECRET);
  // "Quit Strata" shows in browser mode only.
  if (is('GET', '/api/app/mode')) return send(appUi.state());
  if (is('POST', '/api/app/quit')) {
    // A page of another site cannot send this header without asking the host first.
    if (!req.headers['x-strata-client']) return error(res, 403, 'Not allowed.');
    const verdict = appUi.quit();
    return verdict.ok ? json(res, verdict.status, { stopping: true }) : error(res, verdict.status, verdict.error);
  }
  // The window process registers its updater, or everything moves to a browser tab.
  if (is('POST', '/api/control/ui')) {
    if (!fromShell()) return error(res, 403, 'Not allowed.');
    const body = await readBody(req);
    try {
      if (body.bridge) appUi.setBridge(body.bridge);
      if (body.mode === 'browser' || body.open === true) guard.toBrowser();
      if (body.mode === 'browser') return send(await appUi.switchToBrowser({ url: `http://127.0.0.1:${PORT}/`, reason: body.reason, notice: typeof body.notice === 'string' ? body.notice.slice(0, 300) : '', openPage: body.open !== false }));
      if (body.open === true) return send({ ...appUi.state(), opened: await appUi.openPage(`http://127.0.0.1:${PORT}/`) });
      return send(appUi.state());
    } catch (err) { return error(res, 400, err.message); }
  }
  if (is('POST', '/api/control/shutdown')) {
    if (!fromShell()) return error(res, 403, 'Not allowed.');
    json(res, 202, { stopping: true });
    setImmediate(() => void shutdown());
    return;
  }

  // Files dropped on the app window (Linux, macOS): the page fetches each once (native-drop.mjs).
  if (is('POST', '/api/app/drop')) {
    if (!fromShell()) return error(res, 403, 'Not allowed.');
    return answer(async () => ({ files: await nativeDrops.add((await readBody(req)).paths) }));
  }
  const dropGet = /^\/api\/app\/drop\/([0-9a-f-]{36})$/.exec(path);
  if (dropGet && method === 'GET') {
    const file = nativeDrops.take(dropGet[1]);
    if (!file) return error(res, 404, 'That file is no longer available. Drop it again.');
    res.writeHead(200, fileResponseHeaders(file.type, file.bytes.length)); res.end(file.bytes); return;
  }

  if (is('GET', '/api/setup')) return send(setupState());
  if (is('GET', '/api/engine/first-run')) {
    if (!control?.updateCheck) return send({ status: 'unavailable', gpus: [] });
    const info = await engineFirstRun({ control, gpus: hardware.cachedHardware()?.gpus ?? [] });
    try { let at = componentsDirectory(); while (at && !existsSync(at) && dirname(at) !== at) at = dirname(at); const f = statfsSync(at); info.freeBytes = Number(f.bavail) * Number(f.bsize); } catch { /* unknown: no warning */ }
    return json(res, 200, info);
  }
  if (path === '/api/engines' && method === 'GET') {
    const { status, body } = await engineLibrary.inventory();
    return json(res, status, body);
  }
  if (path.startsWith('/api/engines/') && method === 'POST') {
    const { status, body } = await engineLibrary.act(path.slice('/api/engines/'.length), await readBody(req));
    return json(res, status, body);
  }
  if (is('GET', '/api/engine/job')) {
    // Without waiting for Control: the first-run card needs it before that.
    const kinds = ['update-engine', 'install-engine-file'];
    return send({ job: native.state().jobs.filter(j => kinds.includes(j.kind)).slice(-1)[0] ?? null });
  }
  if (is('POST', '/api/engine/from-file')) {
    // An engine package chosen in the page (offline). Control checks and installs it.
    const name = String(req.headers['x-file-name'] ?? 'engine.tar.gz').replace(/[^A-Za-z0-9._-]/g, '_').slice(-120);
    if (!/\.(tar\.gz|tgz|tar\.xz|zip)$/i.test(name)) return error(res, 400, 'This is not a Strata engine package. Choose the .tar.gz or .zip file from the release page.');
    const folder = join(store.DATA_DIR, 'incoming-engine');
    mkdirSync(folder, { recursive: true, mode: 0o700 });
    const target = join(folder, name);
    try {
      await pipeline(req, createWriteStream(target, { mode: 0o600 }));
      return json(res, 202, await native.operation('install-engine-file', { path: target }));
    } catch (err) {
      try { rmSync(target, { force: true }); } catch { }
      throw err;
    }
  }
  if (path === '/api/updates/check' && method === 'GET' && control?.updateCheck) {
    const report = updateReviews.register(await checkComponentUpdates({ control, appUpdater, appVersion: process.env.STRATA_APP_VERSION || null }));
    if (report?.engine?.confirmedCurrent === true) {
      native.reconcileEngineJobs?.({ checkedAt: report.checkedAt, engineCurrent: true });
    }
    return json(res, 200, report);
  }
  if (path === '/api/updates/blocker' && method === 'GET') return json(res,200,{ reason: await updateBlocker() });
  if (path === '/api/updates/status' && method === 'GET') return json(res,200,await updateReviews.status());
  if (path === '/api/updates/stage' && method === 'POST') {
    const { id, idle } = await readBody(req);
    try { updateReviews.stage(id, idle); return json(res,202,await updateReviews.status()); }
    catch (e) { return error(res,409,e.message); }
  }
  if (path === '/api/updates/cancel' && method === 'POST') {
    updateReviews.cancel((await readBody(req)).id);
    return json(res,200,await updateReviews.status());
  }
  if (path === '/api/updates/check' && method === 'GET') return json(res, 200, await checkUpdates({ appVersion:appVersionToShow(setupState().app.version,native.state().version), engineVersion:native.state().available?(native.state().installed?.engine?.version??null):(await engine.config()).engine.version }));

  if (is('POST', '/api/setup/step')) {
    const body = await readBody(req), { setup } = store.get();
    const step = Math.max(1, Math.min(4, migrateSetup({ step: body.step, flowVersion: body.flowVersion }).step));
    return send(saveSetup({ complete: false, step, dismissed: !!body.dismissed, choices: { ...setup.choices, ...body.choices }, history: [...(setup.history ?? []), { step, at: new Date().toISOString() }] }));
  }

  if (is('POST', '/api/setup/complete')) {
    if (!models.library().loaded&&!native.hasLive()) return error(res, 409, 'Load a model before completing setup.');
    return send(saveSetup({ dismissed: false, complete: true, step: 4, completedAt: new Date().toISOString() }));
  }

  // --- hardware
  if (path === '/api/hardware') {
    const force = param('reprobe') === '1';
    await hardware.detect({ force });
    const hw = await hardware.settled();
    if (force) monitor.init(hub, hw);
    return send(hw);
  }

  // --- models
  if (is('GET', '/api/local-models/browse')) {
    const shortcuts = [{name:'Model directory',path:store.MODELS_DIR},{name:'Home',path:process.env.USERPROFILE??process.env.HOME}].filter(s=>s.path);
    return answer(() => ({ ...browseLocalModels(param('directory') ?? store.MODELS_DIR), shortcuts }), 400);
  }
  if (is('POST', '/api/local-models/inspect')) return answer(async () => inspectLocalModel((await readBody(req)).path));
  if (is('POST', '/api/local-models')) {
    const body=await readBody(req);
    try {
      const preview=inspectLocalModel(body.path),previous=variant(preview.variant.id);
      if(body.name!==undefined){if(typeof body.name!=='string'||!body.name.trim()||body.name.length>160)return error(res,400,'Enter a display name up to 160 characters.');preview.variant.name=body.name.replace(/[\x00-\x1f\x7f]/g,' ').trim();if(!preview.variant.name)return error(res,400,'Enter a display name.');preview.variant.label=`${preview.variant.name} · ${preview.variant.quant}`;}
      if(previous && runtimeModels.hasVariant(previous.id) && JSON.stringify(previous.local)!==JSON.stringify(preview.variant.local))return error(res,409,'Unload this local model before replacing its file reference.');
      localModels.add(preview);
      return send({library:runtimeModels.libraryState(models.localModelAdded()),variantId:preview.variant.id});
    } catch (err) { return error(res,400,err.message); }
  }
  if (is('POST', '/api/storage/models-directory')) {
    const body = await readBody(req);
    let directory;
    try { directory = store.validateModelsDirectory(body.directory); }
    catch (err) { return error(res, 400, err.message); }
    const changed = directory !== store.MODELS_DIR;
    const instances = runtimeState().instances;
    if (storageChanging || modelOperations || models.directoryBusy() || imageModels.busy()||native.state().jobs.some(j=>j.state==='running')) return error(res, 409, 'Finish or cancel model downloads and loading before changing the folder.');
    if (serving.state().requests.some(r => ['queued', 'generating'].includes(r.state))) return error(res, 409, 'Finish or cancel model requests before changing the folder.');
    if (changed && instances.length && body.unload !== true) return error(res, 409, 'Unload the current models before changing the folder.');
    const nativePlan=nativeUnloadPlan({changed,unload:body.unload,instances:native.state().instances});
    if(nativePlan.refuse)return error(res,409,nativePlan.refuse);
    const expected = body.expectedInstances;
    if (changed && expected !== undefined &&
        (!sameInstances(expected?.native, nativePlan.ids) || !sameInstances(expected?.runtime, instances.map(i => i.id)))) {
      return error(res, 409, instancesChanged);
    }
    storageChanging = true;
    try {
      for (const id of nativePlan.ids) await native.unload(id);
      if (changed) {
        if (native.state().instances.length || !sameInstances(instances.map(i => i.id), runtimeState().instances.map(i => i.id))) return error(res, 409, instancesChanged);
        if (models.REAL) await models.unload();
        else for (const instance of instances) runtimeModels.unload(instance.id);
        store.changeModelsDirectory(directory);
        monitor.idle('Model directory changed');
      }
      models.init(hub);
      const images = await imageModels.rescan(changed);
      const hw = await hardware.detect({ force: true });
      const library = runtimeModels.libraryState(models.library());
      hub.send('models', library); hub.send('setup', setupState()); hub.send('engine', await engine.config());
      return send({ library, imageModels: images, runtime: runtimeState(), hardware: hw, setup: setupState() });
    } catch (err) { return error(res, 400, err.message); }
    finally { storageChanging = false; hub.send('models', models.library()); hub.send('setup', setupState()); }
  }
  if (is('GET', '/api/image-models')) return send(imageModels.library());
  if (is('PATCH', '/api/image-models')) return send(imageModels.select((await readBody(req)).selected));
  if (is('POST', '/api/image-models/apply')) return send(imageModels.apply());
  const imageMatch = /^\/api\/image-models\/(q4|q5|q6|q8)\/(install|cancel)$/.exec(path);
  if (imageMatch && method === 'POST') {
    const [, id, action] = imageMatch;
    return send(action === 'install' ? imageModels.install(id) : await imageModels.cancel(id));
  }
  if(is('GET', '/api/runtime'))return send(runtimeState());
  if(is('POST', '/api/runtime/plan'))return send(runtimeModels.plan(await readBody(req)));
  if(is('POST', '/api/runtime/load')){
    const body=await readBody(req);const checked=await engine.validate({...body.config,variantId:body.variantId});
    if(!checked.ok)return error(res,400,checked.issues.filter(i=>i.level==='error').map(i=>i.message).join(' '));
    if(models.REAL)return error(res,409,'This native host supports one model on automatic GPU placement.');
    try{const plan=runtimeModels.plan(body);if(!plan.allowed)return error(res,409,'This model does not fit the selected setup.');for(const instance of native.state().instances)await native.unload(instance.id);return send(runtimeModels.load(body));}catch(err){return error(res,409,err.message);}
  }
  const runtimeMatch=/^\/api\/runtime\/([^/]+)\/(unload|default)$/.exec(path);
  if(runtimeMatch && method==='POST'){
    const [,id,action]=runtimeMatch;runtimeState();
    if(models.REAL && action==='unload'){
      const instance=runtimeModels.state().instances.find(i=>i.id===id);
      if(!instance)return error(res,404,'This model is no longer loaded.');
      if(serving.state().requests.some(r=>r.instanceId===id && ['queued','generating'].includes(r.state)))return error(res,409,'Finish or cancel this model’s requests first.');
      await models.unload();hub.send('engine',await engine.config());runtimeState();return send(runtimeState());
    }
    try{return send(action==='unload'?runtimeModels.unload(id):runtimeModels.setDefault(id));}
    catch(err){return error(res,409,err.message);}
  }
  if (is('GET', '/api/models')) return send(runtimeModels.libraryState(models.library()));

  const modelMatch = /^\/api\/models\/([^/]+)(?:\/(install|cancel|load))?$/.exec(path);
  if (modelMatch) {
    const [, id, action] = modelMatch;
    if (method === 'DELETE') {if(runtimeModels.hasVariant(id))return error(res,409,'Unload every instance of this model before deleting its files.');return send(runtimeModels.libraryState(models.remove(id)));}
    if (method === 'POST' && action === 'install') { try { return send(runtimeModels.libraryState(await models.install(id))); } catch (err) { return error(res, err.status ?? 500, err.message); } }
    if (method === 'POST' && action === 'cancel') return send(runtimeModels.libraryState(models.cancel(id)));
    if (method === 'POST' && action === 'load') {
      const hw = await hardware.detect();
      if(!models.REAL){
        const gpuIds=hw.gpus.filter(g=>g.usable!==false&&g.backend!=='cpu'&&g.vendor!=='cpu'&&!g.software).map(g=>g.id??`${g.vendor}:${g.index}`);
        try{const choice={variantId:id,gpuIds,config:engineChoice(),executionMode:'single'};const plan=runtimeModels.plan(choice);if(!plan.allowed)throw new Error('This model does not fit the selected setup.');for(const instance of native.state().instances)await native.unload(instance.id);runtimeModels.load(choice);}
        catch(err){return error(res,409,err.message);}
        await monitor.setModel(id);hub.send('engine',await engine.config());
        return send(runtimeModels.libraryState(models.library()));
      }
      return error(res,409,'Strata runs models only on its own engine, so this model can\'t load here. Open Models and choose a model there, or use "Use a local GGUF…" for a file you already have.');
    }
  }

  if (is('POST', '/api/models/unload')) {
    if(!models.REAL && runtimeModels.state().defaultId){runtimeModels.unload(runtimeModels.state().defaultId);return send(runtimeModels.libraryState(models.library()));}
    const lib = await models.unload({ onPhase: () => monitor.idle('Model unloaded') });
    hub.send('engine', await engine.config());
    return send(runtimeModels.libraryState(lib));
  }

  // --- engine
  if (is('GET', '/api/engine')) return send(await engine.config());
  if (is('PATCH', '/api/engine')) {
    const body = await readBody(req);
    const checked = await engine.validate(body);
    if (!checked.ok) return error(res, 400, checked.issues.filter(i => i.level === 'error').map(i => i.message).join(' '));
    const cfg = await engine.patch(body);
    if (body.beginner?.contextLength) {
      monitor.setContextMax(CONTEXT_TOKENS[body.beginner.contextLength] ?? 32768);
    }
    return send(cfg);
  }
  if (is('POST', '/api/engine/restart')) {
    monitor.idle('Engine restarting');
    const cfg = await engine.restart();
    monitor.setModel(store.get().loaded);
    return send(cfg);
  }
  if (is('POST', '/api/engine/validate')) return send(await engine.validate(await readBody(req) ?? {}));
  if (is('GET', '/api/engine/status')) return send(supervisor.status());

  // --- serving
  if (is('GET', '/api/serving/tunnel')) return send(await cloudflare.inspect());
  if (is('POST', '/api/serving/tunnel')) {
    return answer(async () => {
      const body = await readBody(req);
      if (!['start', 'stop', 'prepare'].includes(body.action)) throw new Error('Unknown tunnel action.');
      await cloudflare[body.action](...(body.action === 'start' ? [body] : []));
      return serving.state();
    });
  }
  if (is('POST', '/api/monitor/snapshot')) return answer(async () => {
    const body = await readBody(req, 25 * 1024 * 1024);
    return saveSnapshot(body.data, { filename: body.filename, title: body.title });
  });
  if (is('POST', '/api/serving/share')) {
    return answer(async () => { const on = (await readBody(req)).enabled === true; await (on ? localShare.start() : localShare.stop()); serving.rememberSharing(on); return serving.state(); });
  }
  if (is('GET', '/api/serving')) return send(serving.state());
  if (is('PATCH', '/api/serving')) return send(serving.patch(await readBody(req)));
  // #12197: Return the saved API key ONLY on explicit loopback click (never in GET /api/serving or /api/state).
  if (is('POST', '/api/serving/key')) {
    if (!serving.isLoopbackAddress(req.socket?.remoteAddress) || serving.foreignOrigin(req.headers?.origin)) {
      return error(res, 403, 'API key copy is only available from this computer.');
    }
    const apiKey = serving.readApiKey();
    if (!apiKey) return error(res, 404, 'No API key is set.');
    return send({ apiKey });
  }
  const cancelMatch = /^\/api\/serving\/requests\/([^/]+)\/cancel$/.exec(path);
  if (cancelMatch && method === 'POST') return send(serving.cancel(cancelMatch[1]));

  // --- monitor
  if (path === '/api/monitor') {
    monitor.watch();
    if (param('drives') === '1') monitor.watchDrives();
    if (param('watch') === '1') return send({});
    const snapshot = monitor.snapshot();
    return send(param('monitor') === 'delta' ? hub.monitorSnapshot(snapshot) : snapshot);
  }

  // --- skills / workspace
  if (is('GET', '/api/skills')) {
    skillState = skills(skillState);
    syncAgentSkills();
    return send(skillState);
  }
  if (is('POST', '/api/skills')) {
    const body = await readBody(req);
    try {
      const preferences = skillPreferences(body, { enabled: true });
      const { name, description = '', triggers = [], body: instructions } = skillEdit(body);
      if (!name || name.length > 80) throw new Error('Give the skill a name of up to 80 characters.');
      if (!instructions || instructions.length > 40000) throw new Error('Write instructions of up to 40,000 characters.');
      if (description.length > 400) throw new Error('Use up to 400 characters for the description.');
      const id = writeCreatedSkill(CREATED_SKILLS, { name, description, body: instructions }, newId =>
        saveNewSkill(newId, preferences, body.triggers === undefined ? {} : { triggers }));
      publishSkills();
      return json(res, 201, { id: `my-${id}`, skills: skillState });
    } catch (e) { return error(res, 400, e.message); }
  }
  if ((path === '/api/skills/preview' || path === '/api/skills/add') && method === 'POST') {
    if (!isLocal(req)) return error(res, 403, 'Open Strata on the host computer to import a skill folder.');
    const body = await readBody(req);
    try {
      if (path === '/api/skills/preview') {
        const folder = await pick(body.path, 'Choose a skill folder containing SKILL.md');
        return folder === null ? undefined : json(res, 200, await workspaceImports.preview(folder));
      }
      const added = await workspaceImports.add(body, (id, edit) => saveNewSkill(id, skillPreferences(body, { enabled: false }), edit));
      publishSkills();
      return send({ added, id: `ws-${added}`, skills: skillState });
    } catch (e) {
      if (e.code === 'skill-review-required' || e.code === 'skill-already-exists') return error(res, 409, e.message, { code: e.code });
      return error(res, 400, e.message);
    }
  }
  const skillDelete = /^\/api\/skills\/([^/]+)$/.exec(path);
  if (skillDelete && method === 'DELETE') {
    const skill = skillState.find(s => s.id === decodeURIComponent(skillDelete[1]));
    if (!skill) return error(res, 404, 'Skill not found.');
    const saved = store.get();
    const nextRemoved = Array.isArray(saved.removedSkills) ? [...saved.removedSkills] : [];
    let targetDir;
    if (skill.source === 'bundled') {
      if (!nextRemoved.includes(skill.id)) nextRemoved.push(skill.id);
    } else {
      const baseDir = skill.source === 'created' ? CREATED_SKILLS : skill.source === 'workspace' ? join(WORKSPACE, 'skills') : null;
      if (!baseDir) return error(res, 400, 'Only skills you added or wrote can be removed from this page.');
      const slug = skill.id.replace(/^(?:my|ws)-/, '');
      targetDir = slug ? resolve(baseDir, slug) : '';
      const allowedRoot = resolve(baseDir);
      if (!slug || !targetDir || dirname(targetDir) !== allowedRoot) return error(res, 400, 'That skill folder cannot be removed safely.');
      if (existsSync(targetDir) && (!lstatSync(baseDir).isDirectory() || !lstatSync(targetDir).isDirectory())) {
        return error(res, 409, 'The skill folder changed. Refresh skills and try again.');
      }
    }
    const nextPrefs = { ...(saved.skillPreferences ?? {}) };
    delete nextPrefs[skill.id];
    const nextEdits = { ...(saved.skillEdits ?? {}) };
    delete nextEdits[skill.id];
    // First the settings, then the folder: a failure in either leaves the skill with its edits.
    store.updatePersisted({ skillPreferences: nextPrefs, skillEdits: nextEdits, removedSkills: nextRemoved });
    try {
      if (targetDir && existsSync(targetDir)) archiveSkillFolder(targetDir, join(store.DATA_DIR, SKILLS_REMOVED));
    } catch (e) {
      store.updatePersisted({ skillPreferences: saved.skillPreferences, skillEdits: saved.skillEdits, removedSkills: saved.removedSkills });
      return error(res, 500, e.message);
    }
    skillFolders.delete(skill.id);
    skillState = skillState.filter(s => s.id !== skill.id);
    publishSkills();
    return send(skillState);
  }
  const skillMatch = /^\/api\/skills\/([^/]+)$/.exec(path);
  if (skillMatch && method === 'PATCH') {
    const body = await readBody(req);
    const skillId = decodeURIComponent(skillMatch[1]);
    const skill = skillState.find(s => s.id === skillId);
    if (!skill) return error(res, 404, 'Skill not found.');
    // `was`: the fields as the window opened them. A save of its own that is sent once more is no change of another window.
    const [now, was, next] = [skill, body.was, body].map(x => k => JSON.stringify(x?.[k] ?? null));
    if (Object.keys(body.was ?? {}).some(k => now(k) !== was(k) && now(k) !== next(k))) return error(res, 409, 'This skill was changed in another window. Copy your words, close this and open the skill again to see the newest version.');
    try {
      const preferences = skillPreferences(body, skill);
      const edit = { ...store.get().skillEdits?.[skillId], ...skillEdit(body) };
      const row = withSkillSettings(skill, preferences, edit, skill);
      saveSkillSettings(skillId, preferences, edit);
      skillState = skillState.map(s => s.id === skillId ? row : s);
    } catch (e) { return error(res, 400, e.message); }
    publishSkills();
    return send(skillState);
  }

  if (path === '/api/workspace') {
    const root = param('root');
    const found = root ? workspaces.find((w) => w.id === root) : null;
    // The id of a removed folder must not break the app.
    return send(workspaceListing(found?.path ?? WORKSPACE));
  }

  // --- workspaces
  // A save names the revision it read, so it never writes over a newer one of another window.
  if (is('GET', '/api/rules')) { try { return send(userRules.read()); } catch (e) { return error(res, e.status ?? 500, e.message, { code: e.code }); } }
  if (is('PUT', '/api/rules')) {
    const body = await readBody(req);
    try { return send(userRules.write(body.text, body.revision)); } catch (e) { return error(res, e.status ?? 400, e.message, { code: e.code }); }
  }

  if (is('GET', '/api/chat/folder')) {
    const id = param('sessionId') ?? '';
    let folder = null;
    try { folder = chatFolders.info(id); return send({ folder, default: chatRoot(id, null, true) }); }
    catch (e) { return send({ folder, default: null, error: e.message }); }
  }
  if (is('POST', '/api/chat/folder')) {
    const body = await readBody(req);
    const id = String(body.sessionId ?? '');
    if (!id) return error(res, 400, 'sessionId is required');
    if (agent.isRunning(id)) return error(res, 409, 'This chat is still working. Stop it or wait for it to finish, then choose the folder.');
    try {
      if (body.path === null || body.path === '') { chatFolders.clear(id); goals?.folder(id, chatNow.of(id).dir); return send({ folder: null }); }
      const folder = chatFolders.set(id, body.path); goals?.folder(id, chatNow.of(id).dir); return send({ folder });
    } catch (e) { return error(res, 400, e.message); }
  }
  if (is('POST', '/api/files/open')) {
    const body = await readBody(req);
    return answer(() => openFile(chatRoot(String(body.sessionId ?? '')), body.path, String(body.how ?? 'app')), ofFile);
  }
  /* Dropped or pasted files: multipart, a JSON data address, or raw bytes. A picture gets an id that the next message names (imageIds). */
  if (is('POST', '/api/chat/upload')) {
    const sid = param('sessionId') ?? '';
    if (!sid) return error(res, 400, 'sessionId is required');
    return answer(async () => ({ files: uploads.accept(sid, { body: await readRaw(req), contentType: req.headers['content-type'], name: param('name'), stage: param('stage') === '1' }) }), byCode({ 'too-big': 413 }));
  }
  const uploadGet = /^\/api\/chat\/upload\/([0-9a-f-]{36})$/.exec(path);
  if (uploadGet && method === 'GET') {
    const img = uploads.image(uploadGet[1]);
    if (!img) return error(res, 404, 'That picture is no longer available.');
    res.writeHead(200, { 'content-type': img.type, 'content-length': img.bytes.length, 'cache-control': 'no-store', 'x-content-type-options': 'nosniff' }); res.end(img.bytes); return;
  }
  if (is('GET', '/api/files/preview')) {
    const sid = param('sessionId') ?? '';
    return answer(() => previewFile(chatRoot(sid), param('path'), sid), ofFile);
  }
  if (is('GET', '/api/files/raw')) {
    try { const f = rawFile(chatRoot(param('sessionId') ?? ''), param('path')); res.writeHead(200, fileResponseHeaders(f.mime, f.bytes.length)); res.end(f.bytes); return; }
    catch (e) { return error(res, ofFile(e), e.message); }
  }
  /* A message too long for the window becomes a file or a shortened preview (oversize.mjs). */
  if (is('POST', '/api/chat/oversize')) {
    const body = await readBody(req, 12 * 1024 * 1024);
    const text = String(body.text ?? '');
    if (!text.trim()) return error(res, 400, 'text is required');
    let instance = null;
    try { instance = native.resolveInstance(body.nativeModelId ?? native.state().defaultId); } catch { /* no local model: the length alone decides */ }
    try { return send(await prepareOversized({ mode: body.mode === 'file' ? 'file' : 'preview', text, root: chatRoot(String(body.sessionId ?? '')), instance })); }
    catch (e) { return error(res, 400, 'The message could not be prepared. Try a shorter message.'); }
  }
  /* "Attach as context": the next message names the file. */
  if (is('GET', '/api/chat/attachments')) return send({ files: chatAttachments.list(param('sessionId') ?? '') });
  if (is('POST', '/api/chat/attachments')) {
    const body = await readBody(req); const id = String(body.sessionId ?? '');
    return answer(() => ({ files: chatAttachments[body.remove === true ? 'remove' : 'add'](id, resolveChatFile(chatRoot(id), body.path)) }), ofFile);
  }
  if (is('GET', '/api/files/path')) return answer(() => ({ path: resolveChatFile(chatRoot(param('sessionId') ?? ''), param('path')) }), ofFile);
  if (is('GET', '/api/workspaces')) {
    try { savedWorkspaces.get(); } catch { /* still held: read later */ }
    return send({ workspaces });
  }

  if (is('POST', '/api/workspaces')) {
    const body = await readBody(req);
    const target = resolve(String(body.path ?? '').trim().replace(/^~/, store.HOME));
    if (!target) return error(res, 400, 'Choose a folder first.');
    let st;
    try { st = statSync(target); } catch { return error(res, 400, "That folder doesn't exist."); }
    if (!st.isDirectory()) return error(res, 400, "That's a file, not a folder.");
    if (workspaces.some(w => w.path === target)) return error(res, 400, 'That folder is already in your workspaces.');
    const ws = { id: `ws_${Math.random().toString(36).slice(2, 8)}`, name: basename(target) || target, path: target };
    workspaces = [...workspaces, ws];
    saveWorkspaces();
    return send(ws);
  }

  if (path.startsWith('/api/workspaces/') && method === 'PATCH') {
    const id = path.split('/')[3];
    const body = await readBody(req);
    const name = String(body.name ?? '').trim().slice(0, 80);
    if (!name) return error(res, 400, 'Type a name for this workspace.');
    const at = workspaces.findIndex(w => w.id === id);
    if (at < 0) return error(res, 404, 'That workspace is not in your list.');
    workspaces = workspaces.map((w, i) => (i === at ? { ...w, name } : w));
    saveWorkspaces();
    return send(workspaces[at]);
  }

  if (path.startsWith('/api/workspaces/') && method === 'DELETE') {
    const id = path.split('/')[3];
    if (id === workspaces[0]?.id) return error(res, 400, 'The first workspace cannot be removed.');
    const removed = workspaces.find((w) => w.id === id);
    workspaces = workspaces.filter((w) => w.id !== id);
    saveWorkspaces();
    if (removed?.path && !workspaces.some((w) => w.path === removed.path)) {
      try { await workspaceIndexManager.removeWorkspace(removed.path); } catch { }
      try { cognitiveMemoryStore.forgetWorkspace?.(removed.path); } catch { }
    }
    return send({ ok: true });
  }

  if (is('POST', '/api/workspaces/pick')) {
    try {
      const folder = await pick((await readBody(req)).path, 'Choose a folder for Strata');
      return folder === null ? undefined : json(res, 200, { path: folder });
    } catch (e) { return error(res, e.status ?? 400, e.message); }
  }

  // --- agent --------------------------------------------------------------
  if (path === '/api/agent/status' && method === 'GET') return json(res, 200, { ...agent.status(), pendingSessionMaintenance: lifecycle.pendingCount() });
  // A chat the person deleted in the app: drop its Harness session and the host's entry for it, so the two registries
  // do not grow with every chat of every day (the app's memory climbed until the WebView2 renderer OOMed).
  if (path === '/api/agent/chat/forget' && method === 'POST') {
    const body = await readBody(req);
    if (typeof body.chatId !== 'string' || !body.chatId) return error(res, 400, 'chatId is required');
    // A delayed notification from an older window must not detach a live chat.
    if (!chatStore.deleted(body.chatId)) return error(res, 409, 'Delete the conversation in the library first.');
    await lifecycle.drain();
    return json(res, 200, { ok: true });
  }
  // Reset a chat's Harness session while keeping its saved messages/plan (e.g. "Continue in a fresh context").
  if (path === '/api/agent/chat/reset' && method === 'POST') {
    const body = await readBody(req);
    const id = typeof body.chatId === 'string' && body.chatId ? body.chatId : (typeof body.sessionId === 'string' && body.sessionId ? body.sessionId : '');
    if (!id) return error(res, 400, 'chatId is required');
    try { agent.resetSession(id); return json(res, 200, { ok: true }); }
    catch (e) { return error(res, e.code === 'turn-active' ? 409 : 400, e.message, e.code ? { code: e.code } : {}); }
  }
  // When the assistant summarises an old part of a chat (Settings -> Chat). null puts a name back to automatic;
  // the running assistant picks the new number up on its next message (it is part of the profile's signature).
  if (path === '/api/agent/context-optimizer' || path === '/api/agent/context-optimizer/test') {
    if (!isLocal(req)) return error(res, 403, 'Open the local Strata app to manage Context Optimizer.');
    if (is('GET', '/api/agent/context-optimizer')) return send(optimizerSettings());
    if (method !== 'POST') return error(res, 405, 'Method not allowed.');
    const body = await readBody(req, 4096);
    let config;
    try { config = contextOptimizerSettings(body); }
    catch (e) { return error(res, 400, e.message); }
    if (path.endsWith('/test')) {
      if (!config.baseUrl || !config.model) return error(res, 400, 'Enter a local server address and model ID to test.');
      const start = performance.now();
      const signal = new AbortController();
      res.once('close', () => signal.abort());
      const ok = await probeContextOptimizer(config, signal.signal);
      if (res.destroyed) return;
      return send({ ok, durationMs: Math.round(performance.now() - start) });
    }
    saveAgentChat({ contextOptimizer: config });
    return send(config);
  }
  if (is('GET', '/api/agent/compaction')) return send(compactionView(store.get().agentChat ?? {}, compactionModelLine()));
  if (is('GET', '/api/agent/helper-limit')) return send({ helperLimitMin: helperLimitMin(store.get().agentChat?.helperLimitMin) });
  if (is('POST', '/api/agent/helper-limit')) {
    const body = await readBody(req);
    const value = body?.helperLimitMin ?? null;
    if (value !== null && helperLimitMin(value) === null) return error(res, 400, 'helperLimitMin is 30, 60 or 120 (minutes), or null for Off.');
    saveAgentChat({ helperLimitMin: helperLimitMin(value) });
    return send({ helperLimitMin: helperLimitMin(value) });
  }
  if (is('GET', '/api/agent/goal-engine')) return send(goalSwitch());
  if (is('POST', '/api/agent/goal-engine')) {
    const { on } = await readBody(req) ?? {}; if (typeof on !== 'boolean') return error(res, 400, 'on is true or false.'); if (goalEnv) return error(res, 409, 'STRATA_GOAL_ENGINE is set for this start of Strata and decides.');
    saveAgentChat({ goalEngine: on }); return send(goalSwitch());
  }
  if (is('GET', '/api/agent/goals-night')) return send(goals ? goalNight() : {});
  if (is('POST', '/api/agent/goals-night')) {
    const { goOn, awake } = await readBody(req) ?? {}; if (![goOn, awake].every(x => [undefined, true, false].includes(x))) return error(res, 400, 'goOn and awake are true or false.');
    saveAgentChat({ ...(goOn !== undefined && { goalsGoOn: goOn }), ...(awake !== undefined && { goalsAwake: awake }) }); return send(goalNight());
  }
  if (is('POST', '/api/agent/compaction')) {
    const body = await readBody(req);
    const next = { ...store.get().agentChat };
    for (const [name, min, max] of [['thresholdRatio', MIN_THRESHOLD_RATIO, 0.99], ['headroomFraction', 0, 0.5]]) {
      if (!Object.hasOwn(body, name)) continue;
      if (body[name] === null) { next[name] = null; continue; }
      const value = compactionNumber(body[name], min, max);
      if (value === null) return error(res, 400, `${name} is a fraction between ${min} and ${max}, or null for automatic.`);
      next[name] = value;
    }
    store.update({ agentChat: next });
    setCompactionChoice(next);
    return send(compactionView(store.get().agentChat ?? {}, compactionModelLine()));
  }
  // The agent's model requests, with the person's Response settings (llm-shape.mjs).
  const llmRoute = /^\/api\/internal\/agent-llm\/([A-Za-z0-9_.~-]+)(\/.*)$/.exec(path);
  if (llmRoute) { llmProxy(req, res, llmRoute[1], llmRoute[2] + (url.search ?? '')); return; }
  // Resume runs rounds, so it is a chat stream with {goalAction:'resume'}.
  if (is('GET', '/api/goal')) {
    return answer(async () => ({ goal: goals?.view(param('chatId') ?? '') ?? await agent.goalState(param('chatId') ?? ''), ...(goals && { engine: true }) }), 400);
  }
  const goalPage = goals && { GET: /^\/api\/goal\/(versions)$/, POST: /^\/api\/goal\/(back|bring|again|answer|rights|look)$/ }[method]?.exec(path);
  if (goalPage) try {
    const q = method === 'GET' ? Object.fromEntries(url.searchParams) : await readBody(req); let dir = null; try { dir = chatRoot(String(q.chatId ?? ''), q.workspaceId || null); } catch { /* a goal of the chat itself needs none */ }
    return send(await goals.page(goalPage[1], { ...q, dir }));
  } catch (e) { return error(res, 409, e.message); }
  const goalAsk = goals && { GET: /^\/api\/goal\/(card)$/, POST: /^\/api\/goal\/(try)$/ }[method]?.exec(path);
  if (goalAsk) try {
    const q = method === 'GET' ? Object.fromEntries(url.searchParams) : await readBody(req), known = chatNow.of(String(q.chatId ?? '')).opts?.mode ?? chatStore.summary(String(q.chatId ?? ''))?.preferences?.mode;
    return send(await goalCard[goalAsk[1]]({ ...q, mode: goalAsk[1] === 'try' && known ? known : chatModeOf(q.mode), dir: chatRoot(String(q.chatId ?? ''), q.workspaceId || null) }));
  } catch (e) { return error(res, 409, e.message); }
  const goalAct = /^\/api\/goal\/(pause|edit|clear)$/.exec(path);
  if (goalAct && method === 'POST') {
    const body = await readBody(req), own = String(body.chatId ?? body.sessionId ?? '');
    if (goals?.get(own)) {
      const edit = goalAct[1] === 'edit', now = goals.view(own), other = 'This goal was replaced in another window. Look at the new goal and try again.'; if (body.goalId && !sameGoal(String(body.goalId), now.id, edit)) return error(res, 409, edit ? 'The goal of these words is over. Nothing was changed.' : other);
      if (edit && typeof body.was === 'string' && body.was !== now.objective) return error(res, 409, other);      // two windows with the same dialog: the second may not write over the first unseen
      try { await (edit ? goals.edit(own, body.text) : goals[goalAct[1]](own)); return send({ goal: goals.view(own) }); } catch (e) { return error(res, 400, e.message); }
    }
    return answer(() => agent.goalControl({ chatId: own, action: goalAct[1], text: body.text, goalId: body.goalId }), byCode({ 'goal-unreachable': 503, 'goal-changed': 409 }));
  }
  // "Start as goal" streams: /api/plan/start-goal below.
  if (is('GET', '/api/plan')) return send({ plan: agent.planState(param('sessionId') ?? param('chatId') ?? '') });
  const planAct = /^\/api\/plan\/(approve|edit|reject)$/.exec(path);
  if (planAct && method === 'POST') {
    const body = await readBody(req);
    const chatId = String(body.sessionId ?? body.chatId ?? '');
    // An edit keeps the plan's id, so the revision the person saw is compared.
    const now = agent.planState(chatId);   // no plan: planControl says why
    if (now && body.expectedUpdatedAt && now.updatedAt !== body.expectedUpdatedAt)
      return error(res, 409, 'This plan changed. Review the latest version in this chat.');
    return answer(() => agent.planControl({ chatId, planId: typeof body.planId === 'string' ? body.planId : null, action: planAct[1], steps: body.steps, title: body.title }), byCode({ 'plan-gone': 409, 'plan-used': 409 }));
  }
  if (is('POST', '/api/chat/pause-for-update')) return answer(() => agent.prepareForUpdate(), 409);
  // Takes back a pause that no update followed. While one runs, its job does that itself.
  if (is('POST', '/api/chat/resume-after-update')) {
    if (native.state().jobs.some(j => j.kind === 'update-strata' && j.state === 'running')) return error(res, 409, 'A Strata update is running. Agent work resumes when it ends, unless the app restarts.');
    return answer(() => agent.resumeAfterUpdate(), 500);
  }
  // A word for the reply that runs.
  if (is('POST', '/api/chat/steer')) {
    const { sessionId, requestId, message } = await readBody(req);
    if (!validChatId(sessionId)) return error(res, 400, 'That is not a chat id.');
    return answer(async () => typedCommand(sessionId, message, 'steer-idle') ?? await agent.steerMessage({ chatId: sessionId, requestId, text: message }), byCode({ 'steer-idle': 409, 'turn-changed': 412, 'steer-empty': 400 }, 502));
  }
  // Messages for behind the goal: queued, taken back, listed.
  if (is('GET', '/api/chat/queue')) return send(agent.takeQueue(param('sessionId') ?? ''));
  if (is('POST', '/api/chat/queue')) {
    const body = await readBody(req);
    return answer(async () => typedCommand(String(body.sessionId ?? ''), body.message, 'queue-idle') ?? await agent.queueMessage({ chatId: String(body.sessionId ?? ''), requestId: body.requestId, text: body.message }), byCode({ 'queue-idle': 409, 'turn-changed': 412 }));
  }
  // The answer to a question of the agent, or a skip.
  if (is('POST', '/api/chat/answer')) {
    const body = await readBody(req);
    return answer(() => agent.answerQuestion({ chatId: String(body.sessionId ?? ''), requestId: body.requestId, callId: String(body.callId ?? ''), answers: body.answers, skip: body.skip === true }), byCode({ 'question-gone': 409 }));
  }
  if (is('GET', '/api/chat/helpers')) {
    const sessionId = param('sessionId');
    if (!validChatId(sessionId)) return error(res, 400, 'That is not a chat id.');
    return send(helperRecords.read(sessionId));
  }
  if (is('POST', '/api/chat/helpers')) {
    const { sessionId, action, helperIds } = await readBody(req);
    if (!validChatId(sessionId) || !['archive', 'restore'].includes(action) ||
        !Array.isArray(helperIds) || !helperIds.length || !helperIds.every(validHelperId)) {
      return error(res, 400, 'Choose the helpers you want to update.');
    }
    const saved = await savedChat(sessionId);
    const records = helperRecords.read(sessionId);
    const ids = [...new Set(helperIds)].filter(id => {
      if (action === 'restore') return recordFor(records, id)?.archived;
      const row = chatHelperRow(sessionId, id, saved);
      return row && !busyHelper(row);
    });
    if (!ids.length && action === 'restore') return send(records);
    if (!ids.length) return error(res, 409, 'No helpers could be updated. A helper that is still running must finish or be stopped first.');
    return send(helperRecords.archive(sessionId, ids, action === 'archive'));
  }
  // A receipt means that the Harness took it.
  if (is('POST', '/api/chat/helper')) {
    const { sessionId, helperId, message, delivery } = await readBody(req);
    if (noHelper(sessionId, helperId)) return;
    if (recordFor(helperRecords.read(sessionId), helperId)?.archived &&
        !(agent.isRunning(sessionId) && busyHelper(agent.helperState(sessionId, helperId)))) {
      return error(res, 409, 'Restore this helper before sending it a message.');
    }
    const text = typeof message === 'string' ? message.trim().slice(0, 8000) : '';
    let receipt;
    try { receipt = await agent.messageHelper({ chatId: sessionId, helperId, text, delivery }); }
    catch (e) { return error(res, e.code === 'helper-idle' || e.code === 'helper-refused' ? 409 : 400, e.message); }
    try {
      return send({ ...receipt, message: helperRecords.message(sessionId, helperId, receipt, text) });
    } catch (err) {
      // The helper has the message: an error here would bring a second one.
      console.warn('[strata] Could not save helper message history:', err.code);
      return send({ ...receipt, historySaved: false });
    }
  }
  if (is('POST', '/api/chat/helper/stop')) {
    const body = await readBody(req);
    return answer(() => agent.stopHelper({ chatId: String(body.sessionId ?? ''), helperId: body.helperId }), byCode({ 'helper-gone': 409 }));
  }
  if (is('POST', '/api/chat/helper/window')) {
    const { sessionId, helperId, name } = await readBody(req);
    if (noHelper(sessionId, helperId)) return;
    return answer(() => appUi.openHelper(sessionId, helperId, String(name ?? '').slice(0, 80)), 502);
  }
  if (is('GET', '/api/chat/helper/state')) {
    const sessionId = param('sessionId') ?? '';
    const helperId = param('helperId') ?? '';
    if (noHelper(sessionId, helperId)) return;
    const recent = agent.helperState(sessionId, helperId);
    const active = agent.isRunning(sessionId);
    if (recent && active) return send({ agent: recent, active });
    return send({ agent: chatHelperRow(sessionId, helperId, await savedChat(sessionId)), active });
  }
  if (is('POST', '/api/chat/queue/cancel')) {
    const body = await readBody(req);
    return answer(() => agent.cancelQueued({ chatId: String(body.sessionId ?? ''), id: String(body.id ?? '') }), byCode({ 'queue-gone': 409 }));
  }
  if (is('GET', '/api/agent/tools')) return send(agentTools.view());
  if (is('PUT', '/api/agent/tools')) return answer(async () => { const set = agentTools.update(await readBody(req)); chatMcpToggles.setFeatureEnabled(set.perChatMcpToggles === true); void goals?.tick(); return set; });
  const chatMcpRoute = /^\/api\/chat\/([^/]+)\/mcp-tools$/.exec(path);
  if (chatMcpRoute && method === 'GET') {
    const chatId = decodeURIComponent(chatMcpRoute[1]);
    return answer(() => chatMcpToolsView(chatId, Number(url.searchParams.get('context') || 0)));
  }
  if (chatMcpRoute && method === 'PUT') {
    const chatId = decodeURIComponent(chatMcpRoute[1]);
    return answer(async () => {
      const b = await readBody(req);
      const sessionId = agent.sessionOf?.(chatId);
      if (Array.isArray(b.disabled)) chatMcpToggles.setChatDisabled(chatId, b.disabled, sessionId);
      else if (typeof b.server === 'string' && typeof b.enabled === 'boolean') chatMcpToggles.toggleServer(chatId, b.server, b.enabled, sessionId);
      else throw new Error('Specify server and enabled, or disabled list.');
      return await chatMcpToolsView(chatId, Number(b.context || 0));
    });
  }
  if (is('POST', '/api/agent/tools/custom')) return answer(async () => { const out = agentTools.addCustom(await readBody(req)); mcpToolsDiscovery.clear(); return out; });
  const customToolRoute = /^\/api\/agent\/tools\/custom\/([A-Za-z0-9_-]+)$/.exec(path);
  if (customToolRoute && method === 'PATCH') return answer(async () => { const out = agentTools.editCustom(customToolRoute[1], await readBody(req)); mcpToolsDiscovery.clear(); return out; });
  if (customToolRoute && method === 'DELETE') return answer(() => { const out = agentTools.removeCustom(customToolRoute[1]); mcpToolsDiscovery.clear(); return out; }, 400);
  if (is('GET', '/api/agent/pending')) {
    const params = url.searchParams;
    // Without a chat: every chat that waits for a yes, for the task board.
    if (!params.has('chatId')) return send({ chats: agent.pendingAll(), goals: goals?.missed() ?? [] });
    // `jobs`: the ends of the chat's background commands, null while one runs. One that is not named ended with an earlier run of the app: `lost`.
    const chatId = params.get('chatId') ?? '';
    return send({ pending: agent.pendingFor(chatId), ...agent.cardEnds(chatId) });
  }
  /* Yes or no to one call of one chat; an old or foreign id is refused. */
  if (is('POST', '/api/chat/approval')) {
    const b = await readBody(req);
    if (typeof b.sessionId !== 'string' || typeof b.toolId !== 'string' || !['approve', 'deny'].includes(b.decision)) return error(res, 400, 'sessionId, toolId and decision (approve or deny) are required');
    if (!b.approvalKey || typeof b.approvalKey !== 'string') return error(res, 409, 'Review the current request before answering.');
    if (b.decision === 'approve') {
      try {
        const cwd = agent.workingFolder?.(b.sessionId), goal = agent.goalFolder(b.sessionId, b.requestId);   // a goal stays in the folder in which it began
        if (goal ? b.expectedFolder && resolve(b.expectedFolder) !== resolve(goal) : (b.expectedFolder && resolve(b.expectedFolder) !== resolve(chatRoot(b.sessionId))) || (cwd && resolve(cwd) !== resolve(chatRoot(b.sessionId)))) return error(res, 409, 'This folder changed. Review the action again.');
      } catch (e) { return error(res, 409, e.message); }
    }
    return answer(() => agent.approve({ chatId: b.sessionId, requestId: b.requestId, callId: b.toolId, decision: b.decision, approvalKey: b.approvalKey, requestedAt: b.requestedAt, forGoals: b.forGoals === true, allowInChat: b.allowInChat === true }), byCode({ 'approval-gone': 409 }));
  }
  /* G-39 (#12470): Cancel an active MCP 2.0 Task (`tasks/cancel`). */
  if (is('POST', '/api/chat/mcp-task/cancel')) {
    const b = await readBody(req);
    if (typeof b.sessionId !== 'string' || (!b.taskId && !b.toolId)) return error(res, 400, 'sessionId and taskId or toolId are required');
    return answer(() => agent.cancelMcpTask({ chatId: b.sessionId, callId: b.toolId, taskId: b.taskId }));
  }
  /* The desktop shell's own choices (#3402, #3477): the port it asks for, the tray, and a desktop notification through the shell. */
  if (path === '/api/locale' && method === 'GET') return json(res, 200, systemLocale());
  if (path === '/api/shell' && method === 'GET') return json(res, 200, await shellState());
  if (is('POST', '/api/file-notices')) return send({ notices: takeFileNotices() });
  if (path === '/api/shell/tray' && method === 'POST') {
    const b = await readBody(req);
    const engineState = ['stopped', 'loading', 'running', 'error'].includes(b.engineState) ? b.engineState : 'stopped';
    const rawModel = typeof b.engineModel === 'string' ? b.engineModel.trim() : '';
    const engineModel = rawModel && !/[\\/]|\.\.|:\/\//.test(rawModel) ? rawModel.replace(/[\r\n\t\x00-\x1f]/g, '').slice(0, 48).trim() : '';
    const flags = typeof b.quit === 'string' ? { quit: b.quit.slice(0, 128) } : {
      latest: typeof b.latest === 'string' ? b.latest.slice(0, 200) : '',
      update: b.update === true ? '1' : '0', downloads: b.downloads === true ? '1' : '0',
      engine_state: engineState,
      engine_model: engineModel,
      can_load_last: b.canLoadLast === true ? '1' : '0',
      can_unload: b.canUnload === true ? '1' : '0',
    };
    const result = await appUi.tray(flags);
    if (result.action?.[0] === 'latest') {
      const entry = chatStore.summary(result.action[1]);
      if (!entry || entry.archived || entry.trashedAt || entry.workspace !== b.workspace || result.action[1] !== flags.latest)
        result.action = ['history', ''];
    }
    return json(res, 200, result);
  }
  if (path === '/api/shell/prefs' && method === 'POST') {
    const b = await readBody(req);
    const wantsAutoStart = Boolean(b && typeof b === 'object' && 'autoStart' in b);
    const prevPrefs = wantsAutoStart ? readShellPrefs() : null;
    if (wantsAutoStart) {
      // Route login autostart through the active shell bridge (including dynamically registered Linux AppImage window bridge)
      // and verify registration succeeded before persisting autoStart in shell-prefs.json (#12754).
      const want = b.autoStart === true;
      if (appUi.mode === 'window') {
        let reg;
        try { reg = await appUi.setAutoStart(want); }
        catch (e) { return error(res, 500, e?.message || 'Could not update the login startup setting.'); }
        if (reg?.available === false && shellNotifier) {
          try { reg = await shellNotifier.setAutoStart(want); }
          catch (e) { return error(res, 500, e?.message || 'Could not update the login startup setting.'); }
        }
        if (reg?.available === false) return error(res, 503, 'The desktop shell bridge is not ready yet. Try again in a moment.');
        if (reg && reg.updated === false) return error(res, 500, reg.error || 'Could not update the login startup setting.');
      } else if (shellNotifier) {
        try {
          const reg = await shellNotifier.setAutoStart(want);
          if (reg && reg.updated === false) return error(res, 500, reg.error || 'Could not update the login startup setting.');
        } catch (e) { return error(res, 500, e?.message || 'Could not update the login startup setting.'); }
      }
    }
    try { writeShellPrefs(b); } catch (e) {
      if (wantsAutoStart && prevPrefs && appUi.mode === 'window') void appUi.setAutoStart(prevPrefs.autoStart === true).catch(() => {});
      return error(res, 400, e.message);
    }
    return json(res, 200, await shellState());
  }
  if (is('POST', '/api/shell/notify')) {
    const b = await readBody(req);
    if (!shellNotifier || typeof b.title !== 'string') return send({ shown: false });
    try { return send(await shellNotifier.notify({ title: b.title, body: String(b.body ?? '') })); } catch { return send({ shown: false }); }
  }
  if (is('POST', '/api/shell/title')) {
    const b = await readBody(req);
    if (!shellNotifier || typeof b.title !== 'string') return send({ updated: false });
    try { return send(await shellNotifier.setTitle(b.title)); } catch { return send({ updated: false }); }
  }
  if (is('GET', '/api/shell/window')) return send(await appUi.windowState());
  if (is('POST', '/api/shell/window')) {
    const b = await readBody(req);
    const result = await appUi.windowAction(typeof b.action === 'string' ? b.action : '');
    return json(res, result.status ?? 200, result);
  }
  if (is('POST', '/api/shell/monitor-window')) return answer(() => appUi.openMonitorWindow(), 502);
  /* The mode holds from the next tool call on, goal and helpers included (setMode). */
  if (is('POST', '/api/chat/mode')) {
    const b = await readBody(req);
    if (typeof b.sessionId !== 'string' || !['manual', 'plan', 'bypass', 'chat'].includes(b.mode)) return error(res, 400, 'sessionId and mode (manual, plan or bypass) are required');
    try { return send(await agent.setMode(b.sessionId, b.mode, Number.isSafeInteger(b.n) ? b.n : undefined)); } catch (e) { return error(res, e.code === 'mode-unavailable' ? 409 : 502, e.message, e.pick); }
  }
  if (is('POST', '/api/chat/title')) {
    const b = await readBody(req);
    const prompt = String(b?.prompt ?? '').trim();
    if (!prompt) return error(res, 400, 'prompt is required');
    const messages = buildTitleMessages(prompt, String(b?.answer ?? '').trim());
    let instance = null;
    // A chat in the background can end after the model changed: its title is never asked of another one.
    if (b.boundProvider && !b.remoteModel && !b.nativeModelId) return send({ title: null });
    if (b.boundProvider ? !b.remoteModel && b.nativeModelId : native.hasLive() || b.nativeModelId) {
      try { instance = native.resolveInstance(b?.nativeModelId ?? native.state().defaultId); } catch { instance = null; }
      if (b.boundProvider && instance?.id !== b.nativeModelId) return send({ title: null });
    }
    if (instance && skipAutoTitle(instance)) return send({ title: null });   // one slot: the request would push out the chat the agent works in (title-policy.mjs)
    const signal = AbortSignal.timeout(10000);
    try {
      let said = null;
      if (instance) {
        const r = await fetch(`http://127.0.0.1:${instance.port}/v1/chat/completions`, {
          method: 'POST',
          headers: { 'content-type': 'application/json', authorization: `Bearer ${instance.key}` },
          signal,
          body: JSON.stringify({ model: instance.apiModelId, messages, temperature: 0.2, reasoning_effort: 'none', max_tokens: 24, stream: false }),
        });
        if (r.ok) said = (await r.json().catch(() => null))?.choices?.[0]?.message?.content ?? '';
      } else if (b?.remoteModel?.connectionId && b?.remoteModel?.modelId) {
        said = '';
        await modelProviders.stream({
          selection: b.remoteModel, message: messages[1].content, history: [], thinking: 'off', systemPrompt: messages[0].content, signal,
          onFrame: frame => { if (frame.type === 'delta' && typeof frame.text === 'string') said += frame.text; },
        });
      }
      return send({ title: said === null ? null : cleanGeneratedTitle(said) });
    } catch { return send({ title: null }); }
  }
  /* A page that has just loaded asks which turns run, and takes one over: what was said meanwhile, then the live frames. A turn that ended while it was away is sent
   *  once, whole. 404: there is nothing to take over. */
  if (is('GET', '/api/chat/active')) return send({ turns: agent.runningTurns(), modes: agent.chatModes(), woken: [...agent.wokenTurns(), ...(goals?.unseen() ?? [])] });   // the ends of goals last: words that wait go out behind them
  if (is('POST', '/api/chat/attach')) {
    const b = await readBody(req);
    if (typeof b.sessionId !== 'string' || !b.sessionId) return error(res, 400, 'sessionId is required');
    if (!validTurnId(b.requestId)) return error(res, 400, 'A request ID is required to reconnect.');
    const controller = new AbortController();
    const gone = () => { if (!res.writableEnded) controller.abort(); };
    res.on('close', gone);
    let started = false;
    const write = frame => {
      if (res.writableEnded || res.destroyed) return;
      if (!started) {
        started = true;
        const out = chatChannels.open(req, res, NDJSON);
        if (out !== res) { res.off('close', gone); res = out; res.on('close', gone); }   // the receipt closes the first one: that is not the page going away
        keepStreamAlive(res);
      }
      writeFrame(res, frame);
    };
    pageOf(write, () => res);
    const ended = goals?.replay(b.sessionId, b.requestId);   // a goal that is over: the journal has it, once
    if (ended) {      // words that waited behind it go out behind the last end
      const { released: messages, queue } = agent.takeQueue(b.sessionId, { release: !goals.unseen().some(x => x.chatId === b.sessionId) }); if (messages.length) ended.splice(-1, 0, { type: 'queued-release', messages, queue });
      ended.forEach(write); res.end(); return;
    }
    const attached = agent.attach({ chatId: b.sessionId, requestId: b.requestId, onFrame: write, signal: controller.signal });
    if (!attached) {
      // The old host may be gone. A checkpoint never starts a model, allows a tool or sends the prompt again. An end without "done" marks a partial answer.
      const frames = await chatRecovery.replay(b.sessionId, b.requestId, savedChat);
      if (!frames) return error(res, 404, 'There is no turn to take over.', { code: 'no-turn' });
      for (const frame of frames) write(frame);
      res.end();
      return;
    }
    await Promise.race([attached.ended, new Promise(r => controller.signal.addEventListener('abort', r, { once: true }))]);
    if (!res.writableEnded) res.end();
    return;
  }
  if (is('POST', '/api/chat/detach')) {
    const b = await readBody(req);
    return send({ detached: chatChannels.drop(req.headers[CHANNEL_HEADER], b.stream) });
  }
  /* Answers when the turn has really ended. */
  if (is('POST', '/api/chat/stop')) {
    const b = await readBody(req);
    if (typeof b.sessionId !== 'string') return error(res, 400, 'sessionId is required');
    if (b.requestId !== undefined && !validTurnId(b.requestId)) return error(res, 400, 'Invalid request ID.');
    const forkId = b.requestId === undefined && forkTs.byChat(b.sessionId), trialId = trialByChat.get(b.sessionId);
    if (forkId) return send({ stopped: await forkTs.stop(forkId), ended: 'time-skip' });
    if (trialId && b.requestId === undefined) return send({ stopped: await stopTrial(trialId), ended: 'time-skip' });
    return answer(() => agent.stop(b.sessionId, { requestId: b.requestId }), 502);
  }

  // --- chat stream
  if ((path === '/api/chat/stream' || path === '/api/plan/start-goal') && method === 'POST') {
    const body = await readBody(req,12*1024*1024);
    const modeN = Number.isSafeInteger(body.modeN) ? body.modeN : agent.modeNumber(body.sessionId);   // before any wait: what the person picks from now on is newer
    if (body.requestId !== undefined && !validTurnId(body.requestId)) return error(res, 400, 'Invalid request ID.');
    if (path === '/api/plan/start-goal') { body.message = '/plan start'; if (typeof body.planId !== 'string') return error(res, 400, 'planId is required'); }
    let images;try{const named=Array.isArray(body.imageIds)&&body.imageIds.length?uploads.dataUrls(typeof body.sessionId==='string'?body.sessionId:'',body.imageIds):[];images=validateChatImages([...(Array.isArray(body.images)?body.images:[]),...named]);}catch(e){return error(res,400,e.message);}
    if(images.length&&body.remoteModel){let own;try{own=modelProviders.resolve(body.remoteModel);}catch(e){return error(res,409,e.message);}const refused=await pictureRefusal(own.connection,own.model);if(refused)return error(res,409,refused);}
    else if(images.length){let selected;try{selected=localModel(body.nativeModelId);}catch(e){return error(res,409,e.message);}if(!selected.vision)return error(res,409,selected.visionReady===false?'Picture reading for this version comes later.':'This model was started without picture reading. Open Models, turn on Read pictures and load it again, or choose a model that reads pictures.');}
    // The Resume button has no words of its own.
    const message = body.goalAction === 'resume' ? '/goal resume' : String(body.message ?? '').trim();
    if (!message) return error(res, 400, 'message is required');
    const workspaceId = typeof body.workspaceId === 'string' ? body.workspaceId : null;
    if (body.sessionId && lifecycle.block(body.sessionId))
      return error(res, 409, 'Restore this conversation before sending.');
    if (body.sessionId && body.agent !== false && body.mode !== 'chat' && body.tools !== false) {
      try { chatRoot(body.sessionId, workspaceId); }
      catch (e) { return error(res, 409, e.message); }
    }

    res = chatChannels.open(req, res, NDJSON);
    keepStreamAlive(res);   // a quiet turn stays open
    const controller = untilLeft(res);

    /* A page that goes away only lets go of the turn: it runs on in the Harness. */
    const chatId = typeof body.sessionId === 'string' && body.sessionId ? body.sessionId : null;
    const chatOnlyMode = body.mode === 'chat';
    body.mode = chatModeOf(body.mode);
    const agentSkip = process.env.STRATA_AGENT === 'off' ? 'The agent is turned off (STRATA_AGENT=off).'
      : body.agent === false || body.tools === false || chatOnlyMode ? 'This chat runs without the agent.'
      : !chatId ? 'This request did not name a chat.'
      : !(body.remoteModel || native.hasLive()) ? 'The agent needs a loaded Strata model or an API model.'
      : agentWindowNoteFor(body);
    const capability = chatId && !agentSkip ? agent.status() : null;
    const refuse = why => res.end(JSON.stringify({ type: 'error', requestId: body.requestId, ...why }) + '\n');
    // "/plan start" must never reach a model as text.
    if ((path === '/api/plan/start-goal' || body.goalAction === 'resume') && (!capability || capability.state === 'unavailable')) {
      refuse({ message: agentSkip || 'The agent is unavailable. Check the agent settings and try again.' });
      return;
    }
    // Takes this id before anything is reset, taken or started. A page that loads again uses /attach.
    let admission;
    if (capability && capability.state !== 'unavailable') body.requestId ??= `req-${randomUUID()}`;
    if (chatId && body.requestId) {
      try {
        if (capability && capability.state !== 'unavailable') {
          admission = agent.reserveRequest(chatId, body.requestId, controller.signal, /^\/goal\s/i.test(message));
        } else if (agent.requestReceipt(chatId, body.requestId)) {
          refuse({ code: 'request-duplicate',
            message: 'This message was already submitted. Reopen this chat to check the result.' });
          return;
        }
      } catch (e) {
        const plain = ['file-held', 'request-storage', 'request-duplicate', 'turn-active', 'update-paused', 'chat-inactive', 'AGENT_SESSION_RECOVERY'].includes(e?.code)
          ? e : { code: 'request-storage', message: 'Could not verify this request. Check local storage before trying again.' };
        refuse({ code: plain.code, message: plain.message });
        return;
      }
    }
    const journal = chatRecovery.begin(chatId, body.requestId, () => {
      if (!res.writableEnded && !res.destroyed) res.write(JSON.stringify({
        type: 'notice', code: 'chat-checkpoint', message: 'Could not save reply progress. Keep this window open until the reply is saved.',
      }) + '\n');
    });
    // With the Harness the journal goes on without a page.
    if (!capability || capability.state === 'unavailable') {
      res.once('close', () => journal?.finish());
      // A reply without words is there for the names of its files, which only the agent reads. Some servers refuse an empty message.
      if (Array.isArray(body.history)) body.history = body.history.filter(m => m?.role !== 'assistant' || typeof m.content !== 'string' || m.content.trim());
    }
    const history = Array.isArray(body.history) ? body.history : [];
    if (chatId && capability) {
      if (capability.state !== 'unavailable') {
        const skipped = mcpSkippedNotices(capability.skippedServers);
        for (const notice of skipped) res.write(`${JSON.stringify({ type: 'notice', ...notice })}\n`);
        let turnFolder = null;
        try { turnFolder = chatRoot(chatId, workspaceId); } catch { /* the turn itself says that the folder is gone */ }
        const turnCtx = {
          sessionId: chatId,
          workspacePath: turnFolder,
          mode: typeof body.mode === 'string' ? body.mode : 'manual',
          history: Array.isArray(body.history) ? body.history : [],
          vision: !body.remoteModel && !!native.readyInstances().find(i => i.id === (body.nativeModelId ?? native.state().defaultId))?.vision,
        };
        activeVisualTurns.set(chatId, turnCtx);
        const clearTurnCtx = () => { if (activeVisualTurns.get(chatId) === turnCtx) activeVisualTurns.delete(chatId); };
        let detachedEnded = null;
        try {
          const result = await runAgentTurn({ res, controller, chatId, body, message, workspaceId, images, journal, admission, modeN });
          if (result?.detached && result.ended) detachedEnded = result.ended;
        } finally {
          admission?.finishCommand('interrupted');
          if (detachedEnded) void detachedEnded.finally(clearTurnCtx);
          else clearTurnCtx();
          setTimeout(() => void goals?.tick(chatId), 300).unref();
        }
        res.end();
        return;
      }
      // Always notify when the Agent Harness is unavailable — even if the standalone visual browser
      // handles a web prompt — so shell/hardware turns never appear silently bypassed (#12731).
      res.write(`${JSON.stringify({ type: 'notice', code: 'agent-unavailable', message: `${capability.reason}`, ...(capability.detail ? { details: capability.detail } : {}) })}\n`);
      let priorArtifactHtml = null;
      try { priorArtifactHtml = ((await savedChat(chatId))?.messages ?? []).flatMap(m => m?.artifacts ?? []).findLast(a => a?.kind === 'website' && typeof a.content === 'string' && a.content.trim())?.content ?? null; } catch { /* none */ }
      const wantsVisual = visualBrowser.available().found && shouldUseVisualBrowser({
        message, history,
        hasActiveBrowser: !!visualBrowser.getState(chatId)?.active || !!priorArtifactHtml,
        explicit: body.visualBrowser === true,
      });
      if (wantsVisual) {
        const turnCwd = chatRoot(chatId, workspaceId);
        let endpoint = null, servingEntry;
        const turnStarted = Date.now();
        const turnCancel = new AbortController();
        const turnSignal = AbortSignal.any([controller.signal, turnCancel.signal]);
        if (body.remoteModel) {
          try {
            const resolved = modelProviders.resolve(body.remoteModel);
            if (resolved.connection.protocol === 'openai-chat') {
              if (resolved.model.contextMax == null) await visionProbe.check(resolved.connection, resolved.model.id);
              endpoint = {
                baseUrl: resolved.connection.baseUrl, apiKey: resolved.connection.apiKey || '', modelId: resolved.model.id, label: resolved.model.name || resolved.model.id,
                contextMax: effectiveContext(resolved.model, visionProbe.knownContext(resolved.connection, resolved.model.id)) ?? ASSUMED_API_CONTEXT,
                vision: resolved.model.vision !== false, remoteModel: true,
              };
              servingEntry = serving.open({ client: 'Strata chat', endpoint: '/chat/completions', model: `${resolved.connection.name} · ${resolved.model.name}`, cancel: () => turnCancel.abort() });
            }
          } catch { endpoint = null; }
        } else if (native.hasLive() || body.nativeModelId) {
          try {
            const instance = localModel(body.nativeModelId);
            const level = String(body.thinking ?? (isGlimmerInstance(instance) ? 'xhigh' : isLing32Instance(instance) ? 'off' : 'high'));
            const tBudget = Number.isInteger(body.thinkingBudget) && body.thinkingBudget > 0 ? Math.min(body.thinkingBudget, 262144) : 0;
            endpoint = {
              assertCurrent: () => {
                if (native.resolveInstance(instance.id) !== instance) throw new Error('The model server changed. Reload this model.');
              },
              baseUrl: `http://127.0.0.1:${instance.port}/v1`, apiKey: instance.key, modelId: instance.apiModelId, label: instance.label,
              contextMax: instance.metrics?.engine?.max_context ?? instance.context ?? 32768,
              vision: !!instance.vision, remoteModel: false,
              extra: { reasoning_effort: effortWord(instance, level), ...(tBudget > 0 && level.toLowerCase() !== 'off' ? { reasoning_budget_tokens: tBudget } : {}) },
            };
            servingEntry = serving.open({ client: 'Strata chat', endpoint: '/chat/completions', model: instance.apiModelId, instanceId: instance.id, gpuIds: instance.gpus.map(String), cancel: () => turnCancel.abort() });
          } catch { endpoint = null; }
        }
        if (endpoint) {
          const { id } = servingEntry, tell = frame => { if (!res.writableEnded && !res.destroyed) res.write(`${JSON.stringify({ ...frame, requestId: id })}\n`); };
          serving.mark(id, { state: 'generating' });
          const applied = selectSkills(skillState, message, workspaceId);
          const standaloneTurnCtx = {
            sessionId: chatId,
            workspacePath: turnCwd,
            mode: typeof body.mode === 'string' ? body.mode : 'manual',
            history: Array.isArray(body.history) ? body.history : [],
            vision: !!endpoint.vision,
          };
          activeVisualTurns.set(chatId, standaloneTurnCtx);
          try {
            const out = await runVisualBrowserTurn({
              visualBrowser,
              sessionId: chatId,
              message: withSkills(skillState, message, workspaceId),
              history: historyWithSkills(skillState, history, workspaceId),
              savedHtml: priorArtifactHtml,
              images,
              systemPrompt: [SYSTEM_PROMPT, userRules.promptBlock()].filter(Boolean).join('\n\n'),
              workspacePath: turnCwd,
              mode: body.mode,
              endpoint,
              skills: applied.map(s => s.name),
              signal: turnSignal,
              onFrame: frame => { journal?.frame({ ...frame, requestId: id }); tell(frame); },
            });
            serving.mark(id, { tokensIn: out.tokensIn, tokensOut: out.tokensOut, tps: out.tps, promptTps: out.promptTps, usageSource: 'reported' });
            serving.finish(id, { tokensOut: out.tokensOut, durationMs: Date.now() - turnStarted });
          } catch (err) {
            const msg = turnSignal.aborted ? 'Request cancelled. Partial output is preserved.' : (err?.message ?? 'Browser turn failed.');
            serving.finish(id, { durationMs: Date.now() - turnStarted, error: msg });
            if (!turnSignal.aborted) tell({ type: 'error', message: msg });
          } finally {
            if (activeVisualTurns.get(chatId) === standaloneTurnCtx) activeVisualTurns.delete(chatId);
          }
          res.end();
          return;
        }
      }
    } else if (agentSkip && chatId && body.agent !== false && body.tools !== false && !chatOnlyMode && process.env.STRATA_AGENT !== 'off') {
      res.write(`${JSON.stringify({ type: 'notice', code: 'agent-skipped', message: agentSkip })}\n`);
    }

    const plain = withPlainStatus(frame => { journal?.frame(frame); if (!res.writableEnded && !res.destroyed) res.write(`${JSON.stringify(frame)}\n`); });
    res.on('close', () => plain.dispose());
    await runTurn({
      message, history, onFrame: plain, clientRequestId: body.requestId, signal: controller.signal, client: 'Strata chat', workspaceId,
      sessionId: typeof body.sessionId === 'string' ? body.sessionId : null,
      remoteModel: body.remoteModel ?? null,
      nativeModelId:body.nativeModelId,
      images,useTools:body.useTools===true,thinking:body.thinking??'high',thinkingBudget:Number.isInteger(body.thinkingBudget)&&body.thinkingBudget>0?Math.min(body.thinkingBudget,262144):0,
    });
    res.end();
    return;
  }

  return error(res, 404, `No route for ${method} ${path}`);
}

/* --- OpenAI-compatible API */

const V1_FOREIGN_PAGE = 'Other websites can\'t use this API while no API key is set. Set an API key in Serving to allow it.';
/** `via`: 'app' (this port), 'share' (LAN) or 'tunnel'. MCP tools only on 'app'. */
async function openai(req, res, path, method, via) {
  if (!serving.authorized(req)) return error(res, 401, 'Invalid API key');
  // Without a key a page of another site may not use the model.
  if (serving.v1OriginRefused(req, via)) return error(res, 403, V1_FOREIGN_PAGE);
  try {
    if (committingUpdate && method !== 'GET') return error(res, 503, 'Strata is applying an update.');
    if (method !== 'GET') activeWrites++;
    try { return await routeInference(req, res, path, method, via); }
    finally { if (method !== 'GET') activeWrites--; }
  } catch (err) {
    const tooLarge = err instanceof BodyTooLargeError;
    if (!tooLarge && !(err instanceof InvalidJsonError)) throw err;
    if (res.headersSent) return res.end();
    const status = tooLarge ? 413 : 400;
    const limitMib = tooLarge ? Math.round((err.limit / (1024 * 1024)) * 10) / 10 : 0;
    const message = tooLarge ? `Request body too large (limit: ${limitMib} MiB)` : 'Invalid JSON in request body';
    if (path === '/v1/messages') {
      return json(res, status, { type: 'error', error: { type: tooLarge ? 'request_too_large' : 'invalid_request_error', message } });
    }
    return json(res, status, { error: { type: 'invalid_request_error', message, param: null, code: tooLarge ? 'request_too_large' : 'invalid_json' } });
  }
}

async function routeInference(req, res, path, method, via) {
  const maxBody = inferenceBodyLimit();
  const lazyList = typeof native.lazyModels === 'function' ? native.lazyModels() : [];
  const servingSnap = serving.state();
  const hotSwitchOn = servingSnap.hotSwitchModels === true;
  const hotSwitchFn = hotSwitchOn
    ? (asked, signal) => hotSwitcher.switchTo(asked, { signal, timeoutMs: servingSnap.hotSwitchTimeoutMs })
    : null;
  if(native.state().instances.length){
    if(path==='/v1/models'&&method==='GET'&&(lazyList.length||hotSwitchOn)){
      const liveRows=nativeModelEntries(native.readyInstances());
      const seenIds=new Set(liveRows.map(r=>r.id));
      const extraLazy=lazyList.length?lazyModelEntries(lazyList,seenIds):[];
      for(const r of extraLazy)seenIds.add(r.id);
      const extraInstalled=hotSwitchOn?installedModelEntries(readyInstalledModels(native),seenIds):[];
      return json(res,200,{object:'list',data:[...liveRows,...extraLazy,...extraInstalled]});
    }
    if(path==='/v1/models'&&method==='GET')return json(res,200,{object:'list',data:nativeModelEntries(native.readyInstances())});
    if(method==='POST'&&['/v1/chat/completions','/v1/messages','/v1/responses'].includes(path)){if(store.get().serving?.pauseServing)return error(res,503,'New API requests are paused.');if(path==='/v1/responses'&&!native.state().capabilities.responses)return error(res,501,'Update the native Strata installation to use the Responses API.');if(hotSwitchFn)return nativeGateway({req,res,path,body:await readBody(req,maxBody),control:native,serving,mcpAllowed:model=>serving.mcpToolsAllowed(req,via,model),hotSwitch:hotSwitchFn});return nativeGateway({req,res,path,body:await readBody(req,maxBody),control:native,serving,mcpAllowed:model=>serving.mcpToolsAllowed(req,via,model)});}
  } else if (hotSwitchOn || lazyList.length) {
    const installedList = hotSwitchOn ? readyInstalledModels(native) : [];
    // #12568 (lazy_load) & G-37 (opt-in hot-switch): expose unloaded installed models on /v1/models and load on demand.
    if (path === '/v1/models' && method === 'GET') {
      const lazyRows = lazyModelEntries(lazyList);
      const seenIds = new Set(lazyRows.map(r => r.id));
      const installedRows = hotSwitchOn ? installedModelEntries(installedList, seenIds) : [];
      return json(res, 200, { object: 'list', data: [...lazyRows, ...installedRows] });
    }
    if (method === 'POST' && ['/v1/chat/completions', '/v1/messages', '/v1/responses'].includes(path)) {
      if (store.get().serving?.pauseServing) return error(res, 503, 'New API requests are paused.');
      const body = await readBody(req, maxBody);
      if (hotSwitchFn && body?.model) {
        try {
          await hotSwitchFn(body.model, undefined);
        } catch (switchErr) {
          const status = Number.isInteger(switchErr?.status) && switchErr.status >= 400 && switchErr.status < 600 ? switchErr.status : 503;
          return json(res, status, { error: { message: String(switchErr?.message ?? switchErr), type: 'server_error', param: 'model', code: switchErr?.code ?? 'model_switch_failed' } });
        }
      }
      if (!native.state().instances.length && lazyList.length && typeof native.ensureLazyLoaded === 'function') {
        await native.ensureLazyLoaded(body?.model);
      }
      if (native.state().instances.length) {
        if (path === '/v1/responses' && !native.state().capabilities.responses) return error(res, 501, 'Update the native Strata installation to use the Responses API.');
        return nativeGateway({ req, res, path, body, control: native, serving, mcpAllowed: model => serving.mcpToolsAllowed(req, via, model), hotSwitch: hotSwitchFn });
      }
      if (hotSwitchOn && body?.model) {
        return json(res, 404, { error: { message: `The model "${String(body.model).slice(0, 80)}" is not installed on this computer.`, type: 'invalid_request_error', param: 'model', code: 'model_not_found' } });
      }
    }
  }
  if(path==='/v1/responses'&&method==='POST')return error(res,503,'Load a native Strata model to use the Responses API.');

  if (path === '/v1/models' && method === 'GET') {
    const runtime=runtimeState();
    return json(res,200,{object:'list',data:runtime.instances.map(i=>({id:i.apiModelId,object:'model',created:Math.floor(new Date(i.loadedAt).getTime()/1000),owned_by:'strata',meta:{label:i.family,context:i.memory.context,instanceId:i.id,gpuIds:i.gpuIds,mode:runtime.mode}}))});
  }

  if ((path === '/v1/chat/completions' || path === '/v1/messages') && method === 'POST') {
    if (store.get().serving?.pauseServing) return error(res, 503, 'New API requests are paused. Resume them in Serving.');
    const body = await readBody(req, maxBody);
    const client = clientName(req);
    const anthropic = path === '/v1/messages';
    // Without it a skill of one project does not fire.
    const workspaceId = typeof body.workspaceId === 'string' ? body.workspaceId : null;

    const messages = anthropic
      ? [
          ...(body.system ? [{ role: 'system', content: body.system }] : []),
          ...(body.messages ?? []),
        ]
      : (body.messages ?? []);
    const last = [...messages].reverse().find((m) => m.role === 'user');
    const text =
      typeof last?.content === 'string'
        ? last.content
        : Array.isArray(last?.content)
          ? last.content.map((c) => c.text ?? '').join(' ')
          : '';

    if (!text) return error(res, 400, 'No user message found');

    runtimeState();
    let loaded;
    try{loaded=runtimeModels.resolve(body.model);}
    catch(err){return error(res,409,err.message);}
    loaded={...loaded,id:loaded.apiModelId};

    const id = uid('chatcmpl');
    const created = Math.floor(Date.now() / 1000);
    const wantsStream = body.stream === true;
    const controller = untilLeft(res);

    if (!wantsStream) {
      let out = '';
      let usage = { tokensIn: null, tokensOut: null };
      const result = await runTurn({
        message: text,
        runtimeModelId:loaded.apiModelId,
        history: messages.slice(0, -1),
        onFrame: (frame) => {
          if (frame.type === 'delta') out += frame.text;
          if (frame.type === 'done') usage = { tokensIn: frame.tokensIn, tokensOut: frame.tokensOut };
        },
        client,
        workspaceId,
        signal: controller.signal,
      });
      if (result?.error) return error(res, 500, result.error);
      return anthropic
        ? json(res, 200, {
            id,
            type: 'message',
            role: 'assistant',
            model: loaded.id,
            content: [{ type: 'text', text: out }],
            usage: { input_tokens: usage.tokensIn, output_tokens: usage.tokensOut },
          })
        : json(res, 200, {
            id,
            object: 'chat.completion',
            created,
            model: loaded.id,
            choices: [{ index: 0, message: { role: 'assistant', content: out }, finish_reason: 'stop' }],
            usage: { prompt_tokens: usage.tokensIn, completion_tokens: usage.tokensOut, total_tokens: Number.isFinite(usage.tokensIn) && Number.isFinite(usage.tokensOut) ? usage.tokensIn + usage.tokensOut : null },
          });
    }

    res.writeHead(200, {
      'content-type': 'text/event-stream; charset=utf-8',
      'cache-control': 'no-cache, no-transform',
      connection: 'keep-alive',
    });
    const write = payload => res.write(`data: ${JSON.stringify(payload)}\n\n`), event = (type, more) => res.write(`event: ${type}\ndata: ${JSON.stringify({ type, ...more })}\n\n`);
    const chunk = (delta, finish_reason = null, more) => write({ id, object: 'chat.completion.chunk', created, model: loaded.id, choices: [{ index: 0, delta, finish_reason }], ...more });

    if (anthropic) event('message_start', { message: { id, role: 'assistant', model: loaded.id } });
    else chunk({ role: 'assistant' });

    await runTurn({
      message: text,
      runtimeModelId:loaded.apiModelId,
      history: messages.slice(0, -1),
      workspaceId,
      onFrame: (frame) => {
        if (frame.type === 'delta') {
          if (anthropic) event('content_block_delta', { index: 0, delta: { type: 'text_delta', text: frame.text } });
          else chunk({ content: frame.text });
        }
        if (frame.type === 'done' && !anthropic) {
          chunk({}, 'stop', { usage: { prompt_tokens: frame.tokensIn, completion_tokens: frame.tokensOut } });
        }
        if (frame.type === 'error') {
          if (anthropic) event('error', { error: { type: 'api_error', message: frame.message } });
          else write({ error: { message: frame.message, type: 'server_error' } });
        }
      },
      signal: controller.signal,
      client,
    });

    if (anthropic) event('message_stop');
    else res.write('data: [DONE]\n\n');
    res.end();
    return undefined;
  }

  return error(res, 404, `No route for ${method} ${path}`);
}

/* --- static */

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.webmanifest': 'application/manifest+json; charset=utf-8',
  '.svg': 'image/svg+xml',
  '.woff2': 'font/woff2',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.webp': 'image/webp',
  '.gif': 'image/gif',
  '.mp4': 'video/mp4',
  '.webm': 'video/webm',
  '.ico': 'image/x-icon',
  '.map': 'application/json; charset=utf-8',
  '.pdf': 'application/pdf',
  '.md': 'text/markdown; charset=utf-8',
};

async function staticFile(req, res, path) {
  if (!existsSync(DIST)) {
    res.writeHead(200, { 'content-type': 'text/html; charset=utf-8' });
    res.end(
      `<!doctype html><meta charset="utf-8"><title>Strata</title>
       <body style="font:16px/1.6 -apple-system,system-ui;background:#0e1113;color:#eef1f3;padding:48px">
       <h1 style="margin:0 0 8px">Strata host is running</h1>
       <p style="color:#8e979f">No built web app found at <code>${DIST}</code>.</p>
       <p>For development run <code>npm run dev</code> (Vite on :5199 proxies /api here).<br>
       For a single port run <code>npm run build:web &amp;&amp; npm run serve</code>.</p>
       <p style="color:#8e979f">API: <a style="color:#4ade80" href="/api/health">/api/health</a> ·
       <a style="color:#4ade80" href="/api/hardware">/api/hardware</a> ·
       <a style="color:#4ade80" href="/v1/models">/v1/models</a></p></body>`,
    );
    return;
  }

  const safe = normalize(path).replace(/^(\.\.[/\\])+/, '');
  let file = join(DIST, safe);
  if (!file.startsWith(DIST)) return error(res, 403, 'Forbidden');

  if (!existsSync(file) || statSync(file).isDirectory()) {
    if (extname(path)) return error(res, 404, 'Asset not found');
    const index = join(DIST, 'index.html');
    if (!existsSync(index)) return error(res, 404, 'Not found');
    file = index;
  }

  if (basename(file) === 'index.html') {
    // The token goes only to the host's own page, and no other site may put it into a frame.
    const html = readFileSync(file, 'utf8');
    const body = Buffer.from(guard.closed() ? '<!doctype html><meta http-equiv="refresh" content="1">' : guard.mayHaveToken(req) ? guard.inject(html) : html, 'utf8');
    res.writeHead(200, { 'content-type': 'text/html; charset=utf-8', 'cache-control': 'no-store', 'content-length': body.length, 'x-frame-options': 'SAMEORIGIN', 'content-security-policy': "frame-ancestors 'self'" });
    res.end(req.method === 'HEAD' ? undefined : body);
    return;
  }
  const type = MIME[extname(file)] ?? 'application/octet-stream';
  const size=statSync(file).size;
  const headers={'content-type':type,'cache-control':file.endsWith('index.html')?'no-store':'public, max-age=3600','accept-ranges':'bytes'};
  if(req.headers.range) {
    const match=/^bytes=(\d*)-(\d*)$/.exec(req.headers.range);
    const start=match?.[1]?Number(match[1]):match?.[2]?Math.max(0,size-Number(match[2])):NaN;
    const end=match?.[1]&&match[2]?Math.min(size-1,Number(match[2])):size-1;
    if(!Number.isSafeInteger(start)||!Number.isSafeInteger(end)||start>end||start<0||start>=size){res.writeHead(416,{'content-range':`bytes */${size}`});res.end();return;}
    res.writeHead(206,{...headers,'content-range':`bytes ${start}-${end}/${size}`,'content-length':end-start+1});
    if(req.method==='HEAD')res.end();else pipeline(createReadStream(file,{start,end}),res).catch(()=>res.destroy());
    return;
  }
  res.writeHead(200,{...headers,'content-length':size});
  if(req.method==='HEAD')res.end();else pipeline(createReadStream(file),res).catch(()=>res.destroy());
}

/* --- start */

startup.finish(serveRequest, () => {
  void chatRecovery.prune(chatStore);
  if (goals) lifecycle.runEnded();   // sessions of goals that nothing knows any more
  goals?.start(Number(process.env.STRATA_GOALS_START_MS ?? 60_000));   // goals that were running go on
  if (process.send) process.send({ type: 'strata-ready', port: PORT });
  // Engines that a crash left behind, after a look at PID, start time and command line.
  if (control && process.env.STRATA_PACKAGED === '1') control.cleanup().catch(() => {});
  // Sharing stays on after a restart.
  if (serving.sharingWasOn()) localShare.start().catch(error => console.error(`[strata] sharing was not brought back: ${error.message}`));
  // The first read of this PC takes seconds: it begins while the window opens. It only reads.
  if (control && process.env.STRATA_PACKAGED === '1') Promise.resolve(native.refresh(false)).catch(() => { /* the page's own read tells the person */ });
  if (process.env.STRATA_PACKAGED !== '1' && (native.hasPendingResume?.() || (control && native.autoLoad().enabled))) Promise.resolve(native.refresh(false)).catch(() => {});
});

const CHAT_DRAIN_MS = Math.min(15000, Math.max(500, Number(process.env.STRATA_SHUTDOWN_CHAT_DRAIN_MS) || 5000));
let stopping=false;
const shutdown = async () => {
  if(stopping)return;stopping=true;
  clearInterval(housekeepingTimer);
  clearInterval(taskTimer);tasks.close();
  const timeout=setTimeout(()=>process.exit(0),control?45000:10000);timeout.unref();   // stopping an engine takes 15 s and more; the shell waits longer
  await goals?.home();goals?.close();
  server.close();
  // Chats go to the disk before anything is torn down.
  await drainChatStore(chatStore, { inFlight: inFlightChatSaves, timeoutMs: CHAT_DRAIN_MS });
  server.closeAllConnections?.();
  await engineLibrary.close();
  catalogDownloads?.close();
  await Promise.allSettled([localShare.stop(),cloudflare.stop(),native.close(),agent.closeRuntime(true),visualBrowser.close()]);
  await lifecycle.close();
  await agent.close();
  try { rulesBack(store.DATA_DIR); } catch (e) { console.error(`[strata] the rules have no copy for 0.2.1: ${e.message}`); }
  cognitiveMemoryStore.close();
  await workspaceIndexManager.close();
  await chatRecovery.drain();
  await drainChatStore(chatStore, { timeoutMs: 1000 });
  await chatStore.close();
  process.exit(0);
};
// Ctrl+C, kill, the terminal closing, Ctrl+Break.
for (const signal of ['SIGINT', 'SIGTERM', 'SIGHUP', 'SIGBREAK']) { try { process.on(signal, shutdown); } catch { /* not on this platform */ } }
// When the shell is gone, stop what this app started and leave. POSIX gives us a new parent; Windows keeps the old ppid, so it is probed.
if (process.env.STRATA_EXIT_WITH_PARENT === '1') {
  const parent = process.ppid;
  const gone = () => {
    if (process.ppid !== parent) return true;
    try { process.kill(parent, 0); return false; } catch (e) { return e.code === 'ESRCH'; }
  };
  setInterval(() => { if (gone()) void shutdown(); }, 1000).unref();
}
// The same without guessing from a pid (it can be given to another program): the shell holds the write end of our stdin, and the system closes it when the shell ends in any way.
if (process.env.STRATA_EXIT_WITH_STDIN === '1') {
  const lost = () => void shutdown();
  process.stdin.on('end', lost);
  process.stdin.on('close', lost);
  process.stdin.on('error', lost);
  process.stdin.resume();
}

export { server, VARIANTS };

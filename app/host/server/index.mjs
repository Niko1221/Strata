#!/usr/bin/env node
import './safe-rm.mjs';          // rmSync of this Node does nothing on a path like C:\Users\Jörg
import './sandbox-start.mjs';    // first: a start with a relocated profile (a sandbox) takes every folder from there or does not start
import { engineProgressMark } from './agent/engine-progress.mjs';
import { helperLimitMin } from './agent/children.mjs';
import './system-ca.mjs';        // #3722: the operating system's certificates, before any HTTPS request
import { createCloudflare } from './cloudflare.mjs';
import { createConnectorInstaller } from './cloudflared-install.mjs';
import { findRunningConnector } from './cloudflared-find.mjs';
import { openArtifact, sweepIncomingEngines, sweepPreviews } from './artifacts.mjs';
import { saveSnapshot } from './snapshot.mjs';
import { resolvePython, shellPrefix } from './python-resolver.mjs';
import { chooseFolder, chooserUnavailable, typedFolder } from './folder-dialog.mjs';
import { createLocalShare } from './local-share.mjs';
import { workspaceBases } from './model-directory-default.mjs';
import { createTaskService, nextRun, validateTask } from './tasks.mjs';
import { createAgentTaskRunner } from './agent/task-run.mjs';
import { migrateSetup } from './setup.mjs';
import { skillEdit } from './skill-edits.mjs';
import { SKILLS_REMOVED, archiveSkillFolder, folderSkill, materializeSkills, safeWorkspaceDirName, skillSlug, syncScopedSkills, writeCreatedSkill } from './skill-files.mjs';
import { resolveTurnContext } from './turn-context.mjs';
import { skillImports } from './skill-import.mjs';
import { systemFonts } from './fonts.mjs';
import { tuningDir } from './platform-paths.mjs';
import { chatLifecycle } from './agent/chat-lifecycle.mjs';
import { createAgentBridge, plainTurnFailure } from './agent/agent-bridge.mjs';
import { contextOptimizerSettings, probeContextOptimizer, savedContextOptimizer } from './agent/context-optimizer.mjs';
import { agentWindowVerdict, agentWindowNote } from './agent/agent-window.mjs';
import { skipAutoTitle } from './title-policy.mjs';
import { ASSUMED_API_CONTEXT, connectionReasoningEfforts, mcpSkippedNotices, setCompactionChoice, compactionNumber, thresholdRatio, headroomFraction, compactionThreshold, localOutputBudget, DEFAULT_THRESHOLD_RATIO, DEFAULT_HEADROOM_FRACTION } from './agent/profile.mjs';
import { createAgentTools } from './agent/tools-settings.mjs';
import { withPlainStatus } from './agent/status.mjs';
import { findBrowser, findPlaywrightMcp } from './agent/browser-probe.mjs';
import { createVisualBrowserManager } from './visual-browser.mjs';
import { executeVisualBrowserTool, shouldUseVisualBrowser } from './visual-browser-tools.mjs';
import { runVisualBrowserTurn } from './visual-agent-loop.mjs';
import { agentHistory } from './agent/handoff.mjs';
import { createCognitiveMemoryStore, memoryToolResult } from './cognitive-memory.mjs';
import { projectSearch } from './project-search.mjs';
import { buildTitleMessages, cleanGeneratedTitle } from './chat-title.mjs';
import { hy41EffortWord } from './hy4.mjs';
/**
 * Strata engine host.
 *
 *   node server/index.mjs                 # API only (use with `npm run dev`)
 *   node server/index.mjs --dist dist     # API + the built web app on one port
 *
 * Owns hardware detection, the model library, engine tuning, the serving log,
 * live metrics and the local inference API. No runtime dependencies.
 */
import http from 'node:http';
import { homedir } from 'node:os';
import { statfsSync, lstatSync, createReadStream, createWriteStream, existsSync, mkdirSync, readFileSync, readdirSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { pipeline } from 'node:stream/promises';
import { spawn } from 'node:child_process';
import { execFile } from 'node:child_process';
import { promisify } from 'node:util';
import { basename, dirname, extname, isAbsolute, join, normalize, relative, resolve, sep } from 'node:path';
import { fileURLToPath } from 'node:url';

import * as hardware from './hardware.mjs';
import * as models from './models.mjs';
import * as engine from './engine.mjs';
import * as monitor from './monitor.mjs';
import * as serving from './serving.mjs';
import { createRequestGuard } from './request-guard.mjs';
import * as store from './store.mjs';
import { createChatRecovery } from './chat-recovery.mjs';
import { libraryStartup } from './chat-startup.mjs';
import { openChatStore } from './chat-library.mjs';
import { drainChatStore, storeFailure, validChatId } from './chat-store.mjs';
import { busyHelper, createHelperRecords, recordFor, validHelperId } from './chat-helper-records.mjs';
import { makePrivateDir } from './private-file.mjs';
import * as supervisor from './supervisor.mjs';
import { detectBackend, currentBackend, streamChat, inferenceLine } from './inference.mjs';
import { CONTEXT_TOKENS, VARIANTS, localModels, variant } from './catalog.mjs';
import { browseLocalModels, inspectLocalModel } from './local-models.mjs';
import { keepStreamAlive } from './stream-beat.mjs';
import { BodyTooLargeError, EventHub, InvalidJsonError, badRequest, error, inferenceBodyLimit, json, readBody, readRaw, requestUrl, sameSecret, uid } from './util.mjs';
import { createUploads } from './chat-uploads.mjs';
import { createNativeDrops } from './native-drop.mjs';
import { createVisionProbe, effectiveContext, effectiveVision, readsPicturesByDefault } from './vision-probe.mjs';
import { RequestQueue } from './request-queue.mjs';
import { selectSkills, withSkills, historyWithSkills } from './skill-selection.mjs';
import { createModelProviders } from './model-providers.mjs';
import { createForkTimeskip } from './timeskip-fork.mjs';
import { prepareOversized } from './oversize.mjs';
import { createChatFolders, openFile, resolveChatFile, previewFile, rawFile, fileResponseHeaders, createAttachments, stagedPdfs, withAttachments } from './chat-files.mjs';
import { createUserRules, rulesFile } from './user-rules.mjs';
import { createLlmProxy, samplingFromExpert } from './agent/llm-shape.mjs';
import { isLing32Instance, ling32EffortWord } from './ling32.mjs';
import { isQwen4Instance, qwen4EffortWord } from './qwen4.mjs';
import { isGlimmerInstance, glimmerEffortWord } from './glimmer.mjs';
import { isDsv41Instance, dsv41EffortWord } from './dsv41.mjs';
import { isNemochonkInstance, nemochonkEffortWord } from './nemochonk.mjs';
import { checkUpdates, checkComponentUpdates, engineFirstRun } from './updates.mjs';
import { plainNoModel } from './no-model-text.mjs';
import { createAppUi } from './app-ui.mjs';
import { appVersionFrom, appVersionToShow } from './app-version.mjs';
import { createImageModels } from './image-models.mjs';
import { createRuntimeModels } from './runtime-models.mjs';
import { createNativeControl } from './native-control.mjs';
import { createUpdateReview, updateBusy } from './update-review.mjs';
import { createDownloads } from './downloads.mjs';
import { nativeUnloadPlan, sameInstances, instancesChanged } from './storage-check.mjs';
import { installBundledEngine, cleanupAfterInstall } from './bundled-engine.mjs';
import { systemLocale } from './region.mjs';
import { createShellNotifier, DEFAULT_PORT, parsePortNotice, readShellPrefs, writeShellPrefs } from './shell-prefs.mjs';
import { findControl, createControl, componentsDirectory } from './control-runtime.mjs';
import { createEngineLibrary } from './engine-library.mjs';
import { forbidden as acquisitionForbidden } from './acquisition.mjs';
import { randomBytes, randomUUID, timingSafeEqual } from 'node:crypto';
import { nativeGateway } from './native-gateway.mjs';
import { nativeModelEntries } from './native-models.mjs';
import { proxyCompletion } from './inference.mjs';
import { apiPath } from './api-paths.mjs';
import { appHostAnswers, findFreePort, listenProblem } from './ports.mjs';
import { validateChatImages } from './chat-images.mjs';
import { createTimeSkip, measureFolder, timeskipRevisionMessage, imageTypeOf, forgetTrial } from './timeskip.mjs';

const HERE = fileURLToPath(new URL('.', import.meta.url));
const ROOT = resolve(HERE, '..');
const argv = process.argv.slice(2);
const distFlag = argv.indexOf('--dist');
// `STRATA_DIST` exists for carriers that load this module directly rather than starting it as its
// own process (the Electron app does that). Such a carrier cannot rely on `--dist`: when the host
// runs as the Electron main process, `process.argv` is Chromium's switch list and the host's own
// flags are not reliably present. An explicit environment variable is unambiguous, and the CLI
// `--dist` form keeps working unchanged.
const DIST = process.env.STRATA_DIST
  ? resolve(process.env.STRATA_DIST)
  : distFlag >= 0
    ? resolve(argv[distFlag + 1] ?? join(ROOT, 'dist'))
    : join(ROOT, 'dist');
const PORT = Number(process.env.STRATA_PORT ?? 8791);
const HOST = process.env.STRATA_BIND ?? '127.0.0.1';
/* The folder chats work in when nothing else is chosen. It is never the app's own folder (the host is started inside its install
   directory, so `process.cwd()` was "host" in the sidebar and the agent could read and write the app): the person's own
   Documents\Strata\Workspace (the models folder is next to it, not in it), created on first use, unless STRATA_WORKSPACE names one. */
function defaultWorkspace() {
  if (process.env.STRATA_WORKSPACE) return resolve(process.env.STRATA_WORKSPACE);
  const user = process.env.USERPROFILE ?? process.env.HOME ?? homedir();
  for (const base of workspaceBases(user)) {                // #3749: the Documents folder the models folder uses
    const dir = join(base, 'Strata', 'Workspace');
    try { mkdirSync(dir, { recursive: true }); return dir; } catch { /* try the next place */ }
  }
  return user;
}
const WORKSPACE = defaultWorkspace();
const WORKSPACE_NAME = process.env.STRATA_WORKSPACE ? basename(WORKSPACE) : 'Strata';
/** True for the app's own install/source folder or anything inside it. */
const insideApp = path => { const rel = relative(ROOT, resolve(path)); return rel === '' || (!rel.startsWith('..') && !isAbsolute(rel)); };

const hub = new EventHub();
const WORKSPACES_FILE = join(store.DATA_DIR, 'workspaces.json');

function loadWorkspaces() {
  try {
    const parsed = JSON.parse(readFileSync(WORKSPACES_FILE, 'utf8'));
    if (Array.isArray(parsed) && parsed.length) {
      // An earlier version saved the app's own folder as the first workspace. The first entry keeps its id (chats point at it) and moves to the default folder.
      if (parsed[0]?.id === 'root' && typeof parsed[0].path === 'string' && insideApp(parsed[0].path)) parsed[0] = { ...parsed[0], aliases: [...new Set([...(parsed[0].aliases ?? []), parsed[0].path])], path: WORKSPACE, name: WORKSPACE_NAME };
      return parsed;
    }
  } catch {
    /* first run */
  }
  return [{ id: 'root', name: WORKSPACE_NAME, path: WORKSPACE }];
}

let workspaces = loadWorkspaces();
const resolveWorkspaceId = ws => {
  if (typeof ws !== 'string' || !ws.trim() || !Array.isArray(workspaces)) return null;
  const hit = workspaces.find(w => w.id === ws || w.path === ws || (Array.isArray(w.aliases) && w.aliases.includes(ws)));
  return hit?.id ?? null;
};

// A single worker owns the profile, including migration and rollback.
const server = http.createServer();
server.on('error', error => {
  if (server.listening) { console.error(`[strata] ${error.message}`); return; }
  // a taken or Windows-reserved port: one plain sentence instead of a stack trace
  console.error(`[strata] ${listenProblem(error, PORT, HOST)}`);
  if (error?.code === 'EADDRINUSE') {
    // #8819: the port is held by an App Host an earlier session left behind. It answers /api/health like a healthy host: leave it running and exit 0, and the shell
    // that started this process attaches to it (desktop start_host) instead of showing "START FAILED". Anything else on the port stays the failure it was.
    void appHostAnswers(PORT, HOST).then(answers => {
      if (answers) console.error(`[strata] A Strata host already answers on port ${PORT}: not starting a second one, the app attaches to it.`);
      process.exit(answers ? 0 : 1);
    });
    return;
  }
  process.exit(1);
});
const startup = libraryStartup(server, { port: PORT, host: HOST, packaged: process.env.STRATA_PACKAGED === '1' });
async function openLibrary() {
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
      await startup.retry(e);
    }
  }
}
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
const modelProviders = createModelProviders({ directory: store.DATA_DIR, knownThinks: (connection, modelId) => visionProbe.knownThinks(connection, modelId), changed: value => hub.send('providers', withPictureAnswers(value)) });
const imageModels = createImageModels({ dataDir: store.DATA_DIR, modelsDir: () => store.MODELS_DIR, real: models.REAL, changed: value => hub.send('image-models', value) });
/* The installed app ships Strata Control (python + strata_control) next to the host; a source checkout has none and keeps its older paths. */
const CONTROL = findControl();
const control = createControl({ control: CONTROL, log: line => console.log(line) });
// Files a run as administrator made in Strata's own folders (owner Administrators) are given back to the user at every start; best effort, never blocks.
if (control && process.platform === 'win32' && !process.env.STRATA_NO_REPAIR_ACCESS) void control.repairAccess().catch(() => {});
/* Which window shows the page (the app window or, when that cannot run, a browser tab) and what only the app window can do: app-ui.mjs. */
const appUi = createAppUi({ shutdown: () => shutdown() });
/* The app's version has one source: the desktop shell passes it (STRATA_APP_VERSION, from app/desktop/src-tauri/Cargo.toml). Outside the app it is read from the same file in a checkout, else 'dev'. */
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
    windowDrawing: saved.windowDrawing ?? 'auto',
    ...(saved.windowDrawingFallback ? { windowDrawingFallback: true } : {}),
    portNotice: parsePortNotice(process.env.STRATA_PORT_NOTICE),
  };
}
/* The engine that ships inside the installer is put in the components folder when this PC has none (or an older one); no network, hashes checked. The model list waits for it. */
const bundledEngine = control && !process.env.STRATA_NO_BUNDLED_ENGINE
  ? installBundledEngine({ bundleDir: process.env.STRATA_ENGINE_BUNDLE_DIR || resolve(HERE, '..', '..', 'engine-bundle'), components: componentsDirectory(), log: line => console.log(line) })
  : Promise.resolve({ action: 'none' });
const engineBundleDir = process.env.STRATA_ENGINE_BUNDLE_DIR || resolve(HERE, '..', '..', 'engine-bundle');
/* An update from a per-GPU installer leaves its engine-bundle behind; it goes only when the same engine is complete in the store (sizes and hashes). */
cleanupAfterInstall(bundledEngine, { bundleDir: engineBundleDir, components: componentsDirectory() });
let bundledEngineSettled = !(control && !process.env.STRATA_NO_BUNDLED_ENGINE);
bundledEngine.then(() => { bundledEngineSettled = true; }, () => { bundledEngineSettled = true; });
/* A build made for another make of graphics card is not unpacked; Control's answer then carries the plain sentence (with the right download) instead of its own. */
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
const native=createNativeControl({control,apiKey:()=>store.get().serving?.apiKey??null,beforeUpdate:()=>agent.prepareForUpdate(),afterUpdate:()=>agent.resumeAfterUpdate(),ready:bundledEngine,appUpdater,hardwareProbe:()=>(hardware.cachedHardware()?.gpus??[]).map((g,n)=>({index:g.index??n,vram_gb:g.vramGb})),directory:store.DATA_DIR,modelsDirectory:()=>store.MODELS_DIR,nativeDataDirectory:store.nativeDataDirectory,beforeLoad:async()=>{if(models.REAL&&models.library().loaded){if(serving.state().requests.some(r=>runtimeModels.state().instances.some(i=>i.id===r.instanceId)&&["queued","generating"].includes(r.state)))throw new Error("Finish requests before switching engines.");await models.unload();runtimeState();}},requests:()=>serving.state().requests,changed:value=>hub.send('native',value)});
const engineLibrary = createEngineLibrary({ control, native, otherWork: () =>
  agent.runningTurns().length > 0 || serving.state().requests.some(r => ['queued', 'generating'].includes(r.state)) });
/* The agent: chats become DeepSeek Harness sessions when that component is installed. It is a separate
   pinned component (STRATA_HARNESS_DIR), not part of this host, so its absence is a visible capability
   state and the chat falls back to the direct path with a notice, never silently to another model. */
// What the person chose in Settings -> Tools (tool groups, web search service and key, the browser, their own tools).
const llmProxy = createLlmProxy({ targetOf: key => agent.llmTarget(key), samplingNow: () => samplingFromExpert(store.get().expert), onMarker: marker => agent.noteToolMarker(marker) });
const agentTools = createAgentTools({ read: () => store.get().agentTools, write: value => store.update({ agentTools: value }), dataDir: store.DATA_DIR, browser: () => ({ ...findBrowser(), cli: findPlaywrightMcp(agent.harnessDir()) }) });
agentTools.ensureFile();
const visionProbe = createVisionProbe();
/** The model APIs as the chat picker sees them: each model says whether it reads pictures (what the person ticked, else what the server answered). Unanswered models are asked in the background. */
function withPictureAnswers(list) {
  const secrets = new Map(modelProviders.withSecrets().map(c => [c.id, c]));
  const connections = (list.connections ?? []).map(c => ({ ...c, models: c.models.map(m => {
    const asked = visionProbe.known(c, m.id);
    if ((m.vision == null || m.reasoning == null || m.contextMax == null) && asked === undefined && c.protocol === 'openai-chat' && secrets.has(c.id)) void visionProbe.check(secrets.get(c.id), m.id).catch(() => {});
    // Pictures are on unless the person or the server says no; a model that thinks says so too (OpenRouter's supported_parameters).
    return { ...m, reads: readsPicturesByDefault(m, asked), thinks: !!connectionReasoningEfforts(c, { reasoning: m.reasoning ?? visionProbe.knownThinks(c, m.id) }) };
  }) }));
  return { ...list, connections };
}
/** Why a picture cannot go to this API model, in plain words and with the way to fix it; null when it can. */
async function pictureRefusal(connection, model) {
  if (!connection || !model) return 'This API model is no longer available. Choose another model in the chat picker.';
  if (connection.protocol !== 'openai-chat') return `Pictures can only be sent to model APIs that use the OpenAI chat style. "${connection.name}" uses a different style, so the picture stays in the preview. Add the model through an OpenAI-compatible address (a /v1 address) to send pictures.`;
  // Pictures are on by default: only an explicit no (the person's switch, or the server's own list) stops one.
  if (readsPicturesByDefault(model, await visionProbe.check(connection, model.id))) return null;
  const fix = `open Settings → Models, edit "${connection.name}" and turn on "Read pictures with this model"`;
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

async function executeCognitiveMemoryTool(name, args = {}, wsPath) {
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
    const hits = cognitiveMemoryStore.recall({
      query: args.query ?? '',
      kind: args.kind ?? null,
      workspacePath: wsPath,
      limit: args.limit ?? 6,
    });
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
    return { text: res.removed ? `Removed memory ${res.ids.join(', ')}.` : 'No matching memory found to remove.' };
  }
  if (name === 'workspace_search') {
    const blockedFolders = agentTools.profileView().blockedFolders ?? [];
    const { stats, results } = await workspaceIndexManager.searchWorkspace({
      workspacePath: wsPath,
      query: args.query,
      pathFilter: args.path_filter ?? null,
      limit: args.limit ?? 6,
      blockedFolders,
    });
    const coverage = stats.partial ? ' Some paths were unreadable or exceeded the index limits.' : '';
    if (!results.length) {
      return { text: `No matching code excerpts in ${stats.indexedFiles} indexed files.${coverage}` };
    }
    const formatted = results.map((r, idx) => `[#${idx + 1}] ${r.header} (score ${r.score})\n${r.snippet}`).join('\n\n---\n\n');
    return { text: `Found ${results.length} hybrid match(es) across ${stats.indexedFiles} indexed files.${coverage}\n\n${formatted}` };
  }
  throw new Error(`Unknown Strata memory tool: ${name}`);
}

let lifecycle;
const agent = createAgentBridge({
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
  onGoal: (chatId, goal) => hub.send('goal', { chatId, goal }),
  // The person's Response settings (thinking budget, Expert sampling) reach the agent's model through this host's own forwarding endpoint.
  proxyBase: `http://127.0.0.1:${PORT}/api/internal/agent-llm`,
  expertSampling: () => samplingFromExpert(store.get().expert),
  // How far a local engine has got (the 2 s /metrics poll), for the agent's stall watchdog: it moves while a long prompt is read.
  engineProgress: instanceId => engineProgressMark(native.readyInstances().find(i => i.id === instanceId)),
  // #5996: the person's helper time limit (Settings), read when the watchdog looks, so a change applies to helpers already running.
  helperLimitMs: () => (helperLimitMin(store.get().agentChat?.helperLimitMin) ?? 0) * 60_000,
  onPlan: (chatId, event, plan) => hub.send('plan', { chatId, event, plan }),
  onQueue: (chatId, queue) => hub.send('queue', { chatId, queue }),
  onWake: (chatId, requestId) => hub.send('chat-wake', { chatId, requestId }),
  dataDir: store.DATA_DIR,
  componentsDir: componentsDirectory(),
  // The installer ships the Harness next to the host (<install>/host/server -> <install>/harness).
  bundledDir: resolve(HERE, '..', '..', 'harness'),
  defaultLocalId: () => native.defaultInstanceId(),
  localInstances: () => native.readyInstances().map(i => ({
    id: i.id, label: i.label, baseUrl: `http://127.0.0.1:${i.port}/v1`, modelId: i.apiModelId, arch: i.arch ?? null,
    context: i.metrics?.engine?.max_context ?? i.context ?? undefined, key: i.key, vision: i.vision,
    drafter: i.drafter ?? i.metrics?.engine?.drafter ?? null,
    reasoningEfforts: Array.isArray(i.metrics?.engine?.reasoning_efforts) ? i.metrics.engine.reasoning_efforts : null,
    reasoningLoopRecovery: i.reasoningLoopRecovery === true,
    // The engine's request slots: helper agents never outnumber them.
    slots: i.metrics?.live?.slots?.length || i.parallel || 1,
    // The tool servers set up for this model (Settings, Tools): the agent connects to the same ones.
    mcpServers: i.mcpServers,
    // its "Tool timeout (seconds)": the agent waits as long for those servers as the engine does (#5788)
    mcpTimeoutS: i.mcpTimeoutS ?? null,
  })),
  connections: () => modelProviders.withSecrets().map(c => ({ ...c, models: c.models.map(m => ({ ...m, contextMax: effectiveContext(m, visionProbe.knownContext(c, m.id)), vision: readsPicturesByDefault(m, visionProbe.known(c, m.id)), reasoning: m.reasoning ?? visionProbe.knownThinks(c, m.id) ?? null })) })),
  log: line => console.log(line),
});
// The person's choice of when the assistant summarises an old part of a chat, before the first profile is written.
setCompactionChoice(store.get().agentChat);
/** Where compaction starts on the model the chat would use now, for the Settings line that says it in tokens. */
function compactionModelLine() {
  const list = native.readyInstances();
  const inst = list.find(i => i.id === native.defaultInstanceId()) ?? list[0] ?? null;
  const context = inst?.metrics?.engine?.max_context ?? inst?.context ?? 0;
  if (!inst || !(context > 0)) return null;
  const thresholdTokens = compactionThreshold(context, localOutputBudget(context));
  return { name: inst.label || inst.apiModelId, context, thresholdTokens, percent: Math.round((thresholdTokens / context) * 100) };
}
/** What Settings -> Chat shows about the summarising point: the saved choice, what answers now, and where it came from. */
function compactionView() {
  const saved = store.get().agentChat ?? {};
  const fromEnv = name => { const v = Number.parseFloat(process.env[name]); return Number.isFinite(v) ? v : null; };
  const validRatio = v => compactionNumber(v, 0.1, 0.99) !== null;
  const validFraction = v => compactionNumber(v, 0, 0.5) !== null;
  const sourceOf = (savedValue, envName, valid) => (valid(savedValue) ? 'setting' : (valid(fromEnv(envName)) ? 'environment' : 'default'));
  return {
    choice: { thresholdRatio: validRatio(saved.thresholdRatio) ? saved.thresholdRatio : null, headroomFraction: validFraction(saved.headroomFraction) ? saved.headroomFraction : null },
    effective: { thresholdRatio: thresholdRatio(), headroomFraction: headroomFraction() },
    defaults: { thresholdRatio: DEFAULT_THRESHOLD_RATIO, headroomFraction: DEFAULT_HEADROOM_FRACTION },
    source: { thresholdRatio: sourceOf(saved.thresholdRatio, 'STRATA_COMPACTION_THRESHOLD_RATIO', validRatio), headroomFraction: sourceOf(saved.headroomFraction, 'STRATA_COMPACTION_HEADROOM_FRACTION', validFraction) },
    model: compactionModelLine(),
  };
}
let storageChanging = false;
let modelOperations = 0;
const requestQueue = new RequestQueue(n => monitor.queueWaiting(n));
// The supervisor raises its own event names; surface them on the client stream.
let runtimeModels;
const rawSend = hub.send.bind(hub);
hub.send = (event, payload) => {
  if (event === 'engine-status') rawSend('engine-status', payload);
  else if (event === 'engine-log') rawSend('log', payload);
  else if(event==='models' && runtimeModels){
    runtimeModels.adopt(payload.loaded,{beginner:store.get().beginner,expert:engine.params(),extra:store.get().configExtra??{}});
    rawSend('runtime',runtimeModels.state());rawSend(event,runtimeModels.libraryState(payload));
  } else rawSend(event, payload);
};

/* ------------------------------------------------------------------- boot --- */

const boot = await hardware.detect({ force: true });
models.init(hub);
engine.init(hub);
monitor.init(hub, boot);
monitor.setLiveProbe(() => native.hasActiveWork());
serving.init(hub, { port: PORT, host: HOST });
runtimeModels=createRuntimeModels({hardware:()=>hardware.cachedHardware()??boot,library:()=>models.library(),requests:()=>serving.state().requests,real:models.REAL,changed:value=>{
  if(!models.REAL){const primary=value.instances.find(i=>i.id===value.defaultId);if(store.get().loaded!==(primary?.variantId??null))store.update({loaded:primary?.variantId??null});}
  rawSend('runtime',value);rawSend('models',runtimeModels.libraryState(models.library()));
}});
runtimeModels.adopt(models.library().loaded,{beginner:store.get().beginner,expert:engine.params(),extra:store.get().configExtra??{}});
function runtimeState(){
  if(models.REAL)runtimeModels.adopt(models.library().loaded,{beginner:store.get().beginner,expert:engine.params(),extra:store.get().configExtra??{}});
  return runtimeModels.state();
}

/* No start-up load: the remembered model of the real-engine mode was loaded through a llama.cpp llama-server (0.2.14, also for an imported
   GGUF nobody had loaded). Models run on the Strata engine, whose own start does not come through here. */
const backend = await detectBackend({ force: true });

console.log(`strata host  ·  http://${HOST}:${PORT}`);
console.log(`hardware     ·  ${boot.accelerator.label} / ${boot.accelerator.backend} / ${boot.cpu.cores} cores / ${Math.round(boot.memory.totalGb)} GB`);
const printInference = engine => console.log(`inference    ·  ${models.REAL ? inferenceLine({ backend, engine, settled: bundledEngineSettled }) : 'simulated (design iteration) — set STRATA_REAL_ENGINE=1 for a real engine'}`);
if (models.REAL && control && backend.kind === 'unavailable' && bundledEngineSettled) void control.engine().catch(() => null).then(printInference);
else printInference(null);
console.log(`models dir   ·  ${store.MODELS_DIR}`);
console.log(`workspace    ·  ${WORKSPACE}`);

/* ------------------------------------------------------------------- data --- */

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

/** Skills written in the Skills page live here (one folder each, SKILL.md inside). */
const CREATED_SKILLS = join(store.DATA_DIR, 'skills');
/** What the agent scans: global skills only, written by syncAgentSkills (never mutated per-turn so concurrent chats never clash). */
const AGENT_SKILLS = join(store.DATA_DIR, 'agent', 'skills-live');
/** Per-workspace isolated skill directories so workspace-scoped skills never overwrite each other on disk. */
const AGENT_WORKSPACE_SKILLS = join(store.DATA_DIR, 'agent', 'skills-workspaces');
/** Skill id -> the folder a written or added skill lives in, so the files beside its SKILL.md go to the agent too (#6245). Kept here, not on the
 *  skill, which the page receives. */
let skillFolders = new Map();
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
    enabled: source === 'created', // Never enable an unreviewed workspace folder on discovery.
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

  // Two places hold skills a person brought or wrote: the app's own folder (written in the Skills page) and the workspace's skills folder (added
  // with "Add skill"). Both are plain `<name>/SKILL.md` folders; the frontmatter (name, description) is optional.
  const extra = [];
  const folders = new Map();
  for (const [dir, source] of [[CREATED_SKILLS, 'created'], [join(WORKSPACE, 'skills'), 'workspace']]) {
    try {
      if (!lstatSync(dir, { throwIfNoEntry: false })?.isDirectory()) continue;
      for (const entry of readdirSync(dir, { withFileTypes: true })) {
        if (!entry.isDirectory()) continue;
        const full = join(dir, entry.name);
        const skill = readSkillFolder(full, source);
        if (!skill) continue;
        folders.set(skill.id, full);
        extra.push(skill);
      }
    } catch (e) {
      // An unreadable folder must not prevent startup. On refresh report the failure and retain the prior list.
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

// Files can be moved or temporarily unavailable. Only a deliberate removal clears local edits and scope.
function requireUnusedSkillId(id) {
  const saved = store.get();
  if (!saved.skillPreferences?.[id] && !Object.keys(saved.skillEdits?.[id] ?? {}).length) return;
  const next = id.startsWith('ws-') ? 'Choose a different folder name' : 'Choose a different skill name';
  throw Object.assign(new Error(`Strata has saved changes for “${id.slice(3)}”. ${next} or restore the original folder.`),
    { code: 'skill-already-exists' });
}

// Called with the new folder exclusively reserved. Any read or settings failure rolls back the folder.
// Avoid rescanning unrelated folders after committing a write: a failed read must never invite a second add.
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
syncAgentSkills();

/** Whether a skill applies, given where the reader is. */
/**
 * Records which enabled skills a prompt actually triggered.
 *
 * The triggers were decorative: nothing consulted them, so a skill's list was a
 * claim the product could not back up. Matching them here is what makes "used in
 * N conversations" possible rather than invented.
 */
function noteSkillUse(selected) {
  const hit = new Set(selected.map(s => s.id));
  skillState = skillState.map((s) => {
    if (!hit.has(s.id)) return s;
    return { ...s, useCount: (s.useCount ?? 0) + 1, lastUsedAt: new Date().toISOString() };
  });
  if (hit.size) hub.send('skills', skillState);
}

const execFileAsync = promisify(execFile);

/* ---------------------------------------------------------------- prompt ---
   What Strata puts in front of every conversation. Counted so the context
   breakdown can show where the window actually goes rather than reporting a
   single opaque total. */
const SYSTEM_PROMPT = `You are Strata, a local inference assistant running entirely on this computer.
Answer plainly and briefly. Use only tools actually offered to you. Ask for file content when no file tool is available.
Say when you do not know. Never claim to have done something you have not done.`;

/**
 * Files a tool proposal could plausibly name.
 *
 * Scanned from the workspace so the demo proposes something that exists — it
 * used to name `README.md` unconditionally, including on machines with none.
 */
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

/* ------------------------------------------------------------- workspaces ---
   The host used to expose exactly one root, taken from the environment. A
   sidebar that offers "add a workspace" over a single-root host would be a lie,
   so the roots are now a small persisted registry (loaded above before chatStore).
   The original root is always first and cannot be removed, which keeps existing
   sessions and file paths valid. */
/* The folder each chat works in ("Select a folder"): the agent's working folder and sandbox for that chat. */
const chatAttachments = createAttachments();
const nativeDrops = createNativeDrops();
const uploads = createUploads({ dir: join(store.DATA_DIR, 'uploads'), folderOf: chatId => chatRoot(chatId), attachments: chatAttachments });
const PREVIEWS_DIR = join(store.HOME, 'previews');
const INCOMING_ENGINE_DIR = join(store.DATA_DIR, 'incoming-engine');
function runHousekeeping() {
  try { uploads.sweep(); } catch { /* best effort */ }
  try { sweepPreviews(PREVIEWS_DIR); } catch { /* best effort */ }
  try { sweepIncomingEngines(INCOMING_ENGINE_DIR); } catch { /* best effort */ }
}
runHousekeeping();
const housekeepingTimer = setInterval(runHousekeeping, 6 * 3600_000);
housekeepingTimer.unref?.();
const chatFolders = createChatFolders({ file: join(store.DATA_DIR, 'chat-folders.json') });
lifecycle = chatLifecycle({
  dataDir: store.DATA_DIR, library: chatStore, agent,
  async discard(id) {
    await chatRecovery.discard(id);
    chatFolders.clear(id);
    chatAttachments.take(id);
    helperRecords.forget(id);
  },
});
await lifecycle.drain();
/* The person's own rules for every answer (#5084): the AGENTS.md the Harness reads in agent mode, added to the plain chat paths' prompt too. */
const userRules = createUserRules({ file: rulesFile(store.DATA_DIR) });
/** Where a chat's files are: its chosen folder, else the folder its agent worked in, else the default workspace (chat-files.mjs). One source for every file route. */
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
  try {
    mkdirSync(store.DATA_DIR, { recursive: true });
    writeFileSync(WORKSPACES_FILE, JSON.stringify(workspaces, null, 2));
  } catch (err) {
    console.warn('workspaces · could not persist', err.message);
  }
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

/* ----------------------------------------------------------------- chat io --- */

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
    if (connection.protocol === 'openai-chat' && (model.reasoning == null || model.contextMax == null)) await visionProbe.check(connection, model.id);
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
    const refusedPicture = images.length && /HTTP [45]\d\d/.test(String(err.message)) ? ' If this model does not read pictures, turn off "Read pictures with this model" in Settings → Models (edit this connection), or choose a model that does.' : '';
    const message = requestSignal.aborted ? 'Request cancelled. Partial output is preserved.' : err.name === 'TimeoutError' ? 'The model API timed out. Try again.' : err.message + refusedPicture;
    if (entry) serving.finish(entry.id, { durationMs: Date.now() - started, error: message });
    // The renderer only adopts Serving's id on start. A refused connection
    // fails before that handshake and still belongs to the original request.
    const unavailable = !requestSignal.aborted && (err.code === 'remote-unavailable' || err.name === 'TimeoutError');
    onFrame({ type: 'error', message, requestId: bound ? entry.id : clientRequestId, interrupted: bound,
      ...(unavailable ? { code: 'remote-unavailable' } : {}) });
    return { error: message };
  }
}

/** One agent turn for a chat, streamed to the caller as the NDJSON frames the chat already renders. */
async function runAgentTurn({ res, controller, chatId, body, message, workspaceId, images = [], journal, admission }) {
  const requestId = body.requestId;
  const write = frame => {
    journal?.frame(frame);
    if (!res.writableEnded && !res.destroyed) res.write(`${JSON.stringify(frame)}\n`);
  };
  const cwd = chatRoot(chatId, workspaceId);
  const effectiveWorkspaceId = workspaceId || 'root';
  const rawUserMessage = message;
  let choice, instance = null;
  if (body.remoteModel) {
    choice = { connectionId: String(body.remoteModel.connectionId), modelId: String(body.remoteModel.modelId) };
    // Does this server read pictures? Asked before the agent is built, so a picture is never sent to one that cannot.
    const own = modelProviders.withSecrets().find(c => c.id === choice.connectionId);
    if (own && own.protocol === 'openai-chat') await visionProbe.check(own, choice.modelId);
  }
  else {
    try { instance = native.resolveInstance(body.nativeModelId ?? native.state().defaultId); }
    catch (e) { write({ type: 'error', message: plainNoModel(e.message) }); return null; }
    choice = { instanceId: instance.id };
  }
  if (!admission.proceed()) {
    write({ type: 'done', requestId, finishReason: 'aborted', cancelled: true, usageSource: 'unavailable' });
    return;
  }
  const started = Date.now();
  // A turn the engine is serving must be visible to the rest of the host (Serving, unload guards).
  const entry = instance ? serving.open({ client: 'Strata chat', endpoint: '/agent', model: instance.apiModelId, instanceId: instance.id, gpuIds: instance.gpus.map(String), cancel: () => { void agent.stop(chatId, { requestId }); } }) : null;
  if (entry) serving.mark(entry.id, { state: 'generating' });
  const settle = (tokensOut, error) => {
    if (entry) serving.finish(entry.id, { tokensOut, durationMs: Date.now() - started, ...(error ? { error } : {}) });
  };
  try {
    // "/goal ..." is the Harness's goal command (set, show, pause, resume, clear); everything else is a message.
    const selected = body.stagedPdfs ? stagedPdfs(chatRoot(chatId), body.stagedPdfs) : [];
    const attached = [...new Set([...selected, ...chatAttachments.take(chatId)])];
    if (attached.length && !/^\//.test(message.trim())) message = withAttachments(message, attached);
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
    let memoriesUsed;
    // Cache-safe cross-session recall: attach standing conventions & relevant memories to Turn 1's user message, never mutating the root system prompt.
    if (process.env.STRATA_AGENT_MEMORY !== '0' && !/^\//.test(message.trim()) && !message.startsWith('SCRIPT:') && !agent.sessionOf(chatId)) {
      try {
        const recalled = cognitiveMemoryStore.recallForFirstTurn({ message: rawUserMessage, workspacePath: cwd });
        if (recalled.block) {
          message = `${message}\n\n${recalled.block}`;
          memoriesUsed = recalled.memories;
        }
      } catch { /* recall never blocks a turn */ }
    }
    const goalLine = /^\/goal(?:\s+([\s\S]*))?$/i.exec(message.trim());
    const planLine = /^\/plan(?:\s+([\s\S]*))?$/i.exec(message.trim());
    const researchLine = /^\/research(?:\s+([\s\S]*))?$/i.exec(message.trim());
    // "/compact" summarises the older messages of this chat now (it used to go to the model as text, which answered it as a question).
    const compactLine = /^\/compact\s*$/i.test(message.trim());
    const turnOptions = {
      chatId, requestId, message, workspacePath: cwd, choice, images, admission,
      mode: typeof body.mode === 'string' ? body.mode : null,
      thinking: typeof body.thinking === 'string' ? body.thinking : null,
      thinkingBudget: Number.isFinite(body.thinkingBudget) ? body.thinkingBudget : 0,
      memoriesUsed, ...agentHistory(body),
      onFrame: write, onDetachedFrame: journal?.frame, signal: controller.signal,
    };
    const startPlan = typeof body.planId === 'string' && body.message === '/plan start';
    if (startPlan && body.planRevision && body.planRevision !== agent.planState(chatId)?.updatedAt)
      throw new Error('This plan changed. Review the latest version in this chat.');
    const result = startPlan ? await agent.planGoal({ ...turnOptions, planId: body.planId })
      : compactLine ? await agent.compactCommand(turnOptions)
      : researchLine ? await agent.researchCommand({ ...turnOptions, line: researchLine[1] ?? '' })
      : planLine ? await agent.planCommand({ ...turnOptions, line: planLine[1] ?? '' })
      : goalLine ? await agent.goalCommand({ ...turnOptions, line: goalLine[1] ?? '' }) : await agent.runTurn(turnOptions);
    admission?.finishCommand(result?.error ? 'interrupted' : 'completed');
    if (result?.detached) void result.ended.then(r => settle(r?.tokensOut ?? null, r?.failure ? 'The agent turn failed.' : undefined), () => settle(null));
    else settle(result?.tokensOut ?? null, result?.error ? 'The agent turn failed.' : undefined);
    return result;
  } catch (err) {
    const plain = plainTurnFailure(err);
    write({ type: 'error', message: plain.message, ...(plain.details ? { details: plain.details } : {}), code: plain.code });
    settle(null, plain.message);
    return null;
  }
}

/** The agent is not started on a local model whose window leaves it no room (agent/agent-window.mjs): the sentence for the chat, or null. */
function agentWindowNoteFor(body) {
  if (body?.remoteModel || !(native.hasLive() || body?.nativeModelId)) return null;
  let window = 0;
  try { window = Number(native.resolveInstance(body.nativeModelId ?? native.state().defaultId)?.context) || 0; } catch { return null; }
  const verdict = agentWindowVerdict(window);
  return verdict.ok ? null : agentWindowNote(verdict);
}
async function runTurn({ message, history = [], onFrame, signal, client, clientRequestId, workspaceId = null, sessionId = null, remoteModel = null, runtimeModelId = undefined, nativeModelId, images=[], useTools=false, thinking='medium', thinkingBudget=0 }) {
  if (remoteModel) return runRemoteTurn({ selection: remoteModel, clientRequestId, message, history, images, thinking, onFrame, signal, workspaceId });
  if(native.hasLive()||nativeModelId){
    let instance;try{instance=native.resolveInstance(nativeModelId??native.state().defaultId);}catch(e){const message=plainNoModel(e.message);onFrame({type:'error',message});return {error:message};}const started=Date.now(),cancel=new AbortController();
    const entry=serving.open({client:client??'Strata chat',endpoint:'/chat/completions',model:instance.apiModelId,instanceId:instance.id,gpuIds:instance.gpus.map(String),cancel:()=>cancel.abort()});
    try{serving.mark(entry.id,{state:'generating'});const applied=selectSkills(skillState,message,workspaceId);const hy41Local=instance.arch==='hy4-flash'||/^hy4\.1-flash/i.test(String(instance.model??instance.apiModelId??''));const hy4Local=instance.arch==='hy4flash'||/^hy4-flash/i.test(String(instance.model??instance.apiModelId??''));const inklingLocal=instance.arch==='inkling2_loop'||/^inkling-2-mini/i.test(String(instance.model??instance.apiModelId??''));const lingLocal=isLing32Instance(instance),q4Local=isQwen4Instance(instance),nemoLocal=isNemochonkInstance(instance),glimmerLocal=isGlimmerInstance(instance),dsv41Local=isDsv41Instance(instance);const thinkKey=String(thinking).toLowerCase();const effortWord=q4Local?qwen4EffortWord(thinkKey):dsv41Local?dsv41EffortWord(thinkKey):nemoLocal?nemochonkEffortWord(thinkKey):glimmerLocal?glimmerEffortWord(thinkKey):lingLocal?ling32EffortWord(thinkKey):hy41Local?hy41EffortWord(thinkKey,instance):hy4Local?(thinkKey==='xhigh'?'max':({off:'none',minimal:'high',low:'high',medium:'high',high:'high',max:'max'}[String(thinking).toLowerCase()]??'high')):inklingLocal?({off:'none',xhigh:'max',minimal:'minimal'}[thinkKey]??thinkKey):({off:'none',max:'high'}[String(thinking).toLowerCase()]??(thinkKey==='xhigh'?'high':thinkKey));const result=await proxyCompletion({baseUrl:`http://127.0.0.1:${instance.port}/v1`,modelId:instance.apiModelId,authorization:instance.key,message:withSkills(skillState,message,workspaceId),history:historyWithSkills(skillState,history,workspaceId),images,extra:{strata_mcp:useTools===true,...(thinkingBudget>0&&String(thinking).toLowerCase()!=='off'?{reasoning_budget_tokens:thinkingBudget}:{}),reasoning_effort:effortWord},systemPrompt:[SYSTEM_PROMPT,userRules.promptBlock()].filter(Boolean).join('\n\n'),signal:signal?AbortSignal.any([signal,cancel.signal]):cancel.signal,onFrame:frame=>onFrame({...frame,requestId:entry.id,model:instance.label,contextMax:instance.metrics?.engine?.max_context??instance.context,skills:applied.map(s=>s.name)})});serving.mark(entry.id,{...result,usageSource:result.usageSource});serving.finish(entry.id,{tokensOut:result.tokensOut,durationMs:Date.now()-started});return result;}catch(e){serving.finish(entry.id,{durationMs:Date.now()-started,error:e.message});onFrame({type:'error',message:e.message,requestId:entry.id,interrupted:true,cancelled:cancel.signal.aborted||signal?.aborted||e.cancelled});return {error:e.message};}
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
  // Time to first token: the gap between asking and the first token arriving.
  let firstTokenMs = null;

  try {
    onFrame({ type: 'queued', requestId: entry.id });
    await (models.REAL?requestQueue:runtimeModels.queue(instance.id)).run(requestSignal, async () => {
      requestSignal.throwIfAborted();
      if(!runtimeModels.state().instances.some(i=>i.id===instance.id))throw new Error('This model was unloaded before dispatch.');
      runtimeModels.update(instance.id,{phase:'reading'});
      // Scope is resolved again at dispatch: a disabled skill never stays active
      // merely because the request waited in the queue.
      const appliedSkills = selectSkills(skillState, message, workspaceId);
      const systemPrompt = [SYSTEM_PROMPT, userRules.promptBlock()].filter(Boolean).join('\n\n');   // (the skills go with the message: skill-selection.mjs)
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
            // Time to first *token*. A `tool` frame is a proposal, not generated
            // output, and it arrives before the prompt is even read — counting it
            // reported a 0ms first token. The stream emits `delta` for both
            // reasoning and content; the real-engine path also reports ttftMs
            // itself on the done frame.
            if (firstTokenMs === null && (frame.type === 'delta' || frame.type === 'reasoning')) {
              firstTokenMs = Date.now() - started;
            }
            if (frame.type === 'done' && typeof frame.ttftMs === 'number') firstTokenMs = frame.ttftMs;
            if (frame.type === 'start') {
              // Demo responses cannot demonstrate that instructions affected a model.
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

// `HERE` is app/host/server, so the repository root is three levels up (server -> host -> app); the Terminal's sources are in its terminal/.
const REPO_ROOT = CONTROL ? CONTROL.dir : resolve(HERE, '..', '..', '..', 'terminal');
// The interpreter that drives the job is the same one the launcher would pick, named explicitly so
// a packaged run uses the runtime the bundle carries rather than whatever `python3` resolves to.
const PYTHON = resolvePython({ repo: REPO_ROOT, control: CONTROL });
const TS_PYTHON = PYTHON.command;
const REVISE_SCRIPT = resolve(REPO_ROOT, 'integrations', 'harness', 'revise_once.py');
// A revision attempt is an agent turn, performed by the Harness through the pinned integration
// script — which is a *Python* program, so it is invoked with the interpreter, not with Node.
// This is a configured path, never a value an HTTP caller supplies: accepting one would hand a
// remote caller command execution on the user's machine.
// The default revision step is the app's own assistant (server/timeskip-revise.mjs, run by Node), not the Harness's Python bridge, which
// needs a Harness build next to the checkout that the installed app does not have.
const REVISE_NODE_SCRIPT = resolve(HERE, 'timeskip-revise.mjs');
const TIMESKIP_REVISE = process.env.STRATA_TIMESKIP_REVISE
  ?? `"${process.execPath}" "${REVISE_NODE_SCRIPT}"`;
/** Proves a revision request comes from a job this host started, not from some other program on this PC. */
const INTERNAL_SECRET = randomBytes(24).toString('hex');
/** The model a trial runs on, by run id: the chat's saved API model when it uses one, else the loaded local model. */
const timeskipChoices = new Map();
/** How many of those to keep: a finished run never asks for its model again, and only the newest trials can still be
 * revised. The same bound the request board and the Time-skip listing use (serving.mjs `MAX_REQUESTS`, timeskip.mjs
 * `MAX_LISTED`). */
const TIMESKIP_CHOICE_CAP = 60;
/** Trials this host is driving: run id -> { chatId (the chat that asked), turnChat (the assistant's own chat id), controller, step (the assistant's current status), lastSent }. */
const trials = new Map();
const trialByChat = new Map();
/** What the job is doing, in the person's words, from its phase and the assistant's own current step (notes-split-agent3.md). */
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
/** Forget a trial this host drives: its poll, its entry, the chat's pointer to it, and the model it ran on (a trial
 * whose record on disk is gone can never ask for that model again). Every way out of `watchTrial` and `stopTrial`
 * goes through here, so dropping one of the four can no longer leave the other three behind. */
function dropTrial(id, timer) {
  if (timer) clearInterval(timer);
  forgetTrial({ trials, trialByChat, choices: timeskipChoices }, id);
}
/** Tell the page when the job's phase or the assistant's step changed (SSE `timeskip`), at most every 2 s. */
function watchTrial(id) {
  const trial = trials.get(id);
  if (!trial) return;
  const timer = setInterval(() => {
    const run = timeskip.status(id);
    // The run's record is gone (its folder was deleted, or another program removed it): the trial is over, so it
    // goes with everything keyed on its id - clearing only the timer left the entry, the chat's pointer and the
    // model choice held until the host restarted.
    if (!run) { dropTrial(id, timer); return; }
    const activity = trialActivity(run);
    const key = JSON.stringify([run.phase, activity]);
    if (key !== trial.lastSent) { trial.lastSent = key; hub.send('timeskip', { id, phase: run.phase, activity }); }
    if (['completed', 'cancelled', 'failed', 'interrupted'].includes(run.phase)) dropTrial(id, timer);
  }, 2000);
  timer.unref?.();
  trial.timer = timer;
}
/** Stop a trial the person stopped: the assistant's turn, the job and its processes, and the copies. */
async function stopTrial(id) {
  const trial = trials.get(id);
  if (trial) { trial.controller?.abort(); if (trial.turnChat) void agent.stop(trial.turnChat).catch(() => {}); }
  const stopped = await timeskip.stop(id);
  dropTrial(id, trial?.timer);
  if (stopped) hub.send('timeskip', { id, phase: 'cancelled', activity: null });
  return stopped;
}
/**
 * Tuning, from the App Host.
 *
 * The job contract is Strata Control's (`strata_control/tuning.py`) and is driven through
 * `strata tune`. Two things the UI needs and neither is computable here:
 *
 *   * **what a sweep would search, and why the rest was excluded** — that depends on the selected
 *     engine binary's own flag list, so it is asked of the CLI rather than guessed;
 *   * **recorded jobs and their reports** — read from the job's durable `job.json`.
 *
 * There is deliberately no "run a sweep" route yet. A sweep needs a measurement harness that boots
 * the engine with each candidate, and inventing measurements is exactly what the handoff forbids.
 * The plan and the report are real; the sweep is gated on that harness.
 */
function createTuning({ repoRoot, python, pythonArgs = [], env = process.env } = {}) {
  const cli = join(repoRoot, 'strata.py');
  const stateDir = () => tuningDir(env);

  function runCli(args) {
    return new Promise((resolve) => {
      const child = spawn(python, [...pythonArgs, cli, ...args, '--output', 'json'], {
        cwd: repoRoot, windowsHide: true, env: { ...env, PYTHONUTF8: '1', PYTHONIOENCODING: 'utf-8', STRATA_TUNE_DIR: stateDir() },
        stdio: ['ignore', 'pipe', 'pipe'],
      });
      let out = '', err = '';
      child.stdout.on('data', (b) => { out += b.toString(); });
      child.stderr.on('data', (b) => { err += b.toString(); });
      child.on('error', (e) => resolve({ ok: false, error: e.message }));
      child.on('close', (code) => {
        let parsed = null;
        try { parsed = JSON.parse(out.trim().split('\n').filter(Boolean).pop() ?? ''); } catch { parsed = null; }
        if (!parsed) return resolve({ ok: false, code, error: err.trim() || out.trim() || `exit ${code}` });
        resolve({ ok: Boolean(parsed.ok), code, envelope: parsed });
      });
    });
  }

  return {
    stateDir,
    /** The reviewable plan for one backend/engine pair. */
    async plan({ engine, backend, model, objective = 'generation', trials = 16, repeats = 3 }) {
      if (!engine || !backend) return { ok: false, code: 2, error: 'engine and backend are required' };
      const r = await runCli(['tune', 'plan', '--engine', engine, '--backend', backend,
        '--model', model ?? 'unknown', '--objective', objective,
        '--trials', String(Math.max(0, Math.min(512, Number(trials) || 16))),
        '--repeats', String(Math.max(1, Math.min(10, Number(repeats) || 3)))]);
      return r.ok ? { ok: true, plan: r.envelope.plan } : { ok: false, code: r.code, error: r.error };
    },
    /** Recorded jobs, newest state only: the durable record is the authority. */
    jobs() {
      const root = stateDir();
      if (!existsSync(root)) return [];
      const out = [];
      for (const entry of readdirSync(root, { withFileTypes: true })) {
        if (!entry.isDirectory()) continue;
        const file = join(root, entry.name, 'job.json');
        if (!existsSync(file)) continue;
        try {
          const data = JSON.parse(readFileSync(file, 'utf8'));
          out.push({
            id: data.id, state: data.state,
            backend: data.plan?.backend ?? null, objective: data.plan?.objective ?? null,
            trials: data.report?.trials_run ?? null,
            recommendation: data.report?.recommendation_available === true,
            reason: data.report?.reason ?? null,
            startedAt: data.started_at ?? null, finishedAt: data.finished_at ?? null,
          });
        } catch {
          // A partially written record is skipped rather than reported as an empty job.
        }
      }
      return out;
    },
    job(id) {
      if (!/^[0-9a-f]{8,64}$/.test(String(id ?? ''))) return null;
      const file = join(stateDir(), id, 'job.json');
      if (!existsSync(file)) return null;
      try { return JSON.parse(readFileSync(file, 'utf8')); } catch { return null; }
    },
  };
}

const tuning = createTuning({ repoRoot: REPO_ROOT, python: TS_PYTHON, pythonArgs: PYTHON.args });

/* Time-skip: plan, lever, A all the way, B forked at the lever (notes-split-agent8.md). The older revise-the-draft job above stays reachable with legacy:true. */
const forkTs = createForkTimeskip({ agent, dir: join(store.DATA_DIR, 'timeskip-fork'), notify: (type, data) => hub.send(type, data) });
const timeskip = createTimeSkip({
  repoRoot: REPO_ROOT,
  python: TS_PYTHON,
  pythonArgs: PYTHON.args,
  env: { ...process.env, STRATA_TIMESKIP_DIR: process.env.STRATA_TIMESKIP_DIR ?? '' },
});

const runAgentTask = createAgentTaskRunner({
  agent, workspace: WORKSPACE,
  // The loaded local model. (STRATA_TASK_REMOTE_MODEL="<connection id>:<model id>" lets a developer or an API-only setup name a saved API model instead.)
  choice: () => {
    try { return { instanceId: native.resolveInstance(native.state().defaultId).id }; } catch { /* no local model is ready */ }
    const [connectionId, ...rest] = String(process.env.STRATA_TASK_REMOTE_MODEL ?? '').split(':');
    return connectionId && rest.length ? { connectionId, modelId: rest.join(':') } : null;
  },
});
const tasks = createTaskService({
  read: () => store.get().tasks ?? [],
  write: records => store.update({ tasks: records }),
  notify: task => hub.send('task', { id: task.id, title: task.title, status: task.status, attention: task.attention ?? null, error: task.error ?? null }),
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
const taskTimer = setInterval(() => { if (!committingUpdate) tasks.tick(); }, 15000);
taskTimer.unref();

// The share and tunnel listeners take a free port (the next ones above the host's own) instead of a fixed PORT+1 / PORT+2 that Docker, WSL or Hyper-V may hold or reserve.
// The probe listens on the loopback address only: a probe on 0.0.0.0 made Windows Defender Firewall ask "Allow Node.js to communicate on these networks?" on the
// first start of every new install path (QA 0213). Reserved or taken ports are caught on any address; the share listener itself binds 0.0.0.0 only when the person turns sharing on.
const sharePort = await findFreePort(Number(process.env.STRATA_SHARE_PORT ?? PORT + 1), '127.0.0.1', { skip: [PORT] });
const localShare = createLocalShare({ handle: (req, res, path, method) => openai(req, res, path, method, 'share'), hasKey: () => !!store.get().serving?.apiKey, port: sharePort, allowResponses: true, changed: () => serving.setSharing(localShare.state()) });
const tunnelPort = await findFreePort(Number(process.env.STRATA_TUNNEL_PORT ?? PORT + 2), '127.0.0.1', { skip: [PORT, sharePort] });
const tunnelOrigin = createLocalShare({ handle: (req, res, path, method) => openai(req, res, path, method, 'tunnel'), hasKey: () => !!store.get().serving?.apiKey, host: '127.0.0.1', port: tunnelPort });
const connector = createConnectorInstaller({ directory: join(store.HOME, 'engine', 'cloudflare'), componentDirectory: join(componentsDirectory(), 'cloudflared') });
const cloudflare = createCloudflare({ origin: tunnelOrigin, originUrl: `http://127.0.0.1:${tunnelPort}`, hasKey: () => !!store.get().serving?.apiKey, changed: serving.setTunnel, locate: connector.locate, prepareConnector: connector.ensure, connectorInfo: connector.connector, findRunning: findRunningConnector });
await cloudflare.inspect();

/* --------------------------------------------------------------- routing --- */

const guard = createRequestGuard({ port: PORT, bind: HOST, allowV1Auth: req => !!store.get().serving?.apiKey && serving.authorized(req) });
async function serveRequest(req, res) {
  const url = requestUrl(req);
  if (!url) return badRequest(res);   // #4397: a bad Host or request target is a 400, never an unhandled rejection
  const path = url.pathname;
  const method = req.method ?? 'GET';

  // #7130: who may use this listener from a browser (request-guard.mjs): this PC's own names as Host, the host's own page as Origin, the page's
  // token on every change, and CORS for /v1 only. A preflight is answered only when its page is allowed to send the request that follows.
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
      finally { if (modelOperation) modelOperations--; if (work) activeWrites--; }
    }
    if (path.startsWith('/v1/')) {
      if (storageChanging && method !== 'GET') return error(res, 409, 'Wait for the model folder check to finish.');
      return await openai(req, res, apiPath(path), method, 'app');
    }
    return await staticFile(req, res, path);
  } catch (err) {
    console.error('[strata]', err);
    if (res.headersSent) { res.end(); return; }   // a stream already began: it ends here (a second writeHead would throw out of this handler and end the process)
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

async function api(req, res, path, method, url) {
  if(path==='/api/fonts'&&method==='GET')return json(res,200,await systemFonts());
  // --- chat library -------------------------------------------------------
  // Not held back by a model folder move: saving a chat has nothing to do with the models. A page must name itself (x-strata-client), which
  // a web page from another site cannot do without the browser asking the host first.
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
        return json(res, 200, result);
      }
      if (id === 'search' && method === 'POST') {
        const { term } = await readBody(req);
        if (typeof term !== 'string' || !term.trim() || term.length > 4096) return error(res, 400, 'Enter a shorter search.');
        return json(res, 200, { matches: await chatStore.search(term.trim(), untilClosed(res)) });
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
        if (!chatsRoute[3]) return json(res, 200, { versions: await chatStore.listVersions(id) });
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
        return json(res, 200, result);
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
        return undefined;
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
        return json(res, 200, saved);
      }
      if (id && !subRoute && method === 'DELETE') {
        if (agent.isRunning(id) || agent.pendingFor(id).length) return error(res, 409, 'Stop this chat before deleting it.');
        const photos = chatStore.summary(id)?.photoIds ?? [];
        const removed = await trackChatSave(() => lifecycle.transition(id, true, () => chatStore.remove(id, { baseRev }), true));
        hub.send('chats', { id, deleted: true, from });
        if (photos.length && req.headers['x-strata-library'] === '2') {
          const retained = chatStore.photoIds();
          return json(res, 200, { ...removed, orphans: photos.filter(pid => !retained.has(pid)) });
        }
        return json(res, 200, removed);
      }
    } catch (e) {
      const failure = e instanceof SyntaxError ? { status: 400, message: 'The request must be JSON.', code: 'bad-json' } : storeFailure(e);
      return error(res, failure.status, failure.message, { code: failure.code });
    }
    return error(res, 405, 'Method not allowed.');
  }
  if (storageChanging && !['GET', 'OPTIONS'].includes(method)) return error(res, 409, 'Wait for the model folder check to finish.');
  // --- events -------------------------------------------------------------
  if (path === '/api/events') return hub.add(res, { monitorDelta: url.searchParams.get('monitor') === 'delta' });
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
      });
      res.end(htmlBuf);
      return undefined;
    }
    if (path === '/api/visual-browser/state' && method === 'GET') {
      const sid = url.searchParams.get('sessionId') || '';
      return json(res, 200, { state: sid ? visualBrowser.getState(sid) : null, available: visualBrowser.available() });
    }
    if (path === '/api/visual-browser/viewport' && method === 'POST') {
      const body = await readBody(req);
      const sid = String(body.sessionId ?? '').trim();
      if (!sid) return error(res, 400, 'Missing sessionId.');
      const out = await visualBrowser.setViewport(sid, { preset: body.preset ?? 'desktop' });
      return json(res, 200, { state: visualBrowser.getState(sid), snapshot: out.snapshot });
    }
    if (path === '/api/visual-browser/close' && method === 'POST') {
      const body = await readBody(req);
      const sid = String(body.sessionId ?? '').trim();
      await visualBrowser.close(sid || null);
      return json(res, 200, { closed: true });
    }
    if (path === '/api/visual-browser/call' && method === 'POST') {
      const supplied = String(req.headers.authorization ?? '').replace(/^Bearer\s+/i, '').trim();
      if (!sameSecret(supplied, visualBrowserToken)) return error(res, 401, 'Unauthorized visual browser call.');
      const body = await readBody(req);
      const ctx = await toolTurn(body, 'mcp__strata-visual-browser__' + body.name);
      if (!ctx.ok) return error(res, 409, ctx.error, { code: ctx.code });
      try {
        const out = await executeVisualBrowserTool(visualBrowser, {
          sessionId: ctx.sessionId || 'default',
          name: body.name,
          args: body.args ?? {},
          workspacePath: ctx.workspacePath,
          mode: ctx.mode,
          history: ctx.history,
        });
        return json(res, 200, {
          text: out?.text ?? 'Done.',
          frame: out?.llmFrame ?? out?.frame ?? null,
          includeImage: ctx.vision === true && body.name === 'browser_inspect_design',
        });
      } catch (e) {
        return error(res, 400, e.message ?? 'Visual browser tool failed.');
      }
    }
  }
  if (path === '/api/internal/memory/call' && method === 'POST') {
    const supplied = String(req.headers.authorization ?? '').replace(/^Bearer\s+/i, '').trim();
    if (!sameSecret(supplied, cognitiveMemoryToken)) return error(res, 401, 'Unauthorized memory call.');
    const body = await readBody(req);
    const ctx = await toolTurn(body, 'mcp__strata-memory__' + body.name);
    if (!ctx.ok) return error(res, 409, ctx.error, { code: ctx.code });
    try {
      const out = await executeCognitiveMemoryTool(String(body.name ?? ''), ctx.memoryArgs ?? body.args ?? {}, ctx.workspacePath);
      return json(res, 200, out);
    } catch (e) {
      return error(res, 400, e.message ?? 'Memory tool failed.');
    }
  }
  const resolveKnownWorkspace = (wsId, wsPath) => {
    if (wsId) return workspaces.find(w => w.id === wsId)?.path ?? WORKSPACE;
    if (typeof wsPath === 'string' && wsPath.trim()) {
      const target = resolve(wsPath.trim());
      const allowed = [resolve(WORKSPACE), ...workspaces.map(w => resolve(w.path))];
      if (allowed.some(base => target === base || target.startsWith(base + sep))) return target;
      return null;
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
  if (path === '/api/memory' && method === 'POST') {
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
    return json(res, 200, await workspaceIndexManager.usage(workspaces.map(w => w.path)));
  }
  if (path === '/api/workspace-search' && method === 'POST') {
    const body = await readBody(req);
    const wsPath = resolveKnownWorkspace(body.workspaceId, body.workspacePath);
    if (!wsPath) return error(res, 403, 'That folder is not in your workspaces.');
    try {
      const out = await workspaceIndexManager.searchWorkspace({
        workspacePath: wsPath,
        query: body.query,
        pathFilter: body.pathFilter ?? null,
        limit: body.limit ?? 8,
        blockedFolders: agentTools.profileView().blockedFolders ?? [],
      }, untilClosed(res));
      return json(res, 200, out);
    } catch (e) {
      return error(res, 400, e.message ?? 'Workspace search failed.');
    }
  }
  if(path.startsWith('/api/native')){try{
  if(path==='/api/native'&&method==='GET'&&url.searchParams.get('resume')==='1')return json(res,200,await native.resumeAfterSleep());
  if(path==='/api/native'&&method==='GET')return json(res,200,await native.refresh(url.searchParams.get('refresh')==='1'));
  if(path==='/api/native'&&method==='PATCH')return json(res,200,await native.configure(await readBody(req)));
  if(path==='/api/native/ram-reserve'&&method==='GET')return json(res,200,native.ramReserve());
  if(path==='/api/native/ram-reserve'&&method==='POST')return json(res,200,native.saveRamReserve((await readBody(req))?.gib));
  if(path==='/api/native/drafter-options'&&method==='POST')return json(res,200,await native.drafterOptions(await readBody(req)));
  if(path==='/api/native/download-source'&&method==='GET')return json(res,200,native.downloadSource());
  if(path==='/api/native/download-source'&&method==='POST')return json(res,200,native.saveDownloadSource((await readBody(req))?.source));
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
   try{const logs=join(dirname(componentsDirectory()),'logs');const names=readdirSync(logs).filter(n=>/^desktop-.*\.log$/.test(n)).sort();const crash=names.filter(n=>n.startsWith('desktop-crash-')).slice(-3).reverse();const runs=names.filter(n=>!n.startsWith('desktop-crash-')).slice(-2).reverse();lines.push('',`== Desktop shell: window crash logs (${crash.length} newest) ==`);for(const n of crash)lines.push('',`-- ${n}`,readFileSync(join(logs,n),'utf8'));lines.push('',`== Desktop shell: last lines of the newest ${runs.length} run logs ==`);for(const n of runs)lines.push('',`-- ${n}`,...readFileSync(join(logs,n),'utf8').split(NL).slice(-300));}catch{/* no desktop logs (not the Linux app, or no crash) */}
   try{const runtime=process.env.STRATA_RUNTIME_DIR??join(dirname(componentsDirectory()),'runtime');for(const name of readdirSync(runtime).filter(n=>n.endsWith('.server.log'))){lines.push('',`== ${name} (last lines) ==`,...readFileSync(join(runtime,name),'utf8').split(NL).slice(-200));}}catch{/* no server logs yet */}
   const folder=join(process.env.USERPROFILE??process.env.HOME??homedir(),'Downloads');mkdirSync(folder,{recursive:true});
   const file=join(folder,`strata-diagnostics-${new Date().toISOString().replace(/[:.]/g,'-').slice(0,19)}.txt`);writeFileSync(file,lines.join(NL),'utf8');
   return json(res,200,{path:file});}
  if(path==='/api/native/local/preview'&&method==='POST'){
   /* "Use a local GGUF": pick (or type) the folder or file (.gguf / .strata), and Control says what is in it. Nothing is copied or changed. */
   const typed=await typedFolder((await readBody(req)).path,{isAbsolute,fileType:/\.(gguf|strata)$/i});
   const picked=typed?{path:typed}:await chooseFolder('Choose the folder that holds your GGUF files');
   if(picked.unavailable){const u=chooserUnavailable(picked);return error(res,501,u.message,{code:u.code});};
   if(picked.cancelled)return json(res,200,{cancelled:true});
   return json(res,200,{path:picked.path,preview:await native.localPreview(picked.path)});}
  /* "Use model files I have" (Control's `strata scan`: by content, read only) and the Downloads panel (`strata downloads`: a background queue). */
  if(path==='/api/native/files/scan'&&method==='POST'){
   const body=await readBody(req);
   const typed=await typedFolder(body.path,{isAbsolute,fileType:/\.(gguf|strata)$/i});
   const picked=typed?{path:typed}:await chooseFolder('Choose the folder that holds your model files');
   if(picked.unavailable){const u=chooserUnavailable(picked);return error(res,501,u.message,{code:u.code});}
   if(picked.cancelled)return json(res,200,{cancelled:true});
   return json(res,200,{path:picked.path,scan:await fileDownloads.scan(picked.path,{dest:body.dest||null,pictures:body.pictures!==false,draft:body.draft!==false,loop:body.loop===true})});}
  if(path==='/api/native/files/verify'&&method==='POST')return json(res,202,fileDownloads.startVerify((await readBody(req)).path));
  if(path.startsWith('/api/native/files/verify/')&&method==='GET')return json(res,200,fileDownloads.verifyStatus(decodeURIComponent(path.slice('/api/native/files/verify/'.length))));
  if(path.startsWith('/api/native/files/verify/')&&method==='DELETE')return json(res,200,fileDownloads.cancelVerify(decodeURIComponent(path.slice('/api/native/files/verify/'.length))));
  if(path==='/api/native/downloads'&&method==='GET')return json(res,200,await fileDownloads.list());
  if(path==='/api/native/downloads'&&method==='POST')return json(res,202,{item:await fileDownloads.add(await readBody(req))});
  if(path==='/api/native/downloads/clear'&&method==='POST')return json(res,200,await fileDownloads.clear());
  {const match=/^\/api\/native\/downloads\/([\w.-]+)\/locate$/.exec(path);
   if(match&&method==='POST')return json(res,200,await fileDownloads.locate(match[1],await readBody(req)));}
  {const m=/^\/api\/native\/downloads\/([\w.-]+)\/(pause|resume|cancel|source)$/.exec(path);
   if(m&&method==='POST'){const body=await readBody(req).catch(()=>({}));return json(res,200,{item:await fileDownloads[m[2]](m[1],m[2]==='source'?body?.source:body?.discard===true)});}}
  if(path==='/api/native/benchmark'&&method==='GET')return json(res,200,native.benchmarkReport());
  /* The auto-tuner's saved tunings (Strata Control's presets, shared with the Terminal). Starting a tune or a re-check is POST /api/native/operations with kind autotune / recheck. */
  if(path==='/api/native/tune/status'&&method==='GET')return json(res,200,await native.tuneStatus({model:url.searchParams.get('model'),resourceProfile:url.searchParams.get('resourceProfile')||undefined,vision:url.searchParams.get('vision')||undefined}));
  if(path==='/api/native/tune/effective'&&method==='GET')return json(res,200,await native.tuneEffective({model:url.searchParams.get('model'),resourceProfile:url.searchParams.get('resourceProfile')||undefined,vision:url.searchParams.get('vision')||undefined}));
  if(path==='/api/native/tune/off'&&method==='POST'){const body=await readBody(req);return json(res,200,await native.tuneOff({model:body.model,resourceProfile:body.resourceProfile,vision:body.vision}));}
  if(path==='/api/native/tune/presets'&&method==='GET')return json(res,200,await native.tunePresets.list());
  if(path==='/api/native/tune/undo'&&method==='POST'){const body=await readBody(req);return json(res,200,await native.tunePresets.undoFor({model:body.model,resourceProfile:body.resourceProfile,vision:body.vision}));}
  const tunePreset=/^\/api\/native\/tune\/presets\/([0-9a-f]{8,32})\/(apply|rename|delete|undo)$/.exec(path);
  if(tunePreset&&method==='POST')return json(res,200,await native.tunePresets.action(tunePreset[2],tunePreset[1],await readBody(req)));
  const nativeOperation=/^\/api\/native\/operations\/([a-z0-9-]+)\/cancel$/.exec(path);
  if(nativeOperation&&method==='POST')return json(res,200,await native.cancel(nativeOperation[1]));
  const nativeInstance=/^\/api\/native\/instances\/([a-z0-9-]+)\/(unload|default)$/.exec(path);
  if(nativeInstance&&method==='POST')return json(res,200,nativeInstance[2]==='unload'?await native.unload(nativeInstance[1]):native.setDefault(nativeInstance[1]));
  const nativeSettings=/^\/api\/native\/models\/([a-z0-9_.-]+)\/settings$/.exec(path);
  /* Expert mode shows what will actually run: the saved tuning's values come with the settings (null when none applies or unreadable). */
  if(nativeSettings&&method==='GET'){const settings=native.settings(nativeSettings[1]);let tuned=null;try{const t=await native.tuneEffective({model:nativeSettings[1],resourceProfile:url.searchParams.get('resourceProfile')||undefined,vision:url.searchParams.get('vision')||undefined});tuned=t.applied?t:null;}catch{tuned=null;}return json(res,200,{...settings,tuned,hints:await native.settingsHints?.(nativeSettings[1])});}
  if(nativeSettings&&method==='PATCH'){const saved=native.save(nativeSettings[1],await readBody(req));Promise.resolve(native.refresh?.(true)).catch(()=>{/* the next poll reads it */});return json(res,200,saved);}   /* the Models page reads the saved choices (Draft layer, Expert skip) from the installed list: read it again, or it shows the old choice until the next poll */
  const cacheModel=/^\/api\/native\/models\/([a-z0-9_.-]+)\/conversation-cache$/.exec(path);
  if(cacheModel&&method==='GET')return json(res,200,await native.conversationCache(cacheModel[1]));
  if(cacheModel&&method==='POST')return json(res,200,await native.conversationCache(cacheModel[1],await readBody(req)));
  const nativeSettingsFile=/^\/api\/native\/models\/([a-z0-9_.-]+)\/settings-file$/.exec(path);
  if(nativeSettingsFile&&method==='GET')return json(res,200,native.settingsFile(nativeSettingsFile[1]));
  if(nativeSettingsFile&&method==='POST')return json(res,200,await native.openSettingsFile(nativeSettingsFile[1]));

  // Credentials are handled only on the host. Responses and events expose a key-set flag.
  return error(res,404,'Unknown native control action.');}catch(e){return error(res,/Finish|Unload|running|current operation/.test(e.message)?409:400,e.message,{...(e.code&&typeof e.code==='string'?{code:e.code}:{}),...(e.details?{details:String(e.details)}:{})});}}

  if (path === '/api/model-providers' && method === 'GET') return json(res, 200, withPictureAnswers(modelProviders.list()));
  if (path === '/api/model-providers/discover' && method === 'POST') {
    const body = await readBody(req);
    const controller = new AbortController();
    res.on('close', () => { if (!res.writableEnded) controller.abort(); });
    try { return json(res, 200, await modelProviders.discover(body, controller.signal)); }
    catch (err) { return error(res, 400, err.name === 'TimeoutError' ? 'The model API timed out. Check the address and try again.' : err.message); }
  }
  if (path === '/api/model-providers' && method === 'POST') {
    try { return json(res, 200, withPictureAnswers(modelProviders.save(await readBody(req)))); }
    catch (err) { return error(res, 400, err.message); }
  }
  const providerMatch = /^\/api\/model-providers\/([a-zA-Z0-9-]+)$/.exec(path);
  if (providerMatch && method === 'DELETE') return json(res, 200, withPictureAnswers(modelProviders.remove(providerMatch[1])));

  if(path === '/api/artifacts/open' && method === 'POST') {
    const body=await readBody(req, 30*1024*1024);
    try { return json(res,200,await openArtifact(body,{examplesDir:join(ROOT,'public','examples'),previewsDir:join(store.HOME,'previews')})); }
    catch (e) { if (e?.status === 400) return error(res, 400, e.message); throw e; }
  }

  // Host-owned recurring prompts. Creating a draft never enables a schedule.
  // ------------------------------------------------------------------- Tuning
  //
  // The review surface and the recorded reports. Both are real: the plan is computed from the
  // selected engine binary's own flag list, and a report is read from the job's durable record.
  // There is no run route, because a sweep needs a measurement harness that does not exist yet and
  // a fabricated measurement is worse than no measurement.
  if (path === '/api/tune/plan' && method === 'POST') {
    const body = await readBody(req);
    const result = await tuning.plan({
      engine: String(body.engine ?? '').trim(),
      backend: String(body.backend ?? '').trim(),
      model: body.model ? String(body.model) : undefined,
      objective: body.objective, trials: body.trials, repeats: body.repeats,
    });
    if (!result.ok) return error(res, result.code === 2 ? 400 : 502, result.error);
    return json(res, 200, { plan: result.plan });
  }
  if (path === '/api/tune/engine' && method === 'GET') {
    // The plan is only meaningful for a real engine binary, so the panel asks rather than guessing.
    // `available` is false when nothing is installed, which is a state the panel must show honestly
    // instead of offering a plan that cannot be computed.
    const status = supervisor.status();
    return json(res, 200, {
      available: false,   // the host starts no engine binary of its own (no llama-server)
      path: null,
      backend: status?.backend ?? null,
      running: Boolean(status?.running),
    });
  }
  if (path === '/api/tune/jobs' && method === 'GET') {
    return json(res, 200, { jobs: tuning.jobs(), stateDir: tuning.stateDir() });
  }
  if (path === '/api/tune/job' && method === 'GET') {
    const job = tuning.job(url.searchParams.get('id'));
    if (!job) return error(res, 404, 'No such tuning job.');
    return json(res, 200, { job });
  }

  // ---------------------------------------------------------------- Time-skip
  //
  // The job lives in Strata Control (`strata_control/time_skip.py`) and is driven through its CLI.
  // These routes only start it, follow it and apply its result; they never compute a status or a
  // score of their own, so the UI cannot show progress the job did not report.
  if (path === '/api/timeskip' && method === 'GET') {
    return json(res, 200, { runs: [...forkTs.list(), ...timeskip.list()], stateDir: timeskip.stateDir() });
  }
  if (path === '/api/timeskip/status' && method === 'GET') {
    const id = url.searchParams.get('id');
    if (id && forkTs.has(id)) return json(res, 200, { run: forkTs.status(id) });
    const run = id ? timeskip.status(id) : null;
    if (!run) return error(res, 404, 'No such Time-skip run.');
    return json(res, 200, { run: { ...run, activity: trialActivity(run) } });
  }
  if (path === '/api/timeskip/start' && method === 'POST') {
    const body = await readBody(req);
    const workspaceId = typeof body.workspaceId === 'string' ? body.workspaceId : null;
    const workspace = String(body.workspace ?? '').trim() || ((workspaceId ? workspaces.find(w => w.id === workspaceId)?.path : null) ?? WORKSPACE);
    const prompt = String(body.prompt ?? '').trim().slice(0, 4000);
    if (body.legacy !== true) {
      if (!prompt) return error(res, 400, 'Say what you want made or improved after /time-skip.');
      if (!existsSync(workspace)) return error(res, 400, 'Time-skip works on a folder of your own. Choose a folder for this chat, then try again.');
      let cwd;
      try { cwd = body.sessionId ? chatRoot(body.sessionId, workspaceId) : workspace; }
      catch (e) { return error(res, 409, e.message); }
      if (resolve(cwd) === resolve(ROOT) || resolve(cwd).startsWith(resolve(ROOT) + sep)) return error(res, 400, 'Time-skip works on a folder of your own. Choose a workspace folder for this chat, then try again.');
      if (measureFolder(cwd).tooBig) return error(res, 400, 'This folder is too big to try a change on a copy. Open a smaller folder for this chat, then try again.');
      let choice, slots = 1;
      if (body.remoteModel?.connectionId && body.remoteModel?.modelId) { choice = { connectionId: String(body.remoteModel.connectionId), modelId: String(body.remoteModel.modelId) };
        { const own = modelProviders.withSecrets().find(c => c.id === choice.connectionId); if (own && own.protocol === 'openai-chat') await visionProbe.check(own, choice.modelId); } slots = Number(body.slots) >= 1 ? Math.floor(Number(body.slots)) : 1; }
      else { try { const inst = native.resolveInstance(native.state().defaultId); choice = { instanceId: inst.id }; slots = inst.metrics?.live?.slots?.length || inst.parallel || 1; } catch { return error(res, 503, 'Load a model first, then try Time-skip again.'); } }
      const chatId = typeof body.sessionId === 'string' && body.sessionId ? body.sessionId : null;
      if (chatId && forkTs.byChat(chatId)) return error(res, 409, 'A Time-skip is already running in this chat.');
      const run = forkTs.start({ prompt, workspace: cwd, chatId, choice, thinking: typeof body.thinking === 'string' ? body.thinking : 'Low', slots });
      return json(res, 200, { run, simulated: false });
    }
    const reviseCommand = body.useAgent === false ? null : TIMESKIP_REVISE;
    // The folder of the app itself is never a person's work: "Keep the update" would write into the installation.
    if (resolve(workspace) === resolve(ROOT) || resolve(workspace).startsWith(resolve(ROOT) + sep)) return error(res, 400, 'Time-skip works on a folder of your own. Choose a workspace folder for this chat, then try again.');
    // A trial copies the folder (twice), so a huge folder is refused in plain words instead of filling the disk.
    if (existsSync(workspace)) {
      const size = measureFolder(workspace);
      if (size.tooBig) return error(res, 400, 'This folder is too big to try a change on a copy. Open a smaller folder for this chat, then try again.');
    }
    const result = await timeskip.startDetached({
      workspace, prompt,
      attempts: body.attempts ?? 1,
      reviseCommand,
      extraEnv: { STRATA_HOST_URL: `http://127.0.0.1:${PORT}`, STRATA_INTERNAL_SECRET: INTERNAL_SECRET },
    });
    if (!result.ok) return error(res, result.code === 2 ? 400 : 502, result.error);
    const chatId = typeof body.sessionId === 'string' && body.sessionId ? body.sessionId : null;
    trials.set(result.run.id, { chatId, turnChat: null, controller: null, step: null, lastSent: '' });
    if (chatId) trialByChat.set(chatId, result.run.id);
    watchTrial(result.run.id);
    if (body.remoteModel?.connectionId && body.remoteModel?.modelId) {
      timeskipChoices.set(result.run.id, { connectionId: String(body.remoteModel.connectionId), modelId: String(body.remoteModel.modelId) });
      // The revision step reads this while the job works. Without a bound the map kept one entry for every trial this
      // app ever started - never read again, never dropped. A Map iterates in insertion order, so the oldest goes first.
      if (timeskipChoices.size > TIMESKIP_CHOICE_CAP) timeskipChoices.delete(timeskipChoices.keys().next().value);
    }
    return json(res, 200, { run: { ...result.run, activity: trialActivity(result.run) }, simulated: false });
  }
  if (path === '/api/timeskip/files' && method === 'GET') {
    const fid = url.searchParams.get('id');
    const found = forkTs.has(fid) ? forkTs.files(fid) : timeskip.files(fid);
    if (!found) return error(res, 404, 'No such Time-skip run.');
    return json(res, 200, found);
  }
  /* One picture of a run, original or updated, for the Compare view. Only pictures inside the run's own folders; served as an image and nothing else. */
  if (path === '/api/timeskip/file' && method === 'GET') {
    const iid = url.searchParams.get('id');
    const found = forkTs.has(iid) ? (() => { const p = forkTs.image(iid, url.searchParams.get('path'), url.searchParams.get('version')); return p ? { path: p, type: imageTypeOf(p) } : null; })() : timeskip.image(iid, url.searchParams.get('path'), url.searchParams.get('version'));
    if (!found) return error(res, 404, 'No such picture in this Time-skip run.');
    res.writeHead(200, { 'content-type': found.type, 'cache-control': 'private, max-age=300', 'x-content-type-options': 'nosniff', 'content-security-policy': "sandbox; default-src 'none'; style-src 'unsafe-inline'; img-src data:" });
    createReadStream(found.path).pipe(res);
    return;
  }
  if (path === '/api/timeskip/stop' && method === 'POST') {
    const body = await readBody(req);
    if (forkTs.has(String(body.id ?? ''))) return json(res, 200, { stopped: await forkTs.stop(String(body.id)) });
    return json(res, 200, { stopped: await stopTrial(String(body.id ?? '')) });
  }
  // One revision attempt for a job this host started: the app's assistant works inside the candidate folder.
  if (path === '/api/internal/timeskip-revise' && method === 'POST') {
    if (!sameSecret(req.headers['x-strata-internal'], INTERNAL_SECRET)) return error(res, 403, 'Not allowed.');
    const body = await readBody(req);
    const cwd = String(body.cwd ?? '');
    // Only the job's own candidate folders may be worked in.
    const root = resolve(timeskip.stateDir());
    if (!cwd || !resolve(cwd).startsWith(root + sep)) return error(res, 400, 'That folder is not part of a Time-skip run.');
    const runId = resolve(cwd).slice(root.length + 1).split(sep)[0];
    const chosen = timeskipChoices.get(runId) ?? (() => { try { return { instanceId: native.resolveInstance(native.state().defaultId).id }; } catch { return null; } })();
    if (!chosen) return error(res, 503, 'Load a model first, then try Time-skip again.');
    const chatId = `timeskip:${randomBytes(6).toString('hex')}`;
    // The answer is a stream that starts at once and carries a beat every 15 s: a turn on a slow computer can run for many minutes with
    // nothing to say, and a caller that hears no byte for five minutes gives up (that was "The assistant could not be reached").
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
      await agent.runTurn({ chatId, message: timeskipRevisionMessage(String(body.prompt ?? '')), workspacePath: cwd, choice: chosen, mode: 'bypass', thinking: 'low', history: [], signal: controller.signal, onFrame: frame => {
        if (frame.type === 'delta') text += frame.text ?? '';
        else if (frame.type === 'error') failure = frame.message;
        else if (frame.type === 'status' && trial) {
          // the assistant's own current step (what it is writing or running) rides along with the job's phase
          trial.step = frame.phase === 'idle' ? null : { code: frame.code, text: frame.text, args: frame.args };
        }
      } });
    } catch (e) { failure = failure ?? e.message; } finally { agent.forget(chatId); clearInterval(beat); if (trial) trial.step = null; }
    if (controller.signal.aborted) failure = failure ?? 'The trial was stopped.';
    write(failure ? { type: 'error', message: failure } : { type: 'result', text: text.slice(-600) });
    res.end();
    return undefined;
  }
  if (path === '/api/timeskip/apply' && method === 'POST') {
    const body = await readBody(req);
    if (forkTs.has(String(body.id ?? ''))) {
      try { return json(res, 200, { apply: forkTs.apply({ id: String(body.id), which: body.which === 'a' ? 'a' : 'b', restore: Boolean(body.restore) }) }); }
      catch (e) { return error(res, 400, e.message); }
    }
    const result = await timeskip.apply({
      id: body.id, workspace: body.workspace ?? null,
      dryRun: Boolean(body.dryRun), restore: Boolean(body.restore), attempt: body.attempt ?? null,
    });
    if (!result.ok) {
      // A concurrent user edit is a conflict the caller must see, not a server error to retry.
      return json(res, result.conflict ? 409 : 400, { error: result.error, conflict: Boolean(result.conflict) });
    }
    return json(res, 200, { apply: result.apply });
  }
  if (path === '/api/tasks' && method === 'GET') return json(res, 200, { tasks: tasks.list() });
  // Preview with exactly the same time-zone and DST handling as a saved schedule.
  if (path === '/api/tasks/next' && method === 'GET') {
    try {
      const field = key => url.searchParams.get(key);
      const schedule = validateTask({ title: 'Preview', prompt: 'Preview', frequency: field('frequency'),
        at: field('at'), weekday: field('weekday'), timeZone: field('timeZone') });
      return json(res, 200, { nextRunAt: nextRun(schedule) });
    } catch (e) { return error(res, 400, e.message); }
  }
  if (path === '/api/tasks/draft' && method === 'POST') {
    const body = await readBody(req);
    const description = String(body.description ?? '').trim().slice(0, 12000);
    if (!description) return error(res, 400, 'Describe the task first.');
    const draft = { title: description.slice(0, 70), prompt: description, frequency: /week/i.test(description) ? 'weekly' : /hour/i.test(description) ? 'hourly' : 'daily', at: '09:00', weekday: 1, timeZone: body.timeZone ?? 'UTC', enabled: false, mode: 'plan' };
    if (models.REAL) {
      let text = '', failure = null;
      await runTurn({ message: 'Draft a recurring prompt task from the description below. Return only JSON with title (short), prompt (self-contained; text reasoning only, no file, web, email or external tools), frequency (hourly/daily/weekdays/weekly), at (HH:MM), weekday (0 Sunday to 6 Saturday). Do not claim to execute it. Description: ' + description, signal: AbortSignal.timeout(120000), client: 'Task drafting', onFrame: frame => { if (frame.type === 'delta') text += frame.text ?? ''; if (frame.type === 'error') failure = frame.message; } });
      if (failure) return error(res, 400, failure);
      try {
        // Generated text can suggest timing, never a permission grant, task ID or automatic start.
        const suggestion = JSON.parse(text.replace(/^```(?:json)?\s*|\s*```$/g, '').trim());
        for (const key of ['title', 'prompt', 'frequency', 'at', 'weekday']) {
          if (Object.hasOwn(suggestion, key)) draft[key] = suggestion[key];
        }
      }
      catch { return error(res, 400, 'The model did not return a usable draft. Try again or set up manually.'); }
    }
    try { return json(res, 200, { draft: validateTask(draft), demo: !models.REAL }); }
    catch (e) { return error(res, 400, e.message); }
  }
  if (path === '/api/tasks' && method === 'POST') {
    try { return json(res, 201, tasks.put(await readBody(req))); }
    catch(e) { return error(res, e.code === 'task-changed' ? 409 : 400, e.message); }
  }
  const taskRoute = path.match(/^\/api\/tasks\/([^/]+)(?:\/(run|stop))?$/);
  if (taskRoute) {
    const [, id, action] = taskRoute;
    try {
      const patch = method === 'PATCH' && !action ? await readBody(req) : null;
      const task = tasks.list().find(t => t.id === id);
      if (!task) return error(res, 404, 'Task not found.');
      // Match the exact settings and attempt the user reviewed. Older clients
      // can continue to use the same routes without these optional conditions.
      const version = url.searchParams.get('version'), attempt = url.searchParams.get('attempt');
      if ((version !== null && version !== String(task.version ?? 0)) ||
          (attempt !== null && attempt !== (task.lastRunAt ?? '')))
        return error(res, 409, 'This task changed. Check the latest details and try again.');
      if (patch) return json(res, 200, tasks.put(patch, id));
      if (method === 'DELETE' && !action) return json(res, 200, tasks.remove(id));
      if (method === 'POST' && action === 'run') { if (task.archived) return error(res, 400, 'Restore this task first.'); void tasks.execute(id); return json(res, 202, { accepted:true }); }
      if (method === 'POST' && action === 'stop') { tasks.stop(id); return json(res, 200, { stopped:true }); }
    } catch (e) { return error(res, 400, e.message); }
  }

  // --- health / setup -----------------------------------------------------
  if (path === '/api/health') {
    return json(res, 200, {
      ok: true,
      uptimeSec: Math.round(process.uptime()),
      backend: currentBackend(),
      engine: supervisor.status(),
      clients: hub.size,
    });
  }

  // --- Strata Control: what the installed app runs on, and what it will not do ---------------------
  if (path === '/api/control/status' && method === 'GET') {
    const engine = control ? await control.engine({passive: process.platform === 'win32' && bundledEngineSettled}).catch(e => ({ usable: false, notice: e.message })) : null;
    // the first start copies the engine that came with the app (about a minute): say so instead of "no engine"
    if (engine && !engine.usable && !bundledEngineSettled) engine.notice = 'The engine that came with the app is being set up. This takes a minute the first time.';
    const shapeEngines = Array.isArray(engine?.shapes)
      ? engine.shapes.map(s => ({ shape: s.shape, component: s.component, usable: s.usable === true, version: s.engine?.version ?? null, backend: s.engine?.backend ?? null }))
      : [];
    const anyUsableEngine = Boolean(engine?.usable) || shapeEngines.some(s => s.usable);
    return json(res, 200, {
      packaged: process.env.STRATA_PACKAGED === '1',
      control: control ? { dir: control.control.dir, python: control.control.python, version: control.version, bundle: control.control.bundle } : null,   // control.control: the Control in use now (a first-run update can switch it)
      engine,
      shapeEngines,
      anyUsableEngine,
      engineSetup: !bundledEngineSettled,
      componentsDir: componentsDirectory(),
      acquisition: { forbidden: acquisitionForbidden(), env: process.env.STRATA_NO_ACQUIRE ?? null },
    });
  }
  // The shell (and nothing else) holds the secret that lets it end the host or tell it which window is in use.
  const fromShell = () => {
    const token = process.env.STRATA_SHUTDOWN_TOKEN ?? '';
    return token.length >= 32 && sameSecret(req.headers['x-strata-shutdown'], token);
  };
  // Which window the person is using: the page shows "Quit Strata" in browser mode only.
  if (path === '/api/app/mode' && method === 'GET') return json(res, 200, appUi.state());
  if (path === '/api/app/quit' && method === 'POST') {
    // A web page cannot send this header without the browser asking the host first, and the host refuses pages that are not local (above).
    if (!req.headers['x-strata-client']) return error(res, 403, 'Not allowed.');
    const verdict = appUi.quit();
    return verdict.ok ? json(res, verdict.status, { stopping: true }) : error(res, verdict.status, verdict.error);
  }
  // The shell: the window process registers its updater; or the window could not run and everything moves to a browser tab.
  if (path === '/api/control/ui' && method === 'POST') {
    if (!fromShell()) return error(res, 403, 'Not allowed.');
    const body = await readBody(req);
    try {
      if (body.bridge) appUi.setBridge(body.bridge);
      if (body.mode === 'browser') return json(res, 200, await appUi.switchToBrowser({ url: `http://127.0.0.1:${PORT}/`, reason: body.reason, notice: typeof body.notice === 'string' ? body.notice.slice(0, 300) : '', openPage: body.open !== false }));
      if (body.open === true) return json(res, 200, { ...appUi.state(), opened: await appUi.openPage(`http://127.0.0.1:${PORT}/`) });
      return json(res, 200, appUi.state());
    } catch (err) { return error(res, 400, err.message); }
  }
  // The shell asks for a clean stop (engines this app started are stopped through Control) before it ends the process.
  if (path === '/api/control/shutdown' && method === 'POST') {
    if (!fromShell()) return error(res, 403, 'Not allowed.');
    json(res, 202, { stopping: true });
    setImmediate(() => void shutdown());
    return;
  }

  // Files dropped on the app window (Linux, macOS): the shell hands over the paths, the page fetches each file once (native-drop.mjs).
  if (path === '/api/app/drop' && method === 'POST') {
    if (!fromShell()) return error(res, 403, 'Not allowed.');
    try { return json(res, 200, { files: await nativeDrops.add((await readBody(req)).paths) }); } catch (err) { return error(res, 400, err.message); }
  }
  const dropGet = /^\/api\/app\/drop\/([0-9a-f-]{36})$/.exec(path);
  if (dropGet && method === 'GET') {
    const file = nativeDrops.take(dropGet[1]);
    if (!file) return error(res, 404, 'That file is no longer available. Drop it again.');
    res.writeHead(200, fileResponseHeaders(file.type, file.bytes.length)); res.end(file.bytes); return undefined;
  }

  if (path === '/api/setup' && method === 'GET') return json(res, 200, setupState());
  if (path === '/api/engine/first-run' && method === 'GET') {
    if (!control?.updateCheck) return json(res, 200, { status: 'unavailable', gpus: [] });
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
  if (path === '/api/engine/job' && method === 'GET') {
    // The newest engine download / file install, read without waiting for the native snapshot to connect (the first-run card needs it before that).
    const kinds = ['update-engine', 'install-engine-file'];
    return json(res, 200, { job: native.state().jobs.filter(j => kinds.includes(j.kind)).slice(-1)[0] ?? null });
  }
  if (path === '/api/engine/from-file' && method === 'POST') {
    // The person chose an engine package in the page (the offline path). The bytes come here; Control checks and installs them.
    const name = String(req.headers['x-file-name'] ?? 'engine.tar.gz').replace(/[^A-Za-z0-9._-]/g, '_').slice(-120);
    if (!/\.(tar\.gz|tgz|tar\.xz|zip)$/i.test(name)) return error(res, 400, 'This is not a Strata engine package. Choose the .tar.gz or .zip file from the release page.');
    const folder = join(store.DATA_DIR, 'incoming-engine');
    mkdirSync(folder, { recursive: true, mode: 0o700 });
    const target = join(folder, name);
    try {
      await pipeline(req, createWriteStream(target, { mode: 0o600 }));
      return json(res, 202, await native.operation('install-engine-file', { path: target }));
    } catch (err) {
      try { rmSync(target, { force: true }); } catch { /* best effort */ }
      throw err;
    }
  }
  if (path === '/api/updates/check' && method === 'GET' && control?.updateCheck) return json(res, 200, updateReviews.register(await checkComponentUpdates({ control, appUpdater, appVersion: process.env.STRATA_APP_VERSION || null })));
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

  if (path === '/api/setup/step' && method === 'POST') {
    const body = await readBody(req);
    const s = store.get();
    const step = Math.max(1, Math.min(4, migrateSetup({ step: body.step, flowVersion: body.flowVersion }).step));
    store.update({
      setup: { ...s.setup, flowVersion: 2, complete: false, step, dismissed: !!body.dismissed, choices: { ...s.setup.choices, ...body.choices }, history: [...(s.setup.history ?? []), { step, at: new Date().toISOString() }] },
    });
    const next = setupState();
    hub.send('setup', next);
    return json(res, 200, next);
  }

  if (path === '/api/setup/complete' && method === 'POST') {
    const s = store.get();
    if (!models.library().loaded&&!native.hasLive()) return error(res, 409, 'Load a model before completing setup.');
    store.update({ setup: { ...s.setup, dismissed: false, complete: true, flowVersion: 2, step: 4, completedAt: new Date().toISOString() } });
    const next = setupState();
    hub.send('setup', next);
    return json(res, 200, next);
  }

  // --- hardware -----------------------------------------------------------
  if (path === '/api/hardware') {
    const force = url.searchParams.get('reprobe') === '1';
    const hw = await hardware.detect({ force });
    if (force) monitor.init(hub, hw);
    return json(res, 200, hw);
  }

  // --- models -------------------------------------------------------------
  if (path === '/api/local-models/browse' && method === 'GET') {
    const shortcuts = [{name:'Model directory',path:store.MODELS_DIR},{name:'Home',path:process.env.USERPROFILE??process.env.HOME}].filter(s=>s.path);
    try { return json(res, 200, { ...browseLocalModels(url.searchParams.get('directory') ?? store.MODELS_DIR), shortcuts }); }
    catch (err) { return error(res, 400, err.message); }
  }
  if (path === '/api/local-models/inspect' && method === 'POST') {
    try { const body=await readBody(req); return json(res,200,inspectLocalModel(body.path)); }
    catch (err) { return error(res,400,err.message); }
  }
  if (path === '/api/local-models' && method === 'POST') {
    const body=await readBody(req);
    if(storageChanging)return error(res,409,'Wait for the model folder check to finish.');
    try {
      const preview=inspectLocalModel(body.path),previous=variant(preview.variant.id);
      if(body.name!==undefined){if(typeof body.name!=='string'||!body.name.trim()||body.name.length>160)return error(res,400,'Enter a display name up to 160 characters.');preview.variant.name=body.name.replace(/[\x00-\x1f\x7f]/g,' ').trim();if(!preview.variant.name)return error(res,400,'Enter a display name.');preview.variant.label=`${preview.variant.name} · ${preview.variant.quant}`;}
      if(previous && runtimeModels.hasVariant(previous.id) && JSON.stringify(previous.local)!==JSON.stringify(preview.variant.local))return error(res,409,'Unload this local model before replacing its file reference.');
      localModels.add(preview);
      return json(res,200,{library:runtimeModels.libraryState(models.localModelAdded()),variantId:preview.variant.id});
    } catch (err) { return error(res,400,err.message); }
  }
  if (path === '/api/storage/models-directory' && method === 'POST') {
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
        engine.markStopped(); monitor.idle('Model directory changed');
      }
      models.init(hub);
      const images = await imageModels.rescan(changed);
      const hw = await hardware.detect({ force: true });
      const library = runtimeModels.libraryState(models.library());
      hub.send('models', library); hub.send('setup', setupState()); hub.send('engine', await engine.config());
      return json(res, 200, { library, imageModels: images, runtime: runtimeState(), hardware: hw, setup: setupState() });
    } catch (err) { return error(res, 400, err.message); }
    finally { storageChanging = false; hub.send('models', models.library()); hub.send('setup', setupState()); }
  }
  if (path === '/api/image-models' && method === 'GET') return json(res, 200, imageModels.library());
  if (path === '/api/image-models' && method === 'PATCH') {
    const body = await readBody(req);
    return json(res, 200, imageModels.select(body.selected));
  }
  if (path === '/api/image-models/apply' && method === 'POST') return json(res, 200, imageModels.apply());
  const imageMatch = /^\/api\/image-models\/(q4|q5|q6|q8)\/(install|cancel)$/.exec(path);
  if (imageMatch && method === 'POST') {
    const [, id, action] = imageMatch;
    return json(res, 200, action === 'install' ? imageModels.install(id) : await imageModels.cancel(id));
  }
  if(path==='/api/runtime' && method==='GET')return json(res,200,runtimeState());
  if(path==='/api/runtime/plan' && method==='POST')return json(res,200,runtimeModels.plan(await readBody(req)));
  if(path==='/api/runtime/load' && method==='POST'){
    const body=await readBody(req);const checked=await engine.validate({...body.config,variantId:body.variantId});
    if(storageChanging)return error(res,409,'Wait for the model folder check to finish.');
    if(!checked.ok)return error(res,400,checked.issues.filter(i=>i.level==='error').map(i=>i.message).join(' '));
    if(models.REAL)return error(res,409,'This native host supports one model on automatic GPU placement.');
    try{const plan=runtimeModels.plan(body);if(!plan.allowed)return error(res,409,'This model does not fit the selected setup.');for(const instance of native.state().instances)await native.unload(instance.id);return json(res,200,runtimeModels.load(body));}catch(err){return error(res,409,err.message);}
  }
  const runtimeMatch=/^\/api\/runtime\/([^/]+)\/(unload|default)$/.exec(path);
  if(runtimeMatch && method==='POST'){
    const [,id,action]=runtimeMatch;runtimeState();
    if(models.REAL && action==='unload'){
      const instance=runtimeModels.state().instances.find(i=>i.id===id);
      if(!instance)return error(res,404,'This model is no longer loaded.');
      if(serving.state().requests.some(r=>r.instanceId===id && ['queued','generating'].includes(r.state)))return error(res,409,'Finish or cancel this model’s requests first.');
      await models.unload();engine.markStopped();hub.send('engine',await engine.config());runtimeState();return json(res,200,runtimeState());
    }
    try{return json(res,200,action==='unload'?runtimeModels.unload(id):runtimeModels.setDefault(id));}
    catch(err){return error(res,409,err.message);}
  }
  if (path === '/api/models' && method === 'GET') return json(res, 200, runtimeModels.libraryState(models.library()));

  const modelMatch = /^\/api\/models\/([^/]+)(?:\/(install|cancel|load))?$/.exec(path);
  if (modelMatch) {
    const [, id, action] = modelMatch;
    if (method === 'DELETE') {if(runtimeModels.hasVariant(id))return error(res,409,'Unload every instance of this model before deleting its files.');return json(res, 200, runtimeModels.libraryState(models.remove(id)));}
    if (method === 'POST' && action === 'install') { try { return json(res, 200, runtimeModels.libraryState(await models.install(id))); } catch (err) { return error(res, err.status ?? 500, err.message); } }
    if (method === 'POST' && action === 'cancel') return json(res, 200, runtimeModels.libraryState(models.cancel(id)));
    if (method === 'POST' && action === 'load') {
      const hw = await hardware.detect();
      if(storageChanging)return error(res,409,'Wait for the model folder check to finish.');
      if(!models.REAL){
        const config={beginner:store.get().beginner,expert:engine.params(),extra:store.get().configExtra??{}};
        const gpuIds=hw.gpus.filter(g=>g.usable!==false&&g.backend!=='cpu'&&g.vendor!=='cpu'&&!g.software).map(g=>g.id??`${g.vendor}:${g.index}`);
        try{const choice={variantId:id,gpuIds,config,executionMode:'single'};const plan=runtimeModels.plan(choice);if(!plan.allowed)throw new Error('This model does not fit the selected setup.');for(const instance of native.state().instances)await native.unload(instance.id);runtimeModels.load(choice);}
        catch(err){return error(res,409,err.message);}
        await monitor.setModel(id);engine.markRunning(hw.accelerator.backend);hub.send('engine',await engine.config());
        return json(res,200,runtimeModels.libraryState(models.library()));
      }
      // Strata's own engine only: 0.2.14 started a llama.cpp llama-server here (an imported GGUF, the starter list) in the real-engine mode
      return error(res,409,'Strata runs models only on its own engine, so this model can\'t load here. Open Models and choose a model there, or use "Use a local GGUF…" for a file you already have.');
    }
  }

  if (path === '/api/models/unload' && method === 'POST') {
    if(!models.REAL && runtimeModels.state().defaultId){runtimeModels.unload(runtimeModels.state().defaultId);return json(res,200,runtimeModels.libraryState(models.library()));}
    const lib = await models.unload({ onPhase: () => monitor.idle('Model unloaded') });
    engine.markStopped();
    hub.send('engine', await engine.config());
    return json(res, 200, runtimeModels.libraryState(lib));
  }

  // --- engine -------------------------------------------------------------
  if (path === '/api/engine' && method === 'GET') return json(res, 200, await engine.config());
  if (path === '/api/engine' && method === 'PATCH') {
    const body = await readBody(req);
    const checked = await engine.validate(body);
    if (!checked.ok) return error(res, 400, checked.issues.filter(i => i.level === 'error').map(i => i.message).join(' '));
    const cfg = await engine.patch(body);
    if (body.beginner?.contextLength) {
      monitor.setContextMax(CONTEXT_TOKENS[body.beginner.contextLength] ?? 32768);
    }
    return json(res, 200, cfg);
  }
  if (path === '/api/engine/restart' && method === 'POST') {
    monitor.idle('Engine restarting');
    const cfg = await engine.restart();
    monitor.setModel(store.get().loaded);
    return json(res, 200, cfg);
  }
  if (path === '/api/engine/reset' && method === 'POST') return json(res, 200, await engine.reset());
  if (path === '/api/engine/validate' && method === 'POST') {
    const body = await readBody(req);
    return json(res, 200, await engine.validate(body ?? {}));
  }
  if (path === '/api/engine/status' && method === 'GET') return json(res, 200, supervisor.status());
  if (path === '/api/engine/logs' && method === 'GET') {
    return json(res, 200, {
      logs: supervisor.logs(Number(url.searchParams.get('limit') ?? 200)),
      status: supervisor.status(),
    });
  }
  if (path === '/api/engine/stop' && method === 'POST') {
    const status = await supervisor.stop();
    store.update({ loaded: null });
    monitor.idle('Model unloaded');
    engine.markStopped();
    hub.send('engine', await engine.config());
    hub.send('models', models.library());
    return json(res, 200, status);
  }
  if (path === '/api/engine/export' && method === 'GET') return json(res, 200, await engine.exportConfig());

  // --- serving ------------------------------------------------------------
  if (path === '/api/serving/tunnel' && method === 'GET') return json(res, 200, await cloudflare.inspect());
  if (path === '/api/serving/tunnel' && method === 'POST') {
    try { const body = await readBody(req); if (body.action === 'stop') await cloudflare.stop(); else if (body.action === 'start') await cloudflare.start(body); else if (body.action === 'prepare') await cloudflare.prepare(); else throw new Error('Unknown tunnel action.'); return json(res, 200, serving.state()); }
    catch(e) { return error(res, 400, e.message); }
  }
  if (path === '/api/monitor/snapshot' && method === 'POST') {
    try { const body = await readBody(req, 25 * 1024 * 1024); return json(res, 200, await saveSnapshot(body.data)); }
    catch(e) { return error(res, 400, e.message); }
  }
  if (path === '/api/serving/share' && method === 'POST') {
    try { const body = await readBody(req); if (body.enabled === true) await localShare.start(); else await localShare.stop(); serving.rememberSharing(body.enabled === true); return json(res, 200, serving.state()); }
    catch(e) { return error(res, 400, e.message); }
  }
  if (path === '/api/serving' && method === 'GET') return json(res, 200, serving.state());
  if (path === '/api/serving' && method === 'PATCH') {
    const body = await readBody(req);
    return json(res, 200, serving.patch(body));
  }
  const cancelMatch = /^\/api\/serving\/requests\/([^/]+)\/cancel$/.exec(path);
  if (cancelMatch && method === 'POST') return json(res, 200, serving.cancel(cancelMatch[1]));

  // --- monitor ------------------------------------------------------------
  if (path === '/api/monitor') {
    monitor.watch();
    if (url.searchParams.get('drives') === '1') monitor.watchDrives();
    if (url.searchParams.get('watch') === '1') return json(res, 200, {});
    const snapshot = monitor.snapshot();
    return json(res, 200, url.searchParams.get('monitor') === 'delta' ? hub.monitorSnapshot(snapshot) : snapshot);
  }

  // --- skills / workspace -------------------------------------------------
  if (path === '/api/skills' && method === 'GET') {
    // Re-scan folders, retaining usage and the persisted scope even after a source temporarily disappears.
    skillState = skills(skillState);
    syncAgentSkills();
    return json(res, 200, skillState);
  }
  if (path === '/api/skills' && method === 'POST') {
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
    if (!['127.0.0.1', '::1', '::ffff:127.0.0.1'].includes(req.socket.remoteAddress)) {
      return error(res, 403, 'Open Strata on the host computer to import a skill folder.');
    }
    const body = await readBody(req);
    try {
      if (path === '/api/skills/preview') {
        const typed = await typedFolder(body.path, { isAbsolute });
        const picked = typed ? { path: typed } : await chooseFolder('Choose a skill folder containing SKILL.md');
        if (picked.unavailable) {
          const u = chooserUnavailable(picked);
          return error(res, 501, u.message, { code: u.code });
        }
        if (picked.cancelled) return json(res, 200, { cancelled: true });
        return json(res, 200, await workspaceImports.preview(picked.path));
      }
      const added = await workspaceImports.add(body, (id, edit) => saveNewSkill(id, skillPreferences(body, { enabled: false }), edit));
      publishSkills();
      return json(res, 200, { added, id: `ws-${added}`, skills: skillState });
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
    // A settings failure must leave the skill in place. If archiving fails, keep its existing edits and scope too.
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
    return json(res, 200, skillState);
  }
  const skillMatch = /^\/api\/skills\/([^/]+)$/.exec(path);
  if (skillMatch && method === 'PATCH') {
    const body = await readBody(req);
    const skillId = decodeURIComponent(skillMatch[1]);
    const skill = skillState.find(s => s.id === skillId);
    if (!skill) return error(res, 404, 'Skill not found.');
    try {
      const preferences = skillPreferences(body, skill);
      const edit = { ...store.get().skillEdits?.[skillId], ...skillEdit(body) };
      const row = withSkillSettings(skill, preferences, edit, skill);
      saveSkillSettings(skillId, preferences, edit);
      skillState = skillState.map(s => s.id === skillId ? row : s);
    } catch (e) { return error(res, 400, e.message); }
    publishSkills();
    return json(res, 200, skillState);
  }

  if (path === '/api/workspace') {
    const root = url.searchParams.get('root');
    const found = root ? workspaces.find((w) => w.id === root) : null;
    // A stale id from a saved session falls back to the primary root rather than
    // erroring, so a removed folder cannot break the app.
    return json(res, 200, workspaceListing(found?.path ?? WORKSPACE));
  }

  // --- workspaces ---------------------------------------------------------
  // Read one file for the preview pane. Bounded deliberately: only inside a
  // registered workspace, only text, only up to a size that can be shown.
  if (path === '/api/workspace/file') {
    const rootId = url.searchParams.get('root');
    const rel = url.searchParams.get('path') ?? '';
    const root = (rootId ? workspaces.find((w) => w.id === rootId)?.path : null) ?? WORKSPACE;
    const target = resolve(root, rel);
    // A relative path may not escape its workspace.
    if (target !== resolve(root) && !target.startsWith(resolve(root) + '/')) {
      return error(res, 400, 'That file is outside the workspace.');
    }
    let st;
    try {
      st = statSync(target);
    } catch {
      return error(res, 404, "That file doesn't exist any more.");
    }
    if (!st.isFile()) return error(res, 400, "That's a folder, not a file.");
    const LIMIT = 200 * 1024;
    if (st.size > LIMIT) {
      return json(res, 200, { path: rel, tooLarge: true, sizeKb: st.size / 1024, text: '' });
    }
    let text = '';
    try {
      text = readFileSync(target, 'utf8');
    } catch {
      return json(res, 200, { path: rel, binary: true, sizeKb: st.size / 1024, text: '' });
    }
    // A NUL byte in the first block is the usual signal for a binary file.
    if (text.slice(0, 1024).includes('\u0000')) {
      return json(res, 200, { path: rel, binary: true, sizeKb: st.size / 1024, text: '' });
    }
    return json(res, 200, { path: rel, text, sizeKb: st.size / 1024, updatedAt: st.mtime.toISOString() });
  }

  // The person's own rules for every answer (#5084). A save names the revision it read; another window's newer save is never overwritten.
  if (path === '/api/rules' && method === 'GET') return json(res, 200, userRules.read());
  if (path === '/api/rules' && method === 'PUT') {
    const body = await readBody(req);
    try { return json(res, 200, userRules.write(body.text, body.revision)); } catch (e) { return error(res, e.status ?? 400, e.message, e.code ? { code: e.code } : {}); }
  }

  // The folder a chat works in, and opening its files by path (notes-split-agent8.md).
  if (path === '/api/chat/folder' && method === 'GET') {
    const id = url.searchParams.get('sessionId') ?? '';
    const folder = chatFolders.info(id);
    try { return json(res, 200, { folder, default: chatRoot(id, null, true) }); }
    catch (e) { return json(res, 200, { folder, default: null, error: e.message }); }
  }
  if (path === '/api/chat/folder' && method === 'POST') {
    const body = await readBody(req);
    const id = String(body.sessionId ?? '');
    if (!id) return error(res, 400, 'sessionId is required');
    if (agent.isRunning(id)) return error(res, 409, 'This chat is still working. Stop it or wait for it to finish, then choose the folder.');
    if (body.path === null || body.path === '') { chatFolders.clear(id); return json(res, 200, { folder: null }); }
    try { return json(res, 200, { folder: chatFolders.set(id, body.path) }); } catch (e) { return error(res, 400, e.message); }
  }
  if (path === '/api/files/open' && method === 'POST') {
    const body = await readBody(req);
    try { return json(res, 200, openFile(chatRoot(String(body.sessionId ?? '')), body.path, String(body.how ?? 'app'))); }
    catch (e) { return error(res, e.code === 'outside' ? 403 : 400, e.message); }
  }
  /* Files and pictures dropped or pasted into a chat: multipart, a JSON data address, or raw bytes. A picture comes back with an id the next message names (imageIds). */
  if (path === '/api/chat/upload' && method === 'POST') {
    const sid = url.searchParams.get('sessionId') ?? '';
    if (!sid) return error(res, 400, 'sessionId is required');
    try { const body = await readRaw(req); return json(res, 200, { files: uploads.accept(sid, { body, contentType: req.headers['content-type'], name: url.searchParams.get('name'), stage: url.searchParams.get('stage') === '1' }) }); }
    catch (e) { return error(res, e.code === 'too-big' ? 413 : 400, e.message); }
  }
  const uploadGet = /^\/api\/chat\/upload\/([0-9a-f-]{36})$/.exec(path);
  if (uploadGet && method === 'GET') {
    const img = uploads.image(uploadGet[1]);
    if (!img) return error(res, 404, 'That picture is no longer available.');
    res.writeHead(200, { 'content-type': img.type, 'content-length': img.bytes.length, 'cache-control': 'no-store', 'x-content-type-options': 'nosniff' }); res.end(img.bytes); return undefined;
  }
  if (path === '/api/files/preview' && method === 'GET') {
    const sid = url.searchParams.get('sessionId') ?? '';
    try { return json(res, 200, previewFile(chatRoot(sid), url.searchParams.get('path'), sid)); }
    catch (e) { return error(res, e.code === 'outside' ? 403 : 400, e.message); }
  }
  if (path === '/api/files/raw' && method === 'GET') {
    try { const f = rawFile(chatRoot(url.searchParams.get('sessionId') ?? ''), url.searchParams.get('path')); res.writeHead(200, fileResponseHeaders(f.mime, f.bytes.length)); res.end(f.bytes); return undefined; }
    catch (e) { return error(res, e.code === 'outside' ? 403 : 400, e.message); }
  }
  /* A message too large for the model's window, made small enough to send: its text as a file in the chat's folder, or a shortened preview (oversize.mjs). */
  if (path === '/api/chat/oversize' && method === 'POST') {
    const body = await readBody(req, 12 * 1024 * 1024);
    const text = String(body.text ?? '');
    if (!text.trim()) return error(res, 400, 'text is required');
    let instance = null;
    try { instance = native.resolveInstance(body.nativeModelId ?? native.state().defaultId); } catch { /* no local model: the length alone decides */ }
    try { return json(res, 200, await prepareOversized({ mode: body.mode === 'file' ? 'file' : 'preview', text, root: chatRoot(String(body.sessionId ?? '')), instance })); }
    catch (e) { return error(res, 400, 'The message could not be prepared. Try a shorter message.'); }
  }
  /* "Attach as context": the file is named in the next message of the chat, so the assistant reads it again. */
  if (path === '/api/chat/attachments' && method === 'GET') return json(res, 200, { files: chatAttachments.list(url.searchParams.get('sessionId') ?? '') });
  if (path === '/api/chat/attachments' && method === 'POST') {
    const body = await readBody(req); const id = String(body.sessionId ?? '');
    try { const file = resolveChatFile(chatRoot(id), body.path); return json(res, 200, { files: body.remove === true ? chatAttachments.remove(id, file) : chatAttachments.add(id, file) }); }
    catch (e) { return error(res, e.code === 'outside' ? 403 : 400, e.message); }
  }
  if (path === '/api/files/path' && method === 'GET') {
    try { const p = resolveChatFile(chatRoot(url.searchParams.get('sessionId') ?? ''), url.searchParams.get('path')); return json(res, 200, { path: p }); }
    catch (e) { return error(res, e.code === 'outside' ? 403 : 400, e.message); }
  }
  if (path === '/api/workspaces' && method === 'GET') {
    return json(res, 200, { workspaces });
  }

  if (path === '/api/workspaces' && method === 'POST') {
    const body = await readBody(req);
    const target = resolve(String(body.path ?? '').trim().replace(/^~/, store.HOME));
    if (!target) return error(res, 400, 'Choose a folder first.');
    let st;
    try {
      st = statSync(target);
    } catch {
      return error(res, 400, "That folder doesn't exist.");
    }
    if (!st.isDirectory()) return error(res, 400, "That's a file, not a folder.");
    if (workspaces.some((w) => w.path === target)) {
      return error(res, 400, 'That folder is already in your workspaces.');
    }
    const ws = {
      id: `ws_${Math.random().toString(36).slice(2, 8)}`,
      name: basename(target) || target,
      path: target,
    };
    workspaces = [...workspaces, ws];
    saveWorkspaces();
    return json(res, 200, ws);
  }

  /* A workspace's name is only what the sidebar shows; its folder stays. */
  if (path.startsWith('/api/workspaces/') && method === 'PATCH') {
    const id = path.split('/')[3];
    const body = await readBody(req);
    const name = String(body.name ?? '').trim().slice(0, 80);
    if (!name) return error(res, 400, 'Type a name for this workspace.');
    const at = workspaces.findIndex(w => w.id === id);
    if (at < 0) return error(res, 404, 'That workspace is not in your list.');
    workspaces = workspaces.map((w, i) => (i === at ? { ...w, name } : w));
    saveWorkspaces();
    return json(res, 200, workspaces[at]);
  }

  if (path.startsWith('/api/workspaces/') && method === 'DELETE') {
    const id = path.split('/')[3];
    if (id === workspaces[0]?.id) {
      return error(res, 400, 'The first workspace cannot be removed.');
    }
    const removed = workspaces.find((w) => w.id === id);
    workspaces = workspaces.filter((w) => w.id !== id);
    saveWorkspaces();
    if (removed?.path && !workspaces.some((w) => w.path === removed.path)) {
      try { await workspaceIndexManager.removeWorkspace(removed.path); } catch { /* best effort */ }
      try { cognitiveMemoryStore.forgetWorkspace?.(removed.path); } catch { /* best effort */ }
    }
    return json(res, 200, { ok: true });
  }

  // A native folder chooser. Asking someone who finds computers daunting to type
  // an absolute path is not a real option, so this borrows the system dialog.
  if (path === '/api/workspaces/pick' && method === 'POST') {
    try {
      const typed = await typedFolder((await readBody(req)).path, { isAbsolute });
      const picked = typed ? { path: typed } : await chooseFolder('Choose a folder for Strata');
      if (picked.unavailable) {const u=chooserUnavailable(picked);return error(res,501,u.message,{code:u.code});};
      if (picked.cancelled) return json(res, 200, { cancelled: true });
      return json(res, 200, { path: picked.path });
    } catch (e) {
      return error(res, 400, e.message);
    }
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
    if (!['127.0.0.1', '::1', '::ffff:127.0.0.1'].includes(req.socket.remoteAddress)) {
      return error(res, 403, 'Open the local Strata app to manage Context Optimizer.');
    }
    if (path === '/api/agent/context-optimizer' && method === 'GET') return json(res, 200, optimizerSettings());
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
      return json(res, 200, { ok, durationMs: Math.round(performance.now() - start) });
    }
    store.update({ agentChat: { ...(store.get().agentChat ?? {}), contextOptimizer: config } });
    return json(res, 200, config);
  }
  if (path === '/api/agent/compaction' && method === 'GET') return json(res, 200, compactionView());
  if (path === '/api/agent/helper-limit' && method === 'GET') return json(res, 200, { helperLimitMin: helperLimitMin(store.get().agentChat?.helperLimitMin) });
  if (path === '/api/agent/helper-limit' && method === 'POST') {
    const body = await readBody(req);
    const value = body?.helperLimitMin ?? null;
    if (value !== null && helperLimitMin(value) === null) return error(res, 400, 'helperLimitMin is 30, 60 or 120 (minutes), or null for Off.');
    store.update({ agentChat: { ...(store.get().agentChat ?? {}), helperLimitMin: helperLimitMin(value) } });
    return json(res, 200, { helperLimitMin: helperLimitMin(value) });
  }
  if (path === '/api/agent/compaction' && method === 'POST') {
    const body = await readBody(req);
    const saved = store.get().agentChat ?? {};
    const next = { ...saved };
    for (const [name, min, max] of [['thresholdRatio', 0.1, 0.99], ['headroomFraction', 0, 0.5]]) {
      if (!Object.hasOwn(body, name)) continue;
      if (body[name] === null) { next[name] = null; continue; }
      const value = compactionNumber(body[name], min, max);
      if (value === null) return error(res, 400, `${name} is a fraction between ${min} and ${max}, or null for automatic.`);
      next[name] = value;
    }
    store.update({ agentChat: next });
    setCompactionChoice(next);
    return json(res, 200, compactionView());
  }
  // The assistant's model requests, with the person's Response settings added (llm-shape.mjs). This computer only.
  const llmRoute = /^\/api\/internal\/agent-llm\/([A-Za-z0-9_.~-]+)(\/.*)$/.exec(path);
  if (llmRoute) { llmProxy(req, res, llmRoute[1], llmRoute[2] + (url.search ?? '')); return undefined; }
  // The goal bar (notes-split-agent3.md): the state, and the instant actions. Resume runs rounds, so it is a chat stream with {goalAction:'resume'}.
  if (path === '/api/goal' && method === 'GET') {
    try { return json(res, 200, { goal: await agent.goalState(url.searchParams.get('chatId') ?? '') }); } catch (e) { return error(res, 400, e.message); }
  }
  const goalAct = /^\/api\/goal\/(pause|edit|clear)$/.exec(path);
  if (goalAct && method === 'POST') {
    const body = await readBody(req);
    try { return json(res, 200, await agent.goalControl({ chatId: String(body.chatId ?? body.sessionId ?? ''), action: goalAct[1], text: body.text })); } catch (e) { return error(res, 400, e.message); }
  }
  // Plans (notes-split-agent6.md): the plan of a chat, and the instant actions. "Start as goal" streams, so it is /api/plan/start-goal below.
  if (path === '/api/plan' && method === 'GET') return json(res, 200, { plan: agent.planState(url.searchParams.get('sessionId') ?? url.searchParams.get('chatId') ?? '') });
  const planAct = /^\/api\/plan\/(approve|edit|reject)$/.exec(path);
  if (planAct && method === 'POST') {
    const body = await readBody(req);
    const chatId = String(body.sessionId ?? body.chatId ?? '');
    // Every edit keeps the plan ID. Check the exact revision the person reviewed before accepting an action.
    if (body.expectedUpdatedAt && agent.planState(chatId)?.updatedAt !== body.expectedUpdatedAt)
      return error(res, 409, 'This plan changed. Review the latest version in this chat.');
    try { return json(res, 200, agent.planControl({ chatId, planId: typeof body.planId === 'string' ? body.planId : null, action: planAct[1], steps: body.steps, title: body.title })); }
    catch (e) { return error(res, e.code === 'plan-gone' || e.code === 'plan-used' ? 409 : 400, e.message); }
  }
  if (path === '/api/chat/pause-for-update' && method === 'POST') {
    try { return json(res, 200, await agent.prepareForUpdate()); }
    catch (e) { return error(res, 409, e.message); }
  }
  // Lift a pause nobody followed with an update (#7099). While "Update Strata" runs, the job itself resumes or keeps the pause when it ends.
  if (path === '/api/chat/resume-after-update' && method === 'POST') {
    if (native.state().jobs.some(j => j.kind === 'update-strata' && j.state === 'running')) return error(res, 409, 'A Strata update is running. Agent work resumes when it ends, unless the app restarts.');
    try { return json(res, 200, await agent.resumeAfterUpdate()); }
    catch (e) { return error(res, 500, e.message); }
  }
  // A follow-up for the live parent on the same Harness session.
  if (path === '/api/chat/steer' && method === 'POST') {
    const { sessionId, requestId, message } = await readBody(req);
    if (!validChatId(sessionId)) return error(res, 400, 'That is not a chat id.');
    try { return json(res, 200, await agent.steerMessage({ chatId: sessionId, requestId, text: message })); }
    catch (e) { return error(res, e.code === 'steer-idle' ? 409 : e.code === 'turn-changed' ? 412 : e.code === 'steer-empty' ? 400 : 502, e.message); }
  }
  // Messages typed while a goal runs: queued (shown as queued), taken back, or listed.
  if (path === '/api/chat/queue' && method === 'GET') return json(res, 200, agent.takeQueue(url.searchParams.get('sessionId') ?? '', { release: url.searchParams.get('release') === '1' }));
  if (path === '/api/chat/queue' && method === 'POST') {
    const body = await readBody(req);
    try { return json(res, 200, agent.queueMessage({ chatId: String(body.sessionId ?? ''), requestId: body.requestId, text: body.message })); }
    catch (e) { return error(res, e.code === 'queue-idle' ? 409 : e.code === 'turn-changed' ? 412 : 400, e.message); }
  }
  // The person's answer to a question the agent asked, or a skip (#4244).
  if (path === '/api/chat/answer' && method === 'POST') {
    const body = await readBody(req);
    try { return json(res, 200, await agent.answerQuestion({ chatId: String(body.sessionId ?? ''), requestId: body.requestId, callId: String(body.callId ?? ''), answers: body.answers, skip: body.skip === true })); }
    catch (e) { return error(res, e.code === 'question-gone' ? 409 : 400, e.message); }
  }
  if (path === '/api/chat/helpers' && method === 'GET') {
    const sessionId = url.searchParams.get('sessionId');
    if (!validChatId(sessionId)) return error(res, 400, 'That is not a chat id.');
    return json(res, 200, helperRecords.read(sessionId));
  }
  if (path === '/api/chat/helpers' && method === 'POST') {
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
    if (!ids.length && action === 'restore') return json(res, 200, records);
    if (!ids.length) return error(res, 409, 'No helpers could be updated. A helper that is still running must finish or be stopped first.');
    return json(res, 200, helperRecords.archive(sessionId, ids, action === 'archive'));
  }
  // A message for one helper (#4749). A receipt means the Harness accepted it for delivery.
  if (path === '/api/chat/helper' && method === 'POST') {
    const { sessionId, helperId, message, delivery } = await readBody(req);
    if (!validChatId(sessionId) || !validHelperId(helperId)) return error(res, 400, 'That helper is not known.');
    if (recordFor(helperRecords.read(sessionId), helperId)?.archived &&
        !(agent.isRunning(sessionId) && busyHelper(agent.helperState(sessionId, helperId)))) {
      return error(res, 409, 'Restore this helper before sending it a message.');
    }
    const text = typeof message === 'string' ? message.trim().slice(0, 8000) : '';
    let receipt;
    try { receipt = await agent.messageHelper({ chatId: sessionId, helperId, text, delivery }); }
    catch (e) { return error(res, e.code === 'helper-idle' || e.code === 'helper-refused' ? 409 : 400, e.message); }
    try {
      return json(res, 200, { ...receipt, message: helperRecords.message(sessionId, helperId, receipt, text) });
    } catch (err) {
      // The helper already has the message. Returning a delivery error would invite a duplicate.
      console.warn('[strata] Could not save helper message history:', err.code);
      return json(res, 200, { ...receipt, historySaved: false });
    }
  }
  if (path === '/api/chat/helper/stop' && method === 'POST') {
    const body = await readBody(req);
    try { return json(res, 200, await agent.stopHelper({ chatId: String(body.sessionId ?? ''), helperId: body.helperId })); }
    catch (e) { return error(res, e.code === 'helper-gone' ? 409 : 400, e.message); }
  }
  if (path === '/api/chat/helper/window' && method === 'POST') {
    const { sessionId, helperId, name } = await readBody(req);
    if (!validChatId(sessionId) || !validHelperId(helperId)) return error(res, 400, 'That helper is not known.');
    try { return json(res, 200, await appUi.openHelper(sessionId, helperId, String(name ?? '').slice(0, 80))); }
    catch (e) { return error(res, 502, e.message); }
  }
  if (path === '/api/chat/helper/state' && method === 'GET') {
    const sessionId = url.searchParams.get('sessionId') ?? '';
    const helperId = url.searchParams.get('helperId') ?? '';
    if (!validChatId(sessionId) || !validHelperId(helperId)) return error(res, 400, 'That helper is not known.');
    const recent = agent.helperState(sessionId, helperId);
    const active = agent.isRunning(sessionId);
    if (recent && active) return json(res, 200, { agent: recent, active });
    return json(res, 200, { agent: chatHelperRow(sessionId, helperId, await savedChat(sessionId)), active });
  }
  if (path === '/api/chat/queue/cancel' && method === 'POST') {
    const body = await readBody(req);
    try { return json(res, 200, agent.cancelQueued({ chatId: String(body.sessionId ?? ''), id: String(body.id ?? '') })); }
    catch (e) { return error(res, e.code === 'queue-gone' ? 409 : 400, e.message); }
  }
  if (path === '/api/agent/tools' && method === 'GET') return json(res, 200, agentTools.view());
  if (path === '/api/agent/tools' && method === 'PUT') {
    try { return json(res, 200, agentTools.update(await readBody(req))); } catch (e) { return error(res, 400, e.message); }
  }
  if (path === '/api/agent/tools/custom' && method === 'POST') {
    try { return json(res, 200, agentTools.addCustom(await readBody(req))); } catch (e) { return error(res, 400, e.message); }
  }
  const customToolRoute = /^\/api\/agent\/tools\/custom\/([A-Za-z0-9_-]+)$/.exec(path);
  if (customToolRoute && method === 'PATCH') {
    try { return json(res, 200, agentTools.editCustom(customToolRoute[1], await readBody(req))); } catch (e) { return error(res, 400, e.message); }
  }
  if (customToolRoute && method === 'DELETE') {
    try { return json(res, 200, agentTools.removeCustom(customToolRoute[1])); } catch (e) { return error(res, 400, e.message); }
  }
  if (path === '/api/agent/pending' && method === 'GET') {
    const params = new URL(req.url, 'http://x').searchParams;
    // No chat named: every chat with an approval waiting (the task board lists them without opening each chat).
    if (!params.has('chatId')) return json(res, 200, { chats: agent.pendingAll() });
    return json(res, 200, { pending: agent.pendingFor(params.get('chatId') ?? '') });
  }
  /* Approve / Deny a tool the agent asked about. The answer reaches the Harness approval for exactly
     that chat and call; a stale or foreign id is refused. */
  if (path === '/api/chat/approval' && method === 'POST') {
    const b = await readBody(req);
    if (typeof b.sessionId !== 'string' || typeof b.toolId !== 'string' || !['approve', 'deny'].includes(b.decision)) return error(res, 400, 'sessionId, toolId and decision (approve or deny) are required');
    if (!b.approvalKey || typeof b.approvalKey !== 'string') return error(res, 409, 'Review the current request before answering.');
    if (b.decision === 'approve') {
      try {
        const cwd = agent.workingFolder?.(b.sessionId);
        if ((b.expectedFolder && resolve(b.expectedFolder) !== resolve(chatRoot(b.sessionId))) || (cwd && resolve(cwd) !== resolve(chatRoot(b.sessionId)))) return error(res, 409, 'This folder changed. Review the action again.');
      } catch (e) { return error(res, 409, e.message); }
    }
    try { return json(res, 200, await agent.approve({ chatId: b.sessionId, requestId: b.requestId, callId: b.toolId, decision: b.decision, approvalKey: b.approvalKey, requestedAt: b.requestedAt })); }
    catch (e) { return error(res, e.code === 'approval-gone' ? 409 : 400, e.message); }
  }
  /* The desktop shell's own choices (#3402, #3477): the port it asks for, the tray, and a desktop notification through the shell. */
  if (path === '/api/locale' && method === 'GET') return json(res, 200, systemLocale());
  if (path === '/api/shell' && method === 'GET') return json(res, 200, await shellState());
  if (path === '/api/shell/tray' && method === 'POST') {
    const b = await readBody(req);
    const flags = typeof b.quit === 'string' ? { quit: b.quit.slice(0, 128) } : {
      latest: typeof b.latest === 'string' ? b.latest.slice(0, 200) : '',
      update: b.update === true ? '1' : '0', downloads: b.downloads === true ? '1' : '0',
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
    try { writeShellPrefs(b); } catch (e) { return error(res, 400, e.message); }
    if ('autoStart' in (b ?? {}) && shellNotifier) void shellNotifier.setAutoStart(b.autoStart === true).catch(() => {});
    return json(res, 200, await shellState());
  }
  if (path === '/api/shell/notify' && method === 'POST') {
    const b = await readBody(req);
    if (!shellNotifier || typeof b.title !== 'string') return json(res, 200, { shown: false });
    try { return json(res, 200, await shellNotifier.notify({ title: b.title, body: String(b.body ?? '') })); } catch { return json(res, 200, { shown: false }); }
  }
  if (path === '/api/shell/title' && method === 'POST') {
    const b = await readBody(req);
    if (!shellNotifier || typeof b.title !== 'string') return json(res, 200, { updated: false });
    try { return json(res, 200, await shellNotifier.setTitle(b.title)); } catch { return json(res, 200, { updated: false }); }
  }
  /* The person changed the chat's mode while a turn runs: it applies to the next tool call, goal and helpers included. */
  if (path === '/api/chat/mode' && method === 'POST') {
    const b = await readBody(req);
    if (typeof b.sessionId !== 'string' || !['manual', 'plan', 'bypass'].includes(b.mode)) return error(res, 400, 'sessionId and mode (manual, plan or bypass) are required');
    if (!b.requestId || typeof b.requestId !== 'string') return error(res, 409, 'Review the current reply before changing its mode.');
    try { return json(res, 200, await agent.setMode(b.sessionId, b.mode, b.requestId)); } catch (e) { return error(res, e.code === 'mode-unavailable' ? 409 : 502, e.message); }
  }
  if (path === '/api/chat/title' && method === 'POST') {
    const b = await readBody(req);
    const prompt = String(b?.prompt ?? '').trim();
    if (!prompt) return error(res, 400, 'prompt is required');
    const answer = String(b?.answer ?? '').trim();
    const messages = buildTitleMessages(prompt, answer);
    let instance = null;
    // A background chat can finish after the selected model changed. Never retarget its title.
    if (b.boundProvider && !b.remoteModel && !b.nativeModelId) return json(res, 200, { title: null });
    if (b.boundProvider ? !b.remoteModel && b.nativeModelId : native.hasLive() || b.nativeModelId) {
      try { instance = native.resolveInstance(b?.nativeModelId ?? native.state().defaultId); } catch { instance = null; }
      if (b.boundProvider && instance?.id !== b.nativeModelId) return json(res, 200, { title: null });
    }
    if (instance && skipAutoTitle(instance)) return json(res, 200, { title: null });   // one slot: the request would replace the chat the agent works in (title-policy.mjs)
    if (instance) {
      try {
        const r = await fetch(`http://127.0.0.1:${instance.port}/v1/chat/completions`, {
          method: 'POST',
          headers: { 'content-type': 'application/json', authorization: `Bearer ${instance.key}` },
          signal: AbortSignal.timeout(10000),
          body: JSON.stringify({ model: instance.apiModelId, messages, temperature: 0.2, reasoning_effort: 'none', max_tokens: 24, stream: false }),
        });
        if (!r.ok) return json(res, 200, { title: null });
        const payload = await r.json().catch(() => null);
        const content = payload?.choices?.[0]?.message?.content ?? '';
        return json(res, 200, { title: cleanGeneratedTitle(content) });
      } catch {
        return json(res, 200, { title: null });
      }
    }
    if (b?.remoteModel?.connectionId && b?.remoteModel?.modelId) {
      try {
        let collected = '';
        await modelProviders.stream({
          selection: b.remoteModel,
          message: messages[1].content,
          history: [],
          thinking: 'off',
          systemPrompt: messages[0].content,
          signal: AbortSignal.timeout(10000),
          onFrame: frame => { if (frame.type === 'delta' && typeof frame.text === 'string') collected += frame.text; },
        });
        return json(res, 200, { title: cleanGeneratedTitle(collected) });
      } catch {
        return json(res, 200, { title: null });
      }
    }
    return json(res, 200, { title: null });
  }
  /* A page that has just loaded asks which chats have a turn running (a reload does not stop a turn), and takes one over again: the catch-up
     of what was said while no page was there, then the live frames, as on /api/chat/stream. A turn that ended while the page was away
     (the page names it by requestId) is sent once, whole. 404 when there is nothing to take over. */
  if (path === '/api/chat/active' && method === 'GET') return json(res, 200, { turns: agent.runningTurns(), woken: agent.wokenTurns() });
  if (path === '/api/chat/attach' && method === 'POST') {
    const b = await readBody(req);
    if (typeof b.sessionId !== 'string' || !b.sessionId) return error(res, 400, 'sessionId is required');
    if (!validTurnId(b.requestId)) return error(res, 400, 'A request ID is required to reconnect.');
    const controller = new AbortController();
    res.on('close', () => { if (!res.writableEnded) controller.abort(); });
    let started = false;
    const write = frame => {
      if (res.writableEnded || res.destroyed) return;
      if (!started) { started = true; res.writeHead(200, { 'content-type': 'application/x-ndjson; charset=utf-8', 'cache-control': 'no-cache, no-transform', connection: 'keep-alive' }); keepStreamAlive(res); }
      res.write(`${JSON.stringify(frame)}
`);
    };
    const attached = agent.attach({ chatId: b.sessionId, requestId: b.requestId, onFrame: write, signal: controller.signal });
    if (!attached) {
      // The old host may be gone. Reading a checkpoint must never start a model,
      // approve a tool or replay the prompt. EOF marks a partial answer.
      const frames = await chatRecovery.replay(b.sessionId, b.requestId, savedChat);
      if (!frames) return error(res, 404, 'There is no turn to take over.', { code: 'no-turn' });
      for (const frame of frames) write(frame);
      res.end();
      return;
    }
    await Promise.race([attached.ended, new Promise(r => controller.signal.addEventListener('abort', r, { once: true }))]);
    if (!res.writableEnded) res.end();
    return undefined;
  }
  /* Stop one chat's turn. Resolves once the turn has really ended, not when the cancel was admitted. */
  if (path === '/api/chat/stop' && method === 'POST') {
    const b = await readBody(req);
    if (typeof b.sessionId !== 'string') return error(res, 400, 'sessionId is required');
    if (b.requestId !== undefined && !validTurnId(b.requestId)) return error(res, 400, 'Invalid request ID.');
    // A Time-skip trial of this chat is stopped by the same Stop button (and cleans up its copies).
    const trialId = trialByChat.get(b.sessionId);
    if (trialId && b.requestId === undefined) return json(res, 200, { stopped: await stopTrial(trialId), ended: 'time-skip' });
    try { return json(res, 200, await agent.stop(b.sessionId, { requestId: b.requestId })); } catch (e) { return error(res, 502, e.message); }
  }

  // --- chat ---------------------------------------------------------------
  if ((path === '/api/chat/stream' || path === '/api/plan/start-goal') && method === 'POST') {
    const body = await readBody(req,12*1024*1024);
    if (body.requestId !== undefined && !validTurnId(body.requestId)) return error(res, 400, 'Invalid request ID.');
    if (path === '/api/plan/start-goal') { body.message = '/plan start'; if (typeof body.planId !== 'string') return error(res, 400, 'planId is required'); }
    let images;try{const named=Array.isArray(body.imageIds)&&body.imageIds.length?uploads.dataUrls(typeof body.sessionId==='string'?body.sessionId:'',body.imageIds):[];images=validateChatImages([...(Array.isArray(body.images)?body.images:[]),...named]);}catch(e){return error(res,400,e.message);}
    if(images.length&&body.remoteModel){const own=modelProviders.withSecrets().find(c=>c.id===body.remoteModel.connectionId);const row=own?.models.find(m=>m.id===body.remoteModel.modelId);const refused=await pictureRefusal(own,row);if(refused)return error(res,409,refused);}
    else if(images.length){let selected;try{selected=native.resolveInstance(body.nativeModelId??native.state().defaultId);}catch(e){return error(res,409,e.message);}if(!selected.vision)return error(res,409,selected.visionReady===false?'Picture reading for this version comes later.':'This model was started without picture reading. Open Models, turn on Read pictures and load it again, or choose a model that reads pictures.');}
    // The goal bar's Resume has no words of its own: it is the same turn as "/goal resume".
    const message = body.goalAction === 'resume' ? '/goal resume' : String(body.message ?? '').trim();
    if (!message) return error(res, 400, 'message is required');
    /* Which workspace the caller is in, so a skill narrowed to one project
       does not fire in another. */
    const workspaceId = typeof body.workspaceId === 'string' ? body.workspaceId : null;
    if (body.sessionId && lifecycle.block(body.sessionId))
      return error(res, 409, 'Restore this conversation before sending.');
    if (body.sessionId && body.agent !== false && body.mode !== 'chat' && body.tools !== false) {
      try { chatRoot(body.sessionId, workspaceId); }
      catch (e) { return error(res, 409, e.message); }
    }

    res.writeHead(200, {
      'content-type': 'application/x-ndjson; charset=utf-8',
      'cache-control': 'no-cache, no-transform',
      connection: 'keep-alive',
    });
    keepStreamAlive(res);   // #4878: a quiet turn stays open; the timer ends with the response
    const controller = new AbortController();
    res.on('close', () => { if (!res.writableEnded) controller.abort(); });

    /* Agent turn, when the component is there and this request can use it. A client that disappears
       detaches from the turn (it keeps running in the Harness); Stop is its own request. */
    const chatId = typeof body.sessionId === 'string' && body.sessionId ? body.sessionId : null;
    const chatOnlyMode = body.mode === 'chat';
    const agentSkip = process.env.STRATA_AGENT === 'off' ? 'The agent is turned off (STRATA_AGENT=off).'
      : body.agent === false || body.tools === false || chatOnlyMode ? 'This chat runs without the agent.'
      : !chatId ? 'This request did not name a chat.'
      : !(body.remoteModel || native.hasLive()) ? 'The agent needs a loaded Strata model or an API model.'
      : agentWindowNoteFor(body);
    const capability = chatId && !agentSkip ? agent.status() : null;
    // A plan action must never fall through to a model as the literal text "/plan start".
    if ((path === '/api/plan/start-goal' || body.goalAction === 'resume') && (!capability || capability.state === 'unavailable')) {
      res.end(JSON.stringify({ type: 'error', requestId: body.requestId, message: agentSkip || 'The agent is unavailable. Check the agent settings and try again.' }) + '\n');
      return;
    }
    // Atomically claim this ID before resetting a reply checkpoint, taking
    // attachments or issuing any commands. A client reload uses /attach.
    let admission;
    if (capability && capability.state !== 'unavailable') body.requestId ??= `req-${randomUUID()}`;
    if (chatId && body.requestId) {
      try {
        if (capability && capability.state !== 'unavailable') {
          admission = agent.reserveRequest(chatId, body.requestId, controller.signal);
        } else if (agent.requestReceipt(chatId, body.requestId)) {
          res.end(JSON.stringify({ type: 'error', requestId: body.requestId, code: 'request-duplicate',
            message: 'This message was already submitted. Reopen this chat to check the result.' }) + '\n');
          return;
        }
      } catch (e) {
        const plain = ['request-storage', 'request-duplicate', 'turn-active', 'update-paused', 'chat-inactive', 'AGENT_SESSION_RECOVERY'].includes(e?.code)
          ? e : { code: 'request-storage', message: 'Could not verify this request. Check local storage before trying again.' };
        res.end(JSON.stringify({ type: 'error', requestId: body.requestId, code: plain.code, message: plain.message }) + '\n');
        return;
      }
    }
    const journal = chatRecovery.begin(chatId, body.requestId, () => {
      if (!res.writableEnded && !res.destroyed) res.write(JSON.stringify({
        type: 'notice', code: 'chat-checkpoint', message: 'Could not save reply progress. Keep this window open until the reply is saved.',
      }) + '\n');
    });
    // The Harness keeps its writer when the last page disappears.
    if (!capability || capability.state === 'unavailable') res.once('close', () => journal?.finish());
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
          const result = await runAgentTurn({ res, controller, chatId, body, message, workspaceId, images, journal, admission });
          if (result?.detached && result.ended) detachedEnded = result.ended;
        } finally {
          admission?.finishCommand('interrupted');
          if (detachedEnded) void detachedEnded.finally(clearTurnCtx);
          else clearTurnCtx();
        }
        res.end();
        return undefined;
      }
      let priorArtifactHtml = null;
      try {
        const storedSession = await savedChat(chatId);
        const arts = (storedSession?.messages ?? []).flatMap(m => m?.artifacts ?? []).filter(a => a?.kind === 'website' && typeof a.content === 'string' && a.content.trim());
        if (arts.length) priorArtifactHtml = arts.at(-1).content;
      } catch { priorArtifactHtml = null; }
      const wantsVisual = visualBrowser.available().found && shouldUseVisualBrowser({
        message,
        history: Array.isArray(body.history) ? body.history : [],
        hasActiveBrowser: !!visualBrowser.getState(chatId)?.active || !!priorArtifactHtml,
        explicit: body.visualBrowser === true,
      });
      if (wantsVisual) {
        const turnCwd = chatRoot(chatId, workspaceId);
        let endpoint = null;
        let servingEntry = null;
        const turnStarted = Date.now();
        const turnCancel = new AbortController();
        const turnSignal = AbortSignal.any([controller.signal, turnCancel.signal]);
        if (body.remoteModel) {
          try {
            const resolved = modelProviders.resolve(body.remoteModel);
            if (resolved.connection.protocol === 'openai-chat') {
              if (resolved.model.contextMax == null) await visionProbe.check(resolved.connection, resolved.model.id);
              endpoint = {
                baseUrl: resolved.connection.baseUrl,
                apiKey: resolved.connection.apiKey || '',
                modelId: resolved.model.id,
                label: resolved.model.name || resolved.model.id,
                contextMax: effectiveContext(resolved.model, visionProbe.knownContext(resolved.connection, resolved.model.id)) ?? ASSUMED_API_CONTEXT,
                vision: resolved.model.vision !== false,
                remoteModel: true,
              };
              servingEntry = serving.open({
                client: 'Strata chat',
                endpoint: '/chat/completions',
                model: `${resolved.connection.name} · ${resolved.model.name}`,
                cancel: () => turnCancel.abort(),
              });
            }
          } catch { endpoint = null; }
        } else if (native.hasLive() || body.nativeModelId) {
          try {
            const instance = native.resolveInstance(body.nativeModelId ?? native.state().defaultId);
            const hy41Local = instance.arch === 'hy4-flash' || /^hy4\.1-flash/i.test(String(instance.model ?? instance.apiModelId ?? ''));
            const hy4Local = instance.arch === 'hy4flash' || /^hy4-flash/i.test(String(instance.model ?? instance.apiModelId ?? ''));
            const inklingLocal = instance.arch === 'inkling2_loop' || /^inkling-2-mini/i.test(String(instance.model ?? instance.apiModelId ?? ''));
            const lingLocal = isLing32Instance(instance);
            const q4Local = isQwen4Instance(instance);   // Qwen4-35B-A3B: four levels (off, low, high, xhigh), sent as they are
            const nemoLocal = isNemochonkInstance(instance);   // NemoChonk-Nano-95B-A7B: low, high (default), max; Off sends none
            const glimmerLocal = isGlimmerInstance(instance);   // Meta Muse-Glimmer 1.5: low, medium, high, xhigh (default)
            const dsv41Local = isDsv41Instance(instance);       // DeepSeek-V4.1-Flash-1214: none, low, medium, high (default), max
            const thinkKey = String(body.thinking ?? (glimmerLocal ? 'xhigh' : lingLocal ? 'off' : 'high')).toLowerCase();
            const effortWord = q4Local
              ? qwen4EffortWord(thinkKey)
              : dsv41Local
              ? dsv41EffortWord(thinkKey)
              : glimmerLocal
              ? glimmerEffortWord(thinkKey)
              : nemoLocal
              ? nemochonkEffortWord(thinkKey)
              : glimmerLocal
              ? glimmerEffortWord(thinkKey)
              : lingLocal
              ? ling32EffortWord(thinkKey)
              : hy41Local
              ? hy41EffortWord(thinkKey, instance)
              : hy4Local
              ? (thinkKey === 'xhigh' ? 'max' : ({ off: 'none', minimal: 'high', low: 'high', medium: 'high', high: 'high', max: 'max' }[thinkKey] ?? 'high'))
              : inklingLocal
                ? ({ off: 'none', xhigh: 'max', minimal: 'minimal' }[thinkKey] ?? thinkKey)
                : ({ off: 'none', max: 'high' }[thinkKey] ?? (thinkKey === 'xhigh' ? 'high' : thinkKey));
            const tBudget = Number.isInteger(body.thinkingBudget) && body.thinkingBudget > 0 ? Math.min(body.thinkingBudget, 262144) : 0;
            endpoint = {
              assertCurrent: () => {
                if (native.resolveInstance(instance.id) !== instance) throw new Error('The model server changed. Reload this model.');
              },
              baseUrl: `http://127.0.0.1:${instance.port}/v1`,
              apiKey: instance.key,
              modelId: instance.apiModelId,
              label: instance.label,
              contextMax: instance.metrics?.engine?.max_context ?? instance.context ?? 32768,
              vision: !!instance.vision,
              remoteModel: false,
              extra: {
                reasoning_effort: effortWord,
                ...(tBudget > 0 && thinkKey !== 'off' ? { reasoning_budget_tokens: tBudget } : {}),
              },
            };
            servingEntry = serving.open({
              client: 'Strata chat',
              endpoint: '/chat/completions',
              model: instance.apiModelId,
              instanceId: instance.id,
              gpuIds: instance.gpus.map(String),
              cancel: () => turnCancel.abort(),
            });
          } catch { endpoint = null; }
        }
        if (endpoint) {
          if (servingEntry) serving.mark(servingEntry.id, { state: 'generating' });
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
              history: historyWithSkills(skillState, Array.isArray(body.history) ? body.history : [], workspaceId),
              savedHtml: priorArtifactHtml,
              images,
              systemPrompt: [SYSTEM_PROMPT, userRules.promptBlock()].filter(Boolean).join('\n\n'),
              workspacePath: turnCwd,
              mode: typeof body.mode === 'string' ? body.mode : 'manual',
              endpoint,
              skills: applied.map(s => s.name),
              signal: turnSignal,
              onFrame: frame => {
                journal?.frame(servingEntry ? { ...frame, requestId: servingEntry.id } : frame);
                if (!res.writableEnded && !res.destroyed) {
                  res.write(`${JSON.stringify({ ...frame, ...(servingEntry ? { requestId: servingEntry.id } : {}) })}\n`);
                }
              },
            });
            if (servingEntry) {
              serving.mark(servingEntry.id, { tokensIn: out.tokensIn, tokensOut: out.tokensOut, tps: out.tps, promptTps: out.promptTps, usageSource: 'reported' });
              serving.finish(servingEntry.id, { tokensOut: out.tokensOut, durationMs: Date.now() - turnStarted });
            }
          } catch (err) {
            const msg = turnSignal.aborted ? 'Request cancelled. Partial output is preserved.' : (err?.message ?? 'Browser turn failed.');
            if (servingEntry) serving.finish(servingEntry.id, { durationMs: Date.now() - turnStarted, error: msg });
            if (!res.writableEnded && !res.destroyed && !turnSignal.aborted) {
              res.write(`${JSON.stringify({ type: 'error', message: msg, ...(servingEntry ? { requestId: servingEntry.id } : {}) })}\n`);
            }
          } finally {
            if (activeVisualTurns.get(chatId) === standaloneTurnCtx) activeVisualTurns.delete(chatId);
          }
          res.end();
          return undefined;
        }
      }
      res.write(`${JSON.stringify({ type: 'notice', code: 'agent-unavailable', message: `${capability.reason}`, ...(capability.detail ? { details: capability.detail } : {}) })}\n`);
    } else if (agentSkip && chatId && body.agent !== false && body.tools !== false && !chatOnlyMode && process.env.STRATA_AGENT !== 'off') {
      res.write(`${JSON.stringify({ type: 'notice', code: 'agent-skipped', message: agentSkip })}\n`);
    }

    // A plain chat turn says what it is doing too (reading the message, thinking with a token count, writing).
    const plain = withPlainStatus(frame => { journal?.frame(frame); if (!res.writableEnded && !res.destroyed) res.write(`${JSON.stringify(frame)}\n`); });
    res.on('close', () => plain.dispose());
    await runTurn({
      message,
      history: Array.isArray(body.history) ? body.history : [],
      onFrame: plain,
      clientRequestId: body.requestId,
      signal: controller.signal,
      req,
      client: 'Strata chat',
      workspaceId,
      sessionId: typeof body.sessionId === 'string' ? body.sessionId : null,
      remoteModel: body.remoteModel ?? null,
      nativeModelId:body.nativeModelId,
      images,useTools:body.useTools===true,thinking:body.thinking??'high',thinkingBudget:Number.isInteger(body.thinkingBudget)&&body.thinkingBudget>0?Math.min(body.thinkingBudget,262144):0,
    });
    res.end();
    return undefined;
  }

  return error(res, 404, `No route for ${method} ${path}`);
}

/* -------------------------------------------------- OpenAI-compatible API --- */

/** The /v1 refusal of a page of another site while no API key is set (wording approved by the coordinator 11-16). */
const V1_FOREIGN_PAGE = 'Other websites can\'t use this API while no API key is set. Set an API key in Serving to allow it.';
/** `via`: the listener the request came in on: 'app' (this app's own port), 'share' (LAN sharing) or 'tunnel' (#5661: MCP tools only on 'app'). */
async function openai(req, res, path, method, via) {
  if (!serving.authorized(req)) return error(res, 401, 'Invalid API key');
  // Without an API key, a web page of another site may not use the model (serving.mjs v1OriginRefused; strata serve has the same rule).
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
  if(native.state().instances.length){
    if(path==='/v1/models'&&method==='GET')return json(res,200,{object:'list',data:nativeModelEntries(native.readyInstances())});
    if(method==='POST'&&['/v1/chat/completions','/v1/messages','/v1/responses'].includes(path)){if(store.get().serving?.pauseServing)return error(res,503,'New API requests are paused.');if(path==='/v1/responses'&&!native.state().capabilities.responses)return error(res,501,'Update the native Strata installation to use the Responses API.');return nativeGateway({req,res,path,body:await readBody(req,maxBody),control:native,serving,mcpAllowed:model=>serving.mcpToolsAllowed(req,via,model)});}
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
    // An API client can say which workspace it is acting for; without it, a
    // skill narrowed to one project does not fire.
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
    const started = Date.now();
    const controller = new AbortController();
    res.on('close', () => { if (!res.writableEnded) controller.abort(); });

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
        req,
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
    const write = (payload) => res.write(`data: ${JSON.stringify(payload)}\n\n`);

    if (!anthropic) {
      write({ id, object: 'chat.completion.chunk', created, model: loaded.id, choices: [{ index: 0, delta: { role: 'assistant' }, finish_reason: null }] });
    } else {
      res.write(`event: message_start\ndata: ${JSON.stringify({ type: 'message_start', message: { id, role: 'assistant', model: loaded.id } })}\n\n`);
    }

    await runTurn({
      message: text,
      runtimeModelId:loaded.apiModelId,
      history: messages.slice(0, -1),
      workspaceId,
      onFrame: (frame) => {
        if (frame.type === 'delta') {
          if (anthropic) {
            res.write(`event: content_block_delta\ndata: ${JSON.stringify({ type: 'content_block_delta', index: 0, delta: { type: 'text_delta', text: frame.text } })}\n\n`);
          } else {
            write({ id, object: 'chat.completion.chunk', created, model: loaded.id, choices: [{ index: 0, delta: { content: frame.text }, finish_reason: null }] });
          }
        }
        if (frame.type === 'done' && !anthropic) {
          write({ id, object: 'chat.completion.chunk', created, model: loaded.id, choices: [{ index: 0, delta: {}, finish_reason: 'stop' }], usage: { prompt_tokens: frame.tokensIn, completion_tokens: frame.tokensOut } });
        }
        if (frame.type === 'error') {
          if (anthropic) res.write(`event: error\ndata: ${JSON.stringify({ type: 'error', error: { type: 'api_error', message: frame.message } })}\n\n`);
          else write({ error: { message: frame.message, type: 'server_error' } });
        }
      },
      signal: controller.signal,
      client,
      req,
    });

    if (anthropic) {
      res.write(`event: message_stop\ndata: ${JSON.stringify({ type: 'message_stop' })}\n\n`);
    } else {
      res.write('data: [DONE]\n\n');
    }
    res.end();
    void started;
    return undefined;
  }

  return error(res, 404, `No route for ${method} ${path}`);
}

/* ---------------------------------------------------------------- static --- */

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
    // #7130: the page carries this launch's token (only for the host's own page) and may not be framed by another site (a click on a framed page).
    const html = readFileSync(file, 'utf8');
    const body = Buffer.from(guard.mayHaveToken(req) ? guard.inject(html) : html, 'utf8');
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
    if(req.method==='HEAD')res.end();else createReadStream(file,{start,end}).pipe(res);
    return;
  }
  res.writeHead(200,{...headers,'content-length':size});
  if(req.method==='HEAD')res.end();else createReadStream(file).pipe(res);
}

/* ------------------------------------------------------------------ start --- */

startup.finish(serveRequest, () => {
  void chatRecovery.prune(chatStore);
  if (process.send) process.send({ type: 'strata-ready', port: PORT });
  // Engines a lost owner left behind (an earlier crash, an older version): ended after a PID + start time + command-line check.
  if (control && process.env.STRATA_PACKAGED === '1') control.cleanup().catch(() => {});
  // #8065: sharing the person switched on stays on after a restart (the switch is off on a fresh install and after they turned it off).
  if (serving.sharingWasOn()) localShare.start().catch(error => console.error(`[strata] sharing was not brought back: ${error.message}`));
  // A9: the first read of this PC (the graphics cards, the engine, the models: a few seconds) starts now, while the window is still opening,
  // instead of when the first page asks. The first-run "Your model" step then often finds the list ready. It reads only; nothing is downloaded.
  if (control && process.env.STRATA_PACKAGED === '1') Promise.resolve(native.refresh(false)).catch(() => { /* the page's own read tells the person */ });
  if (process.env.STRATA_PACKAGED !== '1' && (native.hasPendingResume?.() || (control && native.autoLoad().enabled))) Promise.resolve(native.refresh(false)).catch(() => {});
});

const CHAT_DRAIN_MS = Math.min(15000, Math.max(500, Number(process.env.STRATA_SHUTDOWN_CHAT_DRAIN_MS) || 5000));
let stopping=false;
const shutdown = async () => {
  if(stopping)return;stopping=true;
  clearInterval(housekeepingTimer);
  clearInterval(taskTimer);tasks.close();
  const timeout=setTimeout(()=>process.exit(0),control?45000:10000);timeout.unref();   // stopping an engine through Control: drained (15 s), then ended; the shell's deadline is longer
  server.close();
  // #6661: drain any in-flight or queued chat saves to disk before tearing down sockets and exiting.
  await drainChatStore(chatStore, { inFlight: inFlightChatSaves, timeoutMs: CHAT_DRAIN_MS });
  server.closeAllConnections?.();
  await engineLibrary.close();
  await Promise.allSettled([localShare.stop(),cloudflare.stop(),native.close(),agent.closeRuntime(),visualBrowser.close()]);
  await lifecycle.close();
  await agent.close();
  cognitiveMemoryStore.close();
  await workspaceIndexManager.close();
  await chatRecovery.drain();
  await drainChatStore(chatStore, { timeoutMs: 1000 });
  await chatStore.close();
  process.exit(0);
};
// Every ordinary way of being told to stop takes the clean path: Ctrl+C, kill, the terminal closing (SIGHUP), Ctrl+Break.
for (const signal of ['SIGINT', 'SIGTERM', 'SIGHUP', 'SIGBREAK']) { try { process.on(signal, shutdown); } catch { /* not on this platform */ } }
// Started by the desktop shell: when the shell is gone (killed, crashed, logged off) stop what this app started and leave.
// POSIX re-parents us (ppid changes); Windows keeps the old ppid, so the pid is probed (signal 0 never signals).
if (process.env.STRATA_EXIT_WITH_PARENT === '1') {
  const parent = process.ppid;
  const gone = () => {
    if (process.ppid !== parent) return true;
    try { process.kill(parent, 0); return false; } catch (e) { return e.code === 'ESRCH'; }
  };
  setInterval(() => { if (gone()) void shutdown(); }, 1000).unref();
}
// #8819: the same, without guessing from a process id. The Windows/macOS shell starts the host with a pipe as its stdin and keeps the write end open for as long as it lives; the
// system closes it when the shell ends in any way (window closed, crash, killed in Task Manager, logoff), which a probe of the parent's pid cannot promise (a pid the system gave to another
// program, or one this user may not open, looks like a parent that is still there). End of input = the shell is gone: stop what this app started and leave.
if (process.env.STRATA_EXIT_WITH_STDIN === '1') {
  const lost = () => void shutdown();
  process.stdin.on('end', lost);
  process.stdin.on('close', lost);
  process.stdin.on('error', lost);
  process.stdin.resume();
}

export { server, VARIANTS };

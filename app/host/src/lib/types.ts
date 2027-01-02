/** Shared shapes for the Strata host API. Mirrors server/types.d.ts. */

export interface SoftwareUpdate {
  review?: {
    id?: string; target?: string; component: 'app' | 'control';
    app: { current: string; offered?: string }; control: { current?: string; offered?: string };
    required: string[]; blocked: boolean; bytes?: number; changes: string[]; issues: string[]; notes: string;
  };
  installedVersion?: string;
  status: 'available' | 'current' | 'unavailable' | 'error' | 'no-releases';
  latestVersion?: string;
  releaseUrl?: string;
  canInstall: boolean;
  message: string;
  /** The technical reason behind `message`, shown only behind the Details disclosure. */
  details?: string;
  /** Windows desktop update path / custom-launcher profile warning surfaced before updating (#6573). */
  installPathWarning?: string;
  /** True only when the signed feed explicitly confirmed all installed engines are current (not skipped or missing) (#12695). */
  confirmedCurrent?: boolean;
}
export interface UpdateCheckResult { checkedAt: string; strata: SoftwareUpdate; engine: SoftwareUpdate }

export interface ProcessorInfo { id:string; socket:string; model:string; cores:number; threads:number; arch:string; ghz:number; logicalIds?:number[] }
export interface CpuReading { id:string; utilizationPct:number|null }
export interface GpuReading { id:string; temperatureC:number|null; utilizationPct:number|null; memoryUsedGb:number|null; /** The engine's own total for this device (hardware.gpus[].mem_total), when it reports one. */ memoryTotalGb?:number|null; source:string; sampledAt:string; powerW?:number|null; powerLimitW?:number|null; pcieGen?:number|null; pcieGenMax?:number|null; pcieWidth?:number|null; pcieRxMbs?:number|null; fanPct?:number|null; clockMhz?:number|null }

export interface GpuInfo {
  id?: string;
  index: number;
  vendor: 'apple' | 'nvidia' | 'amd' | 'intel' | 'unknown';
  name: string;
  vramGb: number;
  freeVramGb?: number;
  unified: boolean;
  backend: 'metal' | 'cuda' | 'rocm' | 'vulkan' | 'cpu';
  driver?: string;
}

export interface Hardware {
  host: { name: string; platform: string; release: string; arch: string; app: string };
  processors?: ProcessorInfo[];
  cpu: { topologyKnown?:boolean; model: string; cores: number; threads: number; arch: string; ghz: number };
  memory: { totalGb: number; freeGb: number; usedGb: number; pressure: 'low' | 'medium' | 'high' };
  disk: { path: string; totalGb: number; freeGb: number; modelsDir: string };
  gpus: GpuInfo[];
  accelerator: { backend: string; label: string; usableVramGb: number; unified: boolean };
}

export type VariantState =
  | 'available'
  | 'downloading'
  | 'installed'
  | 'loading'
  | 'loaded'
  | 'unloading'
  | 'error';

export interface ModelVariant {
  local?: { path: string; files: { path: string; bytes: number; mtimeMs: number; ctimeMs: number }[]; architecture: string; contextLength: number; hasChatTemplate: boolean; shards: number; metadataSignature: string };
  source?: { repo: string; file: string; bytes?: number };
  downloadUrl?: string;
  kvKbPerToken?: number;
  catalog?: { family: string; version: string; purpose: string; capabilities: string[]; agentApproved: boolean; balancedRank: number; review: string };
  performance?: import('./experience').SpeedEvidence[];
  id: string;
  name: string;
  family: string;
  quant: string;
  label: string;
  params: string;
  blurb: string;
  role: 'best-fit' | 'option';
  ramClass: { minGb: number; maxGb: number; label: string };
  diskGb: number;
  downloadGb: number;
  contextMax: number;
  layerCount: number;
  experts: number;
  hasDraft: boolean;
  kvModes: string[];
  tags: string[];
  state: VariantState;
  progress?: { pct: number; mbps: number; etaSec: number; stage: string };
  error?: string;
  installedAt?: string;
}

export interface LocalModelPreview { variant: ModelVariant; files: string[]; warnings: string[] }
export interface LocalModelFolder { directory: string; parent: string | null; entries: { name: string; path: string; kind: 'folder' | 'model'; bytes?: number }[]; truncated: boolean; shortcuts: { name: string; path: string }[] }

export interface ModelLibrary {
  mode?: 'real' | 'simulated';
  current: string | null;
  loaded: string | null;
  variants: ModelVariant[];
  downloads: { active: number; queued: number; totalGbToday: number };
  disk: { modelsDir: string; usedGb: number; freeGb: number };
}

export type ImageModelChoice = 'off' | 'q4' | 'q5' | 'q6' | 'q8';
export interface ImageModelVariant {
  id: Exclude<ImageModelChoice, 'off'>;
  label: string;
  quant: string;
  file: string;
  bytes: number;
  downloadGb: number;
  downloadUrl: string;
  state: 'available' | 'downloading' | 'installed' | 'error';
  progress?: { pct: number; stage: string };
  error?: string;
}
export interface ImageModelLibrary {
  mode: 'real' | 'simulated';
  family: string;
  sourceUrl: string;
  revision: string;
  selected: ImageModelChoice;
  applied: ImageModelChoice;
  generationAvailable: boolean;
  variants: ImageModelVariant[];
}

export type ModelProtocol = 'openai-chat' | 'openai-responses' | 'anthropic';
export type ModelReasoningFormat = 'auto' | 'default' | 'strata' | 'deepseek' | 'effort';
export interface ApiModel { id: string; name: string; contextMax?: number | null; /** What the person ticked ("This model reads pictures"): true, false, or null for not set. */ vision?: boolean | null; /** The answer in use: the tick, else what the server said; null when nobody knows. */ reads?: boolean | null; /** The provider says the model can think (OpenRouter's supported_parameters): the Reasoning menu then works. */ reasoning?: boolean | null; thinks?: boolean | null }
export interface ModelProviderPreset { id: string; name: string; baseUrl: string; protocol: ModelProtocol; baseUrlHint?: string }
export interface ModelConnection {
  id: string; kind: 'provider' | 'custom'; provider: string | null; name: string;
  baseUrl: string; protocol: ModelProtocol; reasoningFormat?: ModelReasoningFormat; apiKeySet: boolean; models: ApiModel[];
}
export interface ModelProviders { catalog: ModelProviderPreset[]; connections: ModelConnection[] }
export interface RemoteModelSelection { connectionId: string; modelId: string }
export interface ModelConnectionDraft {
  id?: string; kind: 'provider' | 'custom'; provider: string | null; name: string;
  baseUrl: string; protocol: ModelProtocol; reasoningFormat?: ModelReasoningFormat; apiKey: string; clearKey?: boolean; models: ApiModel[];
}

export type Effort = 'fastest' | 'balanced' | 'quality' | 'max';

export interface BeginnerConfig {
  priority: 'speed' | 'balanced' | 'quality' | 'coding';
  contextLength: 'recommended' | `${number}k`;
  readImages: boolean;
  gpuIdle: 'never' | '5m' | '15m' | '1h';
}

export interface ExpertParam {
  applies?: string;
  id: string;
  group: string;
  label: string;
  effect: string;
  type: 'select' | 'number' | 'text' | 'toggle';
  options?: string[];
  value: string | number | boolean;
  recommended: string | number | boolean;
  advanced?: boolean;
}

export interface EngineConfig {
  extra?: Record<string, unknown>;
  variantId: string;
  beginner: BeginnerConfig;
  expert: ExpertParam[];
  predicted: {
    responseSpeed: string;
    memory: string;
    restartNeeded: boolean;
    notes: string[];
  };
  dirty: boolean;
  appliedAt?: string;
  engine: {
    status?: string;
    error?: string | null;
    port?: number;
    running: boolean;
    pid?: number;
    uptimeSec: number;
    version: string;
    backend: string;
    startedAt?: string;
  };
}

export interface RuntimeModel {
  id:string; apiModelId:string; variantId:string; family:string; name:string; quant:string;
  gpuIds:string[]; loadedAt:string; status:'ready'|'loading'|'unloading'|'error'; phase:MonitorState['phase'];
  sampledAt?:number;
  active:number; queued:number; prompt:MonitorState['prompt']; outputTps:number; promptTps:number;
  context:MonitorState['context'];
  memory:{context:number;ramGb:number;gpuGb:number;spillGb:number;reserveGb:number;totalGb:number;devices:{id:string;gb:number}[]};
}
export interface RuntimeModels {
  revision:number; mode:'real'|'simulated'; capabilities:{multipleModels:boolean;deviceAssignment:boolean}; defaultId:string|null;
  instances:RuntimeModel[];
  memory:{ramGb:number;budgetGb:number;reserveGb:number;totalGb:number;fits:boolean;devices:{id:string;name:string;usedGb:number;budgetGb:number}[]};
}

export interface CallerInfo {
  label: string;
  kind?: string;
  transport?: string;
}

export interface QueueEntry {
  id: string;
  client: string;
  model?: string;
  endpoint?: string;
  waitMs?: number | null;
  state: 'queued' | 'generating';
  threadId?: string | null;
}

export interface ApiKeyEntry {
  name: string;
  active: number;
  limit?: number | null;
  reserved?: number | null;
  requests?: number | null;
  tokensIn?: number | null;
  tokensOut?: number | null;
  lastUsedAt?: string | null;
}

export interface ApiKeyMetrics {
  slots?: number | null;
  reservedTotal?: number | null;
  entries: ApiKeyEntry[];
  unlisted?: { active: number; limit?: number | null } | null;
}

export interface ServeRequest {
  instanceId?:string;
  gpuIds?:string[];
  id: string;
  at: string;
  client: string;
  caller?: CallerInfo | null;
  endpoint: string;
  state: 'generating' | 'queued' | 'done' | 'error';
  tokensIn: number | null;
  tokensOut: number | null;
  cancellable?: boolean;
  cancelRequested?: boolean;
  usageSource?: 'reported' | 'demo' | 'unavailable' | 'estimated';
  durationMs: number;
  error?: string;
  model: string;
  cachedTokens?: number | null;
  tps?: number | null;
  promptTps?: number | null;
  hitRate?: number | null;
  pcieShare?: number | null;
  finishReason?: string | null;
}

export interface TunnelState { status: 'idle' | 'starting' | 'connected' | 'stopping' | 'error'; mode: 'quick' | 'domain' | null; url: string | null; error: string | null; warning?: string | null; installed: boolean; originUrl: string; connector?: { path: string; version: string | null; source: string; label: string; summary: string } | null; external?: { kind: 'service' | 'process'; others: number[]; own: number[]; message: string } | null; }

export interface ServingState {
  tunnel?: TunnelState;
  sharing?: { active: boolean; url: string | null; urls?: { interfaceName: string; url: string }[]; warning?: string | null };
  revision?: number;
  running: boolean;
  baseUrl: string;
  /** The address on this computer (the app's own port); baseUrl is the network address while sharing is on. */
  localUrl?: string;
  port: number;
  endpoints: { openai: string; anthropic: string; models: string };
  access: { otherDevices: boolean; apiKeySet: boolean; apiKeyHint: string | null; allowOrigin: string };
  stats: { running: number; waiting: number; completed: number; failed: number; tokensOut: number };
  requests: ServeRequest[];
  /** Per-API-key usage summary (#7067 / V-10), keyed strictly by masked display labels. */
  apiKeyUsage?: { name: string; requests: number; active: number; tokensIn: number; tokensOut: number; lastUsedAt: string | null }[];
  pauseServing: boolean;
  /** G-37 (#6332, #6931, #7078): opt-in automatic model switching on API requests (OFF by default). */
  hotSwitchModels?: boolean;
  hotSwitchTimeoutMs?: number;
  /** #5661: models whose MCP tools an API client of this computer may use (opt-in, default none). */
  mcpTools?: string[];
  /** Origins of pages that may use /v1 without an API key besides the app's own (no UI; PATCH /api/serving). */
  trustedOrigins?: string[];
}

export interface MonitorSample {
  /** Device IDs covered by aggregate GPU history; omitted for legacy host-wide samples. */
  gpuIds?: string[];
  t: number;
  outputTps: number | null;
  promptTps: number | null;
  gpuLoad: number | null;
  vramUsedGb: number | null;
  ramUsedGb: number | null;
  gpuTempC: number | null;
  diskReadGbs: number | null;
  cpuLoad?: number | null;
  powerW?: number | null;
  pcieRxMbs?: number | null;
  gpus?: GpuReading[];
  cpus?: CpuReading[];
}

export interface MonitorState {
  /** Source clock in milliseconds. Indexed history alone cannot establish freshness. */
  sampledAt?: number;
  /** Last completed result per model, independent of the selected request log. */
  latestByModel?: Record<string, ServeRequest>;
  telemetry?: { throughput: string; thermals: string; memory: string; system?:string; context?: string; ttftMs?: number | null };
  phase: 'idle' | 'reading' | 'thinking' | 'generating' | 'loading' | 'error';
  phaseLabel: string;
  variantId: string | null;
  prompt: { done: number; total: number; pct: number };
  generation?: { done:number|null; total:number|null };
  outputTps: number;
  promptTps: number;
  queue: { running: number; waiting: number };
  /** Active calling client label from request headers (never OS process inspection by default; #10258 / #11627). */
  activeCaller?: CallerInfo | null;
  /** Ordered active/waiting requests from engine live.queue + host gateway (#10258 / #11634). */
  queueEntries?: QueueEntry[];
  /** Number of additional waiting requests omitted beyond the queue display cap. */
  queueOmitted?: number;
  /** Per-API-key usage & slot-limit telemetry (#7067 / V-10); display names/masked hints only. */
  apiKeys?: ApiKeyMetrics | null;
  context: {
    requestId?: string;
    sessionId?: string;
    usedTokens: number;
    maxTokens: number;
    pct: number;
    parts?: { system: number; tools: number; messages: number };
  };
  expertCache: { used: number; total: number; memoryGb?:number|null; source?:string };
  hardware: {
    gpus?: GpuReading[];
    cpus?: CpuReading[];
    cpuLoad?: number | null;
    powerW?: number | null;
    powerLimitW?: number | null;
    pcieRxMbs?: number | null;
    /** CPU and SSD temperatures (only where this PC can give one) and the GPU energy used since the host started, in Wh (#3628). */
    cpuTempC?: number | null;
    ssdTempC?: number | null;
    energyWh?: number | null;
    diskReadGbs?: number | null;
    diskWriteMbs?: number | null;
    gpuLoad: number | null;
    vramUsedGb: number | null;
    vramTotalGb: number;
    ramUsedGb: number | null;
    ramTotalGb: number;
    gpuTempC: number | null;
    tempLimitC: number;
  };
  history: MonitorSample[];
  requests?: ServeRequest[];
  conversationCache?: { enabled?:boolean; parked?:number; slots?:number; memoryGb?:number; budgetGb?:number; parks?:number; restores?:number; evictions?:number; lastEvent?:string; lastAt?:number; lastTokens?:number; requests?:number;requestsReused?:number;lastPrompt?:number;lastReused?:number; diskOn?:boolean; diskFiles?:number; diskMemoryGb?:number; diskWrites?:number; diskReads?:number; source:string };
  mcp?: { servers:{ name:string; state:string; transport?:string; info?:{name?:string;version?:string}; error?:string; tools:{name:string;description?:string}[] }[]; tools:number };
  totals: {
    promptMs?: number;
    decodeMs?: number;
    usageRequests?: number;
    latencyRequests?: number;
    tokensIn: number;
    tokensOut: number;
    requests: number;
    avgTps: number;
    since: string;
    ttftMs: number;
    cachedTokens: number;
    uncachedTokens: number;
  };
}

export interface MemoryReference {
  id: string;
  scope: 'workspace' | 'global';
  source: string;
  updatedAt: string;
  stale?: boolean;
}

export interface ChatMessage {
  /** References only. Resolve the matching version locally when the user asks. */
  memoriesUsed?: MemoryReference[];
  handoffLimits?: { omitted: number; clipped: number; pictures: number; files: number };
  /** Offsets refer to this message's content. Never persist a second copy of the file body. */
  attachments?: import('./chat-files').FileAttachment[];
  /** Display text begins here after any inline attachment data. */
  promptOffset?: number;
  /** Durable, human-readable activity records. Unlike the live status line these remain after the turn ends. */
  activity?: { text: string; at: number }[];
  /** The app's own sentences in this reply, with their keys: lib/app-lines.ts shows them in the person's language. */
  appLines?: import('./app-lines').AppLine[];
  /** Tool calls the model is writing right now (a file, a command): live data for the writing card; see ToolDraft. */
  drafts?: ToolDraft[];
  /** The person's message is written with Markdown (a task handover: bold headings and lists), so the bubble draws it as such. */
  markdown?: boolean;
  photos?:import('./chat-photos').ChatPhoto[];
  /** #5993: where each numbered quote of this message came from ([1], [2] ...), so the transcript can label it and jump to it. */
  quotes?: import('./quotes').QuoteSource[];
  /** Reply came from a saved API connection, rather than the local engine. */
  remoteModel?: boolean;
  /** An agent may make multiple requests whose summed usage is not current context occupancy. */
  agentTurn?: boolean;
  /** Reported activity for this reply. Helper and summary costs are separate from the main model. */
  agentUsage?: import('./reply-performance').AgentUsage;
  timeSkipId?: string;
  /** The plan this reply proposed: shown as the plan card in place of the reply text. */
  planId?: string;
  /** The reply in the order it came: text and grouped activity lines (round 8, item 12). Absent on older replies. */
  blocks?: import('./deliverables').MessageBlock[];
  /** The saved skills this reply used (the line under the answer), in the order they were loaded. */
  skills?: { name: string; description: string }[];
  /** Files the assistant made or changed in this reply, one card each. */
  deliverables?: import('./deliverables').Deliverable[];
  /** A line from the app itself (for example from /loop), never sent to the model. */
  local?: boolean;
  ttftMs?: number;
  example?: boolean;
  media?: {kind: 'image' | 'video' | 'gif'; src:string; title:string; caption?:string; poster?:string}[];
  artifacts?: import('./artifacts').PreviewArtifact[];
  /** Successful terminal frame, or null for a partial answer. */
  completedAt?: number | null;
  /** The Harness confirmed that this /compact command actually summarized history. */
  compacted?: boolean;
  /** Set only on incomplete transport exits. Token counts are independent of completion. */
  interrupted?: boolean;
  /** Boundary explicitly signalled by the agent after work events. */
  finalTextAt?: number;
  planRun?: { id: string; state: 'pending' | 'started' | 'rejected' | 'complete' };
  requestId?: string;
  model?: string;
  /** Captured for this turn. Never re-label an old reply with the currently loaded model's quant. */
  quant?: string;
  cachedTokens?: number;
  /** Engine expert-cache hit fraction, separate from prompt reuse. */
  hitRate?: number;
  tpsEstimated?: boolean;
  performanceSamples?: import('./reply-performance').ReplySample[];
  inputTokens?: number;
  /** What the context held after this reply (the last model request's prompt + reply); an agent turn's inputTokens add every request up. */
  contextUsed?: number;
  /** Stream receipt times for this request, independent of engine clocks. */
  progressAt?: number;
  speedAt?: number;
  promptSpeedAt?: number;
  /** Active reasoning interval start and total duration of closed intervals. */
  reasoningStartedAt?: number;
  reasoningMs?: number;
  contextMax?: number;
  usageSource?: 'reported' | 'demo' | 'unavailable' | 'estimated';
  skillsUsed?: string[];
  id: string;
  role: 'user' | 'assistant' | 'system';
  content: string;
  at: string;
  streaming?: boolean;
  stopped?: boolean;
  /** The person stopped the turn of this reply, but it did not end as a stopped one: an error, or a further message followed. */
  stopAsked?: boolean;
  /** A goal run that ended without reaching its goal. */
  goalEnd?: 'paused' | 'blocked' | 'missed';
  demo?: boolean;
  reasoning?: string;
  reasoningOpen?: boolean;
  tokens?: number;
  tps?: number;
  promptTps?: number;
  durationMs?: number;
  error?: string;
  /** What went wrong, as a code the page acts on (a context error offers its own recovery buttons). */
  errorCode?: string;
  failedRemote?: RemoteModelSelection;
  retriedIn?: string;
  /** The writer refused this question before the model request started. */
  unsent?: boolean;
  /** The engine's own text of the error, kept behind Details. */
  errorDetail?: string;
  tools?: ToolCall[];
}

export type ToolState = 'proposed' | 'approved' | 'running' | 'done' | 'denied' | 'error';

/**
 * A tool call the model is still writing (a whole file in one call, say), as the host streams it: the name, the file it is for, a growing size
 * and the tail of the text. It lives on the assistant message while the call is written and is removed when the call is complete (the
 * ordinary tool card takes over) or the reply was cut and the call was lost (`lost`).
 */
export interface ToolDraft {
  id: string;
  name: string;
  /** The file (or address) the call is for; empty until the model has written it. */
  target: string;
  /** Characters of the call's arguments so far (a file's size, a little more because of escapes). */
  bytes: number;
  /** Lines of text written so far. */
  lines: number;
  /** The last part of the text being written, read back from its JSON form (at most 1,600 characters). */
  preview: string;
  /** What the call is: 'write', 'edit', 'shell', ... (same as ToolCall.scope). */
  scope?: 'read' | 'write' | 'shell' | 'connected';
  /** The plain verb for the card while it is written ("Writing"). */
  verb?: string;
}

export interface ToolCall {
  approvalKey?: string;
  /** A card of a goal of the engine: the right that a yes can give for all its goals (server/agent/goal-rights.mjs), and the folder it works in. */
  right?: 'edits' | 'check';
  /** Why it asks although the person said yes before. */
  note?: string;
  folder?: string;
  id: string;
  name: string;
  args: Record<string, unknown>;
  preview: string;
  effect: string;
  scope: 'read' | 'write' | 'shell' | 'connected';
  /** The card's headline in plain words for its current state ("Wrote a file"); the host sends it, the UI translates it. */
  verb?: string;
  /** What the action is on: a file path, the command, a web address. */
  target?: string;
  /** The question an approval card asks in plain words (server/agent/ask.mjs); the page translates it. */
  ask?: { id: string; params?: (string | number)[]; why?: string; detail?: string; closed?: string };
  state: ToolState;
  result?: string;
  durationMs?: number;
  /** Reported by the agent runtime: an approval answers a real request. Absent for design-build examples. */
  live?: boolean;
  /** The person approved this call. A finished card without it was never asked about. */
  approved?: boolean;
  /** #7184: this call failed, and the same call (same tool, same arguments) worked later in the turn. The host sets it; the page does not draw the card. */
  superseded?: boolean;
  /** The background job this call started and that still runs: the call is done, its command is not. */
  background?: string | null;
  /** G-39 (#12470): Live MCP 2.0 progress telemetry (`notifications/progress` / `notifications/message`). */
  progress?: { current?: number | null; total?: number | null; pct?: number | null; message?: string | null; lines?: string[] } | null;
  /** G-39 (#12470): Active or completed MCP 2.0 Task extension state (`io.modelcontextprotocol/tasks`). */
  mcpTask?: { taskId: string; status: 'working' | 'input_required' | 'completed' | 'failed' | 'cancelled'; statusMessage?: string | null; cancellable?: boolean } | null;
  /** Nobody knows how the command ended (it was cut off, or the assistant was closed). */
  unsure?: boolean;
  /** The exit code of a command that has ended. */
  exit?: number;
}

/** How a background command ended (server/agent/events.mjs, jobEnd): what its card gets. */
export type CardEnd = Pick<ToolCall, 'state' | 'verb' | 'exit' | 'unsure'> & { note: string };

/** A folder the model may read, and that sessions are grouped under. */
export interface Workspace {
  id: string;
  name: string;
  path: string;
  /** Earlier folders whose chats belong here (the first workspace moved off the app's own folder). */
  aliases?: string[];
}

export interface SessionAgentReply {
  id: string;
  text: string;
  at: string;
}

export interface SessionAgent {
  id: string;
  name: string;
  description: string;
  status: 'working' | 'completed' | 'failed' | 'queued' | 'cancelled';
  durationMs: number;
  tokens: number;
  /** Time the latest duration measurement was received. */
  updatedAt?: number;
  /** What the helper did, newest last (at most 20, short): a tool it used ({ verb, target }) or words it wrote ({ said }). Shown by View log (#5254). */
  steps?: { verb?: string; target?: string; said?: string }[];
  /** Structured assistant replies from this helper, in order (#6516). */
  replies?: SessionAgentReply[];
}

export type ChatMode = 'chat' | 'auto' | 'manual' | 'accept-edits' | 'plan' | 'bypass';

/**
 * What the board needs to know about a /loop after the window closes: loops live in memory, so the chat keeps a small record of the
 * last one (running, or how it ended). A record that says `running` with no loop behind it is a loop the window closed on.
 */
export interface LoopRecord {
  prompt: string;
  everyMs: number;
  startedAt: number;
  state: 'running' | 'ended';
  answers: number;
  maxRuns?: number;
  /** When the next answer is due (ms), while running. */
  nextAt?: number;
  endedAt?: number;
  /** count, said-done, time, failures, cap; `stopped` when the person typed /loop stop; `closed` when the window closed on it. */
  endedWhy?: 'count' | 'said-done' | 'time' | 'failures' | 'cap' | 'stopped' | 'closed';
  /** The last answer's first words, for the card. */
  lastText?: string;
}

/** later: the host gave these words back while another chat was open. They go out when their chat is opened. */
/** `back`: the host did not begin this message, so its words go back into the box. */
export interface WaitingInput { id: string; text: string; uncertain?: boolean; later?: boolean; back?: boolean }

export interface Session {
  /** Read-only library entry. Fetch the transcript before editing. */
  summary?: { revision?: number; messageCount: number; photoIds: string[]; preview: string; needsRecovery: boolean; boardMessages?: ChatMessage[]; latestFinishedAt?: number;
    /** Made from an index row only: which pictures the chat uses is not known. */
    partial?: boolean };
  trashedAt?: string;
  /** Backup only. A new process never submits these messages. */
  waitingInputs?: WaitingInput[];
  /** The person dismissed this chat's (or its loop's) card on the board at this time. A later problem brings it back. */
  ackedAt?: string;
  loop?: LoopRecord;
  timeSkips?: import('./time-skip').TimeSkipRun[];
  showcase?: boolean;
  agents?: SessionAgent[];
  /** Finished helper rows the person removed from this chat. */
  dismissedAgentIds?: string[];
  previewOpen?: string;
  closedPreviews?: string[];
  showcaseAgentStates?: boolean;
  preferences?: { access?: 'read' | 'write' | 'full'; thinking?: string; thinkingBudget?: number; mode?: ChatMode; useTools?:boolean; /** false: plain conversation, no tools of any kind. */ agent?: boolean; /** This chat's API model; absent or null means the local model. */ remoteModel?: RemoteModelSelection | null };
  /** A branch does not have retained per-turn input usage. */
  statsAvailable?: boolean;
  id: string;
  title: string;
  defaultTitle?: boolean;
  updatedAt: string;
  createdAt: string;
  messages: ChatMessage[];
  workspace: string;
  tokensIn: number;
  tokensOut: number;
  pinned?: boolean;
  /** Archived until explicitly restored or moved to Trash. */
  archived?: boolean;
  /** ISO timestamp when this conversation was archived. */
  archivedAt?: string;
  /** When this conversation was last on screen. A session is unread when it has
   *  been updated since — which is the only way to tell, with more than a
   *  handful of conversations, which ones have something new in them. */
  lastReadAt?: string;
  /** True while only lightweight index metadata is loaded in memory; messages load lazily on open (#11424). */
  unloaded?: boolean;
  /** Number of messages recorded in the host index before the full session is loaded (#11424). */
  messageCount?: number;
  /** Approximate stored size in bytes from the host index (#11424). */
  storedBytes?: number;
  /** Host workspace id from the lightweight index, used as fallback if workspace path is absent (#11424). */
  workspaceId?: string | null;
  /** Source chat id when this conversation was created as a branch (#11428). */
  sourceSessionId?: string;
}

export interface Skill {
  id: string;
  name: string;
  description: string;
  source: 'bundled' | 'workspace' | 'created';
  /** File instructions when a local edit overrides an imported skill. */
  originalBody?: string;
  enabled: boolean;
  triggers: string[];
  /** The instruction text itself — what the model is actually told. Deciding
   *  whether to trust a skill means reading this, not its name. */
  body?: string;
  /** When set, the skill applies only in this workspace. A skill written for
   *  one project is noise in another, and on/off cannot express "here, not
   *  there". */
  onlyIn?: string | null;
  /** How many times a prompt has actually triggered this skill, and when last. */
  useCount?: number;
  lastUsedAt?: string | null;
  sizeKb: number;
}

export interface WorkspaceFile {
  path: string;
  kind: 'file' | 'dir';
  sizeKb?: number;
  updatedAt?: string;
}

export interface SetupState {
  flowVersion?: number;
  dismissed?: boolean;
  choices?: { onboarding?: { step:number; family?:string; size?:string; context?:number; vision?:boolean; directory?:string; profile?:'work'|'performance'; installJobId?:string; tuneJobId?:string; calibrate?:boolean; manual?:boolean }; variantId?: string; contextLength?: BeginnerConfig["contextLength"]; profile?: import("./experience").Profile; batch?: number; batchAuto?: boolean };
  complete: boolean;
  step: number;
  completedAt?: string;
  history: { step: number; at: string }[];
  app: { version: string; modelsDir: string; dataDir: string; modelsDirNotice?: string };
}

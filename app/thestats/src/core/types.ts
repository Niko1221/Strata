export type Route = 'stats' | 'chat' | 'models' | 'settings';
export type Theme = 'light' | 'dark' | 'system';
export type Pressure = 'nominal' | 'fair' | 'serious' | 'critical';
export type Consent = 'unknown' | 'granted' | 'denied';

export interface DieReading {
  celsius: number;
  at: string;
  source: string;
}

export interface ThermalState {
  pressure: Pressure;
  batteryCelsius: number | null;
  speedLimit: number | null;
  die: DieReading | null;
  consent: Consent;
  at: string;
  platform?: string;
  arch?: string;
  note?: string;
}

export interface RequestRow {
  id: string;
  at: string;
  prompt: string;
  tokens: number;
  tps: number;
  hit: number;
  state: 'done' | 'running' | 'queued' | 'error';
}

export interface HistoryPoint {
  t: number;
  decode: number;
  prefill: number;
  memory: number;
  pressure: number;
}

export interface Telemetry {
  source: 'live' | 'demo' | 'offline';
  phase: 'idle' | 'reading' | 'generating' | 'thinking' | 'error';
  model: string;
  quant: string;
  contextMax: number;
  contextUsed: number;
  decodeTps: number;
  prefillTps: number;
  memoryUsedGb: number;
  memoryTotalGb: number;
  memoryCapGb: number;
  arenaGb: number;
  weightsGb: number;
  kvGb: number;
  expertHit: number;
  expertWindowMb: number;
  windowMs: number;
  tokensPerWindow: number;
  acceptance: number;
  tokensOut: number;
  uptimeS: number;
  requests: RequestRow[];
  history: HistoryPoint[];
}

export interface ModelInfo {
  id: string;
  name: string;
  family: string;
  quant: string;
  sizeGb: number;
  context: number;
  tps: number;
  loaded: boolean;
  installed?: boolean;
  instanceId?: string;
  fit: 'fits' | 'tight' | 'too-big';
  note: string;
}

export interface ChatMessage {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  at: number;
  streaming?: boolean;
  reasoning?: string;
  activity?: string[];
  error?: string;
  tokens?: number;
  tps?: number;
}

export interface ChatSession {
  id: string;
  title: string;
  updated: number;
  createdAt?: number;
  rev?: number;
  messages: ChatMessage[];
  source?: 'host' | 'demo';
}

/** Machine-budget modes. Normal is the only mode that backs the RAM cap down
 *  on swap/power; Sport+ disregards the lifespan-protecting safety features. */
export type MachineMode = 'normal' | 'performance' | 'sport';

export interface Settings {
  theme: Theme;
  capGb: number;
  /** Cap follows the mode/RAM rule in features/machineguard/autoCap.ts. */
  capAuto: boolean;
  thermalLimitC: number;
  mode: MachineMode;
  demoWhenOffline: boolean;
  thermalPrompted: boolean;
}

export const DEFAULT_SETTINGS: Settings = {
  theme: 'system',
  capGb: 7.9,
  capAuto: false,
  thermalLimitC: 95,
  mode: 'normal',
  demoWhenOffline: true,
  thermalPrompted: false,
};

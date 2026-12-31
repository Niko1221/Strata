/**
 * Packages of the Harness that no row of Strata's profile can load (found by following every quoted package name from the active rows, a tool server and the DeepSeek
 * search counted as active). Dropped by stage-harness.mjs; its import check fails when a kept package needs one of them,
 * and its boot check (smokeStage) when a row that is on names one of them.
 */
/** Not reached by upstream's web profile either. */
export const NEVER_LOADED = Object.freeze([
  '@agentclientprotocol/sdk', '@aws-sdk/types', '@babel/runtime', '@deepseek-ai/dsh-acp', '@deepseek-ai/dsh-experimental-agent-team',
  '@deepseek-ai/dsh-experimental-api-speech-to-text', '@deepseek-ai/dsh-experimental-client-ui-agent-team',
  '@deepseek-ai/dsh-experimental-client-ui-cot-translation', '@deepseek-ai/dsh-experimental-client-ui-voice-input',
  '@deepseek-ai/dsh-experimental-inspector', '@deepseek-ai/dsh-experimental-session-inspector', '@deepseek-ai/dsh-experimental-speech-to-text',
  '@deepseek-ai/dsh-experimental-speech-to-text-sensevoice', '@deepseek-ai/dsh-experimental-tool-agent-team', '@deepseek-ai/dsh-experimental-translator',
  '@deepseek-ai/dsh-experimental-worktree', '@deepseek-ai/dsh-package-manifest', '@deepseek-ai/dsh-sdk-jsonrpc-server', '@deepseek-ai/dsh-sdk-protocol',
  '@deepseek-ai/dsh-session-title-all-prompts-llm', '@deepseek-ai/dsh-session-title-first-prompt-llm', '@deepseek-ai/dsh-session-title-llm',
  '@deepseek-ai/dsh-skill-badge', '@deepseek-ai/dsh-skill-office', '@deepseek-ai/dsh-tmux-context', '@deepseek-ai/dsh-tool-ralph',
  '@deepseek-ai/dsh-tool-session-query', '@deepseek-ai/dsh-tool-str-replace-editor', '@deepseek-ai/dsh-tool-terminal',
  '@deepseek-ai/dsh-tool-workspace-dependencies', '@earendil-works/pi-telemetry', '@opentelemetry/sdk-trace', '@standard-schema/spec',
  '@types/http-cache-semantics', '@types/retry', 'json-schema-to-ts', 'parseurl', 'serve-static', 'ts-algebra', 'tslib', 'type-fest', 'undici-types',
]);
/** Only reached from the rows in UNUSED_ROWS (app/host/server/agent/profile.mjs). A host that leaves those rows on must not get a runtime without these packages. */
export const LOADED_BY_UNUSED_ROWS = Object.freeze([
  '@deepseek-ai/dsh-client-hmr', '@deepseek-ai/dsh-client-locale', '@deepseek-ai/dsh-client-resources', '@deepseek-ai/dsh-client-shortcuts',
  '@deepseek-ai/dsh-client-ui-agent-preset', '@deepseek-ai/dsh-client-ui-approval', '@deepseek-ai/dsh-client-ui-attachment',
  '@deepseek-ai/dsh-client-ui-brand-official', '@deepseek-ai/dsh-client-ui-commands', '@deepseek-ai/dsh-client-ui-cordis',
  '@deepseek-ai/dsh-client-ui-deliverables', '@deepseek-ai/dsh-client-ui-goal', '@deepseek-ai/dsh-client-ui-input-trigger',
  '@deepseek-ai/dsh-client-ui-jobs', '@deepseek-ai/dsh-client-ui-message-feedback', '@deepseek-ai/dsh-client-ui-model-selection',
  '@deepseek-ai/dsh-client-ui-open-in-app', '@deepseek-ai/dsh-client-ui-permission-presets', '@deepseek-ai/dsh-client-ui-plan',
  '@deepseek-ai/dsh-client-ui-reference', '@deepseek-ai/dsh-client-ui-renderer', '@deepseek-ai/dsh-client-ui-schedule',
  '@deepseek-ai/dsh-client-ui-secret-mask', '@deepseek-ai/dsh-client-ui-session', '@deepseek-ai/dsh-client-ui-settings',
  '@deepseek-ai/dsh-client-ui-settings-account', '@deepseek-ai/dsh-client-ui-settings-agent-loop', '@deepseek-ai/dsh-client-ui-settings-general',
  '@deepseek-ai/dsh-client-ui-settings-models', '@deepseek-ai/dsh-client-ui-settings-plugins', '@deepseek-ai/dsh-client-ui-settings-session-log',
  '@deepseek-ai/dsh-client-ui-settings-shell', '@deepseek-ai/dsh-client-ui-settings-subagent', '@deepseek-ai/dsh-client-ui-settings-web-search',
  '@deepseek-ai/dsh-client-ui-shortcuts', '@deepseek-ai/dsh-client-ui-sidebar-browser', '@deepseek-ai/dsh-client-ui-sidebar-documentpreview',
  '@deepseek-ai/dsh-client-ui-sidebar-files', '@deepseek-ai/dsh-client-ui-sidebar-right', '@deepseek-ai/dsh-client-ui-sidebar-terminal',
  '@deepseek-ai/dsh-client-ui-skill', '@deepseek-ai/dsh-client-ui-subagent', '@deepseek-ai/dsh-client-ui-trajectory',
  '@deepseek-ai/dsh-client-ui-user-questions', '@deepseek-ai/dsh-client-ui-workflow-run', '@deepseek-ai/dsh-client-ui-workspace',
  '@deepseek-ai/dsh-config-editor', '@deepseek-ai/dsh-deepseek-account-platform', '@deepseek-ai/dsh-deepseek-llm-api-extensions',
  '@deepseek-ai/dsh-file-reference-local', '@deepseek-ai/dsh-harness-dev-context', '@deepseek-ai/dsh-host-open-in-app', '@deepseek-ai/dsh-llm-deepseek',
  '@deepseek-ai/dsh-llm-deepseek-account', '@deepseek-ai/dsh-llm-deepseek-api-key', '@deepseek-ai/dsh-otel',
  '@deepseek-ai/dsh-plugin-package-inventory-deepseek', '@deepseek-ai/dsh-session-log-deepseek', '@deepseek-ai/dsh-session-log-export',
  '@deepseek-ai/dsh-session-stats', '@deepseek-ai/dsh-session-telemetry', '@deepseek-ai/dsh-session-telemetry-otel',
  '@deepseek-ai/dsh-session-turn-outline', '@deepseek-ai/dsh-tool-pwsh-persistent', '@deepseek-ai/dsh-workspace-changes', '@opentelemetry/api-logs',
  '@opentelemetry/otlp-transformer', '@opentelemetry/resources', '@opentelemetry/sdk-logs', '@opentelemetry/sdk-metrics', 'fflate',
]);
export const UNUSED_PACKAGES = Object.freeze([...NEVER_LOADED, ...LOADED_BY_UNUSED_ROWS]);

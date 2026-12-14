use serde_json::{Map, Value, json};
use strata_client::ascii;

use crate::similar::closest;

/// The key the tested configs carry when the server has none (not a secret).
pub const PLACEHOLDER_KEY: &str = "strata-local";
/// The output cap every tested config used.
const OUTPUT_CAP: u64 = 4096;
/// The window every config was tested on.
const TESTED_CONTEXT: u64 = 32768;
/// Where the tested configs make the app compact its conversation.
const COMPACT_AT: u64 = 15000;

/// The running server, as a config needs to know it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Target {
    /// The server root, without `/v1`.
    pub url: String,
    /// The real key, or the placeholder.
    pub key: String,
    pub model: String,
    pub context: u64,
    /// The server reads pictures with this model.
    pub vision: bool,
}

impl Target {
    /// The OpenAI-style base address: the root and `/v1`.
    pub fn base(&self) -> String {
        format!("{}/v1", self.url.trim_end_matches('/'))
    }

    /// The longest prompt a config lets the app send: the window less the tested output cap.
    pub fn input_limit(&self) -> u64 {
        1024.max(self.context.saturating_sub(OUTPUT_CAP))
    }

    /// The longest reply a config lets the app ask for: the tested 4,096 up to the tested window, then an eighth of the window, so
    /// that a compaction summary or a whole file written in one tool call is not cut off.
    pub fn output_cap(&self) -> u64 {
        OUTPUT_CAP.max(self.context / 8)
    }
}

/// Where the app should compact its conversation: the share of the input limit the tested configs used (a 32K server keeps exactly
/// the 15,000 it was tested at), so the summarising request still fits the window.
pub fn compact_at(t: &Target) -> u64 {
    COMPACT_AT.max(t.input_limit() * COMPACT_AT / (TESTED_CONTEXT - OUTPUT_CAP))
}

/// One file an app reads.
pub struct FileSpec {
    /// The path, which may start with `~`.
    pub path: &'static str,
    /// json, toml, yaml or text.
    pub kind: &'static str,
    make: fn(&Target) -> String,
    /// A JSON file merged into an existing one instead of replacing it.
    pub merge: bool,
}

/// Environment lines: name and value, in order.
pub type Env = Vec<(String, String)>;

/// One app, with the config that was tested against a Strata server at 32K context (a prompt whose answer was checked, a tool
/// call whose arguments were checked, streaming, thinking and compaction at about 15K).
pub struct Harness {
    pub id: &'static str,
    pub title: &'static str,
    /// The API it speaks.
    pub speaks: &'static str,
    /// The app version the config was tested with.
    pub tested: &'static str,
    pub files: &'static [FileSpec],
    env: Option<fn(&Target) -> Env>,
    limits: fn(&Target) -> Vec<String>,
    /// One example command.
    pub run: &'static str,
    pub install: &'static str,
    /// Built into the Strata app: nothing to write.
    pub built_in: bool,
    aliases: &'static [&'static str],
}

impl Harness {
    /// Whether the config was tested, in words.
    pub fn status(&self) -> String {
        if self.built_in {
            "built into the Strata app (tested)".to_owned()
        } else if self.tested.is_empty() {
            "not tested yet".to_owned()
        } else {
            format!("tested ({})", self.tested)
        }
    }

    /// What the app's maker's version was tested with (fixed history, nothing about this server).
    pub fn vendor_tested(&self) -> &'static str {
        if self.built_in {
            "built into Strata"
        } else if self.tested.is_empty() {
            "not tested"
        } else {
            self.tested
        }
    }
}

/// A file with the server's address, key, model and context filled in.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RenderedFile {
    pub path: String,
    pub kind: String,
    pub merge: bool,
    pub text: String,
}

/// What to show or write for one app: its files, its environment and its limits in plain words.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rendered {
    pub files: Vec<RenderedFile>,
    pub env: Env,
    pub limits: Vec<String>,
}

/// JSON as Python's `json.dumps(value, indent=2)` writes it.
pub(crate) fn pretty(value: &Value) -> String {
    ascii(&serde_json::to_string_pretty(value).unwrap_or_default())
}

fn starts(t: &Target, prefix: &str) -> bool {
    t.model.trim().to_lowercase().starts_with(prefix)
}

fn is_hy4(t: &Target) -> bool {
    starts(t, "hy4-flash")
}

fn is_inkling(t: &Target) -> bool {
    starts(t, "inkling-2-mini")
}

/// The name an app shows for the model.
pub fn display_name(t: &Target) -> &'static str {
    let model = t.model.to_lowercase();
    let names = [
        (&["hy4-flash"][..], "Tencent Hy4-Flash (Strata, local)"),
        (&["inkling-2-mini"], "Inkling-2-Mini (Strata, local)"),
        (&["qwen4"], "Qwen4-35B-A3B (Strata, local)"),
        (&["ling-3.2", "ling32"], "Ling-3.2-Air (Strata, local)"),
        (&["qwen3.6", "qwen36"], "Qwen3.6-35B-A3B (Strata, local)"),
        (&["ornith-1.5"], "Ornith-1.5-35B-A3B (Strata, local)"),
    ];
    names
        .iter()
        .find(|(prefixes, _)| prefixes.iter().any(|p| model.starts_with(p)))
        .map_or("Qwen3.8-Flash-Next (Strata, local)", |(_, name)| name)
}

/// The thinking level the pi-style apps start at.
fn thinking_level(t: &Target) -> &'static str {
    if is_inkling(t) {
        "off"
    } else if is_hy4(t) {
        "high"
    } else {
        "medium"
    }
}

fn opencode_file(t: &Target) -> String {
    let input = if t.vision {
        json!(["text", "image"])
    } else {
        json!(["text"])
    };
    let mut models = Map::new();
    models.insert(
        t.model.clone(),
        json!({
            "name": display_name(t),
            "type": "chat",
            "capabilities": {
                "tools": true,
                "input": input,
                "output": ["text"],
                "reasoning": {"supported": !is_inkling(t), "effort": ["low", "medium", "high"], "toggle": !is_inkling(t)},
            },
            "compatibility": {"reasoningField": "reasoning_content"},
            "variants": [
                {"id": "low", "settings": {"reasoningEffort": "low"}, "body": {"reasoning_budget_tokens": 2048}},
                {"id": "none", "body": {"reasoning_effort": "none"}},
                {"id": "budget", "body": {"reasoning_budget_tokens": 4096}},
            ],
            "limit": {"context": t.context, "input": t.input_limit(), "output": t.output_cap()},
        }),
    );
    pretty(&json!({
        "$schema": "https://opencode.ai/config.json",
        "model": format!("strata/{}", t.model),
        "compaction": {"auto": true, "buffer": 1024.max(t.input_limit().saturating_sub(compact_at(t)))},
        "share": "disabled",
        "providers": {"strata": {
            "package": "@opencode/ai/providers/openai-compatible",
            "name": "Strata (local)",
            "settings": {"baseURL": t.base(), "apiKey": t.key},
            "models": models,
        }},
    }))
}

fn codex_file(t: &Target) -> String {
    format!(
        "model = \"{model}\"\nmodel_provider = \"strata\"\nmodel_context_window = {context}\n\
         model_auto_compact_token_limit = {compact}\nmodel_reasoning_summary = \"auto\"\napproval_policy = \"never\"\n\
         sandbox_mode = \"workspace-write\"\ncheck_for_update_on_startup = false\n\n[model_providers.strata]\n\
         name = \"Strata (local)\"\nbase_url = \"{base}\"\nwire_api = \"responses\"\nenv_key = \"STRATA_API_KEY\"\n\
         stream_idle_timeout_ms = 600000\n\n[model_providers.strata.capabilities]\nremote_compaction = \"unsupported\"\n",
        model = t.model,
        context = t.context,
        compact = compact_at(t),
        base = t.base(),
    )
}

fn cline_file(t: &Target) -> String {
    pretty(&json!({
        "apiProvider": "openai",
        "openAiBaseUrl": t.base(),
        "openAiApiKey": t.key,
        "openAiModelId": t.model,
        "openAiModelInfo": {"maxTokens": t.output_cap(), "contextWindow": t.context, "supportsImages": true,
                            "supportsPromptCache": true, "inputPrice": 0, "outputPrice": 0},
    }))
}

fn claude_env(t: &Target) -> Env {
    let model = t.model.as_str();
    let mut env = vec![
        ("ANTHROPIC_BASE_URL", t.url.trim_end_matches('/').to_owned()),
        ("ANTHROPIC_AUTH_TOKEN", t.key.clone()),
        ("ANTHROPIC_MODEL", model.to_owned()),
        ("ANTHROPIC_SMALL_FAST_MODEL", model.to_owned()),
        ("ANTHROPIC_DEFAULT_SONNET_MODEL", model.to_owned()),
        ("ANTHROPIC_DEFAULT_OPUS_MODEL", model.to_owned()),
        ("ANTHROPIC_DEFAULT_HAIKU_MODEL", model.to_owned()),
        ("CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC", "1".to_owned()),
        ("DISABLE_AUTOUPDATER", "1".to_owned()),
        ("DISABLE_TELEMETRY", "1".to_owned()),
        ("CLAUDE_CODE_MAX_CONTEXT_TOKENS", t.context.to_string()),
        ("CLAUDE_CODE_MAX_OUTPUT_TOKENS", t.output_cap().to_string()),
    ];
    if t.context <= 40960 {
        env.push(("CLAUDE_CODE_SIMPLE", "1".to_owned()));
    }
    env.into_iter().map(|(k, v)| (k.to_owned(), v)).collect()
}

/// Environment lines as a JSON object.
pub fn env_object(env: &[(String, String)]) -> Value {
    Value::Object(env.iter().map(|(k, v)| (k.clone(), json!(v))).collect())
}

fn claude_file(t: &Target) -> String {
    pretty(&json!({"env": env_object(&claude_env(t))}))
}

fn omp_models(t: &Target) -> String {
    let head = format!(
        "providers:\n  strata:\n    baseUrl: {}\n    api: openai-completions\n    auth: none\n    compat:\n      supportsDeveloperRole: false\n    \
         models:\n      - id: {}\n        name: {}\n",
        t.base(),
        t.model,
        display_name(t)
    );
    let cost = "        cost: {input: 0, output: 0, cacheRead: 0, cacheWrite: 0}\n";
    if is_inkling(t) {
        return format!(
            "{head}        reasoning: false\n        input: [text]\n        contextWindow: {}\n        maxTokens: {}\n{cost}",
            t.context,
            t.output_cap()
        );
    }
    let (efforts, level) = if is_hy4(t) {
        ("[high, max]", "high")
    } else {
        ("[minimal, low, medium, high]", "medium")
    };
    format!(
        "{head}        reasoning: true\n        input: [text]\n        contextWindow: {}\n        maxTokens: {}\n        thinking:\n          \
         mode: effort\n          efforts: {efforts}\n          defaultLevel: {level}\n{cost}",
        t.context,
        t.output_cap()
    )
}

fn omp_config(t: &Target) -> String {
    format!(
        "modelRoles:\n  default: strata/{}\ndefaultThinkingLevel: {}\ncompaction:\n  enabled: true\n  thresholdTokens: {}\n  \
         keepRecentTokens: 4000\n  methodOrder:\n    - soft\n  idleEnabled: false\nsetupVersion: 2\n",
        t.model,
        thinking_level(t),
        compact_at(t)
    )
}

fn pi_models(t: &Target) -> String {
    pretty(&json!({"providers": {"strata": {
        "baseUrl": t.base(),
        "api": "openai-completions",
        "apiKey": t.key,
        "compat": {"supportsDeveloperRole": false, "supportsReasoningEffort": false},
        "models": [{"id": t.model, "name": display_name(t), "reasoning": !is_inkling(t), "input": ["text"],
                    "contextWindow": t.context, "maxTokens": t.output_cap(),
                    "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0}}],
    }}}))
}

fn pi_settings(t: &Target) -> String {
    pretty(&json!({
        "defaultProvider": "strata",
        "defaultModel": t.model,
        "defaultThinkingLevel": thinking_level(t),
        "compaction": {"enabled": true, "reserveTokens": 1024.max(t.context.saturating_sub(compact_at(t))), "keepRecentTokens": 4000},
    }))
}

fn hermes_file(t: &Target) -> String {
    format!(
        "model:\n  default: {}\n  provider: lmstudio\n  base_url: {}\n  context_length: {}\ncompression:\n  enabled: true\n  \
         threshold_tokens: {}\nauxiliary:\n  compression:\n    context_length: 65536\n",
        t.model,
        t.base(),
        t.context,
        compact_at(t)
    )
}

fn openclaw_file(t: &Target) -> String {
    pretty(&json!({
        "models": {"mode": "merge", "providers": {"strata": {
            "baseUrl": t.base(),
            "apiKey": t.key,
            "api": "openai-completions",
            "models": [{"id": t.model, "name": format!("{} (Strata)", t.model), "contextWindow": t.context,
                        "contextTokens": t.context * 23192 / 32768, "maxTokens": t.output_cap(), "reasoning": !is_inkling(t),
                        "input": ["text"], "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0}}],
        }}},
        "agents": {"defaults": {"model": {"primary": format!("strata/{}", t.model)},
                                "compaction": {"enabled": true, "notifyUser": true, "keepRecentTokens": 4000}}},
    }))
}

fn words(lines: &[&str]) -> Vec<String> {
    lines.iter().map(|l| (*l).to_owned()).collect()
}

fn limits_opencode(t: &Target) -> Vec<String> {
    let mut out = vec![format!(
        "The setup needs limit.input (strata connect sets it to {}); without it OpenCode never compacts its conversation.",
        t.input_limit()
    )];
    out.extend(words(&[
        "Its first start downloads a plug-in from npm (internet needed once; the first run can take over a minute).",
        "In a script or over ssh, run it as: opencode run \"...\" < /dev/null (it waits for typing otherwise).",
        "Its system prompt and tools take about 7.4K tokens of the window.",
    ]));
    out
}

fn limits_codex(_: &Target) -> Vec<String> {
    words(&[
        "Codex prints \"Model metadata ... not found\" on every start: harmless, it does not know the model.",
        "It will not send without STRATA_API_KEY set; any text works when the server has no key.",
        "Where the sandbox cannot start (no bubblewrap), use --dangerously-bypass-approvals-and-sandbox only in a throwaway folder.",
        "Its system prompt and tools take about 8.6K tokens of the window.",
    ])
}

fn limits_claude(t: &Target) -> Vec<String> {
    let mut out = vec![
        format!(
            "ANTHROPIC_BASE_URL is the server address {} without /v1: Claude Code adds /v1/messages itself (with /v1 in it the requests \
             go to /v1/v1/messages).",
            t.url
        ),
        format!(
            "Set CLAUDE_CODE_MAX_CONTEXT_TOKENS to the served context ({} here) and CLAUDE_CODE_MAX_OUTPUT_TOKENS={}: without them Claude \
             Code assumes a 100K window and never compacts, or compacts on every turn.",
            t.context,
            t.output_cap()
        ),
    ];
    out.extend(words(&[
        "Set \"anthropic_thinking\": \"on_request\" in strata-<model>.json (or run-defaults.json) so Claude Code's short helper and \
         auto-compaction summary requests do not spend their output room thinking (#6460).",
        "Set --conversation-cache-min-tokens 2048 (for example --conversation-cache-min-tokens 2048 --conversation-cache-slots 8) so \
         Claude Code's small side requests (titles, summaries) do not evict your main parked conversation (#6463).",
        "No Anthropic login or credential is used; the token is only checked by your own server.",
        "The notice [claude-code:unrecognized_model] on stderr is harmless.",
    ]));
    if t.context <= 40960 {
        out.push(
            "Its full prompt is 15.6K tokens (20 tools): with a 32K window use CLAUDE_CODE_SIMPLE=1 (3 tools, 1.25K tokens), as set here."
                .to_owned(),
        );
    }
    out
}

fn limits_cline(t: &Target) -> Vec<String> {
    vec![
        format!(
            "Select 'OpenAI Compatible' in Cline's API Provider settings and point Base URL at {} with Model ID {}.",
            t.base(),
            t.model
        ),
        format!(
            "Set Context Window Size to {} and Max Output Tokens to {}; enable Supports Images when vision is on.",
            t.context,
            t.output_cap()
        ),
        "No cloud key is needed: any API key text works when Strata runs locally without an API key.".to_owned(),
    ]
}

fn limits_omp(_: &Target) -> Vec<String> {
    words(&[
        "Its system prompt and tools take about 7.5K tokens of the window.",
        "One small title/summary request may come back empty because the model spent its 512 tokens thinking; omp carries on.",
    ])
}

fn limits_pi(t: &Target) -> Vec<String> {
    vec![
        "pi has the smallest prompt of the eight (1.5K tokens): the most room for the conversation.".to_owned(),
        format!(
            "It compacts after the turn that crosses the line, so one turn can reach about {}K tokens before it summarises.",
            (compact_at(t) as f64 / 1000.0).round_ties_even()
        ),
    ]
}

fn limits_hermes(t: &Target) -> Vec<String> {
    let mut out = words(&[
        "Hermes refuses a window under 64,000 tokens unless the provider is lmstudio with an explicit context_length: the config uses \
         that, and auxiliary.compression.context_length 65536 for its summariser (the same floor).",
        "Its system prompt and 20 tools take about 12.9K tokens (40% of a 32K window): about 19K is left for the conversation.",
        "Its own 64K minimum floors the compaction threshold, so it compacts later than the value above (around 20K on a 32K window); it \
         still fits 32K.",
    ]);
    if t.context < 65536 {
        out.insert(
            0,
            format!(
                "WARNING: Hermes is built for 64K or more. At {}K it works only through the workaround above.",
                t.context / 1024
            ),
        );
    }
    out
}

fn limits_openclaw(_: &Target) -> Vec<String> {
    words(&[
        "OpenClaw needs Node 24.16 or newer. On older Node, npm install -g openclaw quietly installs an empty 0.0.1 placeholder.",
        "Its own token count runs 10-30% above the server's, so keep contextTokens (set here) below the window.",
        "The embedded agent writes notes into its workspace folder: give it a scratch folder.",
        "Harmless on exit: 'SQLite reclamation Worker failed' and 'semantic vector embeddings unavailable'.",
    ])
}

fn limits_dsh(_: &Target) -> Vec<String> {
    words(&[
        "DeepSeek Harness is Strata's own coding harness inside the Strata app: nothing to write here.",
        "Its package default compaction headroom (64K) is larger than a 32K window; the app's bridge sets it for you.",
    ])
}

/// The apps, in the order they are listed.
pub static HARNESSES: [Harness; 9] = [
    Harness {
        id: "opencode",
        title: "OpenCode",
        speaks: "chat + tools",
        tested: "opencode 2.2.3",
        files: &[FileSpec {
            path: "~/.config/opencode/opencode.json",
            kind: "json",
            make: opencode_file,
            merge: true,
        }],
        env: None,
        limits: limits_opencode,
        run: "opencode run \"your task\"",
        install: "npm i -g opencode-ai",
        built_in: false,
        aliases: &[],
    },
    Harness {
        id: "codex",
        title: "Codex CLI",
        speaks: "responses + tools",
        tested: "codex-cli 0.163.0",
        files: &[FileSpec {
            path: "~/.codex/config.toml",
            kind: "toml",
            make: codex_file,
            merge: false,
        }],
        env: Some(|t| vec![("STRATA_API_KEY".to_owned(), t.key.clone())]),
        limits: limits_codex,
        run: "codex exec --skip-git-repo-check \"your task\"",
        install: "npm i -g @openai/codex",
        built_in: false,
        aliases: &[],
    },
    Harness {
        id: "claude-code",
        title: "Claude Code",
        speaks: "messages + tools",
        tested: "Claude Code 2.1.302",
        files: &[FileSpec {
            path: "~/.claude/settings.json",
            kind: "json",
            make: claude_file,
            merge: true,
        }],
        env: Some(claude_env),
        limits: limits_claude,
        run: "claude -p \"your task\"",
        install: "npm i -g @anthropic-ai/claude-code",
        built_in: false,
        aliases: &["claude"],
    },
    Harness {
        id: "cline",
        title: "Cline",
        speaks: "chat + tools",
        tested: "Cline 3.17",
        files: &[FileSpec {
            path: "~/.cline/strata-provider.json",
            kind: "json",
            make: cline_file,
            merge: true,
        }],
        env: None,
        limits: limits_cline,
        run: "",
        install: "Install Cline in VS Code (saoudrizwan.claude-dev)",
        built_in: false,
        aliases: &[],
    },
    Harness {
        id: "omp",
        title: "oh-my-pi (omp)",
        speaks: "chat + tools",
        tested: "omp 18.11.2",
        files: &[
            FileSpec {
                path: "~/.omp/agent/models.yml",
                kind: "yaml",
                make: omp_models,
                merge: false,
            },
            FileSpec {
                path: "~/.omp/agent/config.yml",
                kind: "yaml",
                make: omp_config,
                merge: false,
            },
        ],
        env: None,
        limits: limits_omp,
        run: "omp -p \"your task\"",
        install: "curl -fsSL https://omp.sh/install | sh",
        built_in: false,
        aliases: &["oh-my-pi"],
    },
    Harness {
        id: "pi",
        title: "pi (pi.dev)",
        speaks: "chat + tools",
        tested: "pi 0.74.2",
        files: &[
            FileSpec {
                path: "~/.pi/agent/models.json",
                kind: "json",
                make: pi_models,
                merge: true,
            },
            FileSpec {
                path: "~/.pi/agent/settings.json",
                kind: "json",
                make: pi_settings,
                merge: true,
            },
        ],
        env: Some(|_| vec![("PI_SKIP_VERSION_CHECK".to_owned(), "1".to_owned())]),
        limits: limits_pi,
        run: "pi -p \"your task\"",
        install: "npm install -g @earendil-works/pi-coding-agent",
        built_in: false,
        aliases: &[],
    },
    Harness {
        id: "hermes",
        title: "Hermes Agent",
        speaks: "chat + tools",
        tested: "Hermes Agent 2026.9.24",
        files: &[FileSpec {
            path: "~/.hermes/config.yaml",
            kind: "yaml",
            make: hermes_file,
            merge: false,
        }],
        env: Some(|t| vec![("OPENAI_API_KEY".to_owned(), t.key.clone())]),
        limits: limits_hermes,
        run: "hermes chat -Q --yolo -q \"your task\"",
        install: "",
        built_in: false,
        aliases: &["hermes-agent"],
    },
    Harness {
        id: "openclaw",
        title: "OpenClaw",
        speaks: "chat + tools",
        tested: "OpenClaw 2026.10.4",
        files: &[FileSpec {
            path: "~/.openclaw/openclaw.json",
            kind: "json",
            make: openclaw_file,
            merge: true,
        }],
        env: None,
        limits: limits_openclaw,
        run: "openclaw agent --local --agent main --session-id demo --thinking low -m \"your task\"",
        install: "npm install -g openclaw (Node 24.16+)",
        built_in: false,
        aliases: &[],
    },
    Harness {
        id: "deepseek-harness",
        title: "DeepSeek Harness",
        speaks: "the Strata app",
        tested: "DSH 0.2.1-alpha.3",
        files: &[],
        env: None,
        limits: limits_dsh,
        run: "",
        install: "",
        built_in: true,
        aliases: &["deepseek", "dsh"],
    },
];

/// The app with this id, alias or title (case does not matter).
pub fn find(name: &str) -> Option<&'static Harness> {
    let key = name.trim().to_lowercase();
    HARNESSES
        .iter()
        .find(|h| key == h.id || h.aliases.contains(&key.as_str()) || key == h.title.to_lowercase())
}

/// The app id closest to a mistyped name.
pub fn closest_name(name: &str) -> Option<&'static str> {
    let ids: Vec<&'static str> = HARNESSES.iter().map(|h| h.id).collect();
    closest(name, &ids)
}

/// The server root: the address without a trailing `/v1` (people paste the OpenAI-style base).
pub fn server_root(url: &str) -> String {
    let root = url.trim().trim_end_matches('/');
    if root.to_lowercase().ends_with("/v1") {
        root[..root.len() - 3].trim_end_matches('/').to_owned()
    } else {
        root.to_owned()
    }
}

/// The server as the configs see it: its root, its key (the placeholder without one), its model and its window (32K unknown).
pub fn target(url: &str, key: &str, model: &str, context: Option<u64>, vision: bool) -> Target {
    Target {
        url: server_root(url),
        key: if key.is_empty() {
            PLACEHOLDER_KEY.to_owned()
        } else {
            key.to_owned()
        },
        model: if model.is_empty() {
            "strata".to_owned()
        } else {
            model.to_owned()
        },
        context: context.filter(|c| *c != 0).unwrap_or(32768),
        vision,
    }
}

/// The files, environment and limits of `h` for `t`.
pub fn render(h: &Harness, t: &Target) -> Rendered {
    Rendered {
        files: h
            .files
            .iter()
            .map(|f| RenderedFile {
                path: f.path.to_owned(),
                kind: f.kind.to_owned(),
                merge: f.merge,
                text: (f.make)(t),
            })
            .collect(),
        env: h.env.map(|env| env(t)).unwrap_or_default(),
        limits: (h.limits)(t),
    }
}

/// `text` with the key hidden after its first ten characters (the placeholder and no key are left as they are).
pub fn mask(text: &str, key: &str) -> String {
    if key.is_empty() || key == PLACEHOLDER_KEY {
        return text.to_owned();
    }
    let shown: String = key.chars().take(10).collect();
    text.replace(key, &format!("{shown}{}", "•".repeat(8)))
}

#[cfg(test)]
mod tests {
    use super::*;

    const URL: &str = "http://127.0.0.1:18900";

    fn rendered(id: &str, key: &str, model: &str, context: u64) -> Rendered {
        render(
            find(id).unwrap(),
            &target(URL, key, model, Some(context), false),
        )
    }

    fn json_of(file: &RenderedFile) -> Value {
        serde_json::from_str(&file.text).unwrap()
    }

    fn env_of(r: &Rendered, name: &str) -> String {
        r.env.iter().find(|(k, _)| k == name).unwrap().1.clone()
    }

    #[test]
    fn all_nine_are_tested_and_have_limits() {
        let ids: Vec<&str> = HARNESSES.iter().map(|h| h.id).collect();
        assert_eq!(
            ids,
            [
                "opencode",
                "codex",
                "claude-code",
                "cline",
                "omp",
                "pi",
                "hermes",
                "openclaw",
                "deepseek-harness"
            ]
        );
        for h in &HARNESSES {
            assert!(
                !h.tested.is_empty() && h.status().contains("tested"),
                "{}",
                h.id
            );
            assert!(
                !render(h, &target(URL, "", "m", None, false))
                    .limits
                    .is_empty(),
                "{}",
                h.id
            );
        }
        assert_eq!(find("Claude").unwrap().id, "claude-code");
        assert_eq!(find(" OpenCode ").unwrap().id, "opencode");
        assert_eq!(find("dsh").unwrap().id, "deepseek-harness");
        assert!(find("vim").is_none());
        assert_eq!(closest_name("opncode"), Some("opencode"));
        assert_eq!(closest_name("zzzz"), None);
    }

    #[test]
    fn opencode_has_limit_input_and_the_15k_compaction_buffer() {
        let cfg = json_of(&rendered("opencode", "", "qwen3.8-flash-next-q2_0", 32768).files[0]);
        let model = &cfg["providers"]["strata"]["models"]["qwen3.8-flash-next-q2_0"];
        assert_eq!(
            model["limit"],
            json!({"context": 32768, "input": 28672, "output": 4096})
        );
        assert_eq!(cfg["compaction"]["buffer"], 13672);
        assert_eq!(
            cfg["providers"]["strata"]["settings"]["baseURL"],
            format!("{URL}/v1")
        );
        assert_eq!(
            cfg["providers"]["strata"]["settings"]["apiKey"],
            PLACEHOLDER_KEY
        );
        assert_eq!(model["capabilities"]["input"], json!(["text"]));
        let seeing = render(
            find("opencode").unwrap(),
            &target(URL, "", "m", Some(32768), true),
        );
        assert_eq!(
            json_of(&seeing.files[0])["providers"]["strata"]["models"]["m"]["capabilities"]["input"],
            json!(["text", "image"])
        );
        let wide = json_of(&rendered("opencode", "", "m", 131072).files[0]);
        let limit = &wide["providers"]["strata"]["models"]["m"]["limit"];
        assert_eq!(
            limit,
            &json!({"context": 131072, "input": 126976, "output": 16384})
        );
        let trigger = 126976 - wide["compaction"]["buffer"].as_u64().unwrap();
        assert!(trigger + 16384 < 131072);
        let p = &wide["providers"]["strata"];
        assert_eq!(p["package"], "@opencode/ai/providers/openai-compatible");
        let settings: Vec<&String> = p["settings"].as_object().unwrap().keys().collect();
        assert_eq!(settings, ["baseURL", "apiKey"]);
        assert!(p["models"]["m"]["capabilities"]["tools"] == true);
        assert!(p["models"]["m"]["capabilities"]["reasoning"]["supported"] == true);
    }

    #[test]
    fn codex_uses_responses_the_key_variable_and_no_remote_compaction() {
        let out = rendered("codex", "sk-real", "qwen3.8-flash-next-q2_0", 32768);
        let text = &out.files[0].text;
        for want in [
            "wire_api = \"responses\"",
            "model_auto_compact_token_limit = 15000",
            "base_url = \"http://127.0.0.1:18900/v1\"",
            "[model_providers.strata.capabilities]",
            "remote_compaction = \"unsupported\"",
        ] {
            assert!(text.contains(want), "{want}\n{text}");
        }
        assert_eq!(
            out.env,
            [("STRATA_API_KEY".to_owned(), "sk-real".to_owned())]
        );
    }

    #[test]
    fn claude_code_sets_window_and_output_cap_and_has_no_login() {
        let out = rendered("claude-code", "", "qwen3.8-flash-next-q2_0", 32768);
        assert_eq!(env_of(&out, "ANTHROPIC_BASE_URL"), URL);
        assert_eq!(env_of(&out, "CLAUDE_CODE_MAX_CONTEXT_TOKENS"), "32768");
        assert_eq!(env_of(&out, "CLAUDE_CODE_MAX_OUTPUT_TOKENS"), "4096");
        assert_eq!(env_of(&out, "CLAUDE_CODE_SIMPLE"), "1");
        assert_eq!(json_of(&out.files[0])["env"], env_object(&out.env));
        assert!(
            out.limits
                .iter()
                .any(|l| l.contains("CLAUDE_CODE_MAX_OUTPUT_TOKENS=4096"))
        );
        let big = rendered("claude-code", "", "strata", 131072);
        assert_eq!(env_of(&big, "CLAUDE_CODE_MAX_CONTEXT_TOKENS"), "131072");
        assert_eq!(env_of(&big, "CLAUDE_CODE_MAX_OUTPUT_TOKENS"), "16384");
        assert!(!big.env.iter().any(|(k, _)| k == "CLAUDE_CODE_SIMPLE"));
        assert!(
            big.limits
                .iter()
                .any(|l| l.contains("CLAUDE_CODE_MAX_OUTPUT_TOKENS=16384"))
        );
        let joined = big.limits.join("\n");
        assert!(
            joined.contains("\"anthropic_thinking\": \"on_request\"")
                && joined.contains("--conversation-cache-min-tokens")
        );
        let pasted = render(
            find("claude-code").unwrap(),
            &target("http://127.0.0.1:8080/v1/", "k", "m", None, false),
        );
        assert_eq!(
            env_of(&pasted, "ANTHROPIC_BASE_URL"),
            "http://127.0.0.1:8080"
        );
        let opencode = render(
            find("opencode").unwrap(),
            &target("http://127.0.0.1:8080/v1", "", "m", None, false),
        );
        assert!(
            opencode.files[0].text.contains("http://127.0.0.1:8080/v1")
                && !opencode.files[0].text.contains("/v1/v1")
        );
    }

    #[test]
    fn pi_omp_hermes_openclaw_and_cline_numbers() {
        let pi = rendered("pi", "", "qwen3.8-flash-next-q2_0", 32768).files;
        assert_eq!(json_of(&pi[1])["compaction"]["reserveTokens"], 17768);
        assert_eq!(
            json_of(&pi[0])["providers"]["strata"]["models"][0]["contextWindow"],
            32768
        );
        let pi64 = rendered("pi", "", "m", 65536).files;
        assert_eq!(json_of(&pi64[1])["compaction"]["reserveTokens"], 33394);
        let omp = rendered("omp", "", "qwen3.8-flash-next-q2_0", 32768).files;
        assert!(
            omp[1].text.contains("thresholdTokens: 15000")
                && omp[0].text.contains("contextWindow: 32768")
        );
        let hermes = rendered("hermes", "", "m", 32768);
        assert!(
            hermes.files[0].text.contains("provider: lmstudio")
                && hermes.files[0].text.contains("context_length: 65536")
        );
        assert!(hermes.limits[0].starts_with("WARNING: Hermes is built for 64K or more. At 32K"));
        assert!(
            !rendered("hermes", "", "m", 131072)
                .limits
                .iter()
                .any(|l| l.contains("WARNING"))
        );
        let claw = json_of(&rendered("openclaw", "", "m", 32768).files[0]);
        assert_eq!(
            claw["models"]["providers"]["strata"]["models"][0]["contextTokens"],
            23192
        );
        assert!(
            rendered("openclaw", "", "m", 32768)
                .limits
                .iter()
                .any(|l| l.contains("Node 24.16"))
        );
        let cline = json_of(&rendered("cline", "sk-cline", "strata", 131072).files[0]);
        assert_eq!(cline["apiProvider"], "openai");
        assert_eq!(cline["openAiBaseUrl"], format!("{URL}/v1"));
        assert_eq!(cline["openAiModelId"], "strata");
        assert_eq!(cline["openAiModelInfo"]["contextWindow"], 131072);
        assert_eq!(cline["openAiModelInfo"]["maxTokens"], 16384);
        assert_eq!(cline["openAiModelInfo"]["supportsImages"], true);
        for (id, text) in [
            ("omp", "maxTokens: 16384"),
            ("pi", "\"maxTokens\": 16384"),
            ("openclaw", "\"maxTokens\": 16384"),
        ] {
            assert!(
                rendered(id, "", "m", 131072).files[0].text.contains(text),
                "{id}"
            );
        }
        assert!(
            !rendered("omp", "", "m", 131072).files[0]
                .text
                .contains("maxTokens: 4096")
        );
        let dsh = rendered("deepseek-harness", "", "m", 32768);
        assert!(dsh.files.is_empty() && dsh.limits.join(" ").contains("Strata app"));
    }

    #[test]
    fn the_caps_and_the_compaction_point_follow_the_window() {
        let caps: Vec<u64> = [8192, 32768, 65536, 131072, 204800, 524288]
            .iter()
            .map(|c| target(URL, "", "m", Some(*c), false).output_cap())
            .collect();
        assert_eq!(caps, [4096, 4096, 8192, 16384, 25600, 65536]);
        let wide = target(URL, "", "m", Some(262144), false);
        assert_eq!(compact_at(&wide), 135000);
        let cfg = json_of(&rendered("opencode", "", "m", 262144).files[0]);
        assert_eq!(
            wide.input_limit() - cfg["compaction"]["buffer"].as_u64().unwrap(),
            135000
        );
        assert!(
            rendered("codex", "", "m", 262144).files[0]
                .text
                .contains("model_auto_compact_token_limit = 135000")
        );
        assert!(
            rendered("omp", "", "m", 262144).files[1]
                .text
                .contains("thresholdTokens: 135000")
        );
        assert_eq!(compact_at(&target(URL, "", "m", Some(32768), false)), 15000);
        assert!(rendered("pi", "", "m", 262144).limits[1].contains("about 135K tokens"));
    }

    #[test]
    fn every_family_has_its_name_and_thinking() {
        let name = |model: &str| display_name(&target(URL, "k", model, Some(131072), false));
        for (model, want) in [
            ("qwen4-35b-a3b-balanced", "Qwen4-35B-A3B (Strata, local)"),
            ("ling-3.2-air-sq-96", "Ling-3.2-Air (Strata, local)"),
            ("ling32-sq-96", "Ling-3.2-Air (Strata, local)"),
            ("hy4-flash-sq-64", "Tencent Hy4-Flash (Strata, local)"),
            ("inkling-2-mini-sq-20", "Inkling-2-Mini (Strata, local)"),
            (
                "qwen3.8-flash-next-iq3_s",
                "Qwen3.8-Flash-Next (Strata, local)",
            ),
            (
                "ornith-1.5-35b-a3b-q5_k_m",
                "Ornith-1.5-35B-A3B (Strata, local)",
            ),
            (
                "qwen3.6-35b-a3b-ud-q4_k_xl",
                "Qwen3.6-35B-A3B (Strata, local)",
            ),
        ] {
            assert_eq!(name(model), want, "{model}");
        }
        let qwen4 = json_of(&rendered("opencode", "", "qwen4-35b-a3b-balanced", 131072).files[0]);
        assert_eq!(
            qwen4["providers"]["strata"]["models"]["qwen4-35b-a3b-balanced"]["name"],
            "Qwen4-35B-A3B (Strata, local)"
        );
        let hy4 = rendered("omp", "k", "hy4-flash-sq-64", 131072).files;
        assert!(
            hy4[0]
                .text
                .contains("name: Tencent Hy4-Flash (Strata, local)")
        );
        assert!(
            hy4[0].text.contains("efforts: [high, max]")
                && hy4[0].text.contains("defaultLevel: high")
        );
        assert!(
            !hy4[0].text.contains("minimal") && hy4[1].text.contains("defaultThinkingLevel: high")
        );
        let hy4_pi = rendered("pi", "k", "hy4-flash-sq-64", 131072).files;
        assert!(hy4_pi[0].text.contains("Tencent Hy4-Flash (Strata, local)"));
        assert_eq!(json_of(&hy4_pi[1])["defaultThinkingLevel"], "high");
        let qwen = rendered("omp", "k", "qwen3.8-flash-next-iq3_s", 32768).files;
        assert!(
            qwen[0]
                .text
                .contains("efforts: [minimal, low, medium, high]")
                && qwen[1].text.contains("defaultThinkingLevel: medium")
        );
        let ink = "inkling-2-mini-sq-20";
        let ink_oc = json_of(&rendered("opencode", "", ink, 32768).files[0]);
        assert_eq!(
            ink_oc["providers"]["strata"]["models"][ink]["capabilities"]["reasoning"]["supported"],
            false
        );
        let ink_omp = rendered("omp", "", ink, 32768).files;
        assert!(
            ink_omp[0].text.contains("reasoning: false")
                && ink_omp[1].text.contains("defaultThinkingLevel: off")
        );
        assert!(
            rendered("pi", "", ink, 32768).files[1]
                .text
                .contains("\"defaultThinkingLevel\": \"off\"")
        );
    }

    #[test]
    fn json_files_are_written_as_python_writes_them() {
        let text = &rendered("pi", "k", "m", 32768).files[1].text;
        assert!(
            text.starts_with("{\n  \"defaultProvider\": \"strata\",\n  \"defaultModel\": \"m\","),
            "{text}"
        );
        let named = rendered("cline", "", "modèle", 32768);
        assert!(
            named.files[0]
                .text
                .contains("\"openAiModelId\": \"mod\\u00e8le\"")
        );
    }

    #[test]
    fn the_key_is_masked_but_never_the_placeholder() {
        assert_eq!(
            mask("key sk-strata-abcdefghij1234", "sk-strata-abcdefghij1234"),
            "key sk-strata-••••••••"
        );
        assert_eq!(mask("strata-local", PLACEHOLDER_KEY), "strata-local");
        assert_eq!(mask("text", ""), "text");
        assert_eq!(server_root(" http://a:1/V1/ "), "http://a:1");
        assert_eq!(target("http://a:1", "", "", None, false).model, "strata");
    }
}

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::env;
use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::process;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread;
use std::time::{Duration, Instant, UNIX_EPOCH};

use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use strata_helper::json::dumps;
use strata_helper::reason;
use strata_net::rule::{self, Ask, Gone, Missed, Rule, Way};
use ureq::ResponseExt;
use ureq::http::StatusCode;

use crate::Failure;
use crate::parent;
use strata_helper::python;

const PINNED_REVISION: &str = "de4b8e4d43b917e7706784d8bb445c9af86a3540";
const CHECKPOINT: &str = "/Qwen/Qwen3.8-Flash-Next/resolve/";
const QWEN4_REPO: &str = "/Qwen/Qwen4-35B-A3B/";
const QWEN4_REVISION: &str = "e45bb9529f2e6c3f4c2c91984926a3e1619f296d";

/// `verify`'s exit code: a tensor is missing or corrupt.
const BAD: u8 = 3;
/// The server did not answer (the `[X]` lines say so; setup stops).
const NO_ANSWER: u8 = 4;
/// This computer has no connection at all: setup goes on without the draft layer.
pub const OFFLINE: u8 = 5;
/// The download is too slow or stalled for good: the draft layer is optional, setup goes on without it.
const SLOW: u8 = 6;

const TRIES: u32 = 6;
const CDN_TTL: Duration = Duration::from_secs(600);
const STALL_SAY: f64 = 30.0;
const GIVE_UP_IDLE: f64 = 300.0;
const WINDOW: f64 = 180.0;
const MAX_MINUTES: f64 = 30.0;
const AGENT: &str = "strata-mtp-fetch";
const MIB: u64 = 1 << 20;

/// The SHA-256 of every `mtp.*` tensor's bytes in Qwen/Qwen3.8-Flash-Next at the pinned revision (#327: a mirror that ignored the
/// Range header and sent the shard's start is caught, and an install it corrupted is fetched again).
const FLASH_NEXT_PINS: [(&str, &str); 31] = [
    (
        "mtp.fc_embedding.weight",
        "241d6e87ded317a61b1aeb3ca4e28c53f1caba09ad5be66092e91fe5e3e14751",
    ),
    (
        "mtp.fc_hidden.weight",
        "97c8e427ad0177e2c713ed24a397d815b523eda15ef453f1ae6463f6c70a8f96",
    ),
    (
        "mtp.hyper_connection_mixer.hc_norm.weight",
        "ce948a398e15aeaa403c424cda34e6eed296ab2570d591bb5ff3da642b255d64",
    ),
    (
        "mtp.hyper_connection_mixer.input_mix_weight_down.weight",
        "c633d2841fda463e82045e0b93fb8cb8d511ec0c9eda616020f01aca18d71947",
    ),
    (
        "mtp.hyper_connection_mixer.input_mix_weight_up.weight",
        "6565285f0ba2923703252763cfc11d8a9bda40ab42e7548e12464b04dbdbec13",
    ),
    (
        "mtp.layers.0.attn_hyper_connection.block_inject_weight.weight",
        "c8afff64e7f54412d02120097c4255033c55245e1c1eed84cc630d428ccb864c",
    ),
    (
        "mtp.layers.0.attn_hyper_connection.hc_norm.weight",
        "1fb619aeaaf637ccd70f46f1f8f8116e6a46448cb43026b246de8ee8286ed809",
    ),
    (
        "mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight",
        "e80ac8bf3e270e9d5a949ec7c913329dc8de017d69851334820fae7b8c86a7f5",
    ),
    (
        "mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight",
        "f80f1fd44e1183e7764ea496b11ff89ead9dd758f861d4e79a770bf54956b1a5",
    ),
    (
        "mtp.layers.0.mlp.experts.down_proj",
        "539c46234f73bac70450f731f40e715f77ac32faf77def0f3f800e58aaabbbc0",
    ),
    (
        "mtp.layers.0.mlp.experts.gate_up_proj",
        "839e98f9642ebc884b178abd2090b6dc8b0bcd81ed92d7f7a08314c6a68f96d5",
    ),
    (
        "mtp.layers.0.mlp.gate.weight",
        "f0d35fa41b360a08bc0c5b1e5766aa42df960291716ee189208b5d2599462c20",
    ),
    (
        "mtp.layers.0.mlp.shared_expert.down_proj.weight",
        "d2ced8c81367cc494599d1a8cdc279c3dd6579b628ded05acd7495e99cee01d8",
    ),
    (
        "mtp.layers.0.mlp.shared_expert.gate_proj.weight",
        "f4a81109165853b3b64f36d809f98094b599763364070f5fa079200e1c386d4c",
    ),
    (
        "mtp.layers.0.mlp.shared_expert.up_proj.weight",
        "172586861eea53efbff10afc43ded5b6e49c83879e9efc01e089c652bbb0a156",
    ),
    (
        "mtp.layers.0.mlp.shared_expert_gate.weight",
        "acdd306d9996d356e4667a16ff63af6fef086fc7f570f1bc00bbe882a2a93f6e",
    ),
    (
        "mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight",
        "c5782dd92b479a1f8ef43d683fe9c917fd9e8fba81f23c1aae8817bfe4b476a6",
    ),
    (
        "mtp.layers.0.mlp_hyper_connection.hc_norm.weight",
        "21a504876b5e7b788301557c68dfb757999430eba36c66ec8ab96a63604dbfd1",
    ),
    (
        "mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight",
        "b71240036dea954e034d5ae04e097bcd7ac51cb28a44e4c93d198af3447278a1",
    ),
    (
        "mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight",
        "40756866bf2a5e82c28e407f717b6fa07614d593f78e79c7ceb2cd4ffe6dda94",
    ),
    (
        "mtp.layers.0.self_attn.indexer.index_qk_proj.weight",
        "2befafae6e944c1fc651fd73d4d527eb6f138a6c1679065b003128ee3150e859",
    ),
    (
        "mtp.layers.0.self_attn.indexer.k_layernorm.weight",
        "2db621f6a08b4085756fc69d60a4a1bd1d7fbf5d406456d2477075842efaae54",
    ),
    (
        "mtp.layers.0.self_attn.indexer.q_layernorm.weight",
        "afaf59f68e251939970ffdeacad0667dffc657a522bea62cdc44a52816fc49d6",
    ),
    (
        "mtp.layers.0.self_attn.k_norm.weight",
        "8f924b0357cf936e14fc34518205d000e1423aa60626827df81b0804fae8cdfd",
    ),
    (
        "mtp.layers.0.self_attn.k_proj.weight",
        "1a295dc2d6e633e808aeb19e00c97856a1817bbfcc83f5b610e2bfcacfcb8c38",
    ),
    (
        "mtp.layers.0.self_attn.o_proj.weight",
        "9d2fcf0ac6ac19de87f638f710cfd1af6ad14141e75b7d3d5d29fbd06f374219",
    ),
    (
        "mtp.layers.0.self_attn.q_norm.weight",
        "57957aa1e7c5a3ac628bff0ec5522ad55a39b8c0b8bd2d324ae640e3771617ef",
    ),
    (
        "mtp.layers.0.self_attn.q_proj.weight",
        "5220aef3d288f40759f7356af9ef453e5ac0256a38749a9bb803a4e9db58150d",
    ),
    (
        "mtp.layers.0.self_attn.v_proj.weight",
        "39cb12f5424e965fa71fb81db0ee230c701b7b1e0b72c36641fde7e0e41bff41",
    ),
    (
        "mtp.pre_fc_norm_embedding.weight",
        "04c4a570850e06f2d8913da8220d54d4c7f87db6eb6d45480b938e8ba41d6a86",
    ),
    (
        "mtp.pre_fc_norm_hidden.weight",
        "b933b44559879449b1baf2af8385c5c237347307e3fd452394870cb53e6eab6d",
    ),
];

/// The SHA-256 of every `mtp.*` tensor's bytes in Qwen/Qwen4-35B-A3B at the pinned revision (the weights Qwen put in on 2026-12-07,
/// checked against ModelScope's copy too): the GGUF build's draft layer is built from these, whichever source served them (#7909).
const QWEN4_PINS: [(&str, &str); 31] = [
    (
        "mtp.fc_embedding.weight",
        "568a654732d80f4de43c0b8bc6de7e09172f204edf6be9b818f9e073914db036",
    ),
    (
        "mtp.fc_hidden.weight",
        "d9f589995e5eba5bd834334a6c41546e6582fe8f71a942528ddcda5f1d7e240e",
    ),
    (
        "mtp.hyper_connection_mixer.hc_norm.weight",
        "7fe76e763722551197a07994ae8552c912034550d07b01b9b8edbc259bb797cc",
    ),
    (
        "mtp.hyper_connection_mixer.input_mix_weight_down.weight",
        "898077b1da50ec6ce16d54395767b3768beaa807c55d206b02883c242aca9612",
    ),
    (
        "mtp.hyper_connection_mixer.input_mix_weight_up.weight",
        "9ba21fb29d27f4aacc5dc3f442968f4c6672d7088a9d606319ff9568ffc230b2",
    ),
    (
        "mtp.layers.0.attn_hyper_connection.block_inject_weight.weight",
        "a0f3d461ed630bec495e6c6c899c3cd78ace97d3a6d1264a2abd8fcf2b4890d7",
    ),
    (
        "mtp.layers.0.attn_hyper_connection.hc_norm.weight",
        "336fba48c08dda383938bb3a878a288bd5d0f8b138b8273a8c223ef168d2a3ab",
    ),
    (
        "mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight",
        "0fdb944192c862a9ab56e62ebddb6ad12da795322b6e27b68ff2b98bc47f9c43",
    ),
    (
        "mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight",
        "9b9f446f00d2c16dfe80e4919f8b2d4c8968c3ef6eebdbfe0c7a539ce9c98fe2",
    ),
    (
        "mtp.layers.0.mlp.experts.down_proj",
        "e58f7a94610a185b546bb14b39f7a49b581ee741c79b1431741497f68fecf5b2",
    ),
    (
        "mtp.layers.0.mlp.experts.gate_up_proj",
        "8ccb949cc60ecac36b928e4ea4efd20d6fe5fd19e1ca2cfc01c14af2ef522ae7",
    ),
    (
        "mtp.layers.0.mlp.gate.weight",
        "c9365d750b39777d11926b113d34ce68d758189814a0a9537df9cd62158b12cd",
    ),
    (
        "mtp.layers.0.mlp.shared_expert.down_proj.weight",
        "41e071e14f7464d1c4a19948722f8cd31456ef41c3f1f5457bcead5b8fac5e1e",
    ),
    (
        "mtp.layers.0.mlp.shared_expert.gate_proj.weight",
        "43b5d46de6d04c37b94e62b8a327cf7cdeea69ed7104837ece24c55e04e7621a",
    ),
    (
        "mtp.layers.0.mlp.shared_expert.up_proj.weight",
        "ca785076d6ba11d0f4f1e2df0058dad53349a99d8f5bcca2c4dfbda9987512e2",
    ),
    (
        "mtp.layers.0.mlp.shared_expert_gate.weight",
        "bc5a6ad5344a6e14be3446949ee8d7e2dc02faedb819f5c013660d0fd0a80f73",
    ),
    (
        "mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight",
        "83312096d21b8755327833969d150310de9a85c22c49a338d1253c2a80debd6a",
    ),
    (
        "mtp.layers.0.mlp_hyper_connection.hc_norm.weight",
        "4752d33e05fa5f8a183510636851fff1b06af81de4a235e24f3434bd6edbfd53",
    ),
    (
        "mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight",
        "6780d4fc86fb626d1a17ee0f05a6a7af65bad397c7600e5a858acf22dcaa44ee",
    ),
    (
        "mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight",
        "a013bc35e1cb5f465073b7c66e579a808b612186d6e0152a6653225180dbb076",
    ),
    (
        "mtp.layers.0.self_attn.indexer.index_qk_proj.weight",
        "f097baf304d8b70eaa45770a04665a719dfef8047cab88bf843360f2ecb6c867",
    ),
    (
        "mtp.layers.0.self_attn.indexer.k_layernorm.weight",
        "588c363f1acef0bd14e377b5d6b8867b3d499532b3977de3ddd05b2693067e51",
    ),
    (
        "mtp.layers.0.self_attn.indexer.q_layernorm.weight",
        "d487a011f3ade242d923f35826f8b71b82b59181cfdee7149f6398b1964c5b86",
    ),
    (
        "mtp.layers.0.self_attn.k_norm.weight",
        "789aff916950077da61a3dc0f25cb61473026870a4f8d8537aeb813b07b2bd9b",
    ),
    (
        "mtp.layers.0.self_attn.k_proj.weight",
        "1793e0a7fe34afeee576e3368cdf575ebdaf2c8dae6e39a1625d9183ce1daa35",
    ),
    (
        "mtp.layers.0.self_attn.o_proj.weight",
        "5a875408308e90a3321c7be1cbb63bf05d3ca2df6f36de2cd67233e1dfa27de6",
    ),
    (
        "mtp.layers.0.self_attn.q_norm.weight",
        "b635fe5bfdd3d16d0000888aaece244c85c022591632c75b1dd1f6b04dfe5499",
    ),
    (
        "mtp.layers.0.self_attn.q_proj.weight",
        "a889bfdf0209aecc1822ddbe85c4f1279f188cd2c67937ac2c48f90e9fb6b473",
    ),
    (
        "mtp.layers.0.self_attn.v_proj.weight",
        "e080919f317ad8bc419035854effdb687d758ec95253600d4f8346db5f1c24d1",
    ),
    (
        "mtp.pre_fc_norm_embedding.weight",
        "3ec9e57faf8f7a2a61e0f0e3a02f10ef7586d09f1b7e68a1c4a36e92825a36c5",
    ),
    (
        "mtp.pre_fc_norm_hidden.weight",
        "8c5018a0100ac3be3ed17fdc85597df9532d1e363aec845171fcd8bc8127f3e7",
    ),
];

/// What `mtp-fetch` does.
#[derive(Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum Action {
    /// The shards' headers only (a few KB a shard): mtp-inventory.json and mtp-inventory.md.
    Inventory,
    /// The `mtp.*` tensors, one raw file each under tensors/, and mtp-manifest.json; resumable.
    Fetch,
    /// The fetched tensors against their pinned SHA-256 (exit 3: a missing or corrupt one).
    Verify,
}

/// Why a read or a run did not bring what it should.
#[derive(Debug, Clone, PartialEq)]
pub enum Trouble {
    /// The network rule gave the host up.
    Net(rule::Failure),
    /// Anything else: what happened.
    Other(String),
}

impl fmt::Display for Trouble {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Net(failure) => failure.fmt(out),
            Self::Other(words) => out.write_str(words),
        }
    }
}

impl From<io::Error> for Trouble {
    fn from(error: io::Error) -> Self {
        Self::Other(reason(&error))
    }
}

fn other(words: impl Into<String>) -> Trouble {
    Trouble::Other(words.into())
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

fn say_waiting(line: &str) {
    let _ = writeln!(io::stderr(), "  {line} ...");
}

fn variable(name: &str) -> String {
    env::var(name).unwrap_or_default()
}

/// Where the checkpoint is read from: the pinned revision on Hugging Face (or HF_ENDPOINT, a mirror), ModelScope's copy with
/// STRATA_SOURCE=modelscope, another revision with STRATA_MTP_REVISION, or another repository's resolve address (`--repo`).
struct Source {
    repo: String,
    pinned: String,
    revision: String,
}

impl Source {
    /// The source this run reads, from the variables `vars` gives (the environment's) and `given`.
    fn new(vars: impl Fn(&str) -> String, given: Option<&str>) -> Self {
        let endpoint = |name: &str, default: &str| {
            let value = vars(name);
            let value = value.trim().trim_end_matches('/');
            if value.is_empty() { default } else { value }.to_owned()
        };
        let revision = Some(vars("STRATA_MTP_REVISION"))
            .filter(|revision| !revision.is_empty())
            .unwrap_or_else(|| PINNED_REVISION.to_owned());
        let hugging = endpoint("HF_ENDPOINT", "https://huggingface.co");
        let modelscope = matches!(
            vars("STRATA_SOURCE").trim().to_lowercase().as_str(),
            "ms" | "modelscope"
        );
        let (repo, pinned) = if modelscope {
            let endpoint = endpoint("MODELSCOPE_ENDPOINT", "https://www.modelscope.cn");
            let master = format!("{endpoint}/models/Qwen/Qwen3.8-Flash-Next/resolve/master/");
            (master.clone(), master)
        } else {
            (
                format!("{hugging}{CHECKPOINT}{revision}/"),
                format!("{hugging}{CHECKPOINT}{PINNED_REVISION}/"),
            )
        };
        let repo = match given {
            Some(given) if given.ends_with('/') => given.to_owned(),
            Some(given) => format!("{given}/"),
            None => repo,
        };
        Self {
            repo,
            pinned,
            revision,
        }
    }

    /// The pinned SHA-256 of every tensor this run reads; none when it reads something that is not pinned.
    fn pins(&self) -> &'static [(&'static str, &'static str)] {
        if self.repo.contains(QWEN4_REPO) {
            let host = self.repo.split('/').nth(2).unwrap_or("");
            if self.repo.contains(&format!("/resolve/{QWEN4_REVISION}/"))
                || host.contains("modelscope")
            {
                &QWEN4_PINS
            } else {
                &[]
            }
        } else if self.repo == self.pinned {
            &FLASH_NEXT_PINS
        } else {
            &[]
        }
    }
}

fn pin<'a>(table: &[(&str, &'a str)], name: &str) -> Option<&'a str> {
    table
        .iter()
        .find(|(tensor, _)| *tensor == name)
        .map(|(_, hash)| *hash)
}

/// The progress line, `  MTP draft layer: 1.23 / 5.04 GB (24%)`, the form of setup's own download line (the app's progress parser
/// shows it). Bytes are counted as they arrive, so the line moves while a slow range is still coming; the time of the last byte and
/// the pace samples are what the watchdog reads.
pub struct Progress {
    total: u64,
    started: Instant,
    state: Mutex<Counts>,
}

struct Counts {
    done: i64,
    run: i64,
    shown: Option<Instant>,
    last_byte: Instant,
    samples: VecDeque<(Instant, i64)>,
}

impl Progress {
    /// A download of `total` bytes of which `done` are already here.
    pub fn new(total: u64, done: u64) -> Self {
        let now = Instant::now();
        Self {
            total,
            started: now,
            state: Mutex::new(Counts {
                done: done as i64,
                run: 0,
                shown: None,
                last_byte: now,
                samples: VecDeque::from([(now, 0)]),
            }),
        }
    }

    fn add(&self, count: i64) {
        self.add_at(count, Instant::now());
    }

    fn add_at(&self, count: i64, now: Instant) {
        let mut state = lock(&self.state);
        state.done += count;
        state.run += count;
        if count > 0 {
            state.last_byte = now;
        }
        if state
            .samples
            .back()
            .is_some_and(|(at, _)| now - *at >= Duration::from_secs(1))
        {
            let run = state.run;
            state.samples.push_back((now, run));
            while state.samples.len() > 600 {
                state.samples.pop_front();
            }
        }
        self.show_locked(&mut state, false);
    }

    fn take_back(&self, count: u64) {
        lock(&self.state).done -= count as i64;
    }

    fn show(&self, force: bool) {
        self.show_locked(&mut lock(&self.state), force);
    }

    fn show_locked(&self, state: &mut Counts, force: bool) {
        let now = Instant::now();
        if !force
            && state
                .shown
                .is_some_and(|shown| now - shown < Duration::from_secs(2))
        {
            return;
        }
        state.shown = Some(now);
        if self.total > 0 {
            let total = self.total as i64;
            let done = state.done.clamp(0, total);
            let percent = if done >= total {
                100
            } else {
                (100 * done / total).min(99)
            };
            let _ = writeln!(
                io::stderr(),
                "  MTP draft layer: {:6.2} / {:.2} GB ({percent}%)",
                done as f64 / 1e9,
                self.total as f64 / 1e9
            );
        }
    }

    fn pace(state: &Counts, window: f64, now: Instant) -> (f64, f64) {
        let mut old = state.samples[0];
        for sample in &state.samples {
            if (now - sample.0).as_secs_f64() <= window {
                break;
            }
            old = *sample;
        }
        let span = (now - old.0).as_secs_f64().max(1e-6);
        ((state.run - old.1) as f64 / span, span)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Verdict {
    Stall,
    GiveUp,
}

fn verdict(
    progress: &Progress,
    source: &str,
    max_minutes: f64,
    now: Instant,
) -> Option<(Verdict, String)> {
    let state = lock(&progress.state);
    let idle = (now - state.last_byte).as_secs_f64();
    let rest = (progress.total as i64 - state.done).max(0) as f64;
    if max_minutes > 0.0 && idle >= GIVE_UP_IDLE {
        let share = (100 * state.done).div_euclid((progress.total as i64).max(1));
        return Some((
            Verdict::GiveUp,
            format!(
                "no data for {} minutes from {source} at {share}% of the draft layer",
                (idle / 60.0).floor()
            ),
        ));
    }
    if max_minutes > 0.0 && (now - progress.started).as_secs_f64() >= WINDOW {
        let (rate, span) = Progress::pace(&state, WINDOW, now);
        let left = rest / rate.max(1.0);
        if span >= WINDOW * 0.9 && left > max_minutes * 60.0 {
            let would = if left >= 7200.0 {
                format!("{} hours", (left / 3600.0).round_ties_even())
            } else {
                format!("{} minutes", (left / 60.0).round_ties_even())
            };
            return Some((
                Verdict::GiveUp,
                format!(
                    "{source} gives {:.2} MB/s: the {:.2} GB still to come would take {would}",
                    rate / 1e6,
                    rest / 1e9
                ),
            ));
        }
    }
    (idle >= STALL_SAY).then(|| {
        (
            Verdict::Stall,
            format!(
                "no data for {} s from {source}: the connection is stalled; it keeps trying",
                idle.trunc()
            ),
        )
    })
}

fn max_minutes(raw: &str) -> f64 {
    match raw.trim() {
        "" => MAX_MINUTES,
        text => text.parse().unwrap_or(MAX_MINUTES),
    }
}

/// Says so when the fetch stalls, and ends the program (exit 6) when it would take longer than STRATA_MTP_MAX_MIN minutes (30)
/// at the pace of the last 3 minutes, or nothing comes for 5 minutes: the draft layer is optional, so a download that crawls must
/// not hold the install. What came is kept; the next run resumes it.
fn watch(progress: Arc<Progress>, source: String) {
    thread::spawn(move || {
        let mut said: Option<Instant> = None;
        loop {
            thread::sleep(Duration::from_secs(5));
            let now = Instant::now();
            match verdict(
                &progress,
                &source,
                max_minutes(&variable("STRATA_MTP_MAX_MIN")),
                now,
            ) {
                Some((Verdict::Stall, words)) => {
                    if said.is_none_or(|at| now - at >= Duration::from_secs(60)) {
                        said = Some(now);
                        let _ = writeln!(io::stderr(), "  [!]  {words}");
                    }
                }
                Some((Verdict::GiveUp, words)) => {
                    let _ = writeln!(
                        io::stderr(),
                        "  [!]  The draft layer (MTP) is skipped for now: {words}. The model works without it (a little slower); \
                         run setup again later, or use --source modelscope, to get it. What was downloaded is kept."
                    );
                    process::exit(i32::from(SLOW));
                }
                None => {}
            }
        }
    });
}

/// Only one fetch writes a folder: a second one waits for the first (up to 15 minutes) and then finds its tensors done.
fn lock_folder(out: &Path) -> Result<File, Trouble> {
    fs::create_dir_all(out)?;
    let file = OpenOptions::new()
        .read(true)
        .append(true)
        .create(true)
        .open(out.join(".mtp_fetch.lock"))?;
    let until = Instant::now() + Duration::from_secs(900);
    let mut told = false;
    while file.try_lock().is_err() {
        if Instant::now() > until {
            return Err(other(format!(
                "another MTP download is still writing {}: wait for it or end it (Task Manager: strata-prepare.exe), then try again",
                out.display()
            )));
        }
        if !told {
            let _ = writeln!(
                io::stderr(),
                "another MTP download is writing {}: waiting for it to end",
                out.display()
            );
            told = true;
        }
        thread::sleep(Duration::from_secs(2));
    }
    Ok(file)
}

/// Ranges read at once: STRATA_DL_CONNECTIONS (the setting of setup's downloads), else 16, at most 32; 1 reads them one by one.
pub fn connections() -> usize {
    connections_of(&variable("STRATA_DL_CONNECTIONS"))
}

fn connections_of(raw: &str) -> usize {
    let wanted = match raw.trim() {
        "" => 16,
        text => text.parse::<i64>().unwrap_or(16),
    };
    wanted.clamp(1, 32) as usize
}

/// The size of one range request: about one range a connection, 16 to 256 MiB; 64 MiB for one connection.
pub fn pick_chunk(bytes: u64, workers: usize) -> u64 {
    if workers <= 1 {
        return 64 * MIB;
    }
    let per = bytes.div_ceil(workers as u64);
    (per.div_ceil(MIB) * MIB).clamp(16 * MIB, 256 * MIB)
}

/// #327: a range read is only what was asked for when the server says so: 206 and `bytes START-END/...`.
fn check_range(
    status: u16,
    content_range: Option<&str>,
    start: u64,
    end: u64,
) -> Result<(), Trouble> {
    if status != 206 {
        return Err(other(format!(
            "range request not honoured: HTTP {status} instead of 206 (a mirror or proxy that ignores the Range header sends the whole file)"
        )));
    }
    let want = format!("bytes {start}-{end}/");
    if content_range.is_some_and(|text| text.trim().starts_with(&want)) {
        Ok(())
    } else {
        let shown = content_range.map_or_else(|| "None".to_owned(), python::quoted);
        Err(other(format!(
            "range request answered with Content-Range {shown}, not {want}..."
        )))
    }
}

/// What a request under the rule brought instead of an answer, as a trouble.
fn missed(missed: Missed) -> Trouble {
    match missed {
        Missed::Unreachable(failure) => Trouble::Net(failure),
        Missed::Status(answer) => other(status_words(answer.status().as_u16())),
        Missed::Certificate(error) | Missed::Other(error) => other(error.to_string()),
    }
}

fn status_words(code: u16) -> String {
    let reason = StatusCode::from_u16(code)
        .ok()
        .and_then(|status| status.canonical_reason())
        .unwrap_or("");
    format!("HTTP Error {code}: {reason}")
}

/// The range reader of the draft layer's fetch, the GSQ file's patch and the GGUF inspection: every request under the network rule,
/// the address a redirect leads to reused for 10 minutes, a failed range tried again.
pub struct Reader {
    rule: Rule,
    backoff: Duration,
    cdn: Mutex<HashMap<String, (String, Instant)>>,
    answered: AtomicBool,
    agent: &'static str,
}

impl Default for Reader {
    fn default() -> Self {
        Self::named(AGENT)
    }
}

impl Reader {
    fn with(rule: Rule, backoff: Duration, agent: &'static str) -> Self {
        Self {
            rule,
            backoff,
            cdn: Mutex::new(HashMap::new()),
            answered: AtomicBool::new(false),
            agent,
        }
    }

    /// A reader whose requests name `agent` as their User-Agent.
    pub fn named(agent: &'static str) -> Self {
        Self::with(Rule::default(), Duration::from_secs(1), agent)
    }

    /// A reader with short waits, for tests.
    #[cfg(test)]
    pub fn quick() -> Self {
        let times = strata_net::rule::Times {
            tries: vec![0.5, 1.0],
            gap: 0.01,
            stall: 2.0,
            ..strata_net::rule::Times::default()
        };
        Self::with(Rule::with(times, None), Duration::from_millis(1), AGENT)
    }

    /// The length `url`'s answer to a HEAD names (0 when it names none).
    pub fn length(&self, url: &str) -> Result<u64, Trouble> {
        let ask = Ask {
            url,
            head: true,
            headers: &[("User-Agent", self.agent)],
            https_only: false,
        };
        let way = Way {
            tries: None,
            check_memory: true,
            automatic: false,
            say: Some(&say_waiting),
        };
        let answer = self.rule.open(&ask, &way).map_err(missed)?;
        self.answered.store(true, Ordering::SeqCst);
        Ok(answer
            .headers()
            .get("Content-Length")
            .and_then(|value| value.to_str().ok())
            .and_then(|text| text.trim().parse().ok())
            .unwrap_or(0))
    }

    fn landing(&self, url: &str) -> String {
        match lock(&self.cdn).get(url) {
            Some((landed, until)) if *until > Instant::now() => landed.clone(),
            _ => url.to_owned(),
        }
    }

    /// `url`, or the bytes `range` of it: a server that never answered in this run, or a computer that is offline, stops it at once;
    /// after that a failed read is tried again, six times in all.
    pub fn get(
        &self,
        url: &str,
        range: Option<(u64, u64)>,
        progress: Option<&Progress>,
    ) -> Result<Vec<u8>, Trouble> {
        let mut attempt = 0;
        loop {
            let mut counted = 0;
            let trouble = match self.once(url, range, progress, &mut counted) {
                Ok(data) => return Ok(data),
                Err(trouble) => trouble,
            };
            if let Some(progress) = progress
                && counted > 0
            {
                progress.add(-(counted as i64));
            }
            lock(&self.cdn).remove(url);
            let fatal = matches!(&trouble, Trouble::Net(failure)
                if failure.kind == Gone::Offline || !self.answered.load(Ordering::SeqCst));
            attempt += 1;
            if fatal || attempt == TRIES {
                return Err(trouble);
            }
            thread::sleep(self.backoff * (1 << (attempt - 1).min(4)));
            let _ = writeln!(io::stderr(), "retry {url}: {trouble}");
        }
    }

    fn once(
        &self,
        url: &str,
        range: Option<(u64, u64)>,
        progress: Option<&Progress>,
        counted: &mut u64,
    ) -> Result<Vec<u8>, Trouble> {
        let used = self.landing(url);
        let asked = range.map(|(start, end)| format!("bytes={start}-{end}"));
        let mut headers = vec![("User-Agent", self.agent)];
        if let Some(asked) = &asked {
            headers.push(("Range", asked));
        }
        let ask = Ask {
            url: &used,
            head: false,
            headers: &headers,
            https_only: false,
        };
        let way = Way {
            tries: None,
            check_memory: !self.answered.load(Ordering::SeqCst),
            automatic: false,
            say: Some(&say_waiting),
        };
        let answer = self.rule.open(&ask, &way).map_err(missed)?;
        if let Some((start, end)) = range {
            let content_range = answer
                .headers()
                .get("Content-Range")
                .and_then(|value| value.to_str().ok());
            check_range(answer.status().as_u16(), content_range, start, end)?;
        }
        let landed = answer.get_uri().to_string();
        let mut body = answer.into_body().into_reader();
        let mut data = Vec::new();
        match (progress, range) {
            (Some(progress), Some(_)) => {
                let mut block = vec![0; 256 << 10];
                loop {
                    let count = match body.read(&mut block) {
                        Ok(0) => break,
                        Ok(count) => count,
                        Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                        Err(error) => return Err(error.into()),
                    };
                    data.extend_from_slice(&block[..count]);
                    *counted += count as u64;
                    progress.add(count as i64);
                }
            }
            _ => {
                body.read_to_end(&mut data)?;
            }
        }
        if let Some((start, end)) = range
            && data.len() as u64 != end - start + 1
        {
            return Err(other(format!(
                "short range read: {} of {}",
                data.len(),
                end - start + 1
            )));
        }
        if used == url && landed != url {
            lock(&self.cdn).insert(url.to_owned(), (landed, Instant::now() + CDN_TTL));
        }
        self.answered.store(true, Ordering::SeqCst);
        Ok(data)
    }

    /// The bytes `start..=last` of `url` handed to `take` in order, read in `chunk`-sized ranges with `workers` of them in flight:
    /// one slow range holds the oldest place while the others go on (up to about 512 MiB ahead).
    pub fn ranged(
        &self,
        url: &str,
        (start, last): (u64, u64),
        chunk: u64,
        workers: usize,
        progress: Option<&Progress>,
        mut take: impl FnMut(Vec<u8>) -> Result<(), Trouble>,
    ) -> Result<(), Trouble> {
        let mut spans = Vec::new();
        let mut at = start;
        while at <= last {
            let end = (at + chunk - 1).min(last);
            spans.push((at, end));
            at = end + 1;
        }
        if workers <= 1 || spans.len() <= 1 {
            for span in spans {
                take(self.get(url, Some(span), progress)?)?;
            }
            return Ok(());
        }
        let depth = workers.max((3 * workers).min((512 * MIB / chunk.max(1)) as usize));
        let line = Line {
            state: Mutex::new(Queue::default()),
            moved: Condvar::new(),
        };
        thread::scope(|scope| {
            for _ in 0..workers.min(spans.len()) {
                scope.spawn(|| {
                    while let Some(index) = line.next(spans.len(), depth) {
                        let read = self.get(url, Some(spans[index]), progress);
                        line.put(index, read);
                    }
                });
            }
            let mut result = Ok(());
            for index in 0..spans.len() {
                result = line.wait(index).and_then(&mut take);
                if result.is_err() {
                    break;
                }
            }
            line.stop();
            result
        })
    }
}

#[derive(Default)]
struct Queue {
    next: usize,
    taken: usize,
    stopped: bool,
    ready: BTreeMap<usize, Result<Vec<u8>, Trouble>>,
}

struct Line {
    state: Mutex<Queue>,
    moved: Condvar,
}

impl Line {
    fn next(&self, spans: usize, depth: usize) -> Option<usize> {
        let mut queue = lock(&self.state);
        while !queue.stopped && queue.next < spans && queue.next >= queue.taken + depth {
            queue = self
                .moved
                .wait(queue)
                .unwrap_or_else(PoisonError::into_inner);
        }
        if queue.stopped || queue.next >= spans {
            return None;
        }
        queue.next += 1;
        Some(queue.next - 1)
    }

    fn put(&self, index: usize, read: Result<Vec<u8>, Trouble>) {
        lock(&self.state).ready.insert(index, read);
        self.moved.notify_all();
    }

    fn wait(&self, index: usize) -> Result<Vec<u8>, Trouble> {
        let mut queue = lock(&self.state);
        loop {
            if let Some(read) = queue.ready.remove(&index) {
                queue.taken = index + 1;
                self.moved.notify_all();
                return read;
            }
            queue = self
                .moved
                .wait(queue)
                .unwrap_or_else(PoisonError::into_inner);
        }
    }

    fn stop(&self) {
        lock(&self.state).stopped = true;
        self.moved.notify_all();
    }
}

/// The SHA-256 of the file at `path`, in lowercase hex.
fn sha256_of(path: &Path) -> io::Result<String> {
    let mut file = File::open(path)?;
    let mut digest = Sha256::new();
    let mut block = vec![0; 16 << 20];
    loop {
        let count = file.read(&mut block)?;
        if count == 0 {
            break;
        }
        digest.update(&block[..count]);
    }
    Ok(format!("{:x}", digest.finalize()))
}

/// The checkpoint's address: when the pinned revision is gone from the repository (a 404 on its index) the run stops, unless
/// STRATA_ALLOW_UNPINNED=1 reads the current files (their tensors are still checked against the pinned SHA-256).
fn resolve_repo(reader: &Reader, source: &Source) -> Result<String, Trouble> {
    let index = format!("{}model.safetensors.index.json", source.repo);
    let ask = Ask {
        url: &index,
        head: true,
        headers: &[("User-Agent", reader.agent)],
        https_only: false,
    };
    let way = Way {
        tries: None,
        check_memory: true,
        automatic: false,
        say: Some(&say_waiting),
    };
    let pinned = format!("/resolve/{}/", source.revision);
    match reader.rule.open(&ask, &way) {
        Err(Missed::Status(answer)) if answer.status() == 404 && source.repo.contains(&pinned) => {
            if variable("STRATA_ALLOW_UNPINNED").trim() != "1" {
                return Err(other(format!(
                    "the pinned version of the checkpoint ({}) is no longer on Hugging Face: update Strata",
                    source.revision
                )));
            }
            let _ = writeln!(
                io::stderr(),
                "STRATA_ALLOW_UNPINNED=1: the checkpoint's pinned revision {} is gone: reading its current files (main); every \
                 tensor is still checked against the pinned SHA256",
                source.revision
            );
            Ok(source.repo.replace(&pinned, "/resolve/main/"))
        }
        _ => Ok(source.repo.clone()),
    }
}

fn number(row: &Map<String, Value>, key: &str) -> Result<u64, Trouble> {
    row.get(key)
        .and_then(Value::as_u64)
        .ok_or_else(|| other(format!("a tensor of the inventory has no {key}")))
}

fn name(row: &Map<String, Value>) -> Result<&str, Trouble> {
    row.get("name")
        .and_then(Value::as_str)
        .ok_or_else(|| other("a tensor of the inventory has no name"))
}

/// Where a shard's tensors start, and its header.
type Header = (u64, Map<String, Value>);

fn shard_header(reader: &Reader, repo: &str, shard: &str) -> Result<Header, Trouble> {
    let url = format!("{repo}{shard}");
    let head = reader.get(&url, Some((0, 7)), None)?;
    let length = u64::from_le_bytes(head.try_into().map_err(|_| other("short header length"))?);
    let header = reader.get(&url, Some((8, 8 + length - 1)), None)?;
    match serde_json::from_slice(&header) {
        Ok(Value::Object(header)) => Ok((8 + length, header)),
        _ => Err(other(format!("{shard}: its header is not a JSON object"))),
    }
}

/// The shards' headers: where every `mtp.*` tensor is, written to mtp-inventory.json and mtp-inventory.md (also shown).
fn inventory(reader: &Reader, repo: &str, out: &Path) -> Result<Vec<Map<String, Value>>, Trouble> {
    let index = reader.get(&format!("{repo}model.safetensors.index.json"), None, None)?;
    let index: Value = serde_json::from_slice(&index)
        .map_err(|why| other(format!("model.safetensors.index.json: {why}")))?;
    let Some(map) = index.get("weight_map").and_then(Value::as_object) else {
        return Err(other("model.safetensors.index.json has no weight_map"));
    };
    let wanted: BTreeMap<&str, &str> = map
        .iter()
        .filter(|(name, _)| name.starts_with("mtp."))
        .map(|(name, shard)| (name.as_str(), shard.as_str().unwrap_or("")))
        .collect();
    let shards: Vec<&str> = wanted
        .values()
        .copied()
        .collect::<std::collections::BTreeSet<_>>()
        .into_iter()
        .collect();
    let workers = connections().min(8).min(shards.len()).max(1);
    let next = Mutex::new(0);
    let found: Mutex<Vec<Option<Result<Header, Trouble>>>> = Mutex::new(vec![None; shards.len()]);
    thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| {
                loop {
                    let index = {
                        let mut next = lock(&next);
                        *next += 1;
                        *next - 1
                    };
                    let Some(shard) = shards.get(index) else {
                        return;
                    };
                    let header = shard_header(reader, repo, shard);
                    lock(&found)[index] = Some(header);
                }
            });
        }
    });
    let mut rows = Vec::new();
    let mut total = 0;
    for (shard, header) in shards
        .iter()
        .zip(found.into_inner().unwrap_or_else(PoisonError::into_inner))
    {
        let (base, header) = header.unwrap_or_else(|| Err(other("a shard header was not read")))?;
        for (name, meta) in &header {
            if wanted.get(name.as_str()) != Some(shard) {
                continue;
            }
            let offsets = meta
                .get("data_offsets")
                .and_then(Value::as_array)
                .and_then(|pair| Some((pair.first()?.as_u64()?, pair.get(1)?.as_u64()?)))
                .ok_or_else(|| other(format!("{name}: no data_offsets in {shard}")))?;
            let mut row = Map::new();
            row.insert("name".into(), json!(name));
            row.insert("shard".into(), json!(shard));
            row.insert(
                "dtype".into(),
                meta.get("dtype").cloned().unwrap_or(Value::Null),
            );
            row.insert(
                "shape".into(),
                meta.get("shape").cloned().unwrap_or(Value::Null),
            );
            row.insert("start".into(), json!(base + offsets.0));
            row.insert("end".into(), json!(base + offsets.1 - 1));
            row.insert("bytes".into(), json!(offsets.1 - offsets.0));
            total += offsets.1 - offsets.0;
            rows.push(row);
        }
    }
    let present: std::collections::BTreeSet<&str> =
        rows.iter().filter_map(|row| row["name"].as_str()).collect();
    let missing: Vec<Value> = wanted
        .keys()
        .filter(|name| !present.contains(*name))
        .map(|name| json!(name))
        .collect();
    if !missing.is_empty() {
        return Err(other(format!(
            "tensors named in the index but absent from their shard headers: {}",
            python::text(&Value::Array(missing))
        )));
    }
    rows.sort_by(|a, b| a["name"].as_str().cmp(&b["name"].as_str()));
    fs::create_dir_all(out)?;
    let listing = json!({"repo": repo, "total_bytes": total, "tensors": rows});
    fs::write(
        out.join("mtp-inventory.json"),
        dumps(&listing, Some(1), true),
    )?;
    let mut lines = vec![
        "# MTP block in the BF16 checkpoint".to_owned(),
        String::new(),
        format!(
            "{} tensors, {:.3} GB, in {} shards.",
            rows.len(),
            total as f64 / 1e9,
            rows.iter()
                .filter_map(|row| row["shard"].as_str())
                .collect::<std::collections::BTreeSet<_>>()
                .len()
        ),
        String::new(),
        "| tensor | dtype | shape | MB |".to_owned(),
        "|---|---|---|---:|".to_owned(),
    ];
    for row in &rows {
        let shape: Vec<String> = row["shape"]
            .as_array()
            .map(|dims| dims.iter().map(python::text).collect())
            .unwrap_or_default();
        lines.push(format!(
            "| `{}` | {} | {} | {:.1} |",
            python::text(&row["name"]),
            python::text(&row["dtype"]),
            shape.join("x"),
            row["bytes"].as_u64().unwrap_or(0) as f64 / 1e6
        ));
    }
    let text = lines.join("\n") + "\n";
    fs::write(out.join("mtp-inventory.md"), &text)?;
    println!("{text}");
    Ok(rows)
}

fn size_of(path: &Path) -> Option<u64> {
    fs::metadata(path).ok().map(|meta| meta.len())
}

/// The tensors themselves, one raw file each under tensors/, and mtp-manifest.json: resumable, each tensor checked against its
/// pinned SHA-256 (wrong bytes are fetched again once, then refused).
fn fetch(
    reader: &Reader,
    repo: &str,
    table: &[(&str, &str)],
    out: &Path,
    only: Option<&str>,
) -> Result<(), Trouble> {
    let listing = out.join("mtp-inventory.json");
    let kept: Option<Value> = fs::read(&listing)
        .ok()
        .and_then(|text| serde_json::from_slice(&text).ok());
    let same = kept
        .as_ref()
        .and_then(|kept| kept.get("repo"))
        .and_then(Value::as_str)
        == Some(repo);
    let rows = match kept {
        Some(Value::Object(mut kept)) if same => match kept.remove("tensors") {
            Some(Value::Array(rows)) => rows
                .into_iter()
                .map(|row| match row {
                    Value::Object(row) => Ok(row),
                    _ => Err(other("a tensor of the inventory is not an object")),
                })
                .collect::<Result<Vec<_>, _>>()?,
            _ => return Err(other("mtp-inventory.json has no tensors")),
        },
        _ => inventory(reader, repo, out)?,
    };
    let folder = out.join("tensors");
    fs::create_dir_all(&folder)?;
    let mut workers = connections();
    let mut todo = Vec::new();
    for row in rows {
        if only
            .is_none_or(|only| only.is_empty() || name(&row).is_ok_and(|name| name.contains(only)))
        {
            todo.push(row);
        }
    }
    let mut have = 0;
    let mut total = 0;
    for row in &todo {
        let bytes = number(row, "bytes")?;
        total += bytes;
        if let Some(size) = size_of(&folder.join(format!("{}.bin", name(row)?))) {
            have += size.min(bytes);
        }
    }
    let progress = Arc::new(Progress::new(total, have));
    progress.show(true);
    let host = repo
        .split_once("://")
        .map(|(_, rest)| rest.split(['/', '?', '#']).next().unwrap_or(""))
        .filter(|host| !host.is_empty())
        .unwrap_or(repo)
        .to_owned();
    let _ = writeln!(
        io::stderr(),
        "  The draft layer's tensors: {} ({:.2} GB), read from {host}",
        todo.len(),
        total as f64 / 1e9
    );
    watch(Arc::clone(&progress), host.clone());
    if table.is_empty() {
        let _ = writeln!(
            io::stderr(),
            "  [!]  {host}: this revision has no pinned SHA-256 for its tensors, so they are used as downloaded and not checked"
        );
    }
    let mut manifest = Vec::new();
    for mut row in todo {
        let name = name(&row)?.to_owned();
        let bytes = number(&row, "bytes")?;
        let (start, end) = (number(&row, "start")?, number(&row, "end")?);
        let shard = row
            .get("shard")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned();
        let relative = PathBuf::from("tensors").join(format!("{name}.bin"));
        let path = out.join(&relative);
        let chunk = pick_chunk(bytes, workers);
        let want = pin(table, &name);
        if !table.is_empty() && want.is_none() {
            return Err(other(format!(
                "{name} is not one of the tensors this revision's draft layer is pinned to: the checkpoint is not the one Strata expects"
            )));
        }
        if path.exists()
            && !same
            && (want.is_none()
                || size_of(&path) != Some(bytes)
                || sha256_of(&path).ok().as_deref() != want)
        {
            fs::remove_file(&path)?;
        }
        let (mut attempt, mut net_fails) = (0, 0);
        let digest = loop {
            let mut have = size_of(&path).unwrap_or(0);
            if have > bytes {
                fs::remove_file(&path)?;
                have = 0;
            }
            let written = OpenOptions::new()
                .append(true)
                .create(true)
                .open(&path)
                .map_err(Trouble::from)
                .and_then(|mut file| {
                    reader.ranged(
                        &format!("{repo}{shard}"),
                        (start + have, end),
                        chunk,
                        workers,
                        Some(&progress),
                        |data| file.write_all(&data).map_err(Trouble::from),
                    )
                });
            if let Err(trouble) = written {
                net_fails += 1;
                if net_fails > 3 {
                    return Err(other(format!(
                        "{name}: the download keeps failing ({trouble}). Check the connection and try again - what is downloaded is \
                         kept; if Hugging Face is slow to reach, `--source modelscope` reads the same files elsewhere"
                    )));
                }
                workers = (workers / 2).max(4);
                let _ = writeln!(
                    io::stderr(),
                    "{name}: {trouble} - continuing with {workers} connections (try {})",
                    net_fails + 1
                );
                thread::sleep(reader.backoff * (5 * net_fails).min(20));
                continue;
            }
            let size = size_of(&path).unwrap_or(0);
            if size != bytes {
                return Err(other(format!("{}: size {size} != {bytes}", path.display())));
            }
            let digest = sha256_of(&path)?;
            if want.is_none_or(|want| want == digest) {
                break digest;
            }
            progress.take_back(size);
            fs::remove_file(&path)?;
            attempt += 1;
            if attempt > 1 {
                return Err(other(format!(
                    "{name}: sha256 {digest} is not the checkpoint's {} - the download source sends wrong data (a mirror that \
                     ignores Range requests?)",
                    want.unwrap_or("")
                )));
            }
            let _ = writeln!(
                io::stderr(),
                "{name}: wrong bytes (sha256 {}...), fetching it again",
                &digest[..12]
            );
        };
        row.insert("file".into(), json!(relative.display().to_string()));
        row.insert("sha256".into(), json!(digest));
        manifest.push(Value::Object(row));
        let _ = writeln!(io::stderr(), "{name} done");
    }
    progress.show(true);
    fs::write(
        out.join("mtp-manifest.json"),
        dumps(&manifest, Some(1), true),
    )?;
    Ok(())
}

fn modified_ns(meta: &fs::Metadata) -> i64 {
    meta.modified()
        .map_or(0, |at| match at.duration_since(UNIX_EPOCH) {
            Ok(since) => since.as_nanos() as i64,
            Err(before) => -(before.duration().as_nanos() as i64),
        })
}

/// #327: the fetched tensors against their pinned SHA-256; the names that are missing or wrong. A tensor's verdict is kept in
/// tensors/verified.json by size and time, so a later run hashes only what changed.
fn verify(table: &[(&str, &str)], out: &Path) -> Result<Vec<String>, Trouble> {
    let folder = out.join("tensors");
    if table.is_empty() || !folder.is_dir() {
        return Ok(Vec::new());
    }
    let stamps_path = folder.join("verified.json");
    let stamps = match fs::read(&stamps_path)
        .ok()
        .and_then(|text| serde_json::from_slice(&text).ok())
    {
        Some(Value::Object(stamps)) => stamps,
        _ => Map::new(),
    };
    let mut sorted = table.to_vec();
    sorted.sort();
    let (mut bad, mut good) = (Vec::new(), Map::new());
    for (name, want) in sorted {
        let path = folder.join(format!("{name}.bin"));
        let Ok(meta) = fs::metadata(&path) else {
            bad.push(name.to_owned());
            continue;
        };
        let key = json!([meta.len(), modified_ns(&meta), want]);
        if stamps.get(name) != Some(&key) && sha256_of(&path)? != want {
            bad.push(name.to_owned());
            continue;
        }
        good.insert(name.to_owned(), key);
    }
    let _ = fs::write(&stamps_path, dumps(&good, Some(1), true));
    Ok(bad)
}

/// `mtp-fetch`: the draft layer's `mtp.*` tensors from the BF16 checkpoint by range requests, without the 360 GB checkpoint.
pub fn run(
    action: Action,
    out: &Path,
    only: Option<&str>,
    repo: Option<&str>,
) -> Result<u8, Failure> {
    let mut source = Source::new(variable, repo);
    let ended = if action == Action::Verify {
        verify(source.pins(), out).map(|bad| {
            for name in &bad {
                let _ = writeln!(io::stderr(), "MTP tensor missing or corrupt: {name}");
            }
            if bad.is_empty() { 0 } else { BAD }
        })
    } else {
        parent::exit_with_parent();
        let reader = Reader::default();
        let held = if action == Action::Fetch {
            lock_folder(out).map(Some)
        } else {
            Ok(None)
        };
        held.and_then(|_held| {
            source.repo = resolve_repo(&reader, &source)?;
            if action == Action::Inventory {
                inventory(&reader, &source.repo, out).map(|_| 0)
            } else {
                fetch(&reader, &source.repo, source.pins(), out, only).map(|()| 0)
            }
        })
    };
    finish(ended)
}

/// The exit code of a run that ended so: a host the rule gave up is said in two plain lines, and is 5 (offline) or 4.
fn finish(ended: Result<u8, Trouble>) -> Result<u8, Failure> {
    match ended {
        Ok(code) => Ok(code),
        Err(Trouble::Net(failure)) => {
            let _ = writeln!(
                io::stderr(),
                "  [X]  {}",
                failure.headline("the draft layer")
            );
            let _ = writeln!(io::stderr(), "       {}", failure.next_step());
            Ok(if failure.kind == Gone::Offline {
                OFFLINE
            } else {
                NO_ANSWER
            })
        }
        Err(Trouble::Other(why)) => Err(Failure(why)),
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicUsize;

    use super::*;
    use crate::mirror::{Asked, Mirror, Reply, file, serve, status};

    fn bytes(seed: u8, count: usize) -> Vec<u8> {
        (0..count)
            .map(|at| (at as u8).wrapping_mul(31).wrapping_add(seed))
            .collect()
    }

    fn hex(data: &[u8]) -> String {
        format!("{:x}", Sha256::digest(data))
    }

    /// A checkpoint of shards with safetensors headers: every tensor's (name, shard, bytes), plus one tensor that is not `mtp.*`.
    fn checkpoint(tensors: &[(&str, &str, Vec<u8>)]) -> HashMap<String, Vec<u8>> {
        let mut files = HashMap::new();
        let mut map = Map::new();
        let mut shards: BTreeMap<&str, Vec<(&str, &Vec<u8>)>> = BTreeMap::new();
        for (name, shard, data) in tensors {
            shards.entry(shard).or_default().push((name, data));
            map.insert((*name).into(), json!(shard));
        }
        let trunk = bytes(9, 16);
        map.insert("model.embed.weight".into(), json!(tensors[0].1));
        shards
            .entry(tensors[0].1)
            .or_default()
            .push(("model.embed.weight", &trunk));
        for (shard, held) in shards {
            let mut header = Map::new();
            header.insert("__metadata__".into(), json!({"format": "pt"}));
            let mut data = Vec::new();
            for (name, bytes) in held {
                let at = data.len();
                data.extend_from_slice(bytes);
                header.insert(
                    name.into(),
                    json!({"dtype": "BF16", "shape": [bytes.len() / 2], "data_offsets": [at, data.len()]}),
                );
            }
            let text = serde_json::to_vec(&Value::Object(header)).unwrap();
            let mut whole = (text.len() as u64).to_le_bytes().to_vec();
            whole.extend_from_slice(&text);
            whole.extend_from_slice(&data);
            files.insert(format!("/repo/{shard}"), whole);
        }
        files.insert(
            "/repo/model.safetensors.index.json".into(),
            serde_json::to_vec(&json!({"weight_map": map})).unwrap(),
        );
        files
    }

    fn honest(files: HashMap<String, Vec<u8>>) -> Mirror {
        serve(move |asked, _| match files.get(&asked.path) {
            Some(data) => file(data, asked.range),
            None => status(404),
        })
    }

    fn three() -> Vec<(&'static str, &'static str, Vec<u8>)> {
        vec![
            ("mtp.a.weight", "model-1.safetensors", bytes(1, 3000)),
            ("mtp.b.weight", "model-2.safetensors", bytes(2, 5000)),
            ("mtp.c.weight", "model-2.safetensors", bytes(3, 64)),
        ]
    }

    fn manifest(out: &Path) -> Vec<Value> {
        serde_json::from_slice(&fs::read(out.join("mtp-manifest.json")).unwrap()).unwrap()
    }

    #[test]
    fn a_range_read_is_what_was_asked_for() {
        assert!(check_range(206, Some("bytes 0-7/100"), 0, 7).is_ok());
        assert!(check_range(206, Some("  bytes 0-7/*"), 0, 7).is_ok());
        assert_eq!(
            check_range(200, Some("bytes 0-7/100"), 0, 7)
                .unwrap_err()
                .to_string(),
            "range request not honoured: HTTP 200 instead of 206 (a mirror or proxy that ignores the Range header sends the whole file)"
        );
        assert_eq!(
            check_range(206, Some("bytes 0-9/100"), 0, 7)
                .unwrap_err()
                .to_string(),
            "range request answered with Content-Range 'bytes 0-9/100', not bytes 0-7/..."
        );
        assert_eq!(
            check_range(206, None, 0, 7).unwrap_err().to_string(),
            "range request answered with Content-Range None, not bytes 0-7/..."
        );
    }

    #[test]
    fn an_honest_mirror_gives_the_tensors_their_inventory_and_manifest() {
        let tensors = three();
        let mirror = honest(checkpoint(&tensors));
        let out = tempfile::tempdir().unwrap();
        let repo = format!("{}/repo/", mirror.base);
        fetch(&Reader::quick(), &repo, &[], out.path(), None).unwrap();
        for (name, _, data) in &tensors {
            assert_eq!(
                &fs::read(out.path().join("tensors").join(format!("{name}.bin"))).unwrap(),
                data
            );
        }
        let listing: Value =
            serde_json::from_slice(&fs::read(out.path().join("mtp-inventory.json")).unwrap())
                .unwrap();
        assert_eq!(listing["repo"], json!(repo));
        assert_eq!(listing["total_bytes"], json!(8064));
        let names: Vec<_> = manifest(out.path())
            .iter()
            .map(|row| row["name"].clone())
            .collect();
        assert_eq!(
            names,
            [
                json!("mtp.a.weight"),
                json!("mtp.b.weight"),
                json!("mtp.c.weight")
            ]
        );
        let row = &manifest(out.path())[1];
        let keys: Vec<&str> = row
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect();
        assert_eq!(
            keys,
            [
                "name", "shard", "dtype", "shape", "start", "end", "bytes", "file", "sha256"
            ]
        );
        assert_eq!(row["sha256"], json!(hex(&tensors[1].2)));
        assert_eq!(row["shape"], json!([2500]));
        let table = fs::read_to_string(out.path().join("mtp-inventory.md")).unwrap();
        assert!(
            table.contains("3 tensors, 0.000 GB, in 2 shards."),
            "{table}"
        );
        assert!(
            table.contains("| `mtp.b.weight` | BF16 | 2500 | 0.0 |"),
            "{table}"
        );
        assert!(
            mirror
                .asked()
                .iter()
                .all(|asked| !asked.path.contains("embed"))
        );
    }

    #[test]
    fn a_mirror_that_ignores_ranges_is_refused() {
        let files = checkpoint(&three());
        let mirror = serve(move |asked, _| match files.get(&asked.path) {
            Some(data) => file(data, None),
            None => status(404),
        });
        let out = tempfile::tempdir().unwrap();
        let repo = format!("{}/repo/", mirror.base);
        let trouble = fetch(&Reader::quick(), &repo, &[], out.path(), None).unwrap_err();
        assert!(
            trouble
                .to_string()
                .starts_with("range request not honoured: HTTP 200"),
            "{trouble}"
        );
        assert!(!out.path().join("tensors").exists());
    }

    #[test]
    fn ranges_come_back_in_order_and_a_slow_one_does_not_hold_the_others() {
        let data = bytes(7, 10_000);
        let slow_done = Arc::new(AtomicBool::new(false));
        let after_slow = Arc::new(AtomicUsize::new(0));
        let (held, done, later) = (
            data.clone(),
            Arc::clone(&slow_done),
            Arc::clone(&after_slow),
        );
        let mirror = serve(move |asked, _| {
            if asked.range.is_some_and(|(start, _)| start == 0) {
                thread::sleep(Duration::from_millis(400));
                done.store(true, Ordering::SeqCst);
            } else if !done.load(Ordering::SeqCst) {
                later.fetch_add(1, Ordering::SeqCst);
            }
            file(&held, asked.range)
        });
        let url = format!("{}/f", mirror.base);
        for workers in [4, 1] {
            let mut got = Vec::new();
            Reader::quick()
                .ranged(&url, (0, 9_999), 1000, workers, None, |piece| {
                    got.extend(piece);
                    Ok(())
                })
                .unwrap();
            assert_eq!(got, data);
        }
        assert!(after_slow.load(Ordering::SeqCst) >= 3, "the others went on");
        let mut got = Vec::new();
        Reader::quick()
            .ranged(&url, (500, 1499), 1000, 4, None, |piece| {
                got.extend(piece);
                Ok(())
            })
            .unwrap();
        assert_eq!(got, data[500..1500]);
    }

    #[test]
    fn a_failing_range_stops_the_parallel_read() {
        let data = bytes(5, 10_000);
        let mirror = serve(move |asked, _| match asked.range {
            Some((3000, _)) => status(404),
            range => file(&data, range),
        });
        let mut taken = 0;
        let trouble = Reader::quick()
            .ranged(
                &format!("{}/f", mirror.base),
                (0, 9_999),
                1000,
                4,
                None,
                |_| {
                    taken += 1;
                    Ok(())
                },
            )
            .unwrap_err();
        assert_eq!(trouble.to_string(), "HTTP Error 404: Not Found");
        assert_eq!(taken, 3);
    }

    #[test]
    fn the_address_a_redirect_leads_to_is_reused_and_forgotten_after_an_error() {
        let data = bytes(4, 4000);
        let broke = Arc::new(AtomicBool::new(false));
        let (once, served) = (Arc::clone(&broke), data.clone());
        let mirror = serve(move |asked, _| {
            if asked.path == "/repo/f" {
                return Reply::Answer(302, vec![("Location".into(), "/cdn/f".into())], Vec::new());
            }
            if asked.range == Some((2000, 2999)) && !once.swap(true, Ordering::SeqCst) {
                return status(404);
            }
            file(&served, asked.range)
        });
        let reader = Reader::quick();
        let url = format!("{}/repo/f", mirror.base);
        let mut got = Vec::new();
        reader
            .ranged(&url, (0, 3999), 1000, 1, None, |piece| {
                got.extend(piece);
                Ok(())
            })
            .unwrap();
        assert_eq!(got, data);
        let paths: Vec<String> = mirror.asked().into_iter().map(|asked| asked.path).collect();
        assert_eq!(
            paths,
            [
                "/repo/f", "/cdn/f", "/cdn/f", "/cdn/f", "/repo/f", "/cdn/f", "/cdn/f"
            ]
        );
    }

    #[test]
    fn a_connection_that_drops_mid_range_is_tried_again_and_its_bytes_taken_back() {
        let data = bytes(6, 3000);
        let dropped = Arc::new(AtomicBool::new(false));
        let once = Arc::clone(&dropped);
        let mirror = serve(move |asked, _| match asked.range {
            Some((start, end)) if !once.swap(true, Ordering::SeqCst) => {
                let mut whole = Vec::new();
                if let Reply::Answer(_, _, body) = file(&data, Some((start, end))) {
                    whole = body;
                }
                Reply::Cut(whole, 700)
            }
            range => file(&data, range),
        });
        let progress = Progress::new(3000, 0);
        let mut got = Vec::new();
        Reader::quick()
            .ranged(
                &format!("{}/f", mirror.base),
                (0, 2999),
                3000,
                1,
                Some(&progress),
                |piece| {
                    got.extend(piece);
                    Ok(())
                },
            )
            .unwrap();
        assert_eq!(got.len(), 3000);
        assert_eq!(
            lock(&progress.state).done,
            3000,
            "the 700 bytes of the broken try were taken back"
        );
        assert_eq!(mirror.asked().len(), 2);
    }

    #[test]
    fn wrong_bytes_are_fetched_again_once_then_refused() {
        let tensors = three();
        let good = checkpoint(&tensors);
        let mut changed = tensors.clone();
        changed[1].2[2500] ^= 1;
        let bad = checkpoint(&changed);
        let pins: Vec<(&str, String)> = tensors
            .iter()
            .map(|(name, _, data)| (*name, hex(data)))
            .collect();
        let table: Vec<(&str, &str)> = pins
            .iter()
            .map(|(name, hash)| (*name, hash.as_str()))
            .collect();
        let turns = Arc::new(AtomicUsize::new(0));
        let (seen, first, second) = (Arc::clone(&turns), bad.clone(), good);
        let mirror = serve(move |asked, _| {
            let files = if asked.path.ends_with("model-2.safetensors")
                && asked
                    .range
                    .is_some_and(|(start, end)| end - start + 1 == 5000)
                && seen.fetch_add(1, Ordering::SeqCst) == 0
            {
                &first
            } else {
                &second
            };
            match files.get(&asked.path) {
                Some(data) => file(data, asked.range),
                None => status(404),
            }
        });
        let out = tempfile::tempdir().unwrap();
        let repo = format!("{}/repo/", mirror.base);
        fetch(&Reader::quick(), &repo, &table, out.path(), None).unwrap();
        assert_eq!(manifest(out.path())[1]["sha256"], json!(pins[1].1));
        let mirror = honest(bad);
        let out = tempfile::tempdir().unwrap();
        let repo = format!("{}/repo/", mirror.base);
        let trouble = fetch(&Reader::quick(), &repo, &table, out.path(), None)
            .unwrap_err()
            .to_string();
        assert!(trouble.starts_with("mtp.b.weight: sha256 "), "{trouble}");
        assert!(
            trouble.ends_with("(a mirror that ignores Range requests?)"),
            "{trouble}"
        );
        let mut unpinned = table.clone();
        unpinned.retain(|(name, _)| *name != "mtp.c.weight");
        let trouble = fetch(
            &Reader::quick(),
            &repo,
            &unpinned,
            out.path(),
            Some("mtp.c"),
        )
        .unwrap_err()
        .to_string();
        assert!(
            trouble.starts_with("mtp.c.weight is not one of the tensors"),
            "{trouble}"
        );
    }

    #[test]
    fn an_inventory_from_another_address_is_read_again_and_its_tensors_checked() {
        let tensors = three();
        let mirror = honest(checkpoint(&tensors));
        let out = tempfile::tempdir().unwrap();
        let repo = format!("{}/repo/", mirror.base);
        fs::create_dir_all(out.path().join("tensors")).unwrap();
        fs::write(
            out.path().join("mtp-inventory.json"),
            r#"{"repo": "https://elsewhere/", "total_bytes": 1, "tensors": []}"#,
        )
        .unwrap();
        fs::write(
            out.path().join("tensors").join("mtp.a.weight.bin"),
            b"older bytes",
        )
        .unwrap();
        fs::write(
            out.path().join("tensors").join("mtp.c.weight.bin"),
            &tensors[2].2,
        )
        .unwrap();
        let pins: Vec<(&str, String)> = tensors
            .iter()
            .map(|(name, _, data)| (*name, hex(data)))
            .collect();
        let table: Vec<(&str, &str)> = pins
            .iter()
            .map(|(name, hash)| (*name, hash.as_str()))
            .collect();
        fetch(&Reader::quick(), &repo, &table, out.path(), None).unwrap();
        assert_eq!(
            fs::read(out.path().join("tensors").join("mtp.a.weight.bin")).unwrap(),
            tensors[0].2
        );
        let asked = mirror.asked();
        assert!(!asked.iter().any(|asked| {
            asked.path.ends_with("model-2.safetensors")
                && asked
                    .range
                    .is_some_and(|(start, end)| end - start + 1 == 64)
        }));
        let listing = fs::read_to_string(out.path().join("mtp-inventory.json")).unwrap();
        assert!(listing.contains(&repo));
    }

    #[test]
    fn a_resumed_fetch_starts_from_what_is_already_there() {
        let tensors = three();
        let mirror = honest(checkpoint(&tensors));
        let out = tempfile::tempdir().unwrap();
        let repo = format!("{}/repo/", mirror.base);
        fs::create_dir_all(out.path().join("tensors")).unwrap();
        fs::write(
            out.path().join("tensors").join("mtp.b.weight.bin"),
            &tensors[1].2[..1200],
        )
        .unwrap();
        fs::write(
            out.path().join("mtp-inventory.json"),
            dumps(
                &json!({"repo": repo, "total_bytes": 0, "tensors": []}),
                Some(1),
                true,
            ),
        )
        .unwrap();
        inventory(&Reader::quick(), &repo, out.path()).unwrap();
        fetch(&Reader::quick(), &repo, &[], out.path(), Some("mtp.b")).unwrap();
        assert_eq!(
            fs::read(out.path().join("tensors").join("mtp.b.weight.bin")).unwrap(),
            tensors[1].2
        );
        let ranges: Vec<_> = mirror
            .asked()
            .into_iter()
            .filter(|asked| {
                asked.path.ends_with("model-2.safetensors")
                    && asked.range.is_some_and(|(start, _)| start > 100)
            })
            .map(|asked| asked.range.unwrap())
            .collect();
        assert_eq!(ranges.len(), 1);
        assert_eq!(ranges[0].1 - ranges[0].0 + 1, 3800);
        assert_eq!(manifest(out.path()).len(), 1);
    }

    #[test]
    fn verify_keeps_its_verdict_and_names_what_is_missing_or_wrong() {
        let out = tempfile::tempdir().unwrap();
        let folder = out.path().join("tensors");
        assert_eq!(
            verify(&[("t", "x")], out.path()).unwrap(),
            Vec::<String>::new()
        );
        fs::create_dir_all(&folder).unwrap();
        let (one, two) = (bytes(1, 100), bytes(2, 100));
        let (first, second) = (hex(&one), hex(&two));
        let table = [
            ("a", first.as_str()),
            ("b", second.as_str()),
            ("c", first.as_str()),
        ];
        fs::write(folder.join("a.bin"), &one).unwrap();
        fs::write(folder.join("b.bin"), &one).unwrap();
        assert_eq!(verify(&table, out.path()).unwrap(), ["b", "c"]);
        let stamps: Value =
            serde_json::from_slice(&fs::read(folder.join("verified.json")).unwrap()).unwrap();
        assert_eq!(
            stamps.as_object().unwrap().keys().collect::<Vec<_>>(),
            ["a"]
        );
        let file = OpenOptions::new()
            .write(true)
            .open(folder.join("a.bin"))
            .unwrap();
        let when = file.metadata().unwrap().modified().unwrap();
        file.write_all_at_start(&two);
        file.set_modified(when).unwrap();
        assert_eq!(
            verify(&table, out.path()).unwrap(),
            ["b", "c"],
            "an unchanged stamp is not hashed again"
        );
        assert_eq!(verify(&[], out.path()).unwrap(), Vec::<String>::new());
    }

    trait AtStart {
        fn write_all_at_start(&self, data: &[u8]);
    }

    impl AtStart for File {
        fn write_all_at_start(&self, data: &[u8]) {
            let mut file = self;
            io::Seek::seek(&mut file, io::SeekFrom::Start(0)).unwrap();
            file.write_all(data).unwrap();
        }
    }

    #[test]
    fn the_pins_follow_the_source() {
        let source = |pairs: &[(&str, &str)], given: Option<&str>| {
            let pairs: HashMap<String, String> = pairs
                .iter()
                .map(|(name, value)| ((*name).into(), (*value).into()))
                .collect();
            Source::new(|name| pairs.get(name).cloned().unwrap_or_default(), given)
        };
        let pinned = source(&[], None);
        assert_eq!(
            pinned.repo,
            format!("https://huggingface.co/Qwen/Qwen3.8-Flash-Next/resolve/{PINNED_REVISION}/")
        );
        assert_eq!(pinned.pins().len(), 31);
        let mirror = source(&[("HF_ENDPOINT", " https://hf-mirror.com/ ")], None);
        assert!(mirror.repo.starts_with("https://hf-mirror.com/Qwen/"));
        assert_eq!(mirror.pins(), FLASH_NEXT_PINS);
        assert!(
            source(&[("STRATA_MTP_REVISION", "main")], None)
                .pins()
                .is_empty()
        );
        let modelscope = source(&[("STRATA_SOURCE", " ModelScope ")], None);
        assert_eq!(
            modelscope.repo,
            "https://www.modelscope.cn/models/Qwen/Qwen3.8-Flash-Next/resolve/master/"
        );
        assert_eq!(modelscope.pins(), FLASH_NEXT_PINS);
        let other = source(
            &[],
            Some("https://huggingface.co/someone/tune/resolve/main"),
        );
        assert_eq!(
            other.repo,
            "https://huggingface.co/someone/tune/resolve/main/"
        );
        assert!(other.pins().is_empty());
        for repo in [
            format!("https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/{QWEN4_REVISION}/"),
            format!("https://hf-mirror.example/Qwen/Qwen4-35B-A3B/resolve/{QWEN4_REVISION}/"),
            "https://www.modelscope.cn/models/Qwen/Qwen4-35B-A3B/resolve/master/".to_owned(),
        ] {
            assert_eq!(source(&[], Some(&repo)).pins(), QWEN4_PINS, "{repo}");
        }
        assert!(
            source(
                &[],
                Some("https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/main/")
            )
            .pins()
            .is_empty()
        );
        for table in [FLASH_NEXT_PINS, QWEN4_PINS] {
            assert!(table.windows(2).all(|pair| pair[0].0 < pair[1].0));
            assert!(
                table
                    .iter()
                    .all(|(name, hash)| name.starts_with("mtp.") && hash.len() == 64)
            );
        }
    }

    #[test]
    fn the_settings_of_the_environment_are_read_as_python_read_them() {
        assert_eq!(connections_of(""), 16);
        assert_eq!(connections_of(" 8 "), 8);
        assert_eq!(connections_of("x"), 16);
        assert_eq!(connections_of("0"), 1);
        assert_eq!(connections_of("99"), 32);
        assert_eq!(max_minutes(""), 30.0);
        assert_eq!(max_minutes("0"), 0.0);
        assert_eq!(max_minutes(" 2.5"), 2.5);
        assert_eq!(max_minutes("soon"), 30.0);
    }

    #[test]
    fn a_connection_gets_about_one_range() {
        assert_eq!(pick_chunk(1 << 30, 16), 64 * MIB);
        assert_eq!(pick_chunk(1 << 30, 1), 64 * MIB);
        assert_eq!(pick_chunk(100, 16), 16 * MIB);
        assert_eq!(pick_chunk(10 << 30, 16), 256 * MIB);
        assert_eq!(pick_chunk(100 * MIB + 1, 4), 26 * MIB);
    }

    fn at(progress: &Progress, seconds: f64) -> Instant {
        progress.started + Duration::from_secs_f64(seconds)
    }

    #[test]
    fn a_healthy_fetch_is_left_alone_and_a_slow_one_that_finishes_is_waited_for() {
        let progress = Progress::new(1_000_000_000, 0);
        for second in 1..=200 {
            progress.add_at(4_000_000, at(&progress, f64::from(second)));
        }
        assert_eq!(verdict(&progress, "hf", 30.0, at(&progress, 200.5)), None);
        let slow = Progress::new(100_000_000, 0);
        for second in 1..=200 {
            slow.add_at(100_000, at(&slow, f64::from(second)));
        }
        assert_eq!(verdict(&slow, "hf", 30.0, at(&slow, 200.5)), None);
    }

    #[test]
    fn a_crawl_is_given_up_after_the_window_not_before() {
        let progress = Progress::new(5_000_000_000, 0);
        for second in 1..=170 {
            progress.add_at(40_000, at(&progress, f64::from(second)));
        }
        assert_eq!(
            verdict(&progress, "huggingface.co", 30.0, at(&progress, 170.5)),
            None
        );
        for second in 171..=200 {
            progress.add_at(40_000, at(&progress, f64::from(second)));
        }
        let (kind, words) =
            verdict(&progress, "huggingface.co", 30.0, at(&progress, 200.5)).unwrap();
        assert_eq!(kind, Verdict::GiveUp);
        assert_eq!(
            words,
            "huggingface.co gives 0.04 MB/s: the 4.99 GB still to come would take 35 hours"
        );
        assert_eq!(
            verdict(&progress, "huggingface.co", 0.0, at(&progress, 200.5)),
            None
        );
    }

    #[test]
    fn no_byte_for_30_s_says_so_and_for_5_minutes_gives_up() {
        let progress = Progress::new(1000, 0);
        progress.add_at(250, at(&progress, 1.0));
        assert_eq!(verdict(&progress, "h", 30.0, at(&progress, 30.0)), None);
        assert_eq!(
            verdict(&progress, "h", 30.0, at(&progress, 31.9)),
            Some((
                Verdict::Stall,
                "no data for 30 s from h: the connection is stalled; it keeps trying".into()
            ))
        );
        assert_eq!(
            verdict(&progress, "h", 30.0, at(&progress, 362.0)),
            Some((
                Verdict::GiveUp,
                "no data for 6 minutes from h at 25% of the draft layer".into()
            ))
        );
        assert_eq!(
            verdict(&progress, "h", 0.0, at(&progress, 362.0)).map(|(kind, _)| kind),
            Some(Verdict::Stall)
        );
    }

    #[test]
    fn a_folder_is_written_by_one_fetch_at_a_time() {
        let out = tempfile::tempdir().unwrap();
        let first = lock_folder(out.path()).unwrap();
        let began = Instant::now();
        let holder = thread::spawn(move || {
            thread::sleep(Duration::from_millis(300));
            drop(first);
        });
        let second = lock_folder(out.path()).unwrap();
        assert!(began.elapsed() >= Duration::from_millis(300));
        holder.join().unwrap();
        drop(second);
    }

    #[test]
    fn a_host_given_up_ends_the_run_in_plain_words() {
        let failure = |kind| {
            Err(Trouble::Net(rule::Failure {
                host: "huggingface.co".into(),
                kind,
                seconds: 44.0,
                detail: String::new(),
            }))
        };
        assert_eq!(finish(failure(Gone::Offline)).ok(), Some(OFFLINE));
        assert_eq!(finish(failure(Gone::NoAnswer)).ok(), Some(NO_ANSWER));
        assert_eq!(finish(failure(Gone::Again)).ok(), Some(NO_ANSWER));
        assert_eq!(finish(Ok(BAD)).ok(), Some(BAD));
        assert!(matches!(finish(Err(other("broken"))), Err(Failure(why)) if why == "broken"));
    }

    #[test]
    fn an_offline_computer_stops_the_inventory_at_once_and_a_silent_one_after_the_rule() {
        let port = std::net::TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let began = Instant::now();
        let trouble = inventory(
            &Reader::quick(),
            &format!("http://127.0.0.1:{port}/repo/"),
            Path::new("unused"),
        )
        .unwrap_err();
        assert!(
            matches!(
                trouble,
                Trouble::Net(rule::Failure {
                    kind: Gone::Offline,
                    ..
                })
            ),
            "{trouble:?}"
        );
        assert!(began.elapsed() < Duration::from_millis(500));
        let hole = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let repo = format!("http://{}/repo/", hole.local_addr().unwrap());
        let reader = Reader::quick();
        let trouble = inventory(&reader, &repo, Path::new("unused")).unwrap_err();
        assert!(
            matches!(
                trouble,
                Trouble::Net(rule::Failure {
                    kind: Gone::NoAnswer,
                    ..
                })
            ),
            "{trouble:?}"
        );
        let trouble = inventory(&reader, &repo, Path::new("unused")).unwrap_err();
        assert!(
            matches!(
                trouble,
                Trouble::Net(rule::Failure {
                    kind: Gone::Again,
                    ..
                })
            ),
            "{trouble:?}"
        );
    }

    #[test]
    fn a_pinned_revision_that_is_gone_stops_unless_allowed() {
        let mirror = serve(|_, _| status(404));
        let reader = Reader::quick();
        let source = Source {
            repo: format!(
                "{}/Qwen/Qwen3.8-Flash-Next/resolve/{PINNED_REVISION}/",
                mirror.base
            ),
            pinned: String::new(),
            revision: PINNED_REVISION.into(),
        };
        let trouble = resolve_repo(&reader, &source).unwrap_err().to_string();
        assert_eq!(
            trouble,
            format!(
                "the pinned version of the checkpoint ({PINNED_REVISION}) is no longer on Hugging Face: update Strata"
            )
        );
        assert_eq!(
            mirror.asked()[0],
            Asked {
                path: format!(
                    "/Qwen/Qwen3.8-Flash-Next/resolve/{PINNED_REVISION}/model.safetensors.index.json"
                ),
                range: None,
                head: true
            }
        );
        let elsewhere = Source {
            repo: format!("{}/other/", mirror.base),
            ..source
        };
        assert_eq!(resolve_repo(&reader, &elsewhere).unwrap(), elsewhere.repo);
    }
}

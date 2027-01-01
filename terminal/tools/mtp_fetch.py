"""tools/mtp_fetch.py - plan v0.3, P0.3/P6: the MTP block from the BF16 checkpoint, without the checkpoint.

The GSQ-RCO GGUF ships no MTP head. The BF16 checkpoints do: 31 `mtp.*` tensors scattered across safetensors shards
(Qwen/Qwen3.8-Flash-Next: 5.21 GB, default; Qwen/Qwen4-35B-A3B: 1.72 GB, pass `--family qwen4-35b-a3b`). Safetensors
puts a JSON header (name -> dtype, shape, byte range) at the start of each shard, so HTTP range requests can read the
headers and then only the MTP tensors.

    python tools/mtp_fetch.py inventory --out DIR [--family qwen4-35b-a3b]  # headers only (a few KB per shard)
    python tools/mtp_fetch.py fetch --out DIR [--family qwen4-35b-a3b]      # the MTP tensors themselves, resumable
    python tools/mtp_fetch.py verify --out DIR [--family qwen4-35b-a3b]     # check against pinned SHA256 (exit 3: bad)

`fetch` writes one raw file per tensor plus `mtp-manifest.json` (dtype, shape, source shard, byte range,
sha256). It never downloads anything but the ranges named in the headers. Nothing here runs a model.

#327: a mirror or proxy that ignores the Range header answers 200 with the whole shard - its JSON header and
unrelated tensors - and a proxy may cut that to the requested length, so neither the size nor a hash of what was
downloaded catches it (the drafter then accepts nothing, silently).  A range read therefore needs a 206 whose
Content-Range is the range asked for, and every tensor of the pinned revision is checked against SHA256 below.
"""
import sys
if sys.platform == "win32":
    # CPython 3.12's WMI helper (_wmi, behind platform.system() / uname()) takes an access violation in a worker thread when WMI refuses the
    # account (0x80041003) and the caller has already gone (DIAG-WINHOST-0216). Without _wmi, platform uses the registry and the environment.
    sys.modules["_wmi"] = None

import argparse
import collections
import concurrent.futures
import hashlib
import json
import os
import struct
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from strata_control import netpolicy, tls  # noqa: E402

tls.install()       # #3722: the operating system's certificates

# #214: a fixed commit of the checkpoint (its `sha` from https://huggingface.co/api/models/Qwen/Qwen3.8-Flash-Next
# on 2026-09-30), so every install reads the same tensors; STRATA_MTP_REVISION overrides it (e.g. main).  When the
# repository no longer has it, reading stops (resolve_repo) unless STRATA_ALLOW_UNPINNED=1.
PINNED_REVISION = "de4b8e4d43b917e7706784d8bb445c9af86a3540"
REVISION = os.environ.get("STRATA_MTP_REVISION") or PINNED_REVISION
def _effective_source() -> str:
    """Resolve effective download source: STRATA_SOURCE / STRATA_DOWNLOAD_SOURCE env first, then saved download-source.json, else auto."""
    asked = (os.environ.get("STRATA_SOURCE") or "").strip() or (os.environ.get("STRATA_DOWNLOAD_SOURCE") or "").strip()
    try:
        from tools import download_source as _ds
        return _ds.effective(asked or None, _ds.default_home())[0]
    except Exception:                               # noqa: BLE001
        raw = asked.lower()
        return {"ms": "modelscope", "hf": "huggingface", "hf_mirror": "hf-mirror", "hfmirror": "hf-mirror"}.get(raw, raw or "auto")


# #495: HF_ENDPOINT (a mirror, e.g. https://hf-mirror.com) serves the same revision; the SHA256 checks below still apply
_SRC_EFFECTIVE = _effective_source()
HF_ENDPOINT = (os.environ.get("HF_ENDPOINT") or "").strip().rstrip("/") or ("https://hf-mirror.com" if _SRC_EFFECTIVE == "hf-mirror" else "https://huggingface.co")
REPO = HF_ENDPOINT + "/Qwen/Qwen3.8-Flash-Next/resolve/%s/" % REVISION
PINNED = HF_ENDPOINT + "/Qwen/Qwen3.8-Flash-Next/resolve/%s/" % PINNED_REVISION   # SHA256's revision


# STRATA_SOURCE=modelscope (or saved download-source.json: modelscope): the same checkpoint from ModelScope. It serves
# the repository's current files, not a pinned revision, so REPO and PINNED are one URL here: every tensor is still
# checked against the pinned revision's SHA256 below, so a tensor that differs from it is caught, not used.
if _SRC_EFFECTIVE == "modelscope":
    MS_ENDPOINT = (os.environ.get("MODELSCOPE_ENDPOINT") or "").strip().rstrip("/") or "https://www.modelscope.cn"
    REPO = PINNED = MS_ENDPOINT + "/models/Qwen/Qwen3.8-Flash-Next/resolve/master/"
DTYPE_BYTES = {"BF16": 2, "F16": 2, "F32": 4, "F8_E4M3": 1, "I64": 8, "I32": 4}
BAD = 3                                             # `verify`'s exit code: a tensor is missing or corrupt
NO_ANSWER = 4                                       # the server did not answer (the [X] lines say so; setup does not run it again)
OFFLINE = 5                                         # this computer has no connection at all: setup goes on without the draft layer, the model starts (offline users)

# #327: sha256 of every MTP tensor's bytes at PINNED_REVISION (two independent fetches agree, and 29 of them were read
# again from that revision; the two expert tensors' first and last 16 MiB), so a mirror that ignored the
# Range header (it sent the shard's start: its JSON header) is caught, and an install it corrupted is fetched again.
SHA256 = {
    "mtp.fc_embedding.weight":
        "241d6e87ded317a61b1aeb3ca4e28c53f1caba09ad5be66092e91fe5e3e14751",
    "mtp.fc_hidden.weight":
        "97c8e427ad0177e2c713ed24a397d815b523eda15ef453f1ae6463f6c70a8f96",
    "mtp.hyper_connection_mixer.hc_norm.weight":
        "ce948a398e15aeaa403c424cda34e6eed296ab2570d591bb5ff3da642b255d64",
    "mtp.hyper_connection_mixer.input_mix_weight_down.weight":
        "c633d2841fda463e82045e0b93fb8cb8d511ec0c9eda616020f01aca18d71947",
    "mtp.hyper_connection_mixer.input_mix_weight_up.weight":
        "6565285f0ba2923703252763cfc11d8a9bda40ab42e7548e12464b04dbdbec13",
    "mtp.layers.0.attn_hyper_connection.block_inject_weight.weight":
        "c8afff64e7f54412d02120097c4255033c55245e1c1eed84cc630d428ccb864c",
    "mtp.layers.0.attn_hyper_connection.hc_norm.weight":
        "1fb619aeaaf637ccd70f46f1f8f8116e6a46448cb43026b246de8ee8286ed809",
    "mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight":
        "e80ac8bf3e270e9d5a949ec7c913329dc8de017d69851334820fae7b8c86a7f5",
    "mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight":
        "f80f1fd44e1183e7764ea496b11ff89ead9dd758f861d4e79a770bf54956b1a5",
    "mtp.layers.0.mlp.experts.down_proj":
        "539c46234f73bac70450f731f40e715f77ac32faf77def0f3f800e58aaabbbc0",
    "mtp.layers.0.mlp.experts.gate_up_proj":
        "839e98f9642ebc884b178abd2090b6dc8b0bcd81ed92d7f7a08314c6a68f96d5",
    "mtp.layers.0.mlp.gate.weight":
        "f0d35fa41b360a08bc0c5b1e5766aa42df960291716ee189208b5d2599462c20",
    "mtp.layers.0.mlp.shared_expert.down_proj.weight":
        "d2ced8c81367cc494599d1a8cdc279c3dd6579b628ded05acd7495e99cee01d8",
    "mtp.layers.0.mlp.shared_expert.gate_proj.weight":
        "f4a81109165853b3b64f36d809f98094b599763364070f5fa079200e1c386d4c",
    "mtp.layers.0.mlp.shared_expert.up_proj.weight":
        "172586861eea53efbff10afc43ded5b6e49c83879e9efc01e089c652bbb0a156",
    "mtp.layers.0.mlp.shared_expert_gate.weight":
        "acdd306d9996d356e4667a16ff63af6fef086fc7f570f1bc00bbe882a2a93f6e",
    "mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight":
        "c5782dd92b479a1f8ef43d683fe9c917fd9e8fba81f23c1aae8817bfe4b476a6",
    "mtp.layers.0.mlp_hyper_connection.hc_norm.weight":
        "21a504876b5e7b788301557c68dfb757999430eba36c66ec8ab96a63604dbfd1",
    "mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight":
        "b71240036dea954e034d5ae04e097bcd7ac51cb28a44e4c93d198af3447278a1",
    "mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight":
        "40756866bf2a5e82c28e407f717b6fa07614d593f78e79c7ceb2cd4ffe6dda94",
    "mtp.layers.0.self_attn.indexer.index_qk_proj.weight":
        "2befafae6e944c1fc651fd73d4d527eb6f138a6c1679065b003128ee3150e859",
    "mtp.layers.0.self_attn.indexer.k_layernorm.weight":
        "2db621f6a08b4085756fc69d60a4a1bd1d7fbf5d406456d2477075842efaae54",
    "mtp.layers.0.self_attn.indexer.q_layernorm.weight":
        "afaf59f68e251939970ffdeacad0667dffc657a522bea62cdc44a52816fc49d6",
    "mtp.layers.0.self_attn.k_norm.weight":
        "8f924b0357cf936e14fc34518205d000e1423aa60626827df81b0804fae8cdfd",
    "mtp.layers.0.self_attn.k_proj.weight":
        "1a295dc2d6e633e808aeb19e00c97856a1817bbfcc83f5b610e2bfcacfcb8c38",
    "mtp.layers.0.self_attn.o_proj.weight":
        "9d2fcf0ac6ac19de87f638f710cfd1af6ad14141e75b7d3d5d29fbd06f374219",
    "mtp.layers.0.self_attn.q_norm.weight":
        "57957aa1e7c5a3ac628bff0ec5522ad55a39b8c0b8bd2d324ae640e3771617ef",
    "mtp.layers.0.self_attn.q_proj.weight":
        "5220aef3d288f40759f7356af9ef453e5ac0256a38749a9bb803a4e9db58150d",
    "mtp.layers.0.self_attn.v_proj.weight":
        "39cb12f5424e965fa71fb81db0ee230c701b7b1e0b72c36641fde7e0e41bff41",
    "mtp.pre_fc_norm_embedding.weight":
        "04c4a570850e06f2d8913da8220d54d4c7f87db6eb6d45480b938e8ba41d6a86",
    "mtp.pre_fc_norm_hidden.weight":
        "b933b44559879449b1baf2af8385c5c237347307e3fd452394870cb53e6eab6d",
}


# Qwen/Qwen4-35B-A3B at QWEN4_REVISION: sha256 of every `mtp.*` tensor's bytes (31 tensors, 1,717,249,536 bytes).  Qwen replaced the draft layer
# on 2026-12-07 (revision e45bb952, "Update MTP weights (1207)"; only model-00031/32/33-of-00033.safetensors changed, so all 31 hashes are new;
# the first set, from revision 849378c8 of 2026-12-04, is gone).  Read from Hugging Face at that revision, then checked tensor by tensor against
# ModelScope's copy (which already served the new files, so the old pins refused them there).  The Qwen4 GGUF build's draft layer is built
# from these; ModelScope's copy and any HF_ENDPOINT mirror are checked against them too (#7909).
SHA256_QWEN4 = {
    "mtp.fc_embedding.weight":
        "568a654732d80f4de43c0b8bc6de7e09172f204edf6be9b818f9e073914db036",
    "mtp.fc_hidden.weight":
        "d9f589995e5eba5bd834334a6c41546e6582fe8f71a942528ddcda5f1d7e240e",
    "mtp.hyper_connection_mixer.hc_norm.weight":
        "7fe76e763722551197a07994ae8552c912034550d07b01b9b8edbc259bb797cc",
    "mtp.hyper_connection_mixer.input_mix_weight_down.weight":
        "898077b1da50ec6ce16d54395767b3768beaa807c55d206b02883c242aca9612",
    "mtp.hyper_connection_mixer.input_mix_weight_up.weight":
        "9ba21fb29d27f4aacc5dc3f442968f4c6672d7088a9d606319ff9568ffc230b2",
    "mtp.layers.0.attn_hyper_connection.block_inject_weight.weight":
        "a0f3d461ed630bec495e6c6c899c3cd78ace97d3a6d1264a2abd8fcf2b4890d7",
    "mtp.layers.0.attn_hyper_connection.hc_norm.weight":
        "336fba48c08dda383938bb3a878a288bd5d0f8b138b8273a8c223ef168d2a3ab",
    "mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight":
        "0fdb944192c862a9ab56e62ebddb6ad12da795322b6e27b68ff2b98bc47f9c43",
    "mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight":
        "9b9f446f00d2c16dfe80e4919f8b2d4c8968c3ef6eebdbfe0c7a539ce9c98fe2",
    "mtp.layers.0.mlp.experts.down_proj":
        "e58f7a94610a185b546bb14b39f7a49b581ee741c79b1431741497f68fecf5b2",
    "mtp.layers.0.mlp.experts.gate_up_proj":
        "8ccb949cc60ecac36b928e4ea4efd20d6fe5fd19e1ca2cfc01c14af2ef522ae7",
    "mtp.layers.0.mlp.gate.weight":
        "c9365d750b39777d11926b113d34ce68d758189814a0a9537df9cd62158b12cd",
    "mtp.layers.0.mlp.shared_expert.down_proj.weight":
        "41e071e14f7464d1c4a19948722f8cd31456ef41c3f1f5457bcead5b8fac5e1e",
    "mtp.layers.0.mlp.shared_expert.gate_proj.weight":
        "43b5d46de6d04c37b94e62b8a327cf7cdeea69ed7104837ece24c55e04e7621a",
    "mtp.layers.0.mlp.shared_expert.up_proj.weight":
        "ca785076d6ba11d0f4f1e2df0058dad53349a99d8f5bcca2c4dfbda9987512e2",
    "mtp.layers.0.mlp.shared_expert_gate.weight":
        "bc5a6ad5344a6e14be3446949ee8d7e2dc02faedb819f5c013660d0fd0a80f73",
    "mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight":
        "83312096d21b8755327833969d150310de9a85c22c49a338d1253c2a80debd6a",
    "mtp.layers.0.mlp_hyper_connection.hc_norm.weight":
        "4752d33e05fa5f8a183510636851fff1b06af81de4a235e24f3434bd6edbfd53",
    "mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight":
        "6780d4fc86fb626d1a17ee0f05a6a7af65bad397c7600e5a858acf22dcaa44ee",
    "mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight":
        "a013bc35e1cb5f465073b7c66e579a808b612186d6e0152a6653225180dbb076",
    "mtp.layers.0.self_attn.indexer.index_qk_proj.weight":
        "f097baf304d8b70eaa45770a04665a719dfef8047cab88bf843360f2ecb6c867",
    "mtp.layers.0.self_attn.indexer.k_layernorm.weight":
        "588c363f1acef0bd14e377b5d6b8867b3d499532b3977de3ddd05b2693067e51",
    "mtp.layers.0.self_attn.indexer.q_layernorm.weight":
        "d487a011f3ade242d923f35826f8b71b82b59181cfdee7149f6398b1964c5b86",
    "mtp.layers.0.self_attn.k_norm.weight":
        "789aff916950077da61a3dc0f25cb61473026870a4f8d8537aeb813b07b2bd9b",
    "mtp.layers.0.self_attn.k_proj.weight":
        "1793e0a7fe34afeee576e3368cdf575ebdaf2c8dae6e39a1625d9183ce1daa35",
    "mtp.layers.0.self_attn.o_proj.weight":
        "5a875408308e90a3321c7be1cbb63bf05d3ca2df6f36de2cd67233e1dfa27de6",
    "mtp.layers.0.self_attn.q_norm.weight":
        "b635fe5bfdd3d16d0000888aaece244c85c022591632c75b1dd1f6b04dfe5499",
    "mtp.layers.0.self_attn.q_proj.weight":
        "a889bfdf0209aecc1822ddbe85c4f1279f188cd2c67937ac2c48f90e9fb6b473",
    "mtp.layers.0.self_attn.v_proj.weight":
        "e080919f317ad8bc419035854effdb687d758ec95253600d4f8346db5f1c24d1",
    "mtp.pre_fc_norm_embedding.weight":
        "3ec9e57faf8f7a2a61e0f0e3a02f10ef7586d09f1b7e68a1c4a36e92825a36c5",
    "mtp.pre_fc_norm_hidden.weight":
        "8c5018a0100ac3be3ed17fdc85597df9532d1e363aec845171fcd8bc8127f3e7",
}

# Hugging Face answers a /resolve/ address with a redirect to a signed CDN address (valid for about an hour).  Every range of a
# tensor used to go through that redirect and a fresh connection to it; the CDN address of the first answer is reused now
# (and forgotten after any error, so the next try asks again).
CDN_TTL = 600
_cdn = {}
_cdn_lock = threading.Lock()


def _final(url):
    with _cdn_lock:
        hit = _cdn.get(url)
    return hit[0] if hit and hit[1] > time.monotonic() else url


_ANY_BYTES = [False]        # an answer has come in this run: from then on a server that stops answering is retried, not given up at once


def _say_waiting(line):
    print("  %s ..." % line, file=sys.stderr, flush=True)


def get(url, start=None, end=None, retries=6):
    """One range under the network rule (strata_control/netpolicy.py): each try waits at most 12 s, then 30 s, for the server's answer;
    a server that never answered in this run, or a computer that is offline, stops the fetch at once (NetFailure, with the plain sentence);
    after that a failed range is tried `retries` times."""
    for attempt in range(retries):
        counted = 0                                     # bytes of this try already shown in the progress line (taken back when the try fails)
        try:
            used = _final(url)
            req = urllib.request.Request(used, headers={"User-Agent": "strata-mtp-fetch"})
            if start is not None:
                req.add_header("Range", "bytes=%d-%d" % (start, end))
            answer = netpolicy.open_url(netpolicy.urlopen, req, say=_say_waiting,
                                        check_memory=not _ANY_BYTES[0])
            with answer as r:
                if start is not None:
                    check_range(r.status, r.headers.get("Content-Range"), start, end)
                if _PROGRESS[0] is None or start is None:
                    data = r.read()
                else:
                    # the progress line counts bytes as they ARRIVE, not when a whole range is done: a 16 MiB range at 40 KB/s takes 7 minutes, and a
                    # line that moves only then looked like a hang (#7918)
                    buf = bytearray()
                    while True:
                        block = r.read(256 << 10)
                        if not block:
                            break
                        buf += block
                        counted += len(block)
                        _PROGRESS[0].add(len(block))
                    data = bytes(buf)
                landed = getattr(r, "geturl", lambda: url)()
            if start is not None and len(data) != end - start + 1:
                raise IOError("short range read: %d of %d" % (len(data), end - start + 1))
            if used == url and landed and landed != url:
                with _cdn_lock:
                    _cdn[url] = (landed, time.monotonic() + CDN_TTL)
            _ANY_BYTES[0] = True
            return data
        except Exception as e:  # network errors are retried, then surfaced
            if counted and _PROGRESS[0] is not None:
                _PROGRESS[0].add(-counted)
            with _cdn_lock:
                _cdn.pop(url, None)
            if isinstance(e, netpolicy.NetFailure) and (e.kind == "offline" or not _ANY_BYTES[0]):
                raise                                   # nothing came in this run, or no connection at all: say so now
            if attempt == retries - 1:
                raise
            time.sleep(min(2 ** attempt, 16))
            print("retry %s: %s" % (url, e), file=sys.stderr)


_PROGRESS = [None]          # the Progress of this fetch: get() counts the bytes of a range as they arrive


class Progress:
    """One line a couple of seconds, `MTP draft layer: 1.23 / 5.04 GB (24%)`: the form of setup's own download line, so the app's
    progress parser (tools/strata_mcp.py install_progress) shows it.  `done` counts what an earlier run already has.  Bytes are added as
    they arrive (get()), so the line moves while a slow range is still coming; `last_byte` and `samples` are what the Watchdog reads."""
    LABEL = "MTP draft layer"

    def __init__(self, total, done=0, every=2.0, out=None, clock=time.monotonic):
        self.total, self.done, self.every, self.out = total, done, every, out or sys.stderr
        self.clock = clock
        self.last = 0.0
        self.lock = threading.Lock()
        self.started = clock()
        self.last_byte = self.started
        self.run_bytes = 0                              # bytes that arrived in this run (not what an earlier run left)
        self.samples = [(self.started, 0)]              # (time, run_bytes) every second or so: the pace over the last minutes

    def add(self, n):
        with self.lock:
            self.done += n
            self.run_bytes += n
            now = self.clock()
            if n > 0:
                self.last_byte = now
            if now - self.samples[-1][0] >= 1.0:
                self.samples.append((now, self.run_bytes))
                del self.samples[:-600]
            self.show()

    def pace(self, window: float):
        """(bytes per second over the last `window` seconds, seconds covered) of what has arrived in this run."""
        with self.lock:
            now, cur = self.clock(), self.run_bytes
            old = self.samples[0]
            for s in self.samples:
                if now - s[0] <= window:
                    break
                old = s
        span = max(now - old[0], 1e-6)
        return (cur - old[1]) / span, span

    def show(self, force=False):
        now = time.monotonic()
        if not force and now - self.last < self.every:
            return
        self.last = now
        if self.total > 0:
            done = max(0, min(self.done, self.total))
            pct = 100 if done >= self.total else min(99, 100 * done // self.total)
            print("  %s: %6.2f / %.2f GB (%d%%)" % (self.LABEL, done / 1e9, self.total / 1e9, pct), file=self.out, flush=True)


SLOW = 6                    # exit code: the download is too slow or stalled for good; the draft layer is optional, so setup goes on without it
STALL_SAY_S = 30.0          # no byte for this long: the line says so (once a minute)
GIVE_UP_IDLE_S = 300.0      # no byte for this long: given up
WINDOW_S = 180.0            # the pace is judged over this long (and not before it has passed)
MAX_MINUTES = 30.0          # given up when the rest would take longer than this at the pace of the last WINDOW_S seconds (STRATA_MTP_MAX_MIN, 0 = never)


def max_minutes() -> float:
    try:
        return float((os.environ.get("STRATA_MTP_MAX_MIN") or "").strip() or MAX_MINUTES)
    except ValueError:
        return MAX_MINUTES


def verdict(p, source: str, max_min: float, idle_s=None, now=None):
    """What the watchdog says about a fetch in progress: None (go on), ("stall", words) or ("giveup", words).  Pure: tests drive it with a clock."""
    now = p.clock() if now is None else now
    idle = now - p.last_byte if idle_s is None else idle_s
    rest = max(p.total - p.done, 0)
    if max_min > 0 and idle >= GIVE_UP_IDLE_S:
        return "giveup", ("no data for %d minutes from %s at %d%% of the draft layer" % (idle // 60, source, 100 * p.done // max(p.total, 1)))
    if max_min > 0 and now - p.started >= WINDOW_S:
        rate, span = p.pace(WINDOW_S)
        if span >= WINDOW_S * 0.9 and rest / max(rate, 1.0) > max_min * 60:
            return "giveup", ("%s gives %.2f MB/s: the %.2f GB still to come would take %s"
                              % (source, rate / 1e6, rest / 1e9, ("%d hours" % round(rest / max(rate, 1.0) / 3600)) if rest / max(rate, 1.0) >= 7200
                                 else "%d minutes" % round(rest / max(rate, 1.0) / 60)))
    if idle >= STALL_SAY_S:
        return "stall", "no data for %d s from %s: the connection is stalled; it keeps trying" % (idle, source)
    return None


class Watchdog(threading.Thread):
    """Says so when the fetch stalls, and ends it (exit SLOW) when it would take longer than max_minutes() or nothing comes for 5 minutes: the
    draft layer is optional, so a download that crawls (Hugging Face throttled a Linux box to 40 KB/s: hours of silence, #7918) must not hold
    the install.  What came is kept; the next run resumes it."""

    def __init__(self, progress, source: str, every: float = 5.0, exit_fn=None, out=None):
        super().__init__(daemon=True, name="mtp-watchdog")
        self.p, self.source, self.every, self.out = progress, source, every, out or sys.stderr
        self.exit_fn = exit_fn or os._exit
        self.stop = threading.Event()
        self.said = -1e9

    def check(self):
        v = verdict(self.p, self.source, max_minutes())
        if v is None:
            return None
        kind, words = v
        now = self.p.clock()
        if kind == "stall":
            if now - self.said >= 60:
                self.said = now
                print("  [!]  %s" % words, file=self.out, flush=True)
            return v
        print("  [!]  The draft layer (MTP) is skipped for now: %s. The model works without it (a little slower); run setup again later, or use "
              "--source modelscope, to get it. What was downloaded is kept." % words, file=self.out, flush=True)
        self.exit_fn(SLOW)
        return v

    def run(self):
        while not self.stop.wait(self.every):
            self.check()


def lock_folder(out, wait=900.0):
    """Only one fetch writes a folder: a second one (a retry while the first still runs, #3257) waits for the first and then finds
    its tensors done.  Returns the open lock file (keep it open), or exits when the first does not end in `wait` seconds."""
    os.makedirs(out, exist_ok=True)
    f = open(os.path.join(out, ".mtp_fetch.lock"), "a+b")
    end = time.monotonic() + wait
    told = False
    while True:
        try:
            if os.name == "nt":
                import msvcrt
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            return f
        except OSError:
            if time.monotonic() > end:
                sys.exit("another MTP download is still writing %s: wait for it or end it (Task Manager: python.exe), then try again" % out)
            if not told:
                print("another MTP download is writing %s: waiting for it to end" % out, file=sys.stderr, flush=True)
                told = True
            time.sleep(2)


def exit_with_parent():
    """STRATA_EXIT_WITH_PARENT (set by setup.py to its own process id, and by the desktop shell to 1): end when the process that started
    this one ends, so a cancelled or killed setup does not leave a download running on its own (#3257: taskkill /T does not reach a
    grandchild whose parent is gone).  A number is the id to watch.  "1" means "whoever started me", read as our parent id, and is what
    a spawner with nothing between us and the child should keep using: a venv's python.exe on Windows is a launcher that runs the real
    interpreter as its own child, so there getppid() names a stub that lives exactly as long as we do, and a spawner that wants to be
    followed has to say which id it is."""
    raw = (os.environ.get("STRATA_EXIT_WITH_PARENT") or "").strip()
    if raw == "1":                                          # "whoever started me": read the sentinel before the digits,
        parent = os.getppid()                               # else "1" parses as pid 1 and the watch never arms at all
    elif raw.isdigit():
        parent = int(raw)
    else:
        return
    if parent <= 1 or parent == os.getpid():                 # watching our own id would never end, and never fire
        return
    direct = os.getppid()
    if os.name == "nt":
        import ctypes
        k32 = ctypes.windll.kernel32
        k32.OpenProcess.restype = ctypes.c_void_p
        k32.WaitForSingleObject.argtypes = (ctypes.c_void_p, ctypes.c_ulong)
        h = k32.OpenProcess(0x00100000, False, parent)       # SYNCHRONIZE: a handle keeps the answer true if the id is reused
        if not h:
            return                                           # no access (or already gone): nothing to watch
        gone = lambda: k32.WaitForSingleObject(h, 0) == 0
    else:
        def _alive(pid):
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                return False
            except PermissionError:
                return True                                  # it exists; it is not ours to signal
            return True
        gone = lambda: os.getppid() != direct or not _alive(parent)

    def watch():
        while not gone():
            time.sleep(1.5)
        print("the process that started this download has ended: stopping", file=sys.stderr, flush=True)
        os._exit(1)
    threading.Thread(target=watch, daemon=True).start()


def connections():
    """Ranges read at once: STRATA_DL_CONNECTIONS (the setting of setup's downloads), else 16; 1 reads them one by one."""
    try:
        n = int((os.environ.get("STRATA_DL_CONNECTIONS") or "").strip() or 16)
    except ValueError:
        n = 16
    return max(1, min(n, 32))


def ranged(url, start, last, chunk, workers):
    """The bytes start..last of `url` in order, read in `chunk`-sized ranges with `workers` of them in flight.  Each range is
    checked by get() (a 206 with the range asked for), so a server that ignores Range still fails here."""
    spans = []
    pos = start
    while pos <= last:
        spans.append((pos, min(pos + chunk - 1, last)))
        pos = spans[-1][1] + 1
    if workers <= 1 or len(spans) <= 1:
        for a, b in spans:
            yield get(url, a, b)
        return
    todo = iter(spans)
    window = collections.deque()
    # the ranges are handed on in order, so one slow range holds the oldest slot; the connections that are done go on with
    # the next ranges meanwhile (up to `depth` ahead, at most ~512 MiB in memory) instead of waiting for it
    depth = max(workers, min(3 * workers, (512 << 20) // max(chunk, 1)))
    with concurrent.futures.ThreadPoolExecutor(min(workers, len(spans))) as ex:
        for a, b in todo:
            window.append(ex.submit(get, url, a, b))
            if len(window) >= depth:
                break
        while window:
            data = window.popleft().result()
            for a, b in todo:
                window.append(ex.submit(get, url, a, b))
                break
            yield data


def check_range(status, content_range, start, end):
    """#327: a range read is only what was asked for when the server says so: 206 and `bytes START-END/...`."""
    if status != 206:
        raise IOError("range request not honoured: HTTP %s instead of 206 (a mirror or proxy that ignores the Range "
                      "header sends the whole file)" % status)
    want = "bytes %d-%d/" % (start, end)
    if not (content_range or "").strip().startswith(want):
        raise IOError("range request answered with Content-Range %r, not %s..." % (content_range, want))


QWEN4_REPO = "Qwen/Qwen4-35B-A3B"
QWEN4_REVISION = "e45bb9529f2e6c3f4c2c91984926a3e1619f296d"       # = strata_control/qwen4_family.HF_REVISION (a test keeps the two equal)

# #8602: named checkpoint families so manual CLI runs for Qwen4 select the Qwen4-35B-A3B checkpoint
# explicitly instead of silently falling back to the Qwen3.8-Flash-Next default (5.21 GB, n_expert=512).
FAMILY_ALIASES = {
    "qwen3.8-flash-next": "qwen3.8-flash-next",
    "flash-next": "qwen3.8-flash-next",
    "qwen4-35b-a3b": "qwen4-35b-a3b",
    "qwen4": "qwen4-35b-a3b",
}


def _modelscope_repo(repo):
    ms = (os.environ.get("MODELSCOPE_ENDPOINT") or "").strip().rstrip("/") or "https://www.modelscope.cn"
    return ms + "/models/%s/resolve/master/" % repo


def _family_checkpoint(family):
    """Choose the URL and tensor hashes together. A mirror's hostname does not identify the checkpoint."""
    key = FAMILY_ALIASES.get((family or "").strip().lower())
    if not key:
        raise ValueError("unknown family %r (expected one of: %s)" % (family, ", ".join(sorted(FAMILY_ALIASES))))
    if _effective_source() == "modelscope":
        if key == "qwen4-35b-a3b":
            return _modelscope_repo(QWEN4_REPO), SHA256_QWEN4
        return _modelscope_repo("Qwen/Qwen3.8-Flash-Next"), SHA256
    hf = (os.environ.get("HF_ENDPOINT") or "").strip().rstrip("/") or "https://huggingface.co"
    if key == "qwen4-35b-a3b":
        return hf + "/%s/resolve/%s/" % (QWEN4_REPO, QWEN4_REVISION), SHA256_QWEN4
    rev = os.environ.get("STRATA_MTP_REVISION") or PINNED_REVISION
    return hf + "/Qwen/Qwen3.8-Flash-Next/resolve/%s/" % rev, SHA256 if rev == PINNED_REVISION else {}


def family_repo(family: str) -> str:
    """Resolve base URL for a named family."""
    return _family_checkpoint(family)[0]


def repo_label(url: str) -> str:
    """Short `org/repo @ rev` label extracted from a resolve URL so CLI banners show which checkpoint is read."""
    parts = [p for p in urllib.parse.urlsplit(url).path.split("/") if p]
    if "resolve" in parts:
        i = parts.index("resolve")
        repo_parts = parts[1:i] if parts[:1] == ["models"] else parts[:i]
        rev = parts[i + 1] if i + 1 < len(parts) else ""
        if repo_parts:
            short_rev = rev[:12] if len(rev) == 40 else rev
            return "%s @ %s" % ("/".join(repo_parts), short_rev) if short_rev else "/".join(repo_parts)
    return url


def pins() -> dict:
    """The pinned SHA256 of every tensor this run reads (name -> hex), {} when it reads something that is not pinned.  Flash-Next: the pinned
    revision (SHA256 above).  Qwen4-35B-A3B (the GGUF build's draft layer, #7909): its pinned revision on Hugging Face (or a mirror of it,
    HF_ENDPOINT) or ModelScope's copy, which serves the repository's current files - every tensor is checked either way."""
    if "/%s/" % QWEN4_REPO in REPO:
        # Setup can pass the configured ModelScope fallback as --repo even in automatic source mode.
        if ("/resolve/%s/" % QWEN4_REVISION in REPO or REPO == _modelscope_repo(QWEN4_REPO)
                or "modelscope" in REPO.split("/")[2]):
            return SHA256_QWEN4
        return {}
    if "/Qwen/Qwen3.8-Flash-Next/" in REPO:
        if ("/resolve/%s/" % PINNED_REVISION in REPO or REPO == _modelscope_repo("Qwen/Qwen3.8-Flash-Next")
                or "modelscope" in REPO.split("/")[2]):
            return SHA256
        return {}
    return SHA256 if REPO == PINNED else {}


def _inventory_repo(out: str) -> str | None:
    """#8821: read the `repo` URL saved in `mtp-inventory.json` when `verify` is run without `--family` or `--repo`."""
    try:
        with open(os.path.join(out, "mtp-inventory.json"), encoding="utf-8") as f:
            inv = json.load(f)
        repo = inv.get("repo") if isinstance(inv, dict) else None
        return str(repo).strip() or None if repo else None
    except (OSError, ValueError):
        return None


def pinned():
    """The tensors' hashes are the pinned revision's: they apply when this run reads that revision."""
    return bool(pins())


def pick_chunk(nbytes: int, workers: int) -> int:
    """The size of one range request.  Many small ranges cost a request each (seconds before the first byte on Hugging Face's Xet CDN, and
    a TCP slow start); the tensor is cut so that each connection gets about one range: 64 MiB for a 1 GiB tensor over 16 connections, at
    most 256 MiB, at least 16 MiB.  One connection: 64 MiB as before."""
    if workers <= 1:
        return 64 << 20
    per = -(-nbytes // workers)
    return max(16 << 20, min(256 << 20, -(-per // (1 << 20)) * (1 << 20)))


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def resolve_repo():
    """REPO.  When the pinned revision is gone from the repository (a 404 on its index) it stops, unless
    STRATA_ALLOW_UNPINNED=1: then the current files are read (their tensors are still checked against the pinned SHA256)."""
    global REPO
    try:
        req = urllib.request.Request(REPO + "model.safetensors.index.json", method="HEAD",
                                     headers={"User-Agent": "strata-mtp-fetch"})
        netpolicy.open_url(netpolicy.urlopen, req, say=_say_waiting).close()
    except urllib.error.HTTPError as e:
        if e.code == 404 and "/resolve/%s/" % REVISION in REPO:
            if (os.environ.get("STRATA_ALLOW_UNPINNED") or "").strip() != "1":
                sys.exit("the pinned version of the checkpoint (%s) is no longer on Hugging Face: update Strata" % REVISION)
            print("STRATA_ALLOW_UNPINNED=1: the checkpoint's pinned revision %s is gone: reading its current files "
                  "(main); every tensor is still checked against the pinned SHA256" % REVISION, file=sys.stderr)
            REPO = REPO.replace("/resolve/%s/" % REVISION, "/resolve/main/")
    except OSError:
        pass                                        # no answer: get() retries and reports it
    return REPO


def shard_header(shard):
    url = REPO + shard
    n = struct.unpack("<Q", get(url, 0, 7))[0]
    header = json.loads(get(url, 8, 8 + n - 1))
    return 8 + n, header


def inventory(out):
    index = json.loads(get(REPO + "model.safetensors.index.json"))["weight_map"]
    mtp = {k: v for k, v in index.items() if k.startswith("mtp.")}
    rows, total = [], 0
    shards = sorted(set(mtp.values()))
    # one small request pair per shard (28 of them): side by side, not one after the other (28 s -> 4 s)
    with concurrent.futures.ThreadPoolExecutor(max(1, min(connections(), 8, len(shards)))) as ex:
        headers = list(ex.map(shard_header, shards))
    for shard, (base, header) in zip(shards, headers):
        for name, meta in header.items():
            if name in mtp and mtp[name] == shard:
                a, b = meta["data_offsets"]
                rows.append(dict(name=name, shard=shard, dtype=meta["dtype"], shape=meta["shape"],
                                 start=base + a, end=base + b - 1, bytes=b - a))
                total += b - a
    missing = sorted(set(mtp) - set(r["name"] for r in rows))
    if missing:
        sys.exit("tensors named in the index but absent from their shard headers: %s" % missing)
    rows.sort(key=lambda r: r["name"])
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "mtp-inventory.json"), "w", encoding="utf-8") as f:
        json.dump(dict(repo=REPO, total_bytes=total, tensors=rows), f, indent=1)
    lines = ["# MTP block in the BF16 checkpoint", "", "%d tensors, %.3f GB, in %d shards." % (len(rows), total / 1e9, len(set(r["shard"] for r in rows))), "",
             "| tensor | dtype | shape | MB |", "|---|---|---|---:|"]
    for r in rows:
        lines.append("| `%s` | %s | %s | %.1f |" % (r["name"], r["dtype"], "x".join(map(str, r["shape"])), r["bytes"] / 1e6))
    text = "\n".join(lines) + "\n"
    with open(os.path.join(out, "mtp-inventory.md"), "w", encoding="utf-8") as f:
        f.write(text)
    print(text)
    return rows


def fetch(out, only, table=None):
    inv_path = os.path.join(out, "mtp-inventory.json")
    tdir = os.path.join(out, "tensors")
    inv = None
    if os.path.exists(inv_path):
        try:
            with open(inv_path, encoding="utf-8") as f:
                inv = json.load(f)
        except ValueError:
            inv = None
    # The byte ranges belong to one revision: an inventory read from another repository or revision is read again,
    # and a tensor fetched from there is not resumed - it is kept only when it is the pinned revision's (sha256).
    same = isinstance(inv, dict) and inv.get("repo") == REPO
    rows = inv["tensors"] if same else inventory(out)
    os.makedirs(tdir, exist_ok=True)
    manifest = []
    workers = connections()
    todo = [r for r in rows if not only or only in r["name"]]
    have_all = 0
    for r in todo:
        tp = os.path.join(tdir, r["name"] + ".bin")
        if os.path.exists(tp):
            have_all += min(os.path.getsize(tp), r["bytes"])
    progress = Progress(sum(r["bytes"] for r in todo), have_all)
    _PROGRESS[0] = progress
    progress.show(force=True)
    source = urllib.parse.urlsplit(REPO).netloc or REPO
    print("  The draft layer's tensors: %d (%.2f GB), read from %s (%s)" % (len(todo), sum(r["bytes"] for r in todo) / 1e9, source, repo_label(REPO)),
          file=sys.stderr, flush=True)
    watchdog = Watchdog(progress, source)
    watchdog.start()
    try:
        if table is None:
            table = pins()
        if not table:
            print("  [!]  %s: this revision has no pinned SHA-256 for its tensors, so they are used as downloaded and not checked" % source,
                  file=sys.stderr, flush=True)
        for r in todo:
            path = os.path.join(tdir, r["name"] + ".bin")
            chunk = pick_chunk(r["bytes"], workers)
            want = table.get(r["name"])
            if table and want is None:
                sys.exit("%s is not one of the tensors this revision's draft layer is pinned to: the checkpoint is not the one Strata expects" % r["name"])
            if os.path.exists(path) and not same and (
                    want is None or os.path.getsize(path) != r["bytes"] or sha256_of(path) != want):
                os.remove(path)
            attempt, net_fails = 0, 0
            while attempt < 2:
                have = os.path.getsize(path) if os.path.exists(path) else 0
                if have > r["bytes"]:
                    os.remove(path)
                    have = 0
                try:
                    with open(path, "ab") as f:
                        pos = r["start"] + have
                        for data in ranged(REPO + r["shard"], pos, r["end"], chunk, workers):
                            f.write(data)
                            pos += len(data)                # (the progress line was fed by get(), as the bytes arrived)
                except (OSError, urllib.error.URLError) as e:
                    # #3214: a timeout or a dropped connection mid-tensor ends only this try: what was written stays, the next try
                    # continues after it with fewer connections (a link that drops 16 at once often holds 4)
                    net_fails += 1
                    if net_fails > 3:
                        sys.exit("%s: the download keeps failing (%s). Check the connection and try again - what is downloaded is kept; "
                                 "if Hugging Face is slow to reach, `--source modelscope` reads the same files elsewhere" % (r["name"], e))
                    workers = max(4, workers // 2)
                    print("%s: %s - continuing with %d connections (try %d)" % (r["name"], e, workers, net_fails + 1), file=sys.stderr, flush=True)
                    time.sleep(min(5 * net_fails, 20))
                    continue
                if os.path.getsize(path) != r["bytes"]:
                    sys.exit("%s: size %d != %d" % (path, os.path.getsize(path), r["bytes"]))
                digest = sha256_of(path)
                if want is None or digest == want:
                    break
                progress.done -= os.path.getsize(path)
                os.remove(path)                         # wrong bytes (#327): the whole tensor again, once
                attempt += 1
                if attempt > 1:
                    sys.exit("%s: sha256 %s is not the checkpoint's %s - the download source sends wrong data (a mirror "
                             "that ignores Range requests?)" % (r["name"], digest, want))
                print("%s: wrong bytes (sha256 %s...), fetching it again" % (r["name"], digest[:12]), file=sys.stderr)
            manifest.append(dict(r, file=os.path.relpath(path, out), sha256=digest))
            print("%s done" % r["name"], file=sys.stderr, flush=True)
        progress.show(force=True)
        with open(os.path.join(out, "mtp-manifest.json"), "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=1)
    finally:
        watchdog.stop.set()                         # a fetch that is over has nothing to stall: left running, it would end this process after 5 idle minutes


def verify(out, table=None):
    """#327: the fetched tensors against SHA256 -> the names that are missing or wrong.  [] when they are right, or
    when there is nothing to check (no tensors/, or STRATA_MTP_REVISION names another revision).  A tensor's verdict
    is kept in tensors/verified.json by size and mtime, so a later run hashes only what changed."""
    tdir = os.path.join(out, "tensors")
    if table is None:
        table = pins()
    if not table or not os.path.isdir(tdir):
        return []
    stamp_path = os.path.join(tdir, "verified.json")
    try:
        with open(stamp_path, encoding="utf-8") as f:
            stamps = json.load(f)
    except (OSError, ValueError):
        stamps = {}
    bad, good = [], {}
    for name, want in sorted(table.items()):
        path = os.path.join(tdir, name + ".bin")
        if not os.path.exists(path):
            bad.append(name)
            continue
        st = os.stat(path)
        key = [st.st_size, st.st_mtime_ns, want]
        if stamps.get(name) != key and sha256_of(path) != want:
            bad.append(name)
            continue
        good[name] = key
    try:
        with open(stamp_path, "w", encoding="utf-8") as f:
            json.dump(good, f, indent=1)
    except OSError:
        pass
    return bad


def main():
    global REPO
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["inventory", "fetch", "verify"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--only")
    ap.add_argument("--family", choices=sorted(FAMILY_ALIASES),
                    help="named checkpoint family for pinned MTP tensors (default: qwen3.8-flash-next; "
                         "pass --family qwen4-35b-a3b or --family qwen4 for Qwen4-35B-A3B)")
    ap.add_argument("--repo", help="explicit BF16 checkpoint resolve base URL to read the MTP tensors from "
                                   "(default: the pinned Qwen/Qwen3.8-Flash-Next revision - for Qwen4-35B-A3B pass "
                                   "--family qwen4-35b-a3b or its resolve URL; a finetune URL like "
                                   "https://huggingface.co/<user>/<finetune>/resolve/main/ is not checked against pinned SHA256)")
    a = ap.parse_args()
    if a.family and a.repo:
        ap.error("--family and --repo cannot be used together")
    table = None
    if a.family:
        REPO, table = _family_checkpoint(a.family)
    elif a.repo:
        REPO = a.repo if a.repo.endswith("/") else a.repo + "/"
    elif a.cmd == "verify":
        inv_repo = _inventory_repo(a.out)
        if inv_repo:
            REPO = inv_repo if inv_repo.endswith("/") else inv_repo + "/"
    if a.cmd == "verify":                           # offline: the hashes are the pinned revision's
        bad = verify(a.out, table)
        for name in bad:
            print("MTP tensor missing or corrupt: %s" % name, file=sys.stderr)
        sys.exit(BAD if bad else 0)
    exit_with_parent()
    lock = lock_folder(a.out) if a.cmd == "fetch" else None
    try:
        # Falling back to main changes the download URL, not the expected tensor hashes.
        if table is None:
            table = pins()
        resolve_repo()
        inventory(a.out) if a.cmd == "inventory" else fetch(a.out, a.only, table)
    except netpolicy.NetFailure as e:                # the server did not answer, or no connection: one plain sentence, not a traceback
        print("  [X]  " + e.headline("the draft layer"), file=sys.stderr)
        print("       " + e.next_step(), file=sys.stderr)
        sys.exit(OFFLINE if e.kind == "offline" else NO_ANSWER)
    if lock:
        lock.close()


if __name__ == "__main__":
    main()

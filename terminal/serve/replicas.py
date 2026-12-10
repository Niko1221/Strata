"""Data-parallel replicas: N independent engines, each on its own group of cards, behind one server.

A model that fits two cards (IQ3_S on two R9700s) runs better as two 2-card engines than as one 4-card layer split:
the split runs one pipeline whose stages wait on each other, two replicas run two pipelines.  The server keeps its one
HTTP front, its one Service and its one set of endpoints; `ReplicaEngine` stands in for the engine and spreads the
requests over the replicas.

Opt-in, in the run config:

    "replicas": 2                                     the "gpu" list cut into 2 equal groups ([0,1] and [2,3])
    "replicas": [{"gpus": [0, 1]}, {"gpus": [2, 3]}]  the groups named; an entry may add "env" and "args"

or `serve/server.py --replicas 2`.  Nothing changes without it.

Different engine families on one PC.  An entry may name its own "backend" - an engine family ("cuda", "hip", "sycl")
or a make ("nvidia", "amd", "intel") - and that replica then runs that family's engine package beside the others: an
NVIDIA card and an AMD card on one PC, each with its own engine, answering as two replicas (docs/REPLICAS.md).  The
cards of an entry are numbered as that family's own runtime numbers them (CUDA: nvidia-smi; HIP: HIP_VISIBLE_DEVICES /
strata-device; SYCL: Level Zero), so the same number can name a different card in two entries.  An entry may also name
its own "exe" (a path or a "component:" reference) instead of the config's engine.  Every family's engine package must
be installed (`strata update --backend amd` adds one beside the first); a missing package is a refusal that names it,
never a download.  The routing below is unchanged and already prices replicas of different speeds.

Routing.  Each request goes to the replica with the lowest cost, cost = prompt tokens the replica would have to read
again (it holds the start of a conversation in its cache) + LOAD_TOKENS for every request already running there.  A
conversation's next turn therefore goes back to its replica, until that replica is so much busier than another that
reading the prompt again is cheaper than waiting. For replicas with different capacities or observed speed skew,
available slots take priority over full replicas. Once all living replicas have measured prefill rates, unmatched
prompt cost reflects those rates. If those rates are incomplete, measured decode rates break idle cost ties. The index
tracks hashes of 64-token blocks of the prompts and answers served (the engine checks the real prefix).

Host RAM.  Every engine keeps its own copy of the experts in RAM (about 47 GiB for Qwen3.8-Flash-Next IQ3_S), so two
replicas need two copies and four need four.  "replica_shared_arena": true (or STRATA_REPLICA_SHARED_ARENA=1; opt-in)
backs the experts' arena of all replicas with ONE shared memory object (the engine's --shared-expert-arena, MAP_SHARED):
the experts are in RAM once, whatever the number of replicas.  On Linux the object is a memfd the server creates
(os.memfd_create): it is not a file on a mount, so the size of /dev/shm does not limit it; the engines open it as
/proc/<server pid>/fd/<n>.  On Windows it is a named section (CreateFileMapping) the engines open by name.  Without memfd (an old kernel, a sandbox that refuses it) a file in /dev/shm is used instead.
The pack hash in the header refuses another model; the first engine to start reads the experts into it and the others
wait for it and skip the read (a state word in the header: nobody / a pid reading / filled; an engine whose reader died
takes the read over); the server closes the memfd (or unlinks the file) when it ends - an engine that still maps it
keeps its pages, the kernel frees them with the last mapping - and a /dev/shm file whose server is gone is removed at
the next start.  See shared_arena_plan.

CPU cores.  On Linux the replicas get disjoint physical cores (serve/cpu_affinity.py, from PR #1436 by agorevski), so
the host threads of the engines (the expert workers) do not compete.  "replica_cpus": false turns it off.
"""
from __future__ import annotations

import collections
import copy
import math
import os
import sys
import threading
import time

BLOCK = 64                          # tokens per hashed block of a prompt
LOAD_TOKENS = 3000                  # the cost of one request already running on a replica, in prompt tokens
INDEX_MAX = 262144                  # block hashes kept (about 17M tokens of prompts)
HEAL_COOLDOWN_S = 60.0              # a replica that died is started again at most this often


class ReplicaConfigError(ValueError):
    pass


def gpu_groups(cfg: dict) -> list[list[int]]:
    """The cards of each replica, from the config's "replicas" (see the module doc); [] when there are none or one."""
    spec = cfg.get("replicas")
    if spec is None or spec is False:
        return []
    cards = _cards(cfg.get("gpu"))
    if isinstance(spec, bool) or (not isinstance(spec, (int, list))):
        raise ReplicaConfigError(f'"replicas" must be a number or a list of {{"gpus": [...]}}, not {spec!r}')
    if isinstance(spec, int):
        if spec <= 1:
            return []
        if not cards:
            raise ReplicaConfigError(f'"replicas": {spec} needs the "gpu" list to cut into groups (e.g. "gpu": [0, 1, 2, 3])')
        if len(cards) % spec:
            raise ReplicaConfigError(f'"replicas": {spec} does not divide the {len(cards)} cards {cards} evenly: name the '
                                     f'groups ("replicas": [{{"gpus": [0, 1]}}, ...]) or change the count')
        n = len(cards) // spec
        return [cards[i * n:(i + 1) * n] for i in range(spec)]
    groups = []
    spaces = []
    inherited = _family_or_none(cfg.get("backend"))      # an entry with no "backend" numbers as the config's engine does
    for e in spec:
        backend = None
        if isinstance(e, dict):
            if e.get("backend"):
                backend = _family(e["backend"])          # a name that is not an engine family stops here
            if "exe" in e and (not isinstance(e["exe"], str) or not e["exe"].strip()):
                raise ReplicaConfigError('an entry\'s "exe" must be a path or a "component:" reference, not empty')
        g = e.get("gpus") if isinstance(e, dict) else e
        groups.append(_cards(g))
        spaces.append(backend or inherited)
    if any(not g for g in groups):
        raise ReplicaConfigError('every replica needs its cards: {"gpus": [0, 1]}')
    # A card in two replicas is a mistake - but the numbers of two engine families are two numberings: card "0" of the
    # CUDA engine and card "0" of the HIP engine are different cards on a PC that has both (docs/REPLICAS.md).  Within
    # one numbering a card is still in one replica only.
    seen: dict = {}
    for k, g in enumerate(groups):
        for c in g:
            key = (spaces[k], c)
            if key in seen:
                raise ReplicaConfigError(f"a card is in two replicas: {groups}")
            seen[key] = k
    if len(groups) < 2:
        return []
    return groups


def _family_or_none(value):
    """The engine family a name says ("amd" -> hip, "nvidia" -> cuda, "hip-rdna2" -> hip), or None when it names none
    or a name that is not a family."""
    from strata_control.engine_component import split_backend
    from strata_control.targets import BACKEND_MATRIX
    name = split_backend(str(value or "").strip())[0]
    return name if name in BACKEND_MATRIX else None


def _family(value) -> str:
    """"_family_or_none", but ReplicaConfigError for a name that is not an engine family."""
    family = _family_or_none(value)
    if family is None:
        from strata_control.targets import BACKEND_MATRIX
        raise ReplicaConfigError(f'"backend" must be an engine family ({", ".join(sorted(BACKEND_MATRIX))}) or a make '
                                 f'(nvidia, amd, intel), not {value!r}')
    return family


def replica_backends(cfg: dict) -> list:
    """The engine family of each replica, aligned with gpu_groups: the entry's "backend" (a family or a make's name),
    else None - that replica runs the engine the config's own choice resolves, as before.  [] when there are no
    replicas (a number or one group).  Also validates the entries' "backend" names."""
    groups = gpu_groups(cfg)
    if not groups:
        return []
    spec = cfg.get("replicas")
    if not isinstance(spec, list):
        return [None] * len(groups)
    out = []
    for e in spec:
        b = e.get("backend") if isinstance(e, dict) else None
        out.append(_family(b) if b else None)
    return out


def check_backends(backends: list, *, makes=None, platform: str | None = None, say=print) -> None:
    """Every family the replicas name is committed to on this platform and - when the PC's cards can be read - this PC
    has a card of that make: ReplicaConfigError naming the first replica that asks for it.  When the cards cannot be
    read (`makes` empty), one line through `say` and the start goes on: the engine package's own checks are the
    refusal then.  `makes` and `platform` are test seams."""
    from strata_control import engine_component as ec
    from strata_control import targets
    platform = platform or targets.host_platform()
    first: dict[str, int] = {}
    for k, family in enumerate(backends):
        if family and family not in first:
            first[family] = k
    if not first:
        return
    here = ec.gpu_makes_present() if makes is None else makes
    for family, k in first.items():
        ok, why = targets.backend_supported(family, platform)
        if not ok:
            raise ReplicaConfigError(f"replica {k}: {why}")
        if family in ec.MAKE_NAMES:
            if here and family not in here:
                raise ReplicaConfigError(f"replica {k} asks for the {family} engine, but this PC has no "
                                         f"{ec.MAKE_NAMES[family]} card (Strata has engines for "
                                         f"{', '.join(ec.MAKE_NAMES[f] for f in ec.MAKE_NAMES if f in here) or 'no make it can read'})")
            elif not here:
                say(f"[strata] replicas: this PC's graphics cards cannot be read; the {family} replica starts if its "
                    "engine package fits")


def _cards(g) -> list[int]:
    if g is None or g == "":
        return []
    items = g if isinstance(g, (list, tuple)) else str(g).split(",")
    try:
        return [int(str(x).strip()) for x in items if str(x).strip() != ""]
    except ValueError:
        raise ReplicaConfigError(f"cards must be numbers, not {g!r}") from None


def parse_replicas_spec(value) -> int | list:
    """The `--replicas` flag's value as the config's "replicas": a number (the "gpu" list cut into equal groups, as
    before), or a spec of entries "family:cards" separated by "|" - "cuda:0|hip:0" runs one replica on the config's
    NVIDIA engine and one on its AMD engine.  The family is optional ("0|1": every replica on the config's engine) and
    the cards of one entry are comma-separated ("cuda:0,1").  Two or more entries; ReplicaConfigError otherwise."""
    v = str(value).strip()
    if v.isdigit():
        return int(v)
    entries = []
    for part in v.split("|"):
        part = part.strip()
        if not part:
            continue
        name, sep, cards = part.partition(":")
        if sep:
            gpus = _cards(cards)
            if not gpus:
                raise ReplicaConfigError(f'--replicas: every replica needs its cards: "{part}"')
            entries.append({"gpus": gpus, "backend": _family(name)})
        else:
            entries.append({"gpus": _cards(part)})
    if len(entries) < 2:
        raise ReplicaConfigError('--replicas needs two or more replicas: a number, or "cuda:0|hip:0" (docs/REPLICAS.md)')
    return entries


def first_replica_engine(cfg: dict) -> dict:
    """Align the config's own engine to the first replica, in place: "backend" becomes the family the first entry names
    (when it names one), "gpu" becomes the first replica's cards (a scalar when it has one), and the role keys are
    dropped (a role belongs to a layer split; each family numbers its own cards).  The caller validates the spec first
    (`gpu_groups` / `replica_backends`); launch and setup use this so the server's own engine resolution sees the same
    config the person meant."""
    spec = cfg.get("replicas")
    entry = spec[0] if isinstance(spec, list) and spec and isinstance(spec[0], dict) else {}
    if not entry:
        return cfg
    if entry.get("backend"):
        cfg["backend"] = _family(entry["backend"])
    elif not cfg.get("backend") and any(isinstance(e, dict) and e.get("backend") for e in spec):
        from strata_control import engine_component as ec
        if ec.is_reference(cfg.get("exe")):
            try:
                cfg["backend"] = ec.detect_backend()[0] or "cpu"
            except ec.ComponentProblem as e:
                raise ReplicaConfigError(f"cannot determine the first replica's engine: {e}") from e
    cards = _cards(entry.get("gpus"))
    if cards:
        cfg["gpu"] = cards[0] if len(cards) == 1 else cards
    for k in ("gpu_roles", "gpu_cards", "gpu_none", "gpu_order"):
        cfg.pop(k, None)
    return cfg


ARENA_PREFIX = "strata-replicas-"
_MEMFDS: dict = {}                   # the memfds this server created: path (/proc/<pid>/fd/<n>) -> fd
ARENA_MIN_RAM = 8 << 30              # a memfd arena: at least this much free RAM to try (the engine reserves the real size)
ARENA_MIN_FREE = 8 << 30             # /dev/shm must have at least this much free to try (the engine reserves the real size)
ARENA_INCOMPATIBLE = ("--mmap-experts", "--resident-experts", "--shared-expert-arena", "--resident-budget-gib")


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def sweep_stale_arenas(shm: str = "/dev/shm", uid: int | None = None) -> list[str]:
    """Remove the arena files of servers that no longer run (a killed server cannot unlink its own).  A file of a living
    server, or of another user, is never touched; a mapping an engine still holds stays valid either way."""
    if uid is None:
        uid = os.getuid() if hasattr(os, "getuid") else 0
    gone = []
    try:
        names = os.listdir(shm)
    except OSError:
        return gone
    head = f"{ARENA_PREFIX}{uid}-"
    for n in names:
        if not (n.startswith(head) and n.endswith(".bin")):
            continue
        try:
            pid = int(n[len(head):-4])
        except ValueError:
            continue
        if _pid_alive(pid):
            continue
        try:
            os.unlink(os.path.join(shm, n))
            gone.append(n)
        except OSError:
            pass
    return gone


def _free(path: str) -> int:
    try:
        st = os.statvfs(path)
        return st.f_bavail * st.f_frsize
    except OSError:
        return 0


def _mem_available() -> int:
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return 0


def shared_arena_plan(cfg: dict, n_replicas: int, *, shm: str = "/dev/shm", platform: str | None = None,
                      environ=None, free_bytes=None, use_memfd: bool | None = None,
                      engine_versions=None, strata_build: bool = False) -> tuple[str | None, str]:
    """(the file for --shared-expert-arena or None, a line for the log).  Opt-in: "replica_shared_arena": true (or
    STRATA_REPLICA_SHARED_ARENA=1).  Only on Linux (the engine's MAP_SHARED backing), for Qwen's arena (not
    the mapped or budgeted RAM modes, which have no arena), and with room in /dev/shm.  The engine checks the real
    size and reserves it before it loads (a tmpfs that is too small is an error at start, not a bus error later).
    `engine_versions`: the replicas' resolved engine versions (a None entry is unknown); different known versions
    get no arena - the header hashes the model pack, not the engine, and versions may format it differently.
    `strata_build`: the build runs on strata-q4-lite, whose engine does not take --shared-expert-arena at all."""
    environ = os.environ if environ is None else environ
    platform = sys.platform if platform is None else platform
    want = cfg.get("replica_shared_arena")
    if want is None:
        want = str(environ.get("STRATA_REPLICA_SHARED_ARENA", "")).strip().lower() in ("1", "true", "on", "yes")
    if not want or n_replicas < 2:
        return None, ""
    if cfg.get("arch") == "hy4-flash":
        return None, "hy4-flash replicas use their own expert placement"
    if strata_build:
        return None, ("shared expert arena: the .strata build runs on strata-q4-lite, whose engine does not take "
                      "--shared-expert-arena; each replica keeps its own copy of the experts in RAM")
    versions = sorted({str(v) for v in (engine_versions or []) if v})
    if len(versions) > 1:
        return None, ("shared expert arena: the replicas' engines are different versions (" + ", ".join(versions) +
                      "); the arena's experts are read by one engine and mapped by the others, which versions may "
                      "format differently, so each replica keeps its own copy of the experts in RAM")
    args = [str(a) for a in cfg.get("args") or []]
    if isinstance(cfg.get("replicas"), list):
        for e in cfg["replicas"]:
            if isinstance(e, dict):
                args += [str(a) for a in e.get("args") or []]
    if any(a in args for a in ARENA_INCOMPATIBLE):      # before the Windows section: the engine refuses the start with these
        return None, "shared expert arena: this model/config has no private expert arena to share; each replica as before"
    if platform.startswith("win"):
        # a named pagefile-backed section the engines open by name (src/core/pinned.cu); it lives while any engine holds it
        name = f"Local{chr(92)}strata-replicas-{os.getpid()}"
        return f"win:{name}", (f"one shared expert arena for {n_replicas} replicas (a Windows section, {name}): "
                               "the experts are in RAM once")
    if not platform.startswith("linux"):
        return None, "shared expert arena: Linux and Windows only; each replica keeps its own copy of the experts in RAM"
    if use_memfd is None:
        use_memfd = hasattr(os, "memfd_create") and str(cfg.get("replica_shared_arena")).lower() != "devshm"
    if use_memfd:
        avail = free_bytes if free_bytes is not None else _mem_available()
        if avail < ARENA_MIN_RAM:
            return None, (f"shared expert arena: only {avail / 2**30:.1f} GiB of RAM is free; each replica keeps its own "
                          "copy of the experts in RAM")
        try:
            fd = os.memfd_create("strata-replicas-arena", os.MFD_CLOEXEC)
        except OSError:
            fd = -1
        if fd >= 0:
            path = f"/proc/{os.getpid()}/fd/{fd}"
            _MEMFDS[path] = fd
            warn = ""
            try:                 # the arena once plus about 7 GB of private RAM per engine (measured); a warning, never a refusal
                from strata_control import replica_profile as _rp
                q = _rp.quant_of(cfg)
                if q:
                    need = _rp.ARENA_GB[q] + n_replicas * _rp.PER_REPLICA_GB
                    if avail / 2**30 < need + 4:
                        warn = (f" WARNING: about {need:.0f} GB are needed for {n_replicas} engines and {avail / 2**30:.0f} GB "
                                "are free: the last engine may not fit (fewer replicas, or the layer split, is safer)")
            except Exception:    # noqa: BLE001
                pass
            return path, (f"one shared expert arena for {n_replicas} replicas (memory object of the server, not limited by "
                          f"the size of /dev/shm): the experts are in RAM once.{warn}")
    if not (os.path.isdir(shm) and os.access(shm, os.W_OK)):
        return None, f"shared expert arena: {shm} is not usable; each replica keeps its own copy of the experts in RAM"
    free = free_bytes if free_bytes is not None else _free(shm)
    if free < ARENA_MIN_FREE:
        return None, (f"shared expert arena: {shm} has only {free / 2**30:.1f} GiB free (a tmpfs is half the RAM by "
                      "default); each replica keeps its own copy of the experts in RAM")
    sweep_stale_arenas(shm)
    uid = os.getuid() if hasattr(os, "getuid") else 0
    path = os.path.join(shm, f"{ARENA_PREFIX}{uid}-{os.getpid()}.bin")
    return path, f"one shared expert arena for {n_replicas} replicas ({path}): the experts are in RAM once"


def remove_arena(path: str | None) -> None:
    """Close the memfd / unlink the arena file (the server's end, or a start that fell back): engines that map it keep
    their pages."""
    if not path or path.startswith("win:"):      # (a Windows section goes with its last handle)
        return
    fd = _MEMFDS.pop(path, None)
    if fd is not None:
        try:
            os.close(fd)
        except OSError:
            pass
        return
    try:
        os.unlink(path)
    except OSError:
        pass


def _suffixed(path, i: int):
    if not isinstance(path, str) or not path:
        return path
    root, ext = os.path.splitext(path)
    return f"{root}.r{i}{ext}"


def replica_cfg(cfg: dict, i: int, gpus: list[int]) -> dict:
    """The config of replica i: its own cards, log and learned-profile file; the entry's "backend" (its engine family,
    normalized), "exe" (its own engine), "env" and "args" added."""
    c = copy.deepcopy(cfg)
    spec = cfg.get("replicas")
    entry = spec[i] if isinstance(spec, list) and isinstance(spec[i], dict) else {}
    c.pop("replicas", None)
    c["gpu"] = gpus if len(gpus) > 1 else gpus[0]
    c.pop("hip_ordinal", None)                 # a one-card config's Windows ordinal: not for a group
    if entry.get("backend"):
        c["backend"] = _family(entry["backend"])
    if entry.get("exe"):
        c["exe"] = str(entry["exe"])
    c["log"] = _suffixed(cfg.get("log"), i)
    if cfg.get("expert_profile_save"):
        c["expert_profile_save"] = _suffixed(cfg["expert_profile_save"], i)
    if entry.get("env"):
        c["env"] = {**(c.get("env") or {}), **{str(k): str(v) for k, v in entry["env"].items()}}
    if entry.get("args"):
        c["args"] = list(c["args"]) + [str(x) for x in entry["args"]]
    return c


def cpu_sets(n: int, enabled: bool = True):
    """n disjoint sets of CPUs (whole physical cores, SMT siblings together), or None (off, not Linux, or the topology
    cannot be read: the engines then share the cores as they would without replicas)."""
    if not enabled or n < 2 or not hasattr(os, "sched_getaffinity"):
        return None
    try:
        from serve.cpu_affinity import partition_cpu_sets
        return partition_cpu_sets(n, set(os.sched_getaffinity(0)))
    except (ValueError, OSError, ImportError) as e:
        print(f"[strata] replicas: no separate CPU cores ({e})", flush=True)
        return None


class Router:
    """Which replica holds the start of a prompt: chained hashes of its 64-token blocks, each with the set of replicas
    that served it (a bit mask)."""

    def __init__(self, n: int, cap: int = INDEX_MAX):
        self.n, self.cap = n, cap
        self.blocks: collections.OrderedDict[int, int] = collections.OrderedDict()
        self.lock = threading.Lock()

    @staticmethod
    def chain(ids) -> list[int]:
        out, h = [], 0
        for k in range(len(ids) // BLOCK):
            h = hash((h, tuple(ids[k * BLOCK:(k + 1) * BLOCK])))
            out.append(h)
        return out

    def matched(self, ids) -> list[int]:
        """Per replica: how many leading tokens of `ids` it holds (a multiple of BLOCK)."""
        got = [0] * self.n
        alive = (1 << self.n) - 1
        with self.lock:
            for k, h in enumerate(self.chain(ids)):
                m = self.blocks.get(h, 0) & alive
                if not m:
                    break
                alive = m
                for r in range(self.n):
                    if m >> r & 1:
                        got[r] = (k + 1) * BLOCK
        return got

    def note(self, r: int, ids) -> None:
        with self.lock:
            for h in self.chain(ids):
                self.blocks[h] = self.blocks.pop(h, 0) | (1 << r)
            while len(self.blocks) > self.cap:
                self.blocks.popitem(last=False)

    def forget(self, r: int) -> None:
        """Replica r lost its cache (it restarted)."""
        with self.lock:
            bit = ~(1 << r)
            for h in [h for h, m in self.blocks.items() if m >> r & 1]:
                m = self.blocks[h] & bit
                if m:
                    self.blocks[h] = m
                else:
                    del self.blocks[h]


class ReplicaEngine:
    """Stands in for one engine (the interface Service uses), over several."""

    NOT_HERE = {"session_file", "vram", "ctl", "slot_cv"}       # not offered: one conversation file / VRAM resize / control line
    # gpu_busy is NOT propagated: each engine's frozen-check busy signal reads its OWN card (the server sets one per
    # engine in Service.start_telemetry) - a replica mid-prompt on its card is not frozen because another card idles.
    PROPAGATE = {"silence_s"}

    def __init__(self, engines: list, load_tokens: int = LOAD_TOKENS):
        if len(engines) < 2:
            raise ValueError("ReplicaEngine needs two or more engines")
        d = self.__dict__
        d["engines"] = list(engines)
        d["router"] = Router(len(engines))
        d["load_tokens"] = load_tokens
        d["inflight"] = [0] * len(engines)
        d["run_locks"] = [threading.Lock() for _ in engines]    # an engine without batch slots: one request at a time
        d["lock"] = threading.Lock()
        d["tl"] = threading.local()
        d["healing"] = {}
        d["heal_at"] = [0.0] * len(engines)
        d["routed"] = [0] * len(engines)
        d["gen_seen"] = [getattr(e, "gen", 0) for e in engines]
        d["prefill_ewma"] = [None] * len(engines)
        d["decode_ewma"] = [None] * len(engines)

    # ---- attribute plumbing
    @property
    def current(self):
        return getattr(self.tl, "cur", None) or self.engines[0]

    def __getattr__(self, name):
        if name in self.NOT_HERE or name.startswith("__"):
            raise AttributeError(name)
        return getattr(self.current, name)

    def __setattr__(self, name, value):
        if name in self.PROPAGATE:
            for e in self.engines:
                setattr(e, name, value)
        else:
            self.__dict__[name] = value

    @property
    def last(self):
        """The DONE figures of the calling thread's own request (#2892).  An unbatched engine has one shared `last`
        that the next request overwrites the moment the replica's lock is free, so generate() copies the figures of
        this caller's DONE while it still owns the replica; until the thread has had one, the engine's own object."""
        tl = self.tl
        if not hasattr(tl, "last"):
            tl.last = self.current.last
        return tl.last

    @last.setter
    def last(self, value):
        self.current.last = value
        self.tl.last = value

    @property
    def batch(self) -> int:
        """Parallel slots, in total: the Service lets this many requests run at once (it holds no FIFO).  An engine
        without slots counts one."""
        return sum(max(1, int(getattr(e, "batch", 0) or 0)) for e in self.engines)

    @property
    def waiting(self) -> int:
        return sum(int(getattr(e, "waiting", 0) or 0) for e in self.engines)

    @property
    def max_context(self) -> int:
        v = [e.max_context for e in self.engines if getattr(e, "max_context", 0) and e.alive()]
        return min(v) if v else 0

    @property
    def known_ctx(self) -> int:
        v = [getattr(e, "known_ctx", 0) for e in self.engines]
        return min(x for x in v if x) if any(v) else 0

    @property
    def unloaded(self) -> bool:
        return all(getattr(e, "unloaded", False) for e in self.engines)

    @property
    def starting(self) -> bool:
        return not self.alive() and any(getattr(e, "starting", False) for e in self.engines)

    @property
    def info(self) -> dict:
        i = dict(self.engines[0].info)
        i["replicas"] = len(self.engines)
        i["replicas_alive"] = sum(1 for e in self.engines if e.alive())
        return i

    @info.setter
    def info(self, value):
        pass

    @property
    def spawn(self):
        return self.engines[0].spawn

    @property
    def log_path(self):
        return self.engines[0].log_path

    @property
    def progress(self):
        c = getattr(self.tl, "cur", None)
        if c is not None:
            return c.progress
        # #4636: the /metrics thread holds no tl.cur: read it off a replica with a request in flight (a finished one's value is stale)
        return next((e.progress for k, e in enumerate(self.engines) if self.inflight[k] and getattr(e, "progress", None)), None)

    @property
    def prefill_tok_s_mean(self):
        c = getattr(self.tl, "cur", None)
        if c is not None:
            return c.prefill_tok_s_mean
        return next((e.prefill_tok_s_mean for k, e in enumerate(self.engines)
                     if self.inflight[k] and getattr(e, "prefill_tok_s_mean", None) is not None), None)

    @property
    def reused(self):
        """#4636: the running request's reused prefix: its own replica's, else one with a request in flight (never a finished one's)."""
        c = getattr(self.tl, "cur", None)
        if c is not None:
            return c.reused
        return next((e.reused for k, e in enumerate(self.engines) if self.inflight[k] and getattr(e, "reused", 0)), 0)

    @property
    def gen(self):
        """#4636: the serving replica's engine process generation; the /metrics thread has no serving replica, so none."""
        c = getattr(self.tl, "cur", None)
        return c.gen if c is not None else None

    def alive(self) -> bool:
        return any(e.alive() for e in self.engines)

    def exit_code(self):
        return next((c for c in (e.exit_code() for e in self.engines if not e.alive()) if c is not None), None)

    def death_note(self) -> str:
        return next((e.death_note() for e in self.engines if not e.alive()), "")

    def slots_view(self) -> list[dict]:
        out, base = [], 0
        for k, e in enumerate(self.engines):
            n = int(getattr(e, "batch", 0) or 0)
            view = e.slots_view() if n and hasattr(e, "slots_view") else \
                [{"slot": 0, "state": "busy" if self.inflight[k] else "idle", "held_tokens": 0}]
            for s in view:
                out.append({**s, "slot": base + s["slot"], "replica": k})
            base += max(1, n)
        return out

    def replica_view(self) -> list[dict]:
        """For /metrics and /v1/status: each replica's state, requests running, requests routed to it so far, and what
        it is - its engine family, its engine's version and its VRAM.  The server's top-level fields stay replica 0's
        (the established contract); the other replicas' are only here."""
        backs = self.__dict__.get("backends") or [None] * len(self.engines)
        out = []
        for k, e in enumerate(self.engines):
            info = getattr(e, "info", None) or {}
            out.append({"replica": k, "alive": e.alive(), "running": self.inflight[k], "routed": self.routed[k],
                        "batch": int(getattr(e, "batch", 0) or 0), "backend": backs[k],
                        "version": info.get("version"), "vram": info.get("vram")})
        return out

    def replica_logs(self) -> list[tuple]:
        """(log path, log start) of every replica's own log: the conversation-cache counters and the crash diagnostics
        read each replica's log, not only replica 0's."""
        return [(getattr(e, "log_path", None), getattr(e, "log_start", None)) for e in self.engines]

    def dead_diagnostics(self) -> list[dict]:
        """The dead replicas' own words: each one's last error, crash tail, process id, log and exit code.  Crash
        diagnostics name the replica that died, not replica 0's."""
        out = []
        for k, e in enumerate(self.engines):
            if e.alive():
                continue
            tail = ""
            try:
                tail = str(e._crash_tail() or "").strip() if hasattr(e, "_crash_tail") else ""
            except Exception:                           # noqa: BLE001 - a message about a crash never fails on reading a log
                tail = ""
            out.append({"replica": k,
                        "last_err": str(getattr(e, "last_err", None) or "").strip(),
                        "crash_tail": tail,
                        "pid": getattr(getattr(e, "proc", None), "pid", None),
                        "log_path": getattr(e, "log_path", None),
                        "exit_code": e.exit_code() if hasattr(e, "exit_code") else None})
        return out

    def arena_mibs(self) -> list[int]:
        """The expert arena each replica's engine reports (INFO arena_mib), in replica order; 0 where it reports none."""
        out = []
        for e in self.engines:
            try:
                out.append(int((getattr(e, "info", None) or {}).get("arena_mib") or 0))
            except (TypeError, ValueError):
                out.append(0)
        return out

    def reads_images(self) -> bool:
        """Any replica's engine reads pictures (they all serve the same model, so one flag; the check looks at every
        replica, so one that has not reported cannot hide the others')."""
        return any((getattr(e, "info", None) or {}).get("images") == 1 for e in self.engines)

    # ---- life cycle
    def restart(self, tries: int = 3):
        dead = [k for k, e in enumerate(self.engines) if not e.alive()]
        errors: dict[int, BaseException] = {}

        def one(k):
            try:
                self.engines[k].restart(tries)
                self.router.forget(k)
            except BaseException as e:           # noqa: BLE001
                errors[k] = e
        ts = [threading.Thread(target=one, args=(k,), daemon=True) for k in dead]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        if errors and not self.alive():
            raise next(iter(errors.values()))
        for k, e in errors.items():
            print(f"[strata] replica {k} did not start ({e}); the others serve", flush=True)

    def unload(self):
        for e in self.engines:
            e.unload()
        for k in range(len(self.engines)):
            self.router.forget(k)

    def close(self):
        err = None
        for e in self.engines:
            try:
                e.close()
            except BaseException as x:           # noqa: BLE001
                err = err or x
        remove_arena(self.__dict__.get("arena_file"))   # (an engine that still maps it keeps its pages)
        if err:
            raise err

    # ---- routing
    def route(self, ids) -> int:
        """The replica for this prompt (and its running count raised): lowest cost among the living ones."""
        got = self.router.matched(ids)
        with self.lock:
            alive = [k for k, e in enumerate(self.engines) if e.alive()]
            if not alive:
                return -1
            caps = {k: max(1, int(getattr(self.engines[k], "batch", 0) or 0)) for k in alive}
            pf = [self.prefill_ewma[k] for k in alive]
            dec = [self.decode_ewma[k] for k in alive]
            pf_known = all(v is not None for v in pf)
            dec_known = all(v is not None for v in dec)
            pf_skew = pf_known and max(pf) > 1.05 * min(pf)
            dec_skew = dec_known and max(dec) > 1.05 * min(dec)
            opened = [k for k in alive if self.inflight[k] < caps[k]]
            # Equal-capacity, equal-speed replicas keep their original routing, including prefix affinity.
            heterogeneous = len(set(caps.values())) > 1 or pf_skew or dec_skew
            candidates = opened if heterogeneous and opened else alive
            if pf_skew:
                fastest = max(pf)
                speed = {k: max(0.05, self.prefill_ewma[k] / fastest) for k in alive}
                cost = {k: (len(ids) - got[k]) / speed[k] + self.load_tokens * self.inflight[k] for k in candidates}
                k = min(candidates, key=lambda k: (cost[k], self.inflight[k], -speed[k], self.routed[k]))
            else:
                cost = {k: (len(ids) - got[k]) + self.load_tokens * self.inflight[k] for k in candidates}
                # Decode rate is only an idle tie-breaker, not a proxy for prefill time.
                if not pf_known and dec_skew and all(self.inflight[k] == 0 for k in alive):
                    k = min(candidates, key=lambda k: (cost[k], self.inflight[k], -self.decode_ewma[k], self.routed[k]))
                else:
                    k = min(candidates, key=lambda k: (cost[k], self.inflight[k], self.routed[k]))
            self.inflight[k] += 1
            self.routed[k] += 1
        if len(alive) < len(self.engines):
            self.heal()
        return k

    def _observe_speed(self, k, figures, prompt_len, first_s, allow_cancel=False):
        """Record only this request's completed, sufficiently large prefill and decode figures."""
        def positive(value):
            try:
                v = float(value)
                return v if math.isfinite(v) and v > 0 else None
            except (TypeError, ValueError, OverflowError):
                return None

        if figures.get("finish") in ("error", "nonfinite") or (figures.get("finish") == "cancel" and not allow_cancel):
            return
        read = figures.get("prompt_read")
        if read is None:
            try:
                reused = float(figures.get("reused", 0))
            except (TypeError, ValueError, OverflowError):
                reused = float("nan")
            read = prompt_len - reused if math.isfinite(reused) and 0 <= reused <= prompt_len else None
        read = positive(read)
        if read is not None and read > prompt_len:
            read = None
        pf = None
        if read is not None and read >= 256:
            ms = positive(figures.get("prompt_ms"))
            pf = positive(figures.get("prefill_tok_s")) or (read * 1000 / ms if ms else None)
            if pf is None and first_s is not None and first_s > 0:
                pf = read / first_s
        generated = positive(figures.get("generated"))
        decode_ms = positive(figures.get("decode_ms"))
        dec = positive(figures.get("decode_tok_s")) or (generated * 1000 / decode_ms if generated and decode_ms else None)
        with self.lock:
            for rates, sample in ((self.prefill_ewma, positive(pf)), (self.decode_ewma, positive(dec))):
                if sample is not None:
                    rates[k] = sample if rates[k] is None else 0.2 * sample + 0.8 * rates[k]

    def heal(self) -> None:
        """Start a replica that died again, in the background (the others keep serving)."""
        now = time.monotonic()
        for k, e in enumerate(self.engines):
            if e.alive() or getattr(e, "unloaded", False) or getattr(e, "starting", False) or self.healing.get(k):
                continue
            if now < self.heal_at[k]:
                continue
            self.heal_at[k] = now + HEAL_COOLDOWN_S
            self.healing[k] = True

            def run(k=k):
                try:
                    print(f"[strata] replica {k} had stopped; starting it again", flush=True)
                    self.engines[k].restart()
                    self.router.forget(k)
                    print(f"[strata] replica {k} is running again", flush=True)
                except BaseException as x:       # noqa: BLE001
                    print(f"[strata] replica {k} did not start again: {x}", flush=True)
                finally:
                    self.healing[k] = False
            threading.Thread(target=run, daemon=True).start()

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        # imported here: serve.server imports this module
        from serve.server import EngineDied, EngineNonFinite
        k = self.route(ids)
        if k < 0:
            raise EngineDied("no replica is running; this request was not sent")
        e = self.engines[k]
        self.tl.cur = e
        _ = self.last                                         # the caller's figures exist before this request (#2892)
        produced: list[int] = []
        held = False
        gen = None
        native_before = None
        nonfinite = False
        completed = False
        drained = True
        failed = False
        started = first_s = None
        try:
            selected = getattr(cancel, "_strata_replica_selected", None)
            if selected is not None:
                selected(k)
            self.router.note(k, ids)
            if not int(getattr(e, "batch", 0) or 0):          # no slots: this replica takes one request at a time
                lock = self.run_locks[k]
                while not lock.acquire(timeout=0.25):
                    if cancel is not None and cancel.is_set():
                        return
                held = True
            native_before = e.last
            if embeddings is not None:
                gen = e.generate(ids, max_new, sampling, cancel, embeddings=embeddings)
            else:
                gen = e.generate(ids, max_new, sampling, cancel)
            started = time.monotonic()
            for t in gen:
                if t is not None:
                    if first_s is None:
                        first_s = time.monotonic() - started
                    produced.append(t)
                yield t
            completed = True
        except EngineNonFinite:
            nonfinite = True
            raise
        except GeneratorExit:
            raise
        except BaseException:
            failed = True
            raise
        finally:
            # #2892: the replica's pipe belongs to this request until its native exchange is over.  The child
            # generator sends STOP and reads to its DONE when it is closed; that has to happen HERE, before the lock is
            # given back - left to the garbage collector it ran after the next request had sent its GEN, and the two
            # read each other's tokens and DONE.  A close that fails (the engine never answered its STOP) ends the
            # replica: it is not handed on (heal() starts it again), and the error is not lost.
            try:
                if gen is not None:
                    try:
                        gen.close()
                    except BaseException:                     # noqa: BLE001 - the pipe cannot be trusted any more
                        drained = False
                        self.quarantine(k)
                        raise
            finally:
                try:
                    # the figures of the DONE this caller's request read, copied while it still owns the replica; with
                    # no new DONE the caller's earlier object stays, so Service does not record an old result as new
                    if gen is not None and e.last is not native_before:
                        self.tl.last = dict(e.last)
                        # A frontend stop token can close the generator after the first token; its
                        # drained DONE still has valid prefill timing. Do not learn from a client cancellation.
                        client_cancelled = cancel is not None and cancel.is_set()
                        if drained and not failed and not nonfinite and not client_cancelled and (completed or (produced and first_s is not None)):
                            self._observe_speed(k, self.tl.last, len(ids), first_s, allow_cancel=not completed)
                finally:
                    if held:
                        self.run_locks[k].release()
                    with self.lock:
                        self.inflight[k] -= 1
                    if nonfinite:                       # #879: the engine dropped every cached conversation
                        self.router.forget(k)
                    elif produced:
                        self.router.note(k, list(ids) + produced)

    def quarantine(self, k: int) -> None:
        """A replica whose pipe could not be drained is out of the routing until it has been started again: its process
        is ended (nothing it still prints can reach a later request) and heal() restarts it."""
        e = self.engines[k]
        try:
            e.ended = True
        except AttributeError:
            pass
        proc = getattr(e, "proc", None)
        try:
            if proc is not None and proc.poll() is None:
                proc.kill()
        except (OSError, AttributeError, ValueError):
            pass
        self.router.forget(k)

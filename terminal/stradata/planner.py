"""The start of one model on this machine: which program, which cards, where every part of the model goes, and the
engine's arguments.  Nothing here starts anything; the plan is shown first and runconfig.py writes it down.

THE MEMORY MODEL (a Qwen4-35B-A3B `.strata` pack on `strata-q4-lite`; the engine's own rules, engine/src/q4lite):

    one card holds   the dense trunk (the pack minus its routed experts)
                     + the context memory (10 attention layers' K/V for every slot, the 30 GDN layers' state)
                     + the engine's working memory
                     + what it keeps free after the experts: --vram-reserve, at least the draft layer's need when MTP is on
                       (q4_mtp_reserve.hpp: about 1.5 GiB at a 1024-token chunk and 64K context), the picture reader when it is on the card
                     + as many routed experts as fit, hottest first;
    system RAM holds the experts that did not fit (pinned; the card reads them over PCIe) and the PLE table.

`strata-q4-lite` drives ONE card per process.  Several cards are used as REPLICAS: one engine per card, each with the
whole model, the server spreads the requests over them (serve/replicas.py).  One request runs on one card; two at once
run on two cards.  Each replica pins its own copy of the experts that do not fit its card, so the plan checks the RAM
for all of them and shares the PLE table between them in the page cache (`--ple-io mmap`).

The numbers are estimates from the files' sizes and the engine's rules; the engine prints the real placement when it
loads ("experts: N in VRAM (x GiB), M in pinned host memory (y GiB)"), and the app shows that line.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from stradata import discovery
from stradata.engine import COMPONENT_REF, EngineInfo
from stradata.hardware import GIB, Gpu, Hardware
from stradata.settings import AUTO

#: the routed experts of each tier, GiB (strata_control/qwen4_family.PARALLEL_EXPERT_GIB, the engine's own figures)
EXPERT_GIB = {"Compact": 8.0, "Balanced": 18.2, "Ultra": 23.3}
EXPERT_SHARE = 0.83                      # an unknown tier: this share of the file is routed experts
KV_BYTES = {"fp16": 20_480, "int8": 10_560, "fp8": 10_560, "k8v4": 8_160, "q4_0": 5_760}
INDEXER_BYTES = 1_280
GDN_STATE_BYTES = 30 * 32 * 128 * 128 * 4
WORK_GIB = 1.0                           # the HIP / CUDA context, the state arena and the prompt buffers beside the weights
ENGINE_RESERVE_MIB = 640                 # the engine's own --vram-reserve
VISION_GPU_GIB = 1.2                     # the picture reader's weights and one 1024-token picture
OS_RAM_GIB = 6.0                         # RAM left to the system, the desktop and the server
HIP_CHUNK = 1024                         # the AMD engine's own prompt chunk
CUDA_CHUNK = 256
MAX_CONTEXT_ENGINE_OLD = 524288


def mtp_reserve_mib(chunk: int, ctx: int, slots: int = 1) -> float:
    """The VRAM the engine keeps free after the experts when the draft layer is on (engine/src/q4lite/q4_mtp_reserve.hpp)."""
    c = max(chunk, 16)
    arena = 140.0 + 0.4323 * (c - 256) + 0.001374 * (max(ctx, 4) - 8192)
    return arena + 457.0 + 350.0 + 0.07 * max(0, c - 256) + 300.0 * max(0, slots - 1) + 143.0


def kv_gib(ctx: int, kv: str, slots: int = 1) -> float:
    return (ctx * (KV_BYTES.get(kv, KV_BYTES["fp16"]) + INDEXER_BYTES) + GDN_STATE_BYTES) * max(1, slots) / GIB


@dataclass
class CardPlan:
    gpu: Gpu
    free_gib: float
    reserve_gib: float
    dense_gib: float
    kv_gib: float
    work_gib: float
    mtp_gib: float
    vision_gib: float
    experts_gib: float
    experts_total_gib: float

    @property
    def experts_frac(self) -> float:
        return 0.0 if self.experts_total_gib <= 0 else min(1.0, self.experts_gib / self.experts_total_gib)

    @property
    def host_experts_gib(self) -> float:
        return max(0.0, self.experts_total_gib - self.experts_gib)

    @property
    def used_gib(self) -> float:
        return self.dense_gib + self.kv_gib + self.work_gib + self.experts_gib

    def bar(self) -> list:
        """(label, GiB) pieces of the card, for the app's memory bar."""
        return [("model trunk", self.dense_gib), ("experts", self.experts_gib), ("context", self.kv_gib),
                ("engine", self.work_gib), ("draft layer", self.mtp_gib), ("pictures", self.vision_gib), ("kept free", self.reserve_gib)]


@dataclass
class Plan:
    model: discovery.ModelSet
    ok: bool = True
    errors: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    backend: str = "hip"
    exe: str = COMPONENT_REF
    mode: str = "single"                  # single | replicas
    cards: list = field(default_factory=list)       # engine card indices
    context: int = 65536
    context_max: int = 1048576
    kv: str = "int8"
    parallel: int = 1
    mtp: bool = False
    spec_k: int = 2
    vision: bool = False
    vision_device: str = "gpu"
    ple: object = None
    ple_io: str = "auto"
    ram_budget_mib: int | None = None
    ram_reserve_mib: int | None = None
    vram_reserve_mib: dict = field(default_factory=dict)   # card -> MiB
    chunk: int | None = None
    effort: str = "high"
    loop: bool = False
    sampling: dict = field(default_factory=dict)      # the block written to the run config ({}: the model's own per-mode values)
    sampling_view: dict = field(default_factory=dict) # {"thinking": {...}, "instruct": {...}, "source": "..."} for the app
    card_plans: list = field(default_factory=list)
    ram: dict = field(default_factory=dict)
    args: list = field(default_factory=list)
    replica_args: dict = field(default_factory=dict)  # card -> extra args of that replica
    env: dict = field(default_factory=dict)

    @property
    def experts_frac(self) -> float:
        return min((c.experts_frac for c in self.card_plans), default=0.0)

    def headline(self) -> str:
        if not self.ok:
            return "Cannot start: " + "; ".join(self.errors)
        cards = ", ".join(f"GPU{c}" for c in self.cards)
        how = f"{len(self.cards)} replicas ({cards})" if self.mode == "replicas" else f"one engine on {cards}"
        extras = [f"ctx {self.context:,}", f"KV {self.kv}"]
        if self.mtp:
            extras.append(f"MTP x{self.spec_k}")
        if self.vision:
            extras.append(f"pictures on {self.vision_device}")
        if self.parallel > 1:
            extras.append(f"{self.parallel} slots/engine")
        return f"{how} · " + " · ".join(extras) + f" · experts on card {self.experts_frac:.0%}"


def _tier_experts(ms: discovery.ModelSet) -> tuple[float, float]:
    """(file GiB, routed experts GiB) of the pack."""
    file_gib = ms.main.size / GIB
    experts = EXPERT_GIB.get(ms.tier or "")
    if experts is None:
        experts = file_gib * EXPERT_SHARE
    return file_gib, min(experts, file_gib * 0.95)


def _ple_gib(ms: discovery.ModelSet) -> float:
    return (ms.ple.size / GIB) if ms.ple is not None else 0.0


def _card_free_gib(g: Gpu, others_on_card_gib: float = 0.0) -> float:
    """What a start can take on the card: its memory minus what other programs use now (the desktop on a display card)."""
    total = g.vram_total / GIB
    used = (g.vram_used or 0) / GIB
    return max(0.0, total - used - others_on_card_gib)


def _choose_cards(hw: Hardware, wanted) -> tuple[list, list]:
    usable = hw.usable_gpus()
    errors = []
    if wanted not in (None, AUTO, ""):
        by = {g.index: g for g in hw.gpus}
        picked = [by[i] for i in wanted if i in by]
        gone = [i for i in wanted if i not in by]
        if gone:
            errors.append(f"card(s) {', '.join(map(str, gone))} are not on this machine (it has {', '.join(str(g.index) for g in hw.gpus) or 'none'})")
        return picked, errors
    return usable, errors


def _rank_main(g: Gpu, spills: bool = False) -> tuple:
    """Best card for a single engine first.  When the experts do not all fit, the card reads the rest over PCIe every token, so the
    fastest link wins first; otherwise a card with no screen, then the most free memory, then the link, then the lowest number."""
    free = -round((g.vram_free if g.vram_free is not None else g.vram_total) / GIB, 1)
    if spills:
        return (-round(g.link_gbs or 0.0, 1), g.display, free, g.index)
    return (g.display, free, -(g.link_gbs or 0.0), g.index)


def _same_kind(cards: list) -> bool:
    if len(cards) < 2:
        return False
    base = cards[0]
    return all(c.arch == base.arch and abs(c.vram_total - base.vram_total) <= 0.1 * base.vram_total for c in cards)


def plan(ms: discovery.ModelSet, hw: Hardware, eng: EngineInfo, s: dict) -> Plan:
    """The plan for model set `ms` with the effective settings `s` (settings.Settings.effective)."""
    p = Plan(model=ms, backend=hw.backend, exe=eng.exe_ref or COMPONENT_REF)
    if not ms.supported:
        p.ok = False
        p.errors.append(ms.reason)
        return p
    if ms.missing:
        p.ok = False
        p.errors.extend(f"missing {m}" for m in ms.missing)
    if p.backend not in ("hip", "cuda"):
        p.ok = False
        p.errors.append("no AMD or NVIDIA graphics card the engine can run was found" if p.backend == "cpu"
                        else "a .strata pack runs on Linux / Windows with an AMD or NVIDIA card (on a Mac, use `strata launch`)")
    if not eng.found:
        p.ok = False
        p.errors.append("the engine is not installed: press i in the app (or run `stradata install-engine`)")
        if eng.problem:
            p.notes.append(f"engine: {eng.problem}")

    # ---- the cards
    cards, errs = _choose_cards(hw, s.get("gpus"))
    p.errors.extend(errs)
    if errs:
        p.ok = False
    if not cards and p.backend in ("hip", "cuda"):
        p.ok = False
        p.errors.append("no graphics card to run on")
    file_gib, experts_total = _tier_experts(ms)
    dense = max(0.3, file_gib - experts_total)
    ple_gib = _ple_gib(ms)

    # ---- context, context memory, slots
    p.context_max = int(ms.context_max or 262144)
    if not eng.has("context_1m"):
        p.context_max = min(p.context_max, MAX_CONTEXT_ENGINE_OLD)
    p.context = int(s.get("context") or 65536)
    if p.context > p.context_max:
        p.warnings.append(f"the model takes up to {p.context_max:,} tokens of context here; {p.context_max:,} is used")
        p.context = p.context_max
    p.kv = s.get("kv") or "int8"
    par = s.get("parallel")
    p.parallel = 1 if par in (None, AUTO) else int(par)
    if p.parallel > 1 and not eng.has("parallel"):
        p.warnings.append("this engine runs one request at a time (batch slots need engine 0.1.75 or newer)")
        p.parallel = 1
    p.chunk = None if s.get("prefill_chunk") in (None, AUTO) else int(s["prefill_chunk"])
    chunk = p.chunk or (HIP_CHUNK if p.backend == "hip" else CUDA_CHUNK)
    p.effort = s.get("effort") or "high"

    # ---- Loop, draft layer, pictures
    p.loop = bool(s.get("loop")) and ms.loop is not None
    if s.get("loop") and ms.loop is None:
        p.warnings.append("Loop is on but the Loop file (Qwen4-35B-A3B-Loop.safetensors) is not in the model folder; it stays off")
    mtp_word = s.get("mtp") or AUTO
    p.mtp = ms.mtp is not None and mtp_word != "off" and not p.loop
    if mtp_word == "on" and ms.mtp is None:
        p.warnings.append("the draft layer is on but Qwen4-35B-A3B-MTP.strata is not in the model folder (press d to download it)")
    if p.loop and ms.mtp is not None:
        p.notes.append("Loop is on, so the draft layer is off (the engine runs one or the other)")
    p.spec_k = int(s.get("spec_k") or 2)
    vis_word = s.get("vision") or AUTO
    p.vision = ms.vision is not None and vis_word != "off" and eng.has("vision")
    if ms.vision is not None and vis_word != "off" and not eng.has("vision"):
        p.warnings.append(f"this engine ({eng.version or 'unknown version'}) does not read pictures; update it (press i) for picture reading")
    if vis_word == "on" and ms.vision is None:
        p.warnings.append("picture reading is on but the folder has no Qwen4-35B-A3B-Vision.strata (press d to download it)")

    # ---- the per-card memory, first without the picture reader to decide where it goes
    def card_plan(g: Gpu, vision_on_card: bool) -> CardPlan:
        free = _card_free_gib(g)
        res_word = s.get("vram_reserve_mib")
        reserve = (1024 if g.display else 512) if res_word in (None, AUTO) else int(res_word)
        mtp_mib = mtp_reserve_mib(chunk, p.context, p.parallel) if p.mtp else 0.0
        keep = max(reserve, mtp_mib, ENGINE_RESERVE_MIB if res_word in (None, AUTO) else 0) / 1024.0
        vis = VISION_GPU_GIB if vision_on_card else 0.0
        kvg = kv_gib(p.context, p.kv, p.parallel)
        room = free - dense - kvg - WORK_GIB - keep - vis
        return CardPlan(gpu=g, free_gib=free, reserve_gib=max(0.0, keep - mtp_mib / 1024.0), dense_gib=dense, kv_gib=kvg, work_gib=WORK_GIB,
                        mtp_gib=mtp_mib / 1024.0, vision_gib=vis, experts_gib=max(0.0, min(experts_total, room)), experts_total_gib=experts_total)

    vdev = s.get("vision_device") or AUTO
    probe = [card_plan(g, False) for g in cards]
    spills = any(cp.experts_frac < 0.999 for cp in probe)
    p.vision_device = ("cpu" if spills else "gpu") if vdev == AUTO else vdev
    if p.vision and vdev == AUTO and spills:
        p.notes.append("pictures are read on the processor: the experts do not all fit the cards, so the graphics memory goes to them "
                       "(set 'Picture reader on' to gpu for faster pictures and slightly slower answers)")
    for cp in probe:
        if cp.dense_gib + cp.kv_gib + cp.work_gib > cp.free_gib:
            p.errors.append(f"{cp.gpu.short}: the model trunk and {p.context:,} tokens of context need about "
                            f"{cp.dense_gib + cp.kv_gib + cp.work_gib:.1f} GiB, the card has {cp.free_gib:.1f} GiB free; use a smaller context")
            p.ok = False

    # ---- replicas or one engine
    mode_word = s.get("gpu_mode") or AUTO
    ram_total = hw.memory.total / GIB
    res_ram = s.get("ram_reserve_gib")
    os_ram = OS_RAM_GIB if res_ram in (None, AUTO) else float(res_ram)
    host_need = [card_plan(g, p.vision and p.vision_device == "gpu").host_experts_gib for g in cards]

    def ram_fits(n: int) -> bool:
        need = sum(sorted(host_need, reverse=True)[:n]) + ple_gib + os_ram
        return need <= ram_total

    if mode_word == "replicas":
        p.mode = "replicas" if len(cards) >= 2 else "single"
        if len(cards) < 2:
            p.warnings.append("replicas need two or more cards; one engine is used")
        elif not ram_fits(len(cards)):
            p.warnings.append(f"{len(cards)} replicas need about {sum(host_need) + ple_gib + os_ram:.0f} GiB of RAM (each pins its own copy of the experts "
                              f"that do not fit its card); this machine has {ram_total:.0f} GiB, so the coldest experts are read from the drive")
    elif mode_word == "single":
        p.mode = "single"
    else:
        p.mode = "replicas" if len(cards) >= 2 and _same_kind(cards) and ram_fits(len(cards)) else "single"
        if len(cards) >= 2 and p.mode == "single":
            p.notes.append("one engine: " + ("the cards differ" if not _same_kind(cards) else
                                             f"two copies of the experts that do not fit the cards need more than this machine's {ram_total:.0f} GiB of RAM"))
    if p.mode == "single" and cards:
        main = s.get("main_gpu")
        if main not in (None, AUTO):
            chosen = [g for g in cards if g.index == int(main)]
            if not chosen:
                p.errors.append(f"main card {main} is not one of the cards in use")
                p.ok = False
            cards = chosen or cards[:1]
        else:
            cards = sorted(cards, key=lambda g: _rank_main(g, spills))[:1]
    p.cards = [g.index for g in cards]
    p.card_plans = [card_plan(g, p.vision and p.vision_device == "gpu") for g in cards]
    for cp in p.card_plans:
        p.vram_reserve_mib[cp.gpu.index] = int(round(cp.reserve_gib * 1024)) if s.get("vram_reserve_mib") not in (None, AUTO) else (1024 if cp.gpu.display else 512)

    # ---- the PLE table and the RAM
    n = max(1, len(p.card_plans))
    host = sum(cp.host_experts_gib for cp in p.card_plans)
    memlock = hw.memory.memlock_limit
    ple_word = s.get("ple_io") or AUTO
    if ple_word == AUTO:
        can_lock = memlock is None or memlock >= int((ple_gib + 1) * GIB)
        p.ple_io = "mmap" if (n > 1 or not can_lock) else "auto"
        if n == 1 and not can_lock and ms.ple is not None:
            p.notes.append(f"the PLE table is held in the page cache (mmap): this account may lock only {memlock / (1 << 20):.0f} MiB of RAM, "
                           "so a lock would fail and the engine would read the table from the drive. To lock it instead, raise the limit "
                           "(/etc/security/limits.conf: '<you> - memlock unlimited', then log in again)")
    else:
        p.ple_io = ple_word
    if not eng.has("ram_flags"):
        p.ple_io = "auto"
    p.ple = ms.ple
    p.ram_reserve_mib = int(os_ram * 1024) if eng.has("ram_flags") else None
    if n > 1:
        budget = (ram_total - os_ram - (ple_gib if p.ple_io in ("mmap", "auto") else 0.0)) / n
        p.ram_budget_mib = max(1024, int(budget * 1024)) if eng.has("ram_flags") else None
        if host / n > budget:
            p.warnings.append(f"each replica may pin {budget:.1f} GiB of RAM for experts but needs {host / n:.1f} GiB; the rest are read from the drive (slower). "
                              "Use one engine, a smaller pack, or the Q4 PLE table")
    total_ram = host + ple_gib + os_ram
    p.ram = {"total_gib": ram_total, "experts_pinned_gib": host, "ple_gib": ple_gib, "system_gib": os_ram, "need_gib": total_ram,
             "fits": total_ram <= ram_total}
    if n == 1 and total_ram > ram_total:
        p.warnings.append(f"the experts that do not fit the card ({host:.1f} GiB) and the PLE table ({ple_gib:.1f} GiB) need more RAM than this machine has "
                          f"({ram_total:.0f} GiB); part of them is read from the drive")
    if p.card_plans and p.experts_frac < 0.999:
        p.notes.append(f"{p.experts_frac:.0%} of the experts fit on {'each card' if n > 1 else 'the card'}; the rest are read from RAM over PCIe each token. "
                       "This, not the engine, sets the decode speed: a smaller pack (Balanced, Compact) or a shorter context puts more on the card")
    for cp in p.card_plans:
        if cp.gpu.link_width and cp.gpu.link_width < 16 and cp.experts_frac < 0.999:
            p.notes.append(f"{cp.gpu.short} runs at {cp.gpu.link}: experts in RAM are read over that link, so this card decodes slower than one at x16")

    # ---- sampling
    _sampling(p, ms, s)

    # ---- the engine's arguments
    p.args = engine_args(p)
    if n > 1:
        for cp in p.card_plans:
            p.replica_args[cp.gpu.index] = ["--vram-reserve", str(p.vram_reserve_mib[cp.gpu.index])]
    if not ms.can_start():
        p.ok = False
    return p


def _sampling(p: Plan, ms: discovery.ModelSet, s: dict) -> None:
    """The model's own sampling (its generation_config.json / GGUF keys and the card's thinking / non-thinking sets) or the person's."""
    from stradata import tokenizer as T
    card = {"thinking": {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "presence_penalty": 0.0},
            "instruct": {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5}}
    files = T.with_shipped_qwen4(ms.tokenizer) if ms.family == discovery.QWEN4 else dict(ms.tokenizer or {})
    gen = T.generation_config(files) if files else {}
    from_file = {k: gen[k] for k in ("temperature", "top_p", "top_k", "min_p", "repetition_penalty", "presence_penalty") if isinstance(gen.get(k), (int, float))}
    from_file.update(ms.main.sampling or {})
    if s.get("sampling_source") == "custom":
        block = {k: s[k] for k in ("temperature", "top_p", "top_k", "min_p", "presence_penalty", "repetition_penalty") if s.get(k) is not None}
        p.sampling = block
        p.sampling_view = {"source": "custom (Settings)", "thinking": {**card["thinking"], **block}, "instruct": {**card["instruct"], **block}}
        return
    thinking = dict(card["thinking"])
    same = all(abs(float(from_file.get(k, thinking.get(k, 0))) - float(thinking.get(k, 0))) < 1e-6 for k in from_file if k in thinking)
    if from_file and not same:
        # the model's files ask for something else than the model card: their values for every request
        p.sampling = {k: v for k, v in from_file.items() if k != "top_k" or 1 <= int(v) <= 64}
        p.sampling_view = {"source": "the model's files", "thinking": {**thinking, **p.sampling}, "instruct": {**card["instruct"], **p.sampling}}
        return
    p.sampling = {}
    src = "generation_config.json + model card" if gen else "model card"
    p.sampling_view = {"source": src, "thinking": {**thinking, **from_file}, "instruct": card["instruct"]}


def engine_args(p: Plan) -> list:
    """The arguments every engine of the plan gets (a replica's own --vram-reserve is added per replica)."""
    ms = p.model
    a = ["--model", str(ms.main.path)]
    if ms.ple is not None:
        a += ["--ple-gguf", str(ms.ple.path)]
    a += ["--max-ctx", str(p.context), "--kv", p.kv]
    if p.chunk:
        a += ["--chunk", str(p.chunk)]
    if len(p.card_plans) == 1:
        a += ["--vram-reserve", str(p.vram_reserve_mib.get(p.cards[0], 512))]
    if p.vision and ms.vision is not None:
        a += ["--vision", str(ms.vision.path)]
        if p.vision_device in ("cpu", "gpu"):
            a += ["--vision-device", p.vision_device]
    if p.parallel > 1:
        a += ["--parallel", str(p.parallel)]
    if p.ple_io != "auto":
        a += ["--ple-io", p.ple_io]
    if p.ram_budget_mib:
        a += ["--ram-budget-mib", str(p.ram_budget_mib)]
    elif p.ram_reserve_mib:
        a += ["--ram-reserve-mib", str(p.ram_reserve_mib)]
    return a

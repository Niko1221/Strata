#!/usr/bin/env python3
"""Draw the Thor acceleration figures from the campaign records.

  docs/images/thor-accel-decode.png     serving-smoke decode, drafter on vs off, per model
  docs/images/thor-accel-longprompt.png decode tok/s against real prompt length, per arm

Reads docs/bench-results/2026-12-08-community-jetson-thor-sm110-accel/summary.json and
.../longprompt/*.json. Okabe-Ito palette, legend below the panels, no clipped text.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = "/home/sedanrobot2/strata-thor-work"
OUT = os.path.join(REPO, "docs/bench-results/2026-12-08-community-jetson-thor-sm110-accel")
IMG = os.path.join(REPO, "docs/images")
OKABE = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#999999"]
FAM = {"q4": "Qwen4-35B-A3B Compact", "iq": "Qwen3.8-Flash-Next IQ3_S",
       "q36": "Qwen3.6-35B-A3B UD-Q4_K_XL", "ink": "Inkling-2-Mini SQ-20",
       "hy4": "Hy4-Flash SQ-64"}


def fam_of(arm):
    for k in FAM:
        if arm.startswith(k + "_"):
            return k
    return "q4"


def figure_decode(rows):
    groups = {}
    for r in rows:
        if r.get("stage") != "A" or r.get("serial_tok_s") is None:
            continue
        groups.setdefault(fam_of(r["arm"]), []).append(r)
    groups = {k: v for k, v in groups.items() if len(v) > 1}
    if not groups:
        print("no serving-smoke arms with two or more variants; figure skipped")
        return None
    fig, axes = plt.subplots(1, len(groups), figsize=(4.6 * len(groups), 4.5), squeeze=False)
    for ax, (f, arms) in zip(axes[0], groups.items()):
        labels = [a["arm"].split("_", 1)[1] for a in arms]
        ser = [a["serial_tok_s"] for a in arms]
        conc = [a.get("concurrent_tok_s") for a in arms]
        x = range(len(arms))
        w = 0.38
        ax.bar([i - w / 2 for i in x], ser, w, color=OKABE[0], label="one request at a time")
        ax.bar([i + w / 2 for i in x], conc, w, color=OKABE[1], label="four requests at once")
        for i, (s, c) in enumerate(zip(ser, conc)):
            ax.text(i - w / 2, (s or 0) + 0.4, f"{s:.1f}", ha="center", fontsize=7)
            if c:
                ax.text(i + w / 2, c + 0.4, f"{c:.1f}", ha="center", fontsize=7)
        ax.set_xticks(list(x))
        ax.set_xticklabels(labels, fontsize=8, rotation=20, ha="right")
        ax.set_ylabel("generated tokens/s")
        ax.set_title(FAM[f], fontsize=10)
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, fontsize=9)
    fig.suptitle("Jetson AGX Thor (sm_110): drafter / speculation on vs off, 32K context, 4 slots", fontsize=11)
    fig.tight_layout(rect=(0, 0.07, 1, 0.94))
    p = os.path.join(IMG, "thor-accel-decode.png")
    fig.savefig(p, dpi=150)
    plt.close(fig)
    print("wrote", p)
    return p


def figure_long():
    lp = os.path.join(OUT, "longprompt")
    series = []
    if not os.path.isdir(lp):
        print("no long-prompt arms yet; figure skipped")
        return None
    for fn in sorted(os.listdir(lp)):
        if not fn.endswith(".json") or fn == "manifest.json":
            continue
        d = json.load(open(os.path.join(lp, fn)))
        arm = fn[:-5]
        cells = [c for c in d.get("cells") or [] if c.get("decode_tps_median")]
        if not cells:
            continue
        series.append((arm, [(c["prompt_tokens_median"], c["decode_tps_median"], c["ttft_s_median"]) for c in cells]))
    if not series:
        print("long-prompt arms have no usable cells yet; figure skipped")
        return None
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8))
    for i, (arm, pts) in enumerate(series):
        xs = [p[0] for p in pts]
        ax1.plot(xs, [p[1] for p in pts], marker="o", color=OKABE[i % len(OKABE)], label=arm)
        ax2.plot(xs, [p[2] for p in pts], marker="s", color=OKABE[i % len(OKABE)], label=arm)
    for ax, ylab in ((ax1, "generated tokens/s"), (ax2, "time to first token (s)")):
        ax.set_xlabel("prompt tokens (engine-reported)")
        ax.set_ylabel(ylab)
        ax.grid(alpha=0.25)
        ax.set_axisbelow(True)
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v/1000:.0f}K"))
    ax1.set_title("Decode speed against real prompt length", fontsize=10)
    ax2.set_title("First token against real prompt length", fontsize=10)
    fig.legend(loc="lower center", ncol=min(4, len(series)), frameon=False, fontsize=9)
    fig.suptitle("Jetson AGX Thor: does the acceleration hold on long inputs? (1 slot, engine 0.1.75.2)", fontsize=11)
    fig.tight_layout(rect=(0, 0.10, 1, 0.93))
    p = os.path.join(IMG, "thor-accel-longprompt.png")
    fig.savefig(p, dpi=150)
    plt.close(fig)
    print("wrote", p)
    return p


def main():
    rows = json.load(open(os.path.join(OUT, "summary.json")))
    figure_decode(rows)
    figure_long()


if __name__ == "__main__":
    main()

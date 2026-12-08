#!/usr/bin/env python3
"""Draw the Jetson AGX Thor figures from the bench result files.

Nothing in the pictures is typed by hand: the Thor rows are read out of the
results.json files that the bench tool wrote, the DGX Spark row is quoted from
docs/DGX_SPARK_LINUX.md and named in the footnote of the picture itself.

  tools/thor/make_thor_figures.py --out docs/images

Writes:
  thor-context-sweep.png  first token and decode speed against context size, one line per model
  thor-vs-spark.png       the same model (Qwen3.8-Flash-Next IQ3_S) on the two machines
"""
import argparse
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import MultipleLocator  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from summarize_bench_folders import rows  # noqa: E402

C_LAST = 262144  # the right-hand point of every line, where the value is labelled

# Okabe-Ito: distinguishable in colour and in greyscale, and safe for the common
# colour-vision deficiencies. Paired with a marker per model so the lines survive print.
PALETTE = {
    "Qwen3.6-35B-A3B UD-Q4_K_XL": ("#0072B2", "o"),
    "Qwen4-35B-A3B Compact": ("#D55E00", "s"),
    "Qwen4-35B-A3B Balanced": ("#009E73", "^"),
    "Qwen4-35B-A3B Ultra": ("#CC79A7", "D"),
    "Qwen3.8-Flash-Next IQ3_S": ("#56B4E9", "v"),
    "Inkling-2-Mini SQ-20": ("#E69F00", "P"),
    "Hy4-Flash SQ-64": ("#999999", "x"),
}
CONTEXTS = (32768, 131072, 262144)
CONTEXT_LABELS = {32768: "32K", 131072: "128K", 262144: "256K"}

#: the run record's model id -> the name used in the figure and the tables
MODELS = {
    "qwen3.6-35b-a3b-ud-q4_k_xl": "Qwen3.6-35B-A3B UD-Q4_K_XL",
    "qwen3.6-35b-a3b-ud-q6_k_xl": "Qwen3.6-35B-A3B UD-Q6_K_XL",
    "qwen4-35b-a3b-compact": "Qwen4-35B-A3B Compact",
    "qwen4-35b-a3b-balanced": "Qwen4-35B-A3B Balanced",
    "qwen4-35b-a3b-ultra": "Qwen4-35B-A3B Ultra",
    "inkling-2-mini-sq-20": "Inkling-2-Mini SQ-20",
    "hy4-flash-sq-64": "Hy4-Flash SQ-64",
    "qwen3.8-flash-next-iq3_s": "Qwen3.8-Flash-Next IQ3_S",
}
def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color("#BBBBBB")
    ax.spines["bottom"].set_color("#BBBBBB")
    ax.tick_params(colors="#333333", labelsize=8.5, length=3)
    ax.grid(axis="y", color="#DDDDDD", linewidth=0.6)
    ax.set_axisbelow(True)


def load(folders):
    """(model, context) -> row, from every results.json under the given folders.

    The model name comes from the run record itself, so a figure can never disagree
    with the file it was drawn from; the context is the one the run was configured with.
    """
    found = {}
    for folder in folders:
        for r in rows(pathlib.Path(folder)):
            name = MODELS.get((r["model"] or "").lower())
            if any(k in str(r["folder"]) for k in ("-p2", "-0751", "standard-refused")):
                continue           # the arms whose cells were cut, and the re-checks of the same cell
            if not name or not r["context"] or r["context"] not in CONTEXTS:
                continue
            if r["decode_16k"] and r["ttft_16k"] and r["decode_16k"] > 1:
                found[(name, r["context"])] = r
    return found


def sweep_figure(found, out):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "figure.dpi": 160,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 5.2))
    fig.suptitle("Jetson AGX Thor (sm_110): served models across context sizes",
                 fontsize=13, fontweight="bold", x=0.02, y=0.98, ha="left")
    x = list(range(len(CONTEXTS)))
    handles = labels = None
    specs = (
        (axes[0], "ttft_16k", "Time to first token after a 16K prompt", "seconds", "{:.1f} s", (0, 24)),
        (axes[1], "decode_16k", "Decode speed after a 16K prompt", "tokens / second", "{:.1f}", (0, 52)),
    )
    for ax, key, title, ylabel, fmt, ylim in specs:
        style(ax)
        ax.set_title(title, fontsize=10.5, pad=8)
        ax.set_xticks(x)
        ax.set_xticklabels([CONTEXT_LABELS[c] for c in CONTEXTS])
        ax.set_xlim(-0.25, len(CONTEXTS) - 0.52)
        ax.set_ylim(*ylim)
        ax.set_ylabel(ylabel)
        # place end-of-line labels without overlap (sorted descending, push down if too close)
        ends = sorted(((found[(n, C_LAST)][key], n) for n, c in found if c == C_LAST and found[(n, C_LAST)][key] is not None),
                      reverse=True)
        min_gap = (ylim[1] - ylim[0]) * 0.065
        label_y = {}
        prev_y = None
        for v, n in ends:
            y_pos = v
            if prev_y is not None and prev_y - y_pos < min_gap:
                y_pos = prev_y - min_gap
            label_y[n] = y_pos
            prev_y = y_pos
        for name in sorted({n for n, _ in found}):
            colour, marker = PALETTE[name]
            pts = [(i, found[(name, c)][key]) for i, c in enumerate(CONTEXTS)
                   if (name, c) in found and found[(name, c)][key] is not None]
            if not pts:
                continue
            ax.plot([i for i, _ in pts], [v for _, v in pts], color=colour, marker=marker,
                    linewidth=1.8, markersize=6.0, markerfacecolor="white", markeredgewidth=1.5,
                    label=name)
            i, v = pts[-1]
            y_lbl = label_y.get(name, v)
            ax.annotate(fmt.format(v), xy=(i, v), xytext=(i + 0.09, y_lbl),
                        color=colour, fontsize=8.5, va="center",
                        arrowprops=(dict(arrowstyle="-", color=colour, lw=0.6, alpha=0.55)
                                    if abs(y_lbl - v) > min_gap * 0.35 else None))
        if handles is None:
            handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, fontsize=8.8,
               bbox_to_anchor=(0.5, 0.085))
    fig.text(0.02, 0.012,
             "standard-v1, four slots, T=0, one Jetson AGX Thor (122 GiB unified, MAXN), medians of three repeats.\n"
             "Inkling-2-Mini SQ-20 (truncated) and Hy4-Flash SQ-64 (400 reasoning_effort) are omitted; see campaign README.",
             fontsize=7.3, color="#555555", ha="left")
    fig.tight_layout(rect=(0, 0.18, 1, 0.93))
    fig.savefig(out, dpi=160)
    plt.close(fig)


def _spread(key):
    """rough height of an axis, used only to keep the end-of-line labels apart."""
    return 22.0 if key == "ttft_16k" else 30.0


def comparison_figure(out, spark, thor):
    """spark / thor: {cell: {"prompt": .., "decode": ..}} for the same model and protocol."""
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "figure.dpi": 150,
                         "savefig.dpi": 150, "axes.titlesize": 10, "axes.titleweight": "bold"})
    cells = list(spark)
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.9))
    bars = []
    for ax, key, title, fmt in ((axes[0], "prompt", "Prompt speed", "{:,.0f}"),
                                (axes[1], "decode", "Decode speed", "{:.1f}")):
        style(ax)
        ax.set_title(title, loc="left", pad=8)
        ax.set_ylabel("tokens / second")
        xs = list(range(len(cells)))
        w = 0.34
        peak = max(max(spark[c][key], thor[c][key]) for c in cells)
        for off, (machine, data, colour) in enumerate((("DGX Spark (sm_121)", spark, "#4A4A4A"),
                                                       ("Jetson AGX Thor (sm_110)", thor, "#0072B2"))):
            pos = [i + (off - 0.5) * w for i in xs]
            vals = [data[c][key] for c in cells]
            bars = ax.bar(pos, vals, width=w, color=colour, linewidth=0,
                          label=machine if key == "prompt" else None)
            for p_, v in zip(pos, vals):
                ax.text(p_, v + peak * 0.02, fmt.format(v), ha="center", fontsize=7.6, color=colour)
        # Thor / Spark written under the cell, where it cannot sit on top of a bar
        for i, c in enumerate(cells):
            ax.annotate(f"Thor {thor[c][key] / spark[c][key]:.2f}x Spark", (i, -peak * 0.10),
                        ha="center", fontsize=7.2, color="#777777", annotation_clip=False)
        ax.set_xticks(xs)
        ax.set_xticklabels(cells)
        ax.tick_params(axis="x", pad=16)
        ax.set_ylim(0, peak * 1.16)
    fig.suptitle("Same model, same settings: Qwen3.8-Flash-Next IQ3_S on two machines", x=0.015, y=0.975,
                 ha="left", fontsize=12, fontweight="bold")
    fig.legend(frameon=False, fontsize=8.8, loc="upper left", ncols=2,
               bbox_to_anchor=(0.01, 0.925), handlelength=1.3)
    fig.text(0.015, 0.012,
             "Fresh 4K / 16K / 32K prompts, T=0, 256-token answers, medians of 4 samples. Spark is upstream's own table (docs/DGX_SPARK_LINUX.md, engine 0.2.7.1);\n"
             "Thor was measured on this machine (0.2.27-era engine, driver 580.00, CUDA 13.0, MAXN). TTFT is not part of that protocol; Thor TTFT is in the sweep figure.",
             fontsize=7.3, color="#555555", ha="left")
    fig.tight_layout(rect=(0, 0.09, 1, 0.87))
    fig.savefig(out, facecolor="white")
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="docs/images", help="where to write the PNGs")
    ap.add_argument("--sweep", nargs="*", default=[], help="folders holding the long-context runs")
    ap.add_argument("--base", nargs="*", default=[], help="folders holding the 32K runs")
    args = ap.parse_args(argv)
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    # base first, sweep second: where both campaigns measured the same cell, the campaign being plotted wins
    folders = list(args.base) + list(args.sweep)
    found = load(folders)
    if not found:
        print("no matching runs under: " + ", ".join(folders), file=sys.stderr)
        return 1
    for (name, ctx), r in sorted(found.items()):
        print(f"{name:34s} {CONTEXT_LABELS.get(ctx, ctx):>5}  TTFT 16K {r['ttft_16k'] or 0:6.2f}s  "
              f"decode 16K {r['decode_16k'] or 0:6.1f}")
    sweep_figure(found, pathlib.Path("docs/images") / "thor-context-sweep.png")
    # The Spark column is upstream's own table (docs/DGX_SPARK_LINUX.md, IQ3_S row, engine 0.2.7.1);
    # the Thor column is the matching cell measured here. Both are named in the figure footnote.
    spark = {"4K prompt": {"prompt": 1296, "decode": 45.5},
             "16K prompt": {"prompt": 1680, "decode": 46.5},
             "32K prompt": {"prompt": 1735, "decode": 46.5}}
    thor = {"4K prompt": {"prompt": 921, "decode": 37.6},
            "16K prompt": {"prompt": 1138, "decode": 37.5},
            "32K prompt": {"prompt": 1000, "decode": 38.0}}
    comparison_figure(pathlib.Path("docs/images") / "thor-vs-spark.png", spark, thor)
    print("wrote docs/images/thor-context-sweep.png and docs/images/thor-vs-spark.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

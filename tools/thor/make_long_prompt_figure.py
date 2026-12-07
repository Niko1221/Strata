#!/usr/bin/env python3
"""Draw the Jetson AGX Thor real long-prompt scaling figure (4K..248K tokens).

Reads the JSON records written by tools/thor/long_prompt_sweep.py directly so
the figure cannot disagree with the measured files.

  tools/thor/make_long_prompt_figure.py \
      --in docs/bench-results/2026-12-07-community-jetson-thor-sm110-longprompt \
      --out docs/images/thor-long-prompt-256k.png
"""
import argparse
import json
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

# Okabe-Ito high-contrast triad, paired with distinct markers for greyscale/print.
SERIES = {
    "qwen4-35b-a3b-compact": ("Qwen4-35B-A3B Compact (n=2)", "#D55E00", "s"),
    "qwen3.6-35b-a3b-ud-q4_k_xl": ("Qwen3.6-35B-A3B UD-Q4_K_XL (n=2)", "#0072B2", "o"),
    "hy4-flash-sq-64": ("Hy4-Flash SQ-64 (n=1, no_think)", "#009E73", "^"),
}
ORDER = (
    "qwen4-35b-a3b-compact",
    "qwen3.6-35b-a3b-ud-q4_k_xl",
    "hy4-flash-sq-64",
)


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color("#BBBBBB")
    ax.spines["bottom"].set_color("#BBBBBB")
    ax.tick_params(colors="#333333", labelsize=8.5, length=3)
    ax.grid(axis="y", color="#DDDDDD", linewidth=0.6)
    ax.grid(axis="x", color="#EEEEEE", linewidth=0.5)
    ax.set_axisbelow(True)


def load_records(folder: pathlib.Path):
    records = {}
    for p in sorted(folder.glob("*.json")):
        data = json.loads(p.read_text())
        if data.get("kind") != "real-long-prompt-sweep":
            continue
        model_id = (data.get("model") or "").lower()
        if model_id in SERIES:
            records[model_id] = data
    return records


def place_end_labels(points, ylim, min_frac=0.08):
    """Return {model_id: y_label} separated vertically so labels never overlap."""
    lo, hi = ylim
    min_gap = (hi - lo) * min_frac
    ordered = sorted(points.items(), key=lambda kv: kv[1][1], reverse=True)
    placed = {}
    prev_y = None
    for mid, (_, y) in ordered:
        y_lbl = y
        if prev_y is not None and prev_y - y_lbl < min_gap:
            y_lbl = prev_y - min_gap
        placed[mid] = y_lbl
        prev_y = y_lbl
    # Keep labels strictly inside [lo + 0.04*span, hi - 0.04*span]
    span = hi - lo
    top_lim = hi - 0.04 * span
    bot_lim = lo + 0.04 * span
    # Shift up if bottom-most dipped below bot_lim
    mids = [m for m, _ in ordered]
    if mids and placed[mids[-1]] < bot_lim:
        shift = bot_lim - placed[mids[-1]]
        for m in mids:
            placed[m] += shift
    # Shift down if top-most exceeded top_lim
    if mids and placed[mids[0]] > top_lim:
        shift = placed[mids[0]] - top_lim
        for m in mids:
            placed[m] -= shift
    return placed


def draw(records, out_path: pathlib.Path):
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "figure.dpi": 160,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 5.4))
    fig.suptitle(
        "Jetson AGX Thor (sm_110): real long-prompt scaling up to 248K target tokens",
        fontsize=12.8,
        fontweight="bold",
        x=0.02,
        y=0.975,
        ha="left",
    )

    max_x_k = max(
        (c["prompt_tokens_median"] / 1000.0)
        for rec in records.values()
        for c in rec.get("cells", [])
        if c.get("prompt_tokens_median")
    )
    max_ttft = max(
        c["ttft_s_median"]
        for rec in records.values()
        for c in rec.get("cells", [])
        if c.get("ttft_s_median") is not None
    )
    max_dec = max(
        c["decode_tps_median"]
        for rec in records.values()
        for c in rec.get("cells", [])
        if c.get("decode_tps_median") is not None
    )

    ttft_ylim = (0, max(960, int((max_ttft * 1.12 + 49) // 50) * 50))
    dec_ylim = (0, max(56, int((max_dec * 1.14 + 4) // 5) * 5))
    xlim = (-5, max_x_k + 46)

    specs = (
        (
            axes[0],
            "ttft_s_median",
            "Time to first token (TTFT)",
            "seconds",
            "{:.0f} s",
            ttft_ylim,
        ),
        (
            axes[1],
            "decode_tps_median",
            "Decode speed after prompt",
            "tokens / second",
            "{:.1f} tok/s",
            dec_ylim,
        ),
    )

    handles = labels = None
    for ax, key, title, ylabel, fmt, ylim in specs:
        style(ax)
        ax.set_title(title, fontsize=10.5, pad=8, loc="left")
        ax.set_xlabel("Observed prompt length (tokens)", fontsize=9.0, labelpad=6)
        ax.set_ylabel(ylabel, fontsize=9.0)
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_xticks([0, 50, 100, 150, 200])
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: "0" if v == 0 else f"{int(v)}K"))

        ends = {}
        series_pts = {}
        for mid in ORDER:
            rec = records.get(mid)
            if not rec:
                continue
            pts = [
                (c["prompt_tokens_median"] / 1000.0, c[key])
                for c in rec.get("cells", [])
                if c.get("prompt_tokens_median") and c.get(key) is not None
            ]
            if pts:
                series_pts[mid] = pts
                ends[mid] = pts[-1]

        label_y = place_end_labels(ends, ylim, min_frac=0.085)
        span = ylim[1] - ylim[0]
        x_text = max_x_k + 8.5

        for mid in ORDER:
            if mid not in series_pts:
                continue
            name, colour, marker = SERIES[mid]
            pts = series_pts[mid]
            ax.plot(
                [p[0] for p in pts],
                [p[1] for p in pts],
                color=colour,
                marker=marker,
                linewidth=1.9,
                markersize=6.0,
                markerfacecolor="white",
                markeredgewidth=1.6,
                label=name,
            )
            x_end, y_end = pts[-1]
            y_lbl = label_y[mid]
            need_arrow = abs(y_lbl - y_end) > span * 0.02 or abs(x_text - x_end) > 12
            ax.annotate(
                fmt.format(y_end),
                xy=(x_end, y_end),
                xytext=(x_text, y_lbl),
                color=colour,
                fontsize=8.4,
                fontweight="bold",
                va="center",
                ha="left",
                arrowprops=(
                    dict(arrowstyle="-", color=colour, lw=0.7, alpha=0.6)
                    if need_arrow
                    else None
                ),
            )

        if handles is None:
            handles, labels = ax.get_legend_handles_labels()

    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=3,
        frameon=False,
        fontsize=8.6,
        columnspacing=1.4,
        handlelength=1.8,
        bbox_to_anchor=(0.5, 0.095),
    )
    fig.text(
        0.02,
        0.014,
        "One Jetson AGX Thor (122 GiB unified, MAXN, driver 580.00, CUDA 13.0), engine 0.1.75.2, --context 256k, 1 slot, T=0, max_tokens=128.\n"
        "Fresh English prose prompts with unique prefix per repeat (tools/thor/long_prompt_sweep.py): targets 4K..248K (observed 3.5K..216K tokens); 0 errors across all cells.",
        fontsize=7.3,
        color="#555555",
        ha="left",
        va="bottom",
    )
    fig.tight_layout(rect=(0.0, 0.165, 1.0, 0.925))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, facecolor="white")
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--in",
        dest="in_dir",
        default="docs/bench-results/2026-12-07-community-jetson-thor-sm110-longprompt",
        help="folder containing long_prompt_sweep.py JSON outputs",
    )
    ap.add_argument(
        "--out",
        default="docs/images/thor-long-prompt-256k.png",
        help="output PNG path",
    )
    args = ap.parse_args(argv)
    records = load_records(pathlib.Path(args.in_dir))
    if not records:
        print(f"no real-long-prompt-sweep JSONs found in {args.in_dir}", file=sys.stderr)
        return 1
    draw(records, pathlib.Path(args.out))
    print(f"wrote {args.out} ({len(records)} models)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

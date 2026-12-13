"""Rebuild the three RecGen data figures. No training data or service access."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import platform
import runpy

import manim as m
import manimpango
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "replication"
INK, SLATE, GRID = "#102F48", "#40576B", "#D3DFE5"
TEAL, RED, NAVY = "#006B65", "#B54420", "#164981"
TINT, TINT2 = "#E9F5F2", "#F2F6F9"


def read(name):
    with (DATA / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def trace(period, steps):
    """Evaluate the actual control function. Preserve the two sides of each reset."""
    sim = runpy.run_path(str(HERE / "recgen_replay.py"))
    step, dist = sim["step"], sim["dist"]
    exact = full = partial = sim["START"]
    yield 0, 0, 0, "initial"
    for i, z in enumerate(sim["CHUNKS"][:steps], 1):
        exact = step(exact, z)
        before = partial
        full, partial = step(full, z + 1), step(partial, z + 1)
        boundary = i % period == 0 and i < sim["N"]
        error = dist(full, exact)
        assert error == (i - 1) % period + 1
        yield i, error, dist(partial, exact), "pre" if boundary else "update"
        if boundary:
            full, partial = sim["replay"](i), step(before, z)
            retained = dist(partial, exact)
            assert full == exact and retained == (i // period) * (period - 1)
            yield i, 0, retained, "post"


# The grid is 1600 x 900 design units. Pango converts normal text to vector paths.
def pt(x, y):
    return np.array([(x - 800) / 100, (450 - y) / 100, 0])


class Panel(m.Scene):
    def __init__(self, lang, figure, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.lang = lang
        self.figure = figure
        self.font = "Noto Sans JP" if lang == "ja" else "Segoe UI"

    def tr(self, ja, en):
        return ja if self.lang == "ja" else en

    def label(self, text, x, y, h=25, color=INK, bold=False, align="left", width=None):
        font = "Segoe UI" if "× 10" in str(text) else self.font
        obj = m.Text(str(text), font=font, font_size=48, color=color,
                     weight="BOLD" if bold else "NORMAL", disable_ligatures=True)
        obj.scale_to_fit_height(h / 100)
        if width and obj.width * 100 > width:
            obj.scale_to_fit_width(width / 100)
        offset = {"left": 1, "center": 0, "right": -1}[align] * obj.width / 2
        obj.move_to(pt(x, y) + m.RIGHT * offset)
        if (obj.get_left()[0] < -7.9 or obj.get_right()[0] > 7.9
                or obj.get_top()[1] > 4.4 or obj.get_bottom()[1] < -4.4):
            raise ValueError(f"Label exceeds canvas: {text}")
        self.add(obj)

    def line(self, x0, y0, x1, y1, color=GRID, w=2, dashed=False):
        if dashed:
            obj = m.DashedLine(pt(x0, y0), pt(x1, y1), dash_length=0.095,
                               dashed_ratio=0.52, stroke_width=w, color=color)
        else:
            obj = m.Line(pt(x0, y0), pt(x1, y1), color=color, stroke_width=w)
        self.add(obj)

    def box(self, x, y, width, height, color):
        self.add(m.Rectangle(width=width / 100, height=height / 100, stroke_width=0,
                             fill_color=color, fill_opacity=1).move_to(pt(x + width / 2, y + height / 2)))

    def dot(self, x, y, color=TEAL, r=8, square=False, hollow=False):
        obj = m.Square(side_length=r / 55) if square else m.Circle(radius=r / 100)
        self.add(obj.move_to(pt(x, y)).set_fill("#FFFFFF" if hollow else color, opacity=1)
                 .set_stroke(color if hollow else "#FFFFFF", width=3 if hollow else 1.5))

    def header(self, ja, en, sub_ja, sub_en):
        self.line(65, 47, 107, 47, TEAL, 8)
        self.label(f"RECGEN    /    0{self.figure}", 125, 47, 19, TEAL, True)
        self.label(self.tr("合成再帰の追試     2026.12.13", "CONTROLLED REPLAY     13 DEC 2026"),
                   1535, 47, 18, SLATE, True, "right")
        self.label(self.tr(ja, en), 62, 112, 46, INK, True, width=1470)
        self.label(self.tr(sub_ja, sub_en), 65, 177, 25, SLATE, width=1465)

    def footer(self, ja, en):
        self.line(65, 805, 1535, 805)
        self.label(self.tr(ja, en), 66, 852, 22, SLATE, width=1465)

    def construct(self):
        [self.paths, self.cost, self.pairs][self.figure - 1]()

    def paths(self):
        records = list(trace(8, 32))
        self.header("完全復元で誤差はゼロに戻る", "Full replay clears the accumulated error",
                    "K = 8  ｜  256 チャンクの先頭 32 個。各境界で復元する直前と直後の誤差を結んだ。",
                    "K = 8. The first 32 of 256 chunks. Vertical segments connect the errors just before and after each refresh.")
        self.label(self.tr("状態誤差（単位 1/256）", "Joint error in ticks of 1/256"), 67, 248, 23, SLATE, True)
        self.line(740, 248, 798, 248, TEAL, 7)
        self.dot(769, 248)
        self.label(self.tr("全履歴を再処理", "Full prefix"), 815, 248, 23, TEAL, True)
        self.line(1080, 248, 1138, 248, RED, 6, True)
        self.dot(1109, 248, RED, square=True)
        self.label(self.tr("直近 1 チャンクだけ再処理", "Last chunk only"), 1157, 248, 23, RED, True)
        def X(n):
            return 122 + 39 * n

        def Y(v):
            return 710 - 12.8 * v

        self.box(X(0), Y(8), X(32) - X(0), Y(0) - Y(8), TINT)
        for v in range(0, 33, 8):
            self.line(X(0), Y(v), X(32), Y(v), TEAL if v == 8 else GRID, 2, v == 8)
            self.label(v, 97, Y(v), 22, SLATE, align="right")
        for i in range(0, 33, 4):
            if i % 8 == 0:
                self.line(X(i), Y(32), X(i), Y(0), GRID, 2, True)
            self.label(i, X(i), 744, 21, SLATE, align="center")
        self.label(self.tr("生成済みチャンク数", "Generated chunks"), 744, 781, 21, SLATE, align="center")
        for col, color in [(2, RED), (1, TEAL)]:
            for a, b in zip(records, records[1:]):
                if a[0] == b[0] and a[col] == b[col]:
                    continue
                self.line(X(a[0]), Y(a[col]), X(b[0]), Y(b[col]), color,
                          7 if col == 1 else 6, col == 2 and b[3] != "post")
            for i, a, b, kind in records:
                if kind in ("pre", "post"):
                    self.dot(X(i), Y(a if col == 1 else b), color, 7, col == 2, kind == "pre")
        self.label("28/256", 1402, Y(records[-1][2]), 29, RED, True)
        self.label("0", 1402, Y(0), 29, TEAL, True)
        self.label("Kδ = 8/256", 1402, Y(8), 21, TEAL, True, width=142)
        self.footer("最初の 8 ステップは同じ軌道を通る。直近だけを直すと、4 回目の復元後にも 28/256 が残る。",
                    "The paths coincide for eight steps. Replaying only the last chunk leaves 28/256 after four refreshes.")

    def cost(self):
        rows = read("period_results.csv")
        self.header("復元の間隔を広げると、処理時間は短く、最大誤差は大きくなる",
                    "Longer periods reduce time at the cost of higher error",
                    "横軸は復元直前の最大誤差、縦軸は全履歴の再処理を含む時間の中央値。両軸は対数目盛。",
                    "Peak error before refresh versus median time per chunk including replay. Both axes are logarithmic.")
        self.label(self.tr("時間（µs / チャンク）", "Time (µs per chunk)"), 66, 249, 24, SLATE, True)
        def X(k):
            return 133 + 129 * math.log2(k)

        def Y(v):
            return 657 - 73 * math.log2(v)

        for v in [1, 2, 4, 8, 16, 32]:
            self.line(X(1), Y(v), X(32), Y(v))
            self.label(v, 110, Y(v), 21, SLATE, align="right")
            self.line(X(v), Y(32), X(v), 699, GRID, 1.5, True)
            self.label(v, X(v), 727, 22, SLATE, align="center")
        self.label(self.tr("最大誤差（単位 1/256）", "Peak error in ticks of 1/256"), 455, 771, 23, SLATE, align="center")
        points = [(X(float(row["peak_bound"]) * 256), Y(float(row["median_us_per_chunk"]))) for row in rows]
        for a, b in zip(points, points[1:]):
            self.line(*a, *b, TEAL, 5)
        for i, (x, y) in enumerate(points):
            self.dot(x, y, TEAL, 10)
            self.label(f"K = {rows[i]['period']}", x + (25 if i < 5 else -23), y - 20 if i < 5 else y + 8,
                       21, TEAL, True, "left" if i < 5 else "right")
        columns = [901, 1145, 1320, 1514]
        for x, ja, en in zip(columns, ["K", "再処理数", "最大誤差", "時間 (µs)"],
                             ["K", "Replayed", "Peak", "Time (µs)"]):
            self.label(self.tr(ja, en), x, 249, 22, SLATE, True, "right", 158)
        self.line(851, 287, 1533, 287, INK, 3)
        for i, row in enumerate(rows):
            k = int(row["period"])
            count = 255 // k
            v = float(row["median_us_per_chunk"])
            y = 322 + 67 * i
            if i % 2 == 0:
                self.box(851, y - 32, 682, 64, TINT2)
            for x, val in zip(columns, (k, f"{k * count * (count + 1) // 2:,}", f"{k}/256", f"{v:.3f}")):
                self.label(val, x, y, 24, TEAL if x == columns[-1] else INK, True, "right")
        self.line(851, 693, 1533, 693, INK, 2)
        self.label(self.tr("再処理数は 256 チャンク当たりの追加更新数。", "Replayed = extra steps per 256 chunks."),
                   853, 736, 21, SLATE, width=676)
        self.footer("6 点すべてがパレート非支配。Ryzen 5 4500、Windows x64、Python 3.12.10 の単一スレッドで測定。",
                    "All six observed points are nondominated. Ryzen 5 4500, Windows x64, CPython 3.12.10, one thread.")

    def pairs(self):
        rows = read("paired_results.csv")
        self.header("5 比較すべてで時間差の中央値は長い周期に有利", "Median time favored the longer period in all five comparisons",
                    "対応差は短い周期の時間から長い周期の時間を引いた値。点は中央値、横線は各比較の 95.72% 信頼区間。",
                    "Paired difference = time at the shorter period minus time at the longer one. Pointwise 95.72% confidence intervals.")
        for x, ja, en, alignment, width in [
            (70, "周期 K", "Periods", "left", 168), (498, "差の中央値（µs / チャンク、対数軸）", "Median difference (µs per chunk, log scale)", "center", 555),
            (967, "中央値 [95.72% 信頼区間]", "Median [95.72% CI]", "center", 327),
            (1255, "正の組", "Positive", "center", 125), (1442, "Holm 補正 p", "Holm p", "center", 184)
        ]:
            self.label(self.tr(ja, en), x, 254, 22, SLATE, True, alignment, width)
        self.line(65, 295, 1535, 295, INK, 2.5)
        def X(val):
            return 249 + 99 * math.log2(2 * val)

        for i in (0, 2, 4):
            self.box(65, 297 + i * 76, 1470, 76, TINT2)
        for v in [0.5, 1, 2, 4, 8, 16]:
            self.line(X(v), 297, X(v), 679, GRID, 2.5)
            self.label(v, X(v), 709, 20, SLATE, align="center")
        self.line(65, 679, 1535, 679, INK, 2.5)
        for i, row in enumerate(rows):
            y = 335 + i * 76
            lo, mid, hi = (float(row[k + "_us_per_chunk"]) for k in ("ci_low", "median_diff", "ci_high"))
            assert 0.5 <= lo <= mid <= hi <= 16
            self.label(f"{row['small_K']} → {row['large_K']}", 70, y, 24, INK, True)
            self.line(X(lo), y, X(hi), y, NAVY, 6)
            for v in (lo, hi):
                self.line(X(v), y - 12, X(v), y + 12, NAVY, 4)
            self.dot(X(mid), y, TEAL, 8)
            self.label(f"{mid:.3f}  [{lo:.3f}, {hi:.3f}]", 967, y, 24, INK, True, "center", 350)
            self.label(f"{row['positive']}/{row['pairs']}", 1255, y, 24, RED if int(row['negative']) else INK, True, "center")
            p = float(row["p_holm"])
            exp = math.floor(math.log10(p))
            power = str(exp).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))
            self.label(f"{p / 10**exp:.2f} × 10{power}", 1442, y, 25, INK, False, "center", 191)
        self.label(self.tr("8 → 16 では 30 組のうち 2 組で長い周期の方が遅かった。同時間の組は 0 件。",
                           "For 8 vs. 16, the longer period took more time in two of 30 pairs. There were no ties."),
                   69, 763, 23, RED, True, width=1459)
        self.footer("両側の正確符号検定、5 比較を Holm 補正。区間は連続・独立同分布を仮定した個別の信頼区間。",
                    "Two-sided exact sign tests with Holm correction. Each median interval assumes continuous IID differences.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", required=True, type=Path)
    parser.add_argument("--language", choices=("ja", "en", "both"), default="both")
    parser.add_argument("--width", type=int, choices=(1600, 2560, 3200), default=3200)
    args = parser.parse_args()
    if not __debug__:
        raise ValueError("Run without -O to keep the trajectory assertions.")
    runpy.run_path(str(HERE / "verify_replication.py"))["main"]()
    languages = ["ja", "en"] if args.language == "both" else [args.language]
    fonts = ["Segoe UI"] + (["Noto Sans JP"] if "ja" in languages else [])
    if set(fonts) - set(manimpango.list_fonts()):
        raise RuntimeError(f"Install the fonts needed for this render: {fonts}")
    out = args.outdir.resolve()
    out.mkdir(exist_ok=False, parents=True)
    receipt = dict(python=platform.python_version(), manim=m.__version__,
                   manimpango=manimpango.__version__, numpy=np.__version__,
                   fonts=fonts, width=args.width, raw_SHA256=sha(DATA / "paired_raw.csv"),
                   script_SHA256=sha(Path(__file__)), figures={})
    with (out / "trace_K8.csv").open("x", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["chunk", "full_ticks", "last_only_ticks", "phase"])
        writer.writerows(trace(8, 32))
    for lang in languages:
        for n, name in enumerate(("refresh", "pareto", "paired"), 1):
            stem = f"recgen_{n}_{name}_{lang}"
            with m.tempconfig(dict(renderer="cairo", background_color="#FFFFFF", frame_width=16,
                                   frame_height=9, pixel_width=args.width, pixel_height=args.width * 9 // 16,
                                   save_last_frame=True, write_to_movie=False, format="png",
                                   media_dir=str(out / "cache"), images_dir=str(out),
                                   output_file=stem, verbosity="ERROR", disable_caching=True)):
                Panel(lang, n).render()
            path = out / (stem + ".png")
            receipt["figures"][path.name] = sha(path)
            print(path.name, flush=True)
    (out / "render.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n",
                                      encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()

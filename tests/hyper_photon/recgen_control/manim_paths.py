"""Causal support, mHC and engine design. Manim Community, no model data."""

import argparse
import hashlib
import json
from pathlib import Path
import runpy

import manim as m
import manimpango
import numpy as np

ROOT = Path(__file__).resolve().parent
base = runpy.run_path(str(ROOT / "manim_figures.py"))
Panel, pt = base["Panel"], base["pt"]
INK, SLATE, GRID = base["INK"], base["SLATE"], base["GRID"]
TEAL, RED, NAVY, PALE, MIST = [base[n] for n in ("TEAL", "RED", "NAVY", "TINT", "TINT2")]


class PathDiagram(Panel):
    def arrow(self, left, right, color, w=5, pad=10, size=0.17):
        start, end = pt(*left), pt(*right)
        unit = (end - start) / np.linalg.norm(end - start)
        a, b = start + pad * unit / 100, end - pad * unit / 100
        self.add(m.Arrow(a, b, buff=0, stroke_width=w, color=color, tip_length=size,
                         max_tip_length_to_length_ratio=0.35, max_stroke_width_to_length_ratio=12))

    def tag(self, x, y, width, text, color, bg=MIST, h=23):
        self.box(x, y - 32, width, 64, bg)
        self.label(text, x + width / 2, y, h, color, True, "center", width - 20)

    def heading(self, title, subtitle):
        self.line(65, 47, 107, 47, TEAL, 8)
        self.label(f"PHOTON    /    0{self.figure}", 125, 47, 19, TEAL, True)
        self.label(self.tr("構造を示す例    ｜    実モデルの計測値ではない", "SCHEMATIC    /    NO MODEL TRACE"),
                   1535, 47, 19, SLATE, True, "right")
        self.label(self.tr(*title), 63, 110, 46, INK, True, width=1470)
        self.label(self.tr(*subtitle), 65, 177, 26, SLATE, width=1465)
        self.line(65, 215, 1535, 215)
        self.pause(1)

    def pause(self, seconds):
        if getattr(self, "film", False):
            self.wait(seconds)

    def highlight(self, x, y, color):
        if getattr(self, "film", False):
            self.play(m.Flash(pt(x, y), color=color, line_length=0.12, flash_radius=0.21, run_time=0.42))

    def causal(self):
        self.heading(("光円錐が示すのは、情報が届き得る範囲", "A causal cone bounds where information can come from"),
                     ("各層で自位置と直前の最大 2 位置を参照できる例。矢印は情報が伝わる向き。",
                      "Each layer may read the same position and up to two earlier ones. Arrows show information flow."))
        self.label(self.tr("位置 6 へ届く経路", "Paths to position 6"), 67, 262, 28, INK, True)
        self.label(self.tr("青緑は 27 経路のうちの 1 本", "Teal marks one of 27 paths"), 876, 262, 22, TEAL, True, "right")
        self.line(931, 245, 931, 764)

        def point(layer, token):
            return (161 + 87 * token, 665 - 108 * layer)

        verts = [point(0, 0), point(0, 6), point(3, 6)]
        self.add(m.Polygon(*(pt(x, y) for x, y in verts), stroke_width=0, fill_color=PALE, fill_opacity=1))
        for layer in range(4):
            self.label(f"L{layer}", 67, point(layer, 0)[1], 22, SLATE, True)
            for j in range(9):
                if layer == 0:
                    self.label(j, point(0, j)[0], 714, 21, SLATE, align="center")
                if layer and 2 * layer <= j <= 6:
                    for earlier in range(j - 2, j + 1):
                        self.arrow(point(layer - 1, earlier), point(layer, j), "#829EAC", 2.5, 11, 0.105)
        for layer in range(4):
            for j in range(9):
                accessible = 2 * layer <= j <= 6
                self.dot(*point(layer, j), NAVY if accessible else GRID, 8, hollow=not accessible)
        self.label(self.tr("入力トークン位置", "Input token position"), 504, 765, 22, SLATE, align="center")
        self.pause(0.6)
        indices = self.checks["paths"]["example"]
        self.dot(*point(0, indices[0]), TEAL, 13)
        for i, (j, k) in enumerate(zip(indices, indices[1:])):
            self.arrow(point(i, j), point(i + 1, k), TEAL, 8, 13, 0.20)
            self.dot(*point(i + 1, k), TEAL, 13)
            self.highlight(*point(i + 1, k), TEAL)
        self.label("1 → 3 → 5 → 6", 652, 299, 20, TEAL, True, "center")
        self.label(self.tr("KV の参照と情報の向き", "Lookup versus data flow"), 975, 262, 28, INK, True)
        self.tag(974, 399, 182, self.tr("位置 5 の KV", "KV at 5"), NAVY)
        self.tag(1357, 399, 173, self.tr("位置 6", "Position 6"), TEAL, PALE)
        self.arrow((1354, 360), (1160, 360), RED, 5)
        self.label(self.tr("Q で参照", "Lookup"), 1257, 323, 22, RED, True, "center")
        self.pause(1)
        self.arrow((1160, 439), (1354, 439), TEAL, 6)
        self.label(self.tr("V の寄与", "Value contribution"), 1255, 478, 21, TEAL, True, "center")
        self.pause(1)
        self.line(975, 522, 1530, 522)
        for i, (ja, en) in enumerate([
            ("読みに行く先は過去。", "The lookup can point backward."),
            ("過去の KV は書き換えない。", "The read leaves past KV unchanged."),
            ("重みが変えるのは各経路の寄与。", "Weights control the contributions."),
            ("対角だけなら、有効な経路は 1 本。", "Diagonal weights leave one path.")]):
            self.label(self.tr(ja, en), 981, 567 + 56 * i, 24, INK, i == 3, width=543)
        self.footer("重みに依存しないのは固定マスクで許された範囲。実機の光円錐による QSA の枝刈りはスコア上界に依存する。",
                    "The fixed mask bounds possible paths. Strata’s light-cone pruning uses query-dependent score bounds.")
        self.pause(3.2)

    def streams(self):
        self.heading(("mHC は同じトークン位置で残差ストリームを混ぜる", "mHC mixes residual streams at one token position"),
                     ("位置 6 の特徴量を 1 つ取り出す。時間方向の参照と、同位置での混合を分けて考える。",
                      "Follow one feature at position 6. Token access and residual mixing act along different axes."))
        self.label(self.tr("3 ストリームの混合例", "Mixing three streams"), 66, 264, 29, INK, True)
        self.label(self.tr("入力 x", "Input x"), 171, 339, 23, SLATE, True, "center")
        self.label(self.tr("出力 Px", "Output Px"), 664, 339, 23, SLATE, True, "center")
        self.label(self.tr("線幅は係数に対応", "Width encodes weight"), 418, 339, 20, SLATE, align="center")
        self.line(827, 249, 827, 759)
        src = [0, 3, 6]
        dst = self.checks["streams"]["output"]
        for i, val in enumerate(src):
            self.tag(97, 418 + 112 * i, 145, val, NAVY, MIST, 28)
        for diag in (False, True):
            for i in range(3):
                for j in range(3):
                    if (i == j) == diag:
                        self.arrow((250, 418 + 112 * j), (582, 418 + 112 * i),
                                   TEAL if diag else "#6483A5", 10 if diag else 2.5, 6, 0.19)
            self.pause(0.5)
        for i, val in enumerate(dst):
            self.tag(592, 418 + 112 * i, 145, val, TEAL, PALE, 27)
            self.highlight(665, 418 + 112 * i, TEAL)
        self.label(self.tr("平均 3", "Mean 3"), 171, 731, 24, NAVY, True, "center")
        self.label(self.tr("平均 3", "Mean 3"), 664, 731, 24, TEAL, True, "center")
        self.label(self.tr("二重確率行列 P", "Doubly stochastic P"), 879, 264, 29, INK, True)
        self.label(self.tr("どの行も列も和が 1", "Every row and column sums to 1"),
                   1528, 264, 21, SLATE, False, "right", 320)
        for row in range(3):
            for col in range(3):
                self.tag(944 + col * 145, 361 + row * 72, 137, "4/6" if row == col else "1/6",
                         "#FFFFFF" if row == col else NAVY, TEAL if row == col else MIST, 24)
            self.label("1", 1436, 361 + row * 72, 22, TEAL, True, "center")
            self.label("1", 1012 + 145 * row, 581, 22, TEAL, True, "center")
        self.line(1385, 327, 1385, 540, INK, 2)
        self.line(944, 546, 1372, 546, INK, 2)
        self.pause(1)
        self.label(self.tr("この例では平均からの偏差が半分になる。", "Here, deviations from the mean halve."),
                   878, 657, 24, INK, True, width=650)
        self.label(self.tr("置換行列も二重確率だが、偏差の大きさは変わらない。", "A permutation also qualifies and preserves their norm."),
                   878, 726, 23, SLATE, width=650)
        self.footer("残差枝だけの性質。同位置の混合だけでは過去や未来の別のトークンへ情報を送る経路は増えない。",
                    "This property covers the residual branch. Within-position mixing adds no new dependencies across tokens.")
        self.pause(3.5)

    def architecture(self):
        self.heading(("推論エンジンの実装と推論アーキテクチャの設計", "Implementing an engine or designing a new architecture"),
                     ("高速に実行するための変更と、モデルが計算する関数自体の変更では、必要な検証が異なる。",
                      "The evidence depends on whether the model’s mathematical update changes."))
        sides = [
            (65, TEAL, PALE, ("既存モデルを実行する", "Execute an existing model"),
             [("契約", "Contract", "学習済みの層・重み・出力定義を保つ。", "Keep the trained layers, weights and output rule."),
              ("KV", "KV", "配置、転送、同じ選択を保つ枝刈りを設計。", "Plan storage, transfer and selection-preserving pruning."),
              ("残差", "Residual", "元のゲートと加算を実装する。", "Implement the specified gates and residual additions."),
              ("検証", "Verify", "基準実装と ID・ロジット・遅延を比較。", "Compare IDs, logits and latency with a reference.")]),
            (833, NAVY, MIST, ("構造を一から設計する", "Design a new model"),
             [("契約", "Contract", "チャンク、状態、因果マスクを定義する。", "Specify chunks, state and a causal mask."),
              ("KV", "KV", "何を記憶し、いつ再構成するか決める。", "Define what to cache and when to rebuild it."),
              ("残差", "Residual", "mHC を採るなら、混合と注入を分けて設計。", "If using mHC, separate mixing from injection."),
              ("検証", "Verify", "学習・適合後に品質と残差を独立に測る。", "Train or adapt, then measure quality and errors.")])]
        for x, color, bg, title, rows in sides:
            self.box(x, 250, 700, 76, color)
            self.label(self.tr(*title), x + 350, 288, 29, "#FFFFFF", True, "center", 663)
        for i in range(4):
            for x, color, bg, title, rows in sides:
                y = 382 + 111 * i
                ja, en, a, b = rows[i]
                self.tag(x, y, 138, self.tr(ja, en), color, bg, 22)
                self.label(self.tr(a, b), x + 155, y, 24, INK, width=533)
                if i != 3:
                    self.arrow((x + 69, y + 35), (x + 69, y + 76), color, 3.5, 4, 0.11)
                    self.line(x + 155, y + 55, x + 700, y + 55)
            self.pause(1)
        self.footer("独自に実装したエンジンでも既存モデルは実行できる。新しいアーキテクチャの学習と性能評価は別の課題。",
                    "A from-scratch engine can implement an existing model. A new architecture needs its own training and evaluation.")
        self.pause(4)

    def construct(self):
        methods = [self.causal, self.streams, self.architecture]
        if not getattr(self, "film", False):
            methods[self.figure - 4]()
            return
        for i, method in enumerate(methods, 4):
            self.figure = i
            method()
            self.clear()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", required=True, type=Path)
    parser.add_argument("--width", type=int, choices=(1600, 3200), default=3200)
    parser.add_argument("--film", action="store_true", help="Japanese moving diagram instead of six stills")
    args = parser.parse_args()
    checks = runpy.run_path(str(ROOT / "check_paths.py"))["run"]()
    if checks["status"] != "pass" or checks["target"] != [3, 6] or checks["paths"]["count"] != 27:
        raise ValueError("The illustrative model changed")
    if {"Segoe UI", "Noto Sans JP"} - set(manimpango.list_fonts()):
        raise RuntimeError("Install Noto Sans JP and Segoe UI.")
    out = args.outdir.resolve()
    out.mkdir(exist_ok=False, parents=True)
    (out / "paths.json").write_text(json.dumps(checks, indent=2) + "\n", encoding="utf-8", newline="\n")
    film = args.film
    receipt = {"manim": m.__version__, "figures": {}}
    jobs = [("ja", 4, "photon_paths_ja")] if film else [
        (lang, i, f"recgen_{i}_{slug}_{lang}") for lang in ("ja", "en")
        for i, slug in enumerate(("cone", "mhc", "architecture"), 4)]
    for lang, i, stem in jobs:
        with m.tempconfig(dict(renderer="cairo", background_color="#FFFFFF", frame_width=16, frame_height=9,
                               pixel_width=args.width, pixel_height=args.width * 9 // 16, frame_rate=24,
                               save_last_frame=not film, write_to_movie=film, format="mp4" if film else "png",
                               media_dir=str(out / "cache"), images_dir=str(out), video_dir=str(out),
                               output_file=stem, verbosity="ERROR", progress_bar="none", disable_caching=True)):
            panel = PathDiagram(lang, i)
            panel.checks, panel.film = checks, film
            panel.render()
        path = out / (stem + (".mp4" if film else ".png"))
        receipt["figures"][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        print(path.name, flush=True)
    (out / "paths_render.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()

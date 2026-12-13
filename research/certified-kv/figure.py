"""Draw the KV experiments from their checked JSON records."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

from qwen4_pair import check
from replay import experiment

ROOT = Path(__file__).resolve().parent
W, H = 2240, 1260
INK = "#112F47"
BLUE = "#405F99"
TEAL = "#007263"
RUST = "#B74111"
GREY = "#4C6477"
GRID = "#D5E1E6"
BG = "#FAFCFA"
FONT = "Noto Sans JP"


def render(target, cache, *, residency=False):
    for k in ("TEMP", "TMP", "TMPDIR", "MPLCONFIGDIR"):
        os.environ[k] = str(cache)
    import manim as m
    import manimpango
    import numpy as np

    if FONT not in manimpango.list_fonts():
        raise RuntimeError("Install Noto Sans JP before rendering")
    if residency:
        from qwen4_residency import plan
        from residency_capture import check as verify_capture
        record = json.loads((ROOT / "residency.json").read_bytes())
        paired = verify_capture(record)
        capacity = plan()
    else:
        tasks = json.loads((ROOT / "qwen4.json").read_bytes())
        if check(tasks) != 2 or [t["id"] for t in tasks["tasks"]] != ["single_digit", "repeat_letter"]:
            raise ValueError("first-token experiment changed")
        report = json.loads((ROOT / "replay.json").read_bytes())
        if report != experiment():
            raise ValueError("replay drift")

    def at(x, y):
        return np.array([(x - W/2)/100, (H/2 - y)/100, 0.0])

    class Results(m.Scene):
        def box(self, x, y, w, h, c):
            self.add(m.Rectangle(width=w/100, height=h/100, stroke_width=0,
                                 fill_opacity=1, fill_color=c).move_to(at(x+w/2, y+h/2)))

        def label(self, text, x, y, size, c=INK, bold=False, align="left", limit=2000):
            obj = m.Text(text, font=FONT, weight="BOLD" if bold else "NORMAL",
                         font_size=48, color=c, disable_ligatures=True)
            obj.scale(size/self.norm)
            if obj.width * 100 > limit:
                obj.scale_to_fit_width(limit/100)
            obj.move_to(at(x, y) + {"left": 1, "center": 0, "right": -1}[align] * m.RIGHT * obj.width / 2)
            if obj.get_left()[0] < -W/200 or obj.get_right()[0] > W/200:
                raise ValueError(text)
            self.add(obj)

        def residency_plot(self):
            b, t = self.box, self.label
            b(0, 0, W, 14, TEAL)
            t("STRATA     /     PHOTON KV                                         QWEN4-35B-A3B     •     GSQ-RCO IQ3_S", 88, 72, 26, TEAL, True)
            t("KV を同じ INT8 のまま RAM と VRAM に分ける", 84, 166, 62, bold=True)
            t("RTX 5060 Ti 16 GB    /    上限 131,072 セル    /    常駐枠 20,480 セル    /    エキスパート枠 102", 88, 248, 32, GREY)
            b(88, 303, W-176, 2, INK)
            b(W/2, 361, 2, 486, GRID)
            full = capacity["gpu_payload_before"]
            streamed = capacity["gpu_payload_after"]
            if paired["wddm_saved_bytes"] <= 0:
                raise ValueError("expected a measured decrease for this chart")
            plots = [(88, "01    KV 本体の VRAM 容量", "計算値", [full, streamed]),
                     (1200, "02    プロセスの専用 GPU メモリ", "実測値", paired["wddm_ready_bytes"])]
            for x, title, subtitle, values in plots:
                t(title, x, 383, 37, bold=True, limit=750)
                t(subtitle, x+946, 383, 27, GREY, True, "right")
                for i, (name, value, c) in enumerate(zip(("全常駐", "分散後"), values, (BLUE, TEAL))):
                    y = 486 + 132*i
                    t(name, x, y, 31, c, True)
                    t(f"{value/2**20:,.2f} MiB", x+946, y, 33, c, True, "right")
                    b(x, y+37, 946, 32, GRID)
                    b(x, y+37, 946*value/values[0], 32, c)
                saved = values[0] - values[1]
                t(f"{saved/2**20:,.2f} MiB 減", x, 791, 49, TEAL, True)
                t(f"{100*saved/values[0]:.3f} % 減", x+946, 791, 36, TEAL, True, "right")
            b(88, 882, W-176, 2, GRID)
            t("RAM に全層の正本 1,320 MiB を保持。右は READY 後の WDDM 3 標本の中央値で、作業領域も含む。", 88, 943, 32, GREY)
            t(f"短文 {paired['first_vectors']} 問で先頭ロジット全要素と生成した計 {paired['emitted_ids']} トークンが一致", 88, 1055, 43, bold=True)
            b(88, 1134, W-176, 2, INK)
            t("入力は 41〜46 トークン。各設定 1 起動。128K 全長での出力一致や速度向上は未検証。", 88, 1194, 29, GREY)

        def construct(self):
            self.norm = m.Text("国", font=FONT, font_size=48).height * 100
            if residency:
                self.residency_plot()
                return
            b, t = self.box, self.label
            b(0, 0, W, 14, TEAL)
            t("STRATA     /     KV CACHE RESEARCH", 88, 74, 26, TEAL, True)
            t("貪欲デコードの一致判定と KV の選択復元", 84, 164, 61, bold=True)
            t("実モデルでは出力後の誤差を照合し、合成実験では復元前に使える誤差上界を与えた。", 88, 250, 32, GREY)
            b(88, 312, W-176, 2, INK)
            b(1340, 358, 2, 716, GRID)
            t("01    Qwen4-35B   /   最初の 1 トークン", 88, 385, 39, bold=True)
            t("RTX 5060 Ti    ·    各問 248,320 ロジットを比較", 88, 454, 27, GREY)
            for x, c, label in [(90, BLUE, "FP16 の首位差"), (450, TEAL, "INT8 の首位差"), (824, RUST, "最大絶対誤差の 2 倍")]:
                b(x, 520, 31, 12, c)
                t(label, x+48, 525, 27, c, True)
            x0, dx = 344, 64
            for tick in range(0, 15, 2):
                x = x0 + dx*tick
                b(x, 591, 1.5, 382, GRID)
                t(str(tick), x, 1014, 26, GREY, align="center")
            for i, item in enumerate(tasks["tasks"]):
                row = item["last"]
                y = 680 + 203*i
                t(("17 − 12", "R を復唱")[i], 88, y-16, 35, bold=True)
                t("ID " + str(row["reference"]["winner"]) + " で一致", 88, y+43, 24, TEAL)
                unit = 1 << 149
                v = 2*int(row["linf_units"])/unit
                for side, offset, color in [("reference", -22, BLUE), ("approximate", 25, TEAL)]:
                    lead = int(row[side]["margin_units"])/unit
                    b(x0, y+offset-12, dx*lead, 24, color)
                    t(f"{lead:.2f}", x0+dx*lead+16, y+offset, 26, color, True)
                x = x0 + dx*v
                b(x-3, y-49, 6, 102, RUST)
                t(f"{v:.2f}", x, y-82, 26, RUST, True, "center")
            t("首位と次点の差（ロジット）", 792, 1074, 25, GREY, align="center")
            t("02    合成注意モデル", 1410, 385, 39, bold=True)
            t(f"{report['cases']} 例    ·    1 ページ 68 バイト", 1410, 454, 27, GREY)
            base, used = report["reference_bytes"], report["selected_bytes"]
            t("要求したデータ量", 1410, 549, 29, bold=True)
            for i, (name, size, c) in enumerate([("全読込", base, BLUE), ("選択復元", used, TEAL)]):
                y = 619 + i*96
                t(name, 1410, y, 26, c, True)
                t(f"{size:,} B", 2144, y, 29, c, True, "right")
                b(1410, y+29, 730, 21, GRID)
                b(1410, y+29, 730*size/base, 21, c)
            t(f"{100*(1-used/base):.2f}% 減", 1410, 846, 56, TEAL, True)
            t("参照結果と異なった件数", 1410, 944, 29, bold=True)
            t(f"近似のみ  {report['preview_errors']} 件    →    判定後  {report['mismatches']} 件", 1410, 1010, 34, bold=True)
            t(f"完全復元に切り替えた例は {report['decisions']['exact']} 件", 1410, 1074, 25, GREY)
            b(88, 1134, W-176, 2, INK)
            t("左は 2 問の事後検算。右はファイルへの読込要求量。実機の SSD 転送量や推論速度は未測定。", 88, 1194, 29, GREY)

    with m.tempconfig(dict(renderer="cairo", background_color=BG, pixel_width=W, pixel_height=H,
                           frame_width=W/100, frame_height=H/100, save_last_frame=True,
                           write_to_movie=False, format="png", media_dir=str(cache),
                           images_dir=str(target.parent), output_file=target.stem,
                           verbosity="ERROR", disable_caching=True)):
        Results().render()
    print(m.__version__, FONT, target.name, hashlib.sha256(target.read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--residency", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists() or output.suffix != ".png":
        parser.error("supply a fresh PNG path")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as work:
        render(output, Path(work), residency=args.residency)

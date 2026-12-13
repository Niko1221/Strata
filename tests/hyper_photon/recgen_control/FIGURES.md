# RecGen figures · Manim Community 0.19.0

## 図の再生成

実測をやり直さず、保存済みの 150 組のデータと決定論的な再帰から日英の図を出力する。
Python 3.12.10、Windows x64、Segoe UI と Noto Sans JP を使用した。フォントは再配布しない。
以下はこのディレクトリで、必要なパッケージをインストールした環境から実行する。
出力先には未使用の名前を指定する。図の検証だけなら最初のコマンドで足りる。

## Render the figures

Run in this directory. The first command needs only Python 3.12.
Use a fresh output folder and a new PDF name. The names below leave the
original evidence untouched. Both languages use Segoe UI for exponents.
Japanese labels use Noto Sans JP. Only Segoe UI is required for
`--language en`. PDF assembly expects both languages.

```sh
python -I -B verify_replication.py
python -m pip install -r requirements-figures.txt
python -I -B manim_figures.py --outdir rendered --width 3200
python -I -B figures_pdf.py rendered RecGen_Manim_JA_EN.pdf
```

- The first plot evaluates the archived transition. It records two entries
  at each refresh in [trace_K8.csv](figures/trace_K8.csv). The state at chunk
  32 is an intermediate boundary in the original 256-chunk trajectory.
- The second plot uses [period medians](replication/period_results.csv)
  and the replay count from the protocol. The axes are logarithmic.
- The third plot uses [paired differences](replication/paired_results.csv).
  It shows ranks 10 and 21 of 30 paired differences on a positive log scale.
  The two negative observations in the fourth row remain in the statistics.
  The intervals are pointwise. Only the five tests use Holm adjustment.

[The render record](figures/render.json) pins the Python and Manim versions,
the program and raw CSV digests and all six 3200 × 1800 PNG digests.
Two fresh runs on this machine produced byte-identical PNGs, trace CSV
and render record. Font versions, Pango and the graphics stack can change
image bytes across machines. Compare the numerical tables and trace first.
The figures describe a synthetic recurrence. They contain no model sessions.

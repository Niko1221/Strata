# 近似 RecGen の誤差と再エンコード周期

[English version](RecGenBounds_en.md)

[KV の伝達経路、mHC、ヌル境界と判定マージンの証明](CausalPaths_ja.md)

**最大 $K$ 回の近似更新で状態の誤差を $K\delta$ 以下に抑える十分条件** は、境界で KV キャッシュと隠れ状態を正確に復元し、厳密な更新が誤差を増幅せず、各回の残差が $\delta$ 以下に収まること。境界で誤差が $\eta$ まで残る場合の上界は $\eta+K\delta$ になる。

[PHOTON 原論文の付録 A.3](https://arxiv.org/html/2512.20687v2#A1.SS3) の定理 A.6 は、ボトルネックの再帰整合が厳密に成り立つ場合に、RecGen と HierGen の出力分布が一致することを示す。以下は近似時の状態誤差について追加で証明した条件付きの上界である。

[数式と仮定の詳細](PhotonRecGenNote.tex)と[参考文献](PhotonRecGenSources.bib)も参照。

## チャンクごとの残差

チャンク $g$ の開始時の状態を $x_g=(\mathrm{KV}_g,U_g)$、近似状態を $\hat x_g$ とする。**同じ近似状態** $\hat x_g$ から、デコーダーが復元したボトルネックと、生成したチャンク $c_g$ をエンコーダーに通した値を比較する。

$$
d_g=d_B\bigl(\mathrm{Dec}(\hat U_g),\mathrm{Enc}(c_g)\bigr),
\qquad \delta_g=B\,d_g .
$$

$B$ は同じ KV からチャンク要約と上位更新を行うとき、入力の差が状態の距離に伝わる倍率の上限である。生の差をそのまま使うには $B\le1$ などの根拠が要る。

状態の距離 $d$ は三角不等式を満たすとする。同じ乱数を使うサンプリングを含む HierGen の一歩 $F$ が $d(Fx,Fy)\le Ld(x,y)$ を満たすとする。近似状態から厳密な一歩を進めた $F(\hat x_g)$ を間に挟むと、$e_g=d(\hat x_g,x_g)$ について次式を得る。

$$
e_{g+1}\le\delta_g+L e_g .
$$

離散的な `sampleChunk` はトークンの選択境界で出力が跳び得る。同じ乱数を使っても、有限の $L$ が存在するかは別途確認が要る。局所的な評価を使う場合、両軌道と比較する遷移がすべて同じ有効領域に入っていることを確かめる。全変動距離や Wasserstein 距離で分布を比較するには、それに対応した別の定理が必要になる。

## 周期 $K$ の保証

$K$ は正の整数とする。境界 $s=qK$ で $e_s\le\eta$、$0\le L\le1$、各 $\delta_g\le\delta$ なら、更新直前を含む $0\le n\le K$ で

$$
e_{s+n}\le\eta+\sum_{i=0}^{n-1}\delta_{s+i}\le\eta+K\delta .
$$

境界で更新済みの状態を観測するときは $n=g\bmod K<K$。上の $n=K$ は次の復元の直前を指す。$L>1$ では重み付きの上界 $L^n\eta+\sum_{i=0}^{n-1}L^{n-1-i}\delta_{s+i}$ を使う。

最後のチャンクだけを再エンコードしても、過去の KV 誤差が残り得る。例えば厳密な更新が $F(x)=x$、近似更新が $x+\delta$ の場合、近似と厳密更新を交互に行うと、2 回ごとに $\delta$ が累積する。

先頭から再処理して完全復元する場合、全 $N$ チャンクのうち最後の生成後に更新しないなら、再処理する総量は $m=\lfloor(N-1)/K\rfloor$ として $K m(m+1)/2$ チャンクになる。これは処理量であり、遅延は入出力や並列化でも変わる。各 $K$ で復元を含む経過時間を $N$ で割った償却遅延を実測し、$\eta+K\delta$ と合わせてパレート比較する。遅延と誤差上界がともに他候補以下で、少なくとも片方が小さい候補を優先する。

## 事前に手順を定めた合成データの追試

2026年12月13日、Ryzen 5 4500、Windows x64、CPython 3.12.10 の単一スレッドで測定した。対象は 2 個の整数を更新する [256 チャンクの漸化式](recgen_control/README.md)。[事前計画](https://github.com/zapabob/Strata/blob/c7235be28fd9e35168084906e87120c18b6976bb/tests/hyper_photon/recgen_control/PROTOCOL.md)と[検査実装](https://github.com/zapabob/Strata/commit/b35c55964a85d4f02678ab7af160d51221c7d164)を固定し、探索時の計測を除外した。

隣り合う周期を各 30 組、順序を無作為に入れ替えて比較した。各組で「短い周期の時間 − 長い周期の時間」を取った。表の時間は先頭からの復元を含む 1 チャンク当たりのマイクロ秒。差の中央値は、各周期の中央値を引いた値とは一般に一致しない。

| 比較する $K$ | 長い周期が速い組 | 差の中央値（µs） | 中央値の95.72%信頼区間（µs） | Holm 補正後の $p$ |
|---|---:|---:|---:|---:|
| 1 → 2 | 30/30 | 11.255 | 10.071–12.339 | 9.31 × 10⁻⁹ |
| 2 → 4 | 30/30 | 5.922 | 5.381–6.439 | 9.31 × 10⁻⁹ |
| 4 → 8 | 30/30 | 2.787 | 2.517–3.055 | 9.31 × 10⁻⁹ |
| 8 → 16 | 28/30 | 1.321 | 1.243–1.537 | 8.68 × 10⁻⁷ |
| 16 → 32 | 30/30 | 0.663 | 0.622–0.725 | 9.31 × 10⁻⁹ |

5 比較とも差の中央値が正で、両側の正確符号検定の補正後 $p\le0.05$ を満たした。時間の中央値は $K=1$ の 23.232 µs から $K=32$ の 0.830 µs まで下がり、最大誤差は $1/256$ から $32/256$ に増えた。[周期別の集計](recgen_control/replication/period_results.csv)では 6 点すべてがパレート最適だった。

帰無仮説は、各組の 1 回目・2 回目の所要時間がどちらも周期の割り当てによらないこと。検定は各組の順序を独立かつ等確率で割り当て、直前の実行からの持ち越しがないことを仮定する。同時間の組は 0 件だった。区間は 30 個の差の第 10・21 順位で、独立同分布かつ連続な差を仮定した各比較の名目被覆率は 95.72%。5 比較の同時区間ではない。常駐サービスや温度、キャッシュの影響が残り得る。標本単位は実行の組であり、固定された各チャンクを独立な標本としていない。

### 図で見る復元と処理時間

![全履歴の復元では誤差がゼロに戻り、直近だけの復元では4回後に28/256が残る](recgen_control/figures/recgen_1_refresh_ja.png)

![6周期の最大誤差、追加処理量、時間の中央値](recgen_control/figures/recgen_2_pareto_ja.png)

![対応差の中央値と比較ごとの95.72%信頼区間、正の組数、Holm補正後のp値](recgen_control/figures/recgen_3_paired_ja.png)

[Manim による図の再生成](recgen_control/FIGURES.md)では生データを照合してから作図する。最初の図は周期 8 の先頭 32 チャンクを表示している。白抜きは復元直前、塗りつぶしは直後を示す。

### 反証条件と負の対照

完全復元前の誤差 $K/256$、復元後の誤差 0、再処理量のいずれかが 1 回でも予測と異なれば、この漸化式についての予測は失敗となる。[別の全列挙検査](recgen_control/check_bounds.py)では、非拡大写像 3 種と正負・ゼロの摂動を組み合わせ、境界誤差を含めた上界を有理数で検査した。仮定を満たす 28,431 軌道、85,293 更新で[反例は 0 件](recgen_control/replication/bounds.json)だった。

負の対照では、$L=2$ で誤差が $7/256$ となり、線形の $3/256$ を超えた。直近だけを復元すると、残った $1/256$ により 2 回後に $3/256$ となり、完全復元を仮定した $2/256$ を超えた。ともに仮定外の検出例で、正しい重み付き上界と境界誤差込みの上界は満たした。

### 再現手順

`tests/hyper_photon/recgen_control` で `python -I -B verify_replication.py` を実行すると、Python 3.12 で生データのハッシュ、復元境界の誤差、全列挙、集計表の一致を一括検査できる。個別に再解析するには次を実行する。出力先には未作成のディレクトリ名を使う。

```sh
python -I -B check_bounds.py
python -I -B paired_replay.py self-test
python -I -B paired_replay.py analyze replication/paired_raw.csv --outdir reanalysis
```

[生データ](recgen_control/replication/paired_raw.csv)から復元した[比較結果](recgen_control/replication/paired_results.csv)と周期別集計は保存版にバイト単位で一致した。SciPy 1.17.1 でも独立に照合した。再計測は別途 Python 3.12 で `python -I -B paired_replay.py collect --outdir fresh-run` を実行する。時間は環境によって変わる。

## 残差列を調べる

[監査ツール](../../tools/photon_recgen.py) は標準ライブラリだけで動く。次の例は仮の数値である。

```sh
python tools/photon_recgen.py --period 2 --epsilon 0.09 --eta 0.01 --gain 1 --sensitivity 2 0.01 0.02 0.01
```

末尾の数値は時間順の $d_g$。代わりに `--file distances.txt` で 1 行 1 個の値も読める。`--gain` は $L$、`--sensitivity` は $B$、`--epsilon` は許容誤差を表す。入力と同じ周期で各境界の誤差を $\eta$ に戻し、復元直前も含めて調べる。上界は非負の積と和を十進 80 桁で上向きに丸める。

- `trace_peak_bound` は入力列での最大の上界。例では 0.07 になる。
- `uniform_peak_bound` は全ステップで残差の上限を使った場合の上界。例では 0.09 になる。
- `allowed_period_under_cap` はこの仮定で許容できる周期。例では 2 になる。0 は該当なし、`unbounded` はこの漸化式による制約なしを表す。

残差の上限は既定で標本最大値を仮定する。別途根拠がある場合は `--residual-cap` で $d_g$ の上限を指定できる。標本の最大値を超える残差は将来も起こり得る。周期を変更すると軌道自体も変わるため、採用前にその周期で再測定する。

## 証明の前提と検証範囲

[自然数版](lean/PhotonRecGenPeano.lean) は Lean 4 の `Nat.zero`、`Nat.succ`、`Nat.rec` から加法、乗法、順序、残差和を定義する。共通の正の分母 $D$ を持つ非負有理数は、分子だけで同じ証明を使える。任意の非負量を整数単位に切り上げる場合も、$\lceil D(a+b)\rceil\le\lceil Da\rceil+\lceil Db\rceil$ によって加法的上界を維持できる。単位への変換は証明への入力時に行う。`window`、`stateBound`、`exactRefresh` の追加公理への依存が空であることを `#guard_msgs` と `#print axioms` で検査する。

[有理数版](lean/PhotonRecGenBounds.lean) は [既存の PhotonSystem](lean/PhotonMHC_PeanoArithmetic_ZeroAxiom_20261211.lean) と有理数 `PRat` を使う。`envelope_bound` が重み付き漸化式、`window_bound` が区間内、`hybrid_bound` と `exact_refresh_bound` が周期更新後の上界を扱う。有理数版の主要定理は命題外延性 `propext` と商型の `Quot.sound` に依存する。状態の距離の三角不等式、感度、更新の安定性、境界誤差、残差の上限は対応する定理に渡す仮定である。両版とも Lean 4.36.0 で検証した。

別の追試では、原稿 Revision 2.0 の `Hc/PhotonMHC_3136_ConstructiveFix.lean` に有理数版の import だけを切り替えた。Lean 4.36.0 の `#print axioms` で、原稿の 169 定理のうち A.6 を含む 9 件は追加公理なし、23 件は `propext` のみ、137 件は `propext` と `Quot.sound` に依存した。有理数版 9 件は両公理に依存し、独立の自然数版 13 件はすべて追加公理なしだった。これらは形式証明の検査結果で、実機の遅延やモデルが仮定を満たすことの証明には使えない。

## Qwen Sparse Attention との関係

[Qiu らの §2.1.2、図 3](https://arxiv.org/html/2608.30320v1#S2.SS1.SSS2) と [Qwen4 の公式説明](https://github.com/QwenLM/Qwen4/blob/a2d8b7b6ebc9500b13725877f2cefacae5e72e25/README.md) は、QSA が圧縮した索引を使って注意を向けるブロックを選ぶ仕組みの出典である。この選択から RecGen の上界の成立は導けない。Qwen4 での $B,L,\delta,\eta$ は未測定であり、状態の上界からトークン一致や PHOTON KV の選択精度も直接結論づけることはできない。

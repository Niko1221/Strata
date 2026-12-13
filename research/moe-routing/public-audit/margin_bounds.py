"""Audit published aggregate counts only. Uses no GPU or weights."""
from math import comb
from fractions import Fraction
from pathlib import Path

def exact(w,l):
    return min(Fraction(1),Fraction(2*sum(comb(w+l,i) for i in range(min(w,l)+1)),2**(w+l)))

def bounds(n,a,b):
    if not 0<n or not 0<=a<=n or not 0<=b<=n:
        raise ValueError("invalid counts")
    ps=[exact(b-c,a-c) for c in range(max(0,a+b-n),min(a,b)+1)]
    return min(ps),max(ps)

rows=[
    ("high W1","8",144,157,843,743,1029,847),
    ("high R7","8",139,157,811,743,984,847),
    ("high R7","16 補正なし",150,157,793,743,909,847),
    ("xhigh","8",142,161,1432,1172,1728,1311),
    ("xhigh","16 補正なし",155,161,1253,1172,1438,1311)
]

if __name__=="__main__":
    report="""# Qwen4 の MoE 補正を公開集計値からどこまで評価できるか

[SGLang #57122](https://github.com/sgl-project/sglang/issues/57122) の210問の集計を再計算した。各行の変更後は k=16 でトークンごとに補正を入れたもの。モデルは NVFP4、機材は RTX PRO 6000 96 GB。以下は Strata での実測値とは区別する。

|推論設定|対照 k|正答数の変化|全問の合計時間の減少率|平均出力トークン数の減少率|両側正確 McNemar 検定で取り得る p 値の範囲|
|---|---|---:|---:|---:|---:|
"""
    for name,k,a,b,s,t,u,v in rows:
        lo,hi=bounds(210,a,b)
        report+=f"|{name}|{k}|{a} → {b}|{1-t/s:.2%}|{1-v/u:.2%}|{float(lo):.6g} ～ {float(hi):.6g}|\n"
    report+="""
同じ210問に対し、対照と変更後の正答数を a, b とし、共通正答数 c を max(0,a+b−210) から min(a,b) の全整数で動かした。不一致の勝敗は b−c, a−c。各表で帰無確率を 1/2 とした二項分布の小さい側の裾確率を2倍して1で切った。範囲は集計値に矛盾しない表の端点であり、信頼区間ではない。個別結果の対応関係が不明なため、どの行も有意水準5%で結論を一意に決められない。項目間の独立性もこの集計では点検できない。時間も項目別の記録を欠くため、対応のある検定を実施できない。

同報告のバッチ1での1ステップは 9.752 ms から 10.280 ms に約5.4%増えた。出力が短くなると合計時間は減り得る。1ステップの計算が高速化したとは解釈できない。

[Watch Your Norms](https://aclanthology.org/2026.emnlp-main.2389/) の式を拡張方向に用いると、選んだ16個の routed expert の各係数は p_i / S_8 になる。S_8 は学習時の上位8個の確率の和で、共有 expert は対象外。k=16 の無補正群も比較に残し、個数変更と補正の寄与を分ける。

## 再計算

このフォルダーで `python -m unittest test_bounds` の後に `python margin_bounds.py` を実行する。標準ライブラリだけを使う。実装先の既存の議論は [Strata #9554](https://github.com/Niko1221/Strata/issues/9554)。
"""
    Path(__file__).with_name('REPORT-ja.md').write_text(report,encoding='utf-8',newline='\n')
    print('\n'.join(line for line in report.splitlines() if line.startswith('|')))

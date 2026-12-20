# Muse-Glimmer 30B の分割と実機試験

2026-12-20 の研究記録。配布判定は保留。目標の prefill 3,000 tok/s、decode 250 tok/s と品質維持は未達。

## 入力の整合性

[配布元の固定リビジョン](https://huggingface.co/joaoalvarenga/Muse-Glimmer-1.5-30B-GGUF-uncensored/tree/6f336a8c48a080c430df90e3987da1d4f4e41495) と初回の Dense の SHA-256 は一致した。後の読み取りでは次のように変化した。

| 対象 | SHA-256 |
|---|---|
| 初回 Dense | 24ae7b3e9eee2b13932d996ede469c20011618a8e29ca7e631757fc34ea0c3e7 |
| 再読 Dense | 594183f866374a40b7e2b6509d5c094e8a19c05f4e3aef99d2565c700834e208 |
| Q4_K の分割を戻した値 | cf14addeccbb278e21cf1ab006211f5db63abc77d8f24dc8059b0aac05b48704 |

両者に12バイトの差があった。該当位置で配布元と一致したのは Dense が11か所、変換版が1か所。Windows で C ドライブは Full Repair Needed と表示された。原因は未確定。両ファイルの利用と配布を保留し、正常な別媒体に取得した入力から再検証する。初回のハッシュを現物の保証に使わない。

## 変換とルーター

各層の19,968チャネルを256要素単位で20、20、19、19ブロックに分割し、後ろ2組には各1ブロックのゼロを足した。down の Q4_K スケール d と dmin を4倍し、4つの出力を各0.25で合成する。ファイルは15,990,857,600バイト。丸めや加算順序の影響は残る。

検証用コマンドは以下のとおり。出力には新しいファイル名を指定する。検証器はこの入力の連続したテンソル配置を前提にする。

```powershell
python tools/evolution/muse_q4_experts.py $dense $packed
python tools/evolution/verify_muse_q4.py $dense $packed --expected-sha256 24ae7b3e9eee2b13932d996ede469c20011618a8e29ca7e631757fc34ea0c3e7
```

各組にはすでに SwiGLU がある。計算前に実行する組を選ぶには、層入力から寄与を予測する小さなルーターが必要になる。寄与の上限を調べるため、全組を実行した後の出力ベクトルの内積を保存し、組み合わせを全探索した。正規化前の全組の和に対する相対 L2 誤差の中央値を示す。最初の2ステップ、52層、計104点。実際のルーターの精度やタスクの正答率は測っていない。

| 使用数 | 共通倍率 | 独立した非負の倍率 |
|---|---:|---:|
| 1 | 52.79% | 52.79% |
| 2 | 36.06% | 35.59% |
| 3 | 21.97% | 21.70% |
| 4 | 0% | 約0% |

STRATA_MUSE_EXPERT_PROBE=1 で起動し標準エラーを保存する。解析は python tools/evolution/muse_expert_probe.py run.log --independent で行う。診断では同期コピーが入る。速度測定時は環境変数を外す。学習済みのルーターがない現状では4組を維持する。

## RTX 3080 と RTX 5060 Ti

[QSAなしの記録](muse-dual-20261220.json) と同じく、0～19層と20～51層を分担し、隠れ状態をホスト経由で渡した。QSAありでは ctx 2112、VRAM予約1536 MiB、RAM予算12288 MiB。2トークン入力、8トークン出力、ウォームアップ後3回の中央値。decode は先頭を除く7トークンを計時した。

| QSAあり | prefill ms | decode tok/s | 2052入力の prefill tok/s |
|---|---:|---:|---:|
| Dense | 96.3 | 20.39 | 7.00 |
| Q4_K 4組 | 127.4 | 15.10 | 9.29 |

長い入力は1回だけで、位置2051で両GPUが513ページ中512を選択した。QSAは注意の参照先を絞る。FFNの4組はすべて動く。短い入力ではページの削減はない。計11要求に対して先頭の最大ロジットのIDは11件一致、全生成IDは78/82一致、プロンプト末尾のロジットの最大絶対差は1.35273。ウォームアップと反復を含む。変換版は全要求完了後に異常終了した。ビルド差、診断、並行I/O、重みの不一致があり、速度改善や出力差の原因は判定できない。

## CUDA の実測と設計上の制約

[ISO C++20](https://www.iso.org/standard/79358.html) と [CUDA 13.5 の言語対応](https://docs.nvidia.com/cuda/archive/13.5.0/cuda-programming-guide/05-appendices/cpp-language-support.html) に沿って nvcc 13.5.79、C++20、sm_86 と sm_120 を使用した。開発版は既存の CUDA ライブラリとリンクした。

[cuBLAS GemmEx](https://docs.nvidia.com/cuda/archive/13.5.0/cublas/index.html) で INT8、M=19968、K=6656、N=128/512/1024 を測定した。tools/evolution/muse_cuda_probe.cu で Tensor Op を指定したが命令カウンタは未確認。RTX 3080 は134.4/210.3/212.2 TOPS、5060 Ti は96.7/187.6/188.8 TOPS。Q4_K モデル全体の速度には換算できない。

[NVIDIA の行列積の解説](https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/) に基づく次の候補は、prefill で複数トークンをまとめて重みを再利用する GEMM。現行はトークン単位。INT8 化は品質を再検証する必要がある。

[実効帯域の計算](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html) による512 MiBのデバイス内コピーは読み書き合計で683.65、383.84 GB/s。単一系列で毎トークン約15.2 GB読む仮定なら250 tok/sには約3.8 TB/sが必要。コピーの値は理論上限ではなく、層分割では両カードの帯域を同時に使えない。全組を毎回使う構成でCPUやNVMeへ退避すると転送も必要になる。容量不足時の退避は小型テストのみで確認した。

## Julietta による第0層の再学習

[Julietta 0.2.0](https://pypi.org/project/julietta/0.2.0/) を隔離したディレクトリに pip で導入した。上記の配布元から第0層と埋め込みの必要範囲だけを別媒体に取得した。範囲と初回取得時のハッシュをスクリプトに固定した。全ファイルの検証は未完了。

各トークンを独立した長さ1の入力にし、先頭層の attention と SwiGLU を FP32 で計算した。4組の和を教師に、4番目を常に外した先頭15,104チャネルの down 射影 100,532,224 個を直接更新した。学習するルーターはまだない。RTX 3080 で AdamW、学習率0.0001、weight decay 0、バッチ256、48ステップ。ID 0～2047 を乱数シード42で分割した。表は正規化前の教師出力に対する全要素の相対 L2 誤差。

| 対象 | 更新前 | 更新後 |
|---|---:|---:|
| 学習 1,536件 | 48.79% | 13.41% |
| 保留 512件 | 51.20% | 15.12% |
| 別のID 2048～4095、RTX 5060 Ti で保存後再読 | 54.54% | 17.75% |

保存した FP32 射影の SHA-256 は 924ce11d0ca3167e2240df4fc1e5c326f648acc9b1999b3dbe63125aab4941ff。新しいディレクトリと出力名で再現できる。

```powershell
python -m pip install julietta==0.2.0 gguf numpy requests
python tools/evolution/muse_julietta_layer0.py pilot-data projection.npy --fetch
python tools/evolution/muse_julietta_layer0.py pilot-data projection.npy --check
```

層、入力、重みが異なるため、上の104点の選択実験とは直接比較できない。複数トークンでの評価、全層の再学習、Q4_K への再量子化、生成品質と速度の検証は残る。配布用 GGUF への書き戻しは行っていない。

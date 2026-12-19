# 引き継ぎ書：`ds4_to_qwen4_engram`（Strata Cross-Model Engram & Online Residual Memory Bridge）

作成日時: 2026-12-19 (JST)  
対象マシン: `@Taile4f666` (Windows 11 / NVIDIA GeForce RTX 5060 Ti 16 GB `sm_120`)  
対象リポジトリ: `https://github.com/zapabob/Strata`  
最新プッシュ済み `origin/main`: `6887df4577e82bad8ee0049e38df2e3fecfa959d`

---

## 1. プロジェクト概要と到達点

DeepSeek-V4.1-Flash-1214（`194.56 GiB` `Q8_0` Engram、384M rows/layer、6144-d/layer）を **Qwen4-35B-A3B** の Layer-1 PLE（`blk.1.ple_value.weight` / `blk.1.ple_key.weight`、2048-d）へ移植・接続する 3 層アーキテクチャを `tools/ds4_to_qwen4_engram/` 配下に実装し、検証済みの主要コンポーネントを `origin/main` へプッシュ済み。

### 3 層アーキテクチャ
1. **Layer 1 — Static Frontier Memory（蒸留・標準形式重み・CUDA 13.5 / NVMe キャッシュ）**
   - 閉形式 Ridge Warm-Start + Residual SwiGLU MLP 蒸留（`run_rtx5060ti_ridge_distill.py`）
   - 標準 **GGUF v3** / **Safetensors** 出力（`export_ridge_gguf_safetensors.py`）
   - Native **CUDA 13.5 (`sm_120`) + C++20** 融合 Q8_0 VRAM プール＋cuBLAS BF16 推論（`d4q4_vram_q8_kernel.cu`, `d4q4_gguf_reader.hpp`）
   - ゼロアロケーション C++20 NVMe CLOCK キャッシュ（`d4q4_nvme_cache.hpp`）
   - PyPI **`julietta 0.2.0`** による PyTorch 非依存 CUDA Safetensors 推論検証（`verify_julietta_safetensors.py`）
2. **Layer 2 — Online Residual-L1 KKT オーバーレイ＋バイナリ永続化**
   - ヘッダオンリー C++20 log-space Residual-L1 KKT 二分探索・信念状態管理（`ACTIVE` / `SUPERSEDED` / `CONTRADICTED` / `QUARANTINED`）・Ebbinghaus 減衰（`d4q4_online_residual.hpp`）
   - `D4OM` v1 バイナリスナップショット永続化（`d4q4_online_store.hpp`）
3. **Layer 3 — `hakua-memory` 矛盾調停 & Fail-Closed LLM-as-a-Judge ブリッジ**
   - `d4q4_online_residual.hpp` が出力する `engram_contradiction` JSONL を読み込み、ローカル OpenAI 互換 LLM エンドポイントで調停（失敗時は必ず `QUARANTINE` に倒す fail-closed 設計）し、`ebbinghaus.db` / `semantic.db` へ同期（`hakua_engram_judge_bridge.py`, `hakua_llm_judge.py`, `test_hakua_llm_judge.py`）

---

## 2. 使用ライブラリ・ツールチェーン一覧

### 2.1 Python 環境（`H:\Strata\.venv-cu135`）

| 区分 | ライブラリ / ランタイム | 確認済みバージョン・仕様 | 用途 |
| --- | --- | --- | --- |
| ランタイム | **Python** | `3.12.13` | 全 Python スクリプト実行基盤 |
| 深層学習 / GPU | **PyTorch (`torch`)** | `2.16.0+cu135` (`cuda=13.5`) | RTX 5060 Ti (`sm_120`) での閉形式 Ridge 計算・Residual SwiGLU MLP 蒸留・VRAM Q8_0 参照ベンチ |
| 軽量 CUDA 推論 | **Julietta (`julietta`)** | `0.2.0` (`cuda_built=True`)<br>PyPI: `https://pypi.org/project/julietta/`<br>GitHub: `https://github.com/zapabob/Julietta` | PyTorch 非依存の CUDA Safetensors 推論検証 (`verify_julietta_safetensors.py`) |
| 重みフォーマット | **safetensors** | 標準 Safetensors 形式 | `ds4_to_qwen4_ple_ridge.safetensors` の書き出し・読み込み |
| 標準ライブラリのみ（外部依存ゼロ） | `urllib.request`, `urllib.error`, `json`, `re`, `dataclasses`, `os`, `typing` | Python 3.12 標準 | `hakua_llm_judge.py`（OpenAI 互換エンドポイント通信・JSON 厳格バリデーション・fail-closed `QUARANTINE`） |
| 標準ライブラリのみ（外部依存ゼロ） | `sqlite3`, `json` 等 | Python 3.12 標準 | `hakua_engram_judge_bridge.py`（`ebbinghaus.db` / `semantic.db` の読み書き） |
| 標準ライブラリのみ（外部依存ゼロ） | `unittest` | Python 3.12 標準 | `test_hakua_llm_judge.py`（ユニットテスト 5 件） |

### 2.2 C++20 / CUDA 13.5 ネイティブ層

| 区分 | ツール / ライブラリ | 確認済みバージョン・仕様 | 用途 |
| --- | --- | --- | --- |
| CUDA コンパイラ | **NVIDIA CUDA Toolkit (`nvcc`)** | `v13.5` (`nvcc V13.5.37`)<br>`C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\bin\nvcc.exe`<br>Target: `-arch=sm_120` / `CMAKE_CUDA_ARCHITECTURES=120` | `d4q4_vram_q8_kernel.cu` のネイティブコンパイル |
| CUDA リンクライブラリ | **`CUDA::cublas`**, **`CUDA::cudart`** | CUDA 13.5 付属<br>DLL パス: `...\v13.5\bin;...\v13.5\bin\x64` | BF16 Tensor Core GEMM、VRAM プール管理・カーネル起動 |
| C++ 標準・コンパイラ | **C++20** (`MSVC` / `g++`) | MSVC: `/std:c++20 /W4 /O2 /EHsc /wd4819`<br>Linux 検証: `g++ -std=c++20 -O2 -Wall -Wextra -Werror` | 全ヘッダオンリーモジュールおよびテスト実行ファイル |
| ビルドシステム | **CMake** | `>= 3.24` (`CMakeLists.txt`) + `.bat` 群 | `test_d4q4_loader`, `test_d4q4_nvme_cache`, `test_d4q4_online_residual`, `test_d4q4_cuda135` のビルド |
| ゼロ依存 C++20 ヘッダ | C++ 標準ライブラリのみ<br>(`<cstdint>`, `<cstring>`, `<fstream>`, `<stdexcept>`, `<string>`, `<vector>` 等) | 外部ライブラリ依存なし | `d4q4_gguf_reader.hpp`（GGUF v3 リーダー）<br>`d4q4_nvme_cache.hpp`（NVMe CLOCK キャッシュ）<br>`d4q4_online_residual.hpp`（Online Residual-L1 KKT）<br>`d4q4_online_store.hpp`（`D4OM` v1 スナップショット） |

### 2.3 データストア・重みファイル・外部参照

- **`hakua-memory` SQLite DB**（`C:\Users\downl\.hakua-memory\`）
  - `ebbinghaus.db`: `memories`, `memory_relations`, `correction_rehearsals`, `memory_events`
  - `semantic.db`: `evaluations`, `memory_state_cache`
- **エクスポート済み標準重み**（9 tensors）
  - GGUF v3: `ds4_to_qwen4_ple_ridge.gguf`（`39,916,448 B`）
  - Safetensors: `ds4_to_qwen4_ple_ridge.safetensors`（`39,916,508 B`）
- **参照アルゴリズム**
  - `Engramer` ver.0.02（`https://github.com/Summer110622/Engramer`）— log-space Residual-L1 KKT 二分探索の設計着想元

---

## 3. プッシュ済みコミット履歴（`origin/main`）

| Commit SHA | 主な内容 |
| --- | --- |
| `a02e0f6e4` | RTX 5060 Ti Closed-Form Ridge Warm-Start + Residual SwiGLU MLP 蒸留、C++20 Online Residual-L1 KKT オーバーレイ (`d4q4_online_residual.hpp`) |
| `32f571a7a` | Native CUDA 13.5 (`sm_120`) + C++20 融合 Q8_0 VRAM プール & cuBLAS BF16 Ridge (`d4q4_vram_q8_kernel.cu`) |
| `f1ef07114` | 標準 GGUF v3 + Safetensors 出力、ゼロ依存 C++20 GGUF v3 リーダー (`d4q4_gguf_reader.hpp`)、PyPI `julietta 0.2.0` 検証、`hakua-memory` SQLite ブリッジ |
| `6887df457` | `README.md`, `CMakeLists.txt`, `d4q4_online_store.hpp`, `hakua_llm_judge.py`, `test_hakua_llm_judge.py`（5 ファイル / +549 行） |

---

## 4. 実測ベンチマーク要約（検証済み）

### 蒸留品質（18,038 train / 2,005 held-out val）
- **Closed-Form Ridge のみ**（0 backprop, $\lambda=10^4$, `1.15s`）: `kl_val=0.026998`, `mse_ple_val=0.046493`, `cos_ple_val=0.6123`, `cos_ple_key=0.9135`, `cos_emb=0.5282`
- **Ridge + 15-ep Residual SwiGLU MLP**（GGUF v3 / Safetensors）: `kl_val=0.024741`, `mse_ple_val=0.044944`, `cos_ple_val=0.6183`, `cos_ple_key=0.9160`, `cos_emb=0.5302`

### 実行性能
- **Native CUDA 13.5 (`sm_120`) + C++20（実 GGUF v3 重み）**: `B=64` で **`0.00094 ms/tok` (`1,063,980 tok/s`)**、`B=1` で **`0.07293 ms/tok` (`13,711 tok/s`)**、`dequant_max_rel_err=0.00386`
- **PyPI `julietta 0.2.0`（ゼロ PyTorch CUDA Safetensors）**: `B=64` で **`0.0583 ms/tok` (`17,144 tok/s`)**、`max_abs_err=1.86e-07`
- **C++20 NVMe CLOCK キャッシュ（64 MiB、実 194.56 GiB `shard3`）**: Warm **`15.085 ms/tok`**（Cold `173.011 ms/tok` 比 `11.5x`、100% ヒット）
- **C++20 Online Residual-L1 + `D4OM` 永続化**: 64 facts 更新 `5.911 ms`（`64/64` 再現）、検索 `19.6 ns`、1,000 エントリ保存 `0.451 ms` / 読込 `0.391 ms`（`78,822 B`）

---

## 5. 運用上の注意点（Gotchas）

1. **ローカル dirty リポジトリの保護**
   - `C:\Users\downl\Documents\ChatGPT\Strata` 本体の作業ツリーは dirty 状態のため直接コミット・checkout しないこと。
   - 必ず一時ディレクトリに detached `--no-checkout` worktree を作成し、`H:\Strata\tools\ds4_to_qwen4_engram\` から対象ファイルのみ配置して `git push origin HEAD:main` → worktree 削除の手順を踏む。
2. **`--no-checkout` worktree で `git status -s` を実行しない**
   - 作業ツリーが空のためリポジトリ全体のファイルが `D` 表示になり出力が膨大化する。確認には `git diff --cached --stat` や `git show --stat` を使うこと。
3. **Windows `unittest` の別ドライブ制約**
   - `C:` から `python -m unittest H:\...` を実行すると `ValueError: path is on mount 'H:', start on mount 'C:'` が発生する。`cwd=H:\Strata\tools\ds4_to_qwen4_engram` で実行すること。
4. **高負荷時（ベンチマーク稼働中）の `@Taile4f666` 操作**
   - GPU を使うコマンドは実行しないこと。また、負荷が高い時間帯は `start_process` や並列 MCP 呼び出しが 20 秒タイムアウトしやすい点に留意する。

---

## 6. 次のアクション候補

### CPU のみ（ベンチマーク稼働中でも実行可能）
- [ ] `d4q4_online_store.hpp` 用の C++20 ユニットテスト（`test_d4q4_online_store.cpp`）を追加し、`CMakeLists.txt` へ組み込み。
- [ ] `hakua_engram_judge_bridge.py` に `hakua_llm_judge.py` を統合（`--use-llm-judge` / モック LLM での往復テスト）。
- [ ] GitHub Actions（Linux CPU での C++20 ビルド＋Python `unittest`）の CI ワークフロー追加。

### GPU 空き待ち（ベンチマーク完了後）
- [ ] 実ローカル LLM エンドポイント（`STRATA_JUDGE_URL`）を用いた `hakua_llm_judge.py` ⇄ `ebbinghaus.db` / `semantic.db` E2E 調停テスト。
- [ ] `CMakeLists.txt` からの `test_d4q4_cuda135` 一括ビルド・実行確認。

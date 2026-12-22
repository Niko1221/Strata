# Hakua / Strata v0.13.4 / v0.13.4a 統一エンジンビルド・上書きインストール・All-in-One リリース実装ログ

- 日付: 2026-12-22
- 実装AI: Gemini (Antigravity)
- 対象ワークスペース: `C:\Strata\Dev\Strata`
- コミット / タグ: `6043358cb` (`main` → `origin/main` push 済、タグ `v0.13.4` / `v0.13.4a`)
- 公開リリース URL: `https://github.com/zapabob/Strata/releases/tag/v0.13.4a`

## 1. 概要

製品・Control・Desktop・Host・統一エンジンのバージョンを `0.13.4` へ統一し、全 8 言語 README をリライト。`STRATA_UNIFIED_FAMILIES=ON` + `STRATA_BUILD_DSV41=ON` + `STRATA_BUILD_GLIMMER=ON` + `STRATA_BUILD_MUSE_GLIMMER=ON` で統一 CUDA 13.5 エンジン一式（全 10 ファミリー + DSV4.1-1214）をビルドし、この PC へ上書きインストールした上で、GUI + CLI/Control + 統一/専用エンジン + CUDA 13.5 DLL 一式の All-in-One ZIP・Engine ZIP・`SHA256SUMS.txt` を生成して GitHub Release `v0.13.4a` として公開した。

## 2. ビルド・配置成果物

- **Desktop シェル**: `C:\Strata\Apps\Strata-app-0.13.1-stage97\strata-desktop.exe`
  - ProductVersion / FileVersion: `0.13.4`, Size: `7,747,584` bytes, SHA-256: `CFC222E50D794B0D16F1ABBE6316FAA07D3773F6DA5F7C7FE3DFB8FF3C5B673F`
- **Host UI / Server**: `C:\Strata\Apps\Strata-app-0.13.1-stage97\host\` (`0.13.4`, Vite 6.4.6 / 621 modules)
- **Control**: `C:\Strata\Apps\Strata-app-0.13.1-stage97\control\` (`strata 0.13.4`, Python 3.12.15 + `hakua-memory 0.5.1`)
- **統一/専用 CUDA 13.5 エンジン (`sm_86;sm_120`)**:
  - `strata.exe`: `strata 0.13.4` (`414,405,632` bytes), `--families`: `qwen4exp qwen35moe nemochonk muse-glimmer deepseek41 ncx ling32 hy4 inkling2 ergo`
  - `strata-dsv41.exe`: `strata-dsv41 0.13.4` (`76,390,400` bytes)
  - `strata-muse-glimmer.exe`: `strata-muse-glimmer 0.13.4` (`46,696,960` bytes)
  - `strata-glimmer.exe`: `strata-glimmer 0.13.4 (muse-glimmer)` (`53,947,392` bytes)
- **インストール済みエンジンコンポーネント**:
  - `C:\Users\downl\AppData\Local\Strata\components\engine\0.13.4-windows-x86_64-cuda-cuda13` (`1049.3 MiB`, 15 files, manifest SHA-256 `4a753e1e86074c81801014f6d73df2efea8560684c94d1696967573a2adb3b63`, `package_engine.py --verify ok`)
  - Control 解決確認: `ec.resolve(backend='cuda')` → `0.13.4` (`strata.exe`)

## 3. リリースアセット (`v0.13.4a`, Release ID `492943415`)

| ファイル | サイズ | SHA-256 | Asset ID |
| :--- | ---: | :--- | ---: |
| `Strata-All-in-One-v0.13.4-windows-x64-cuda135.zip` | 942.1 MiB | `3e7f2b8a5d37b55849d6a11512c43245cad6bb729a8460378ad1d01b5f6e729e` | `921952108` |
| `Strata-Engine-v0.13.4-windows-x64-cuda135.zip` | 723.4 MiB | `82c93cab54e36f9489f78446a23c29e5d874b5c8a5d1d355ea29b7745261532e` | `921956199` |
| `SHA256SUMS.txt` | 228 B | — | `921959903` |

## 4. 検証結果

- `bump_hakua_product_version.py --show --check`: **OK (`0.13.4`)**
- Host UI ビルド (`node scripts/build.mjs`): **PASS** (6.85s)
- Desktop Rust ビルド (`cargo build --release --features native-only`): **PASS** (45.96s)
- 統一 CUDA 13.5 エンジンビルド (`cmake --build ... -j 2`): **PASS** (17/17, exit 0)
- `package_engine.py --verify`: **PASS** (`ok (14 files)`)
- この PC の上書きインストール検証（Desktop / Host / Control / `ec.resolve(backend='cuda')` / `strata.exe --families` / ショートカット）: **ALL PASS**
- GitHub Release `v0.13.4a` 公開: **PASS** (`https://github.com/zapabob/Strata/releases/tag/v0.13.4a`)

## 5. 残留リスク

- `v0.13.4` タグは Immutable Release ルールによりアセット追加不可のため、アセット一式は `v0.13.4a`（同一コミット `6043358cb`）として Draft → 全アセットアップロード → 公開の手順で公開した。
- CUDA コンポーネントには `strata-vision.exe` を含めていない（テキスト推論専用）。画像入力を使う場合は別途 `strata-vision.exe` を同梱する。

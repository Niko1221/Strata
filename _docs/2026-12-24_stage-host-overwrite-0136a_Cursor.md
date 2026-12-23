# Stage Host 上書き @ 1d67d6cac

- 日付: 2026-12-24
- ソース: `C:\Strata\Dev\Strata\app\host`（`main` @ `1d67d6cac`）
- 先: `C:\Strata\Apps\Strata-app-0.13.1-stage97\host`

## 手順

```powershell
cd C:\Strata\Dev\Strata\app\host
npm run build
robocopy dist C:\Strata\Apps\Strata-app-0.13.1-stage97\host\dist /MIR
robocopy server C:\Strata\Apps\Strata-app-0.13.1-stage97\host\server /MIR /XD node_modules
Copy-Item package.json C:\Strata\Apps\Strata-app-0.13.1-stage97\host\package.json -Force
```

## 検証

- ステージ `host/package.json` → **0.13.6a**
- `python tools/check --only host-build`（リポ root）→ passed

## 未実施

- Tauri `strata-desktop.exe` 再リンク（ショートカット exe は旧ビルドのまま）
- `Strata-0.13.6a-windows-x64-setup.exe` 生成

## ユーザー操作

Strata デスクトップを再起動。About が旧表記の場合は exe 再ビルドが別途必要。
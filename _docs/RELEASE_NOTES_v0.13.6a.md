# Hakua Strata v0.13.6a

Playwright GUI regression gate on staged Host **0.13.6** (`C:\Strata\Apps\Strata-app-0.13.1-stage97`). Tag: **v0.13.6a** on `zapabob/Strata`.

## GUI E2E (2026-12-23)

- Host: `node server/index.mjs --dist dist` on `http://127.0.0.1:8791` (simulated inference).
- `app/host/scripts/pw-real-e2e.mjs` — routes `/#/chat`, `/#/models`, `/#/settings`, `/#/monitor`, `/#/serving` — **PAGE_ERRORS: 0**.
- `app/host/tests/browser/hakua-nav-regression.mjs` — **PASS** (mock `/api/native/downloads` so Downloads dock does not break on empty JSON).

## Vs v0.13.6

Same integration baseline as **v0.13.6**; **0.13.6a** bumps product/Control version strings and adds the Playwright regression script plus the hakua fixture fix.

## Install (this PC)

- Desktop shortcut stage: `C:\Strata\Apps\Strata-app-0.13.1-stage97` (rebuild Host from this tag for About → **0.13.6a**).
- Engine component: `%LOCALAPPDATA%\Strata\components\engine\0.13.6-windows-x86_64-cuda-cuda13`.

## Assets

Unsigned / `windows_qualified: false` — no published installer until signing gate passes (unchanged from v0.13.6 draft).
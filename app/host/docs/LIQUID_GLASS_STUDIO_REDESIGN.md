# Strata Liquid Glass & Enterprise Fluency Redesign Specification

**References studied:**
1. **Strata Host UI (`app/host/src/`)** — `kit/tokens.css`, `kit/components.css`, `app.css`, `annotation-fixes.css`, `liquid.css`, all screen & chat components, and live Playwright captures.
2. **Unsloth Studio (`unslothai/unsloth/tree/main/studio/frontend`)** — `index.css`, `shadcn-tailwind.css`, `components/ui/{button,card,dialog,dropdown-menu,copyable-error-chip,error-details}.tsx`, `components/assistant-ui/{reasoning,message-timing,tool-group}.tsx`, `features/chat/shared-composer.tsx`.
3. **Apple Liquid Glass Overview (`developer.apple.com/documentation/technologyoverviews/liquid-glass`)** — Layer separation (floating glass control layer over crisp content layer), concentric corner geometry, optical specular rims, adaptive translucency, and tactile capsule controls.

---

## 1. Critique of Current Strata Design

### 1.1 "Outline Soup" — Excessive Borders & Confused Control Roles
- **Every secondary button is an outlined wireframe box:** `.st-btn--secondary` currently paints a visible `1px solid var(--st-hairline-strong)` border over a near-flat fill, making toolbars (`Expert mode`, `Save snapshot`, `Cloudflare tunnel`, `Connect an app`, `Storage settings`, `Other local models…`) read as rows of competing rectangular/pill outlines.
- **Buttons and value pickers look identical:** In Unsloth Studio (`button.tsx`), **buttons are filled soft-wash capsules without borders** (`btn-fill`), whereas **borders are reserved for fields and value pickers** (`Select`, `input`, `FamilySwitch`, `VersionPicker`). In Strata today, both carry borders, destroying visual hierarchy.
- **Box-inside-a-box on Models:** `NativeModels.tsx` wraps a single `"Connect an API model"` button inside its own bordered `<section className="st-card">`, creating an empty card frame around one pill button.
- **Flat dark-mode primary buttons:** `[data-theme='dark'] .st-btn--primary` uses a flat 22% green mix with a flat green border, lacking the optical top rim, inner depth, and crisp typography (`600` weight) of Apple's `.glassProminent` buttons.

### 1.2 Corner Radii, Hairlines, Shadows & Native Scrollbar Artifacts
- **Harsh card & divider rules:** `--st-line` (`#dee5ee` light / `#2a3036` dark) at full strength around every `.st-card`, `.st-card__head`, `.summary-list` row, and `.st-table` creates heavy grid lines instead of serene surface separation.
- **Concentricity gaps:** `.st-composer` currently uses `20px` (`--st-r-lg`) around `36px` circular controls at `10px` padding (`18px + 10px = 28px`, or `24px` `--st-r-xl` at `6–8px` inset). Upgrading `.st-composer` and `.dialog-surface` to `24px` (`--st-r-xl`) squircles with `6–8px` control insets achieves true Apple/Unsloth concentric geometry (`outer = inner + inset`).
- **Windows native scrollbar arrows (`▲` / `▼`) in Chromium:** Setting global `scrollbar-color` / `scrollbar-width` in `app.css` and `liquid.css` causes Chromium on Windows to disable `::-webkit-scrollbar` styling and draw clunky OS scrollbars with `▲` and `▼` arrow buttons on `.nav__scroll` and `.main__body`. Scoping `scrollbar-width` to `@supports not selector(::-webkit-scrollbar)` and adding `*::-webkit-scrollbar-button { display: none; width: 0; height: 0; }` restores sleek 6px auto-receding pill thumbs, paired with a subtle top/bottom edge mask on `.nav__scroll`.

### 1.3 Chat Animations, Streaming Feel & Cluttered Information Hierarchy
- **Harsh 1980s block cursor:** `.caret` (`app.css:2578`) is a `7px × 15px` hard-blinking green rectangle (`steps(2, start)`). It feels mechanical rather than fluid.
- **Competing metadata & trace noise during streaming:** While an answer streams, up to five secondary elements compete with the prose:
  1. `<ReasoningBlock>` (`Thinking…` / `Thought for 12s`)
  2. `<details className="activity-history" open={m.streaming}>` (`Work log · N`) — forced open during streaming, pushing the answer downward as steps append!
  3. `<ActivityLine>` (`Ran 2 commands…`)
  4. `<StatusLine>` (`live-status` pulse + verb + elapsed + tokens)
  5. `<ChatTelemetry>` (`4 separate chips` below the composer)
- **Unsloth Studio's `--trace-fade` principle:** Thinking and tool trace rows sit at a softer contrast step (`--st-trace-ink`), stay compact/collapsed by default unless opened by the user, and use a subtle active state so **only the assistant's answer sits at full foreground contrast**.

### 1.4 Unnecessary & Premature Error / Warning Noise
- **Startup/reconnect banner flash:** `ConnectionBar` (`App.tsx`) renders `"Connecting to the local engine…"` on frame 1 whenever `connection === 'connecting'`, flashing a yellow warning bar during brief startup or sub-second reconnects.
- **Stacked duplicate toasts:** `pushToast` (`store.ts`) appends a new toast even when an identical `{ tone, title, body }` toast is already on screen.
- **Alarmist non-errors:** `Models.tsx` renders `<ErrorNotice message="Hardware has not been detected.">` (`role="alert"`, red danger styling) when hardware info has not arrived yet or in preview mode.
- **Undismissable & non-copyable inline errors:** Several `ErrorNotice` instances on `NativeModels`, `Serving`, and `Skills` cannot be dismissed in place, and technical details inside `<details className="error-detail">` lack a 1-click `Copy` chip (unlike Unsloth Studio's `CopyableErrorChip` / `ErrorDetails`).
- **Loud header notes:** `.tasks-note` in `Tasks` competes visually with the page title unless toned down into a quiet inline caption.

---

## 2. Target Design System ("Liquid Glass × Unsloth Studio")

### 2.1 Optical Layering & Material Rules
We strictly uphold Apple's #1 Liquid Glass rule (and `scripts/luminance.mjs` / `scripts/audit-ui.mjs`):
1. **Floating Control Layer (Glass):** Only `.nav`, `.main__head`, `.focusbar`, `.composer`, `.select__pop`, `.menu`, `.telepop`, `.st-toast--toned`, and modal scrims (`.scrim`, `.dialog-scrim`) carry `--st-material-{thin,regular,thick}` (`saturate(180%) blur(...)`). Never nest glass inside glass (`.composerwrap .slashmenu` and mobile `.app[data-nav-open='true'] > .nav` remain opaque).
2. **Content Layer (Crisp Ceramic/Slate Surfaces):** `.st-card`, `.st-tablewrap`, `.dialog-surface`, and `.modal` sit on clean `--st-surface` with whisper hairlines (`--st-card-edge`: `color-mix(in srgb, var(--st-ink) 7%, transparent)` in light, `color-mix(in srgb, var(--st-ink) 9%, transparent)` in dark) — zero heavy wireframe borders.
3. **Dark-Mode Luminance Ceiling:** Every surface `>= 4000px²` stays strictly `<= 0.15` relative luminance (`luminance.mjs`), and every text/focus pairing clears WCAG AA (`4.5:1` text, `3.0:1` focus rings in `contrast.mjs`).

### 2.2 Concentric Geometry & Corner Radii
- **24px (`--st-r-xl`):** `.st-composer`, `.dialog-surface`, `.modal`, `.setupmodal__surface` (with `corner-shape: superellipse(1.5)` where supported).
- **20px (`--st-r-lg`):** `.st-card`, `.st-tablewrap`, `.menu`, `.select__pop`, `.telepop`, `.slashmenu`, `.st-toast--toned`.
- **14px (`--st-r-md`):** `.st-code`, `.rz__body` container, `.fcard`, `.edited`, `.fsum`, multi-line pickers (`.version-trigger`, `.family-trigger`).
- **8px (`--st-r-sm`):** compact badges, checkboxes (`6px`/`8px`), code inline spans (`6px`).
- **Capsule (`--st-r-pill`):** All interactive single-line controls (`.st-btn`, `.st-input` single-line, `.st-tab`, `.navitem`, `.navsession`, `.slashmenu__item`, `.treerow`, `.composer-choice`, `.telemetry__chip`).

### 2.3 Button & Picker Hierarchy
- **`.st-btn--primary` (Liquid Prominent):**
  - Light: `--st-accent-surface` (`20%` emerald over `--st-surface`), `#086a4a` ink (`5.48:1` AA), `1px` `--st-accent-surface-edge`, `inset 0 1px 0 var(--st-specular)` top highlight, `var(--st-sh-card)` subtle lift, `font-weight: 600`.
  - Dark: `color-mix(in srgb, var(--st-accent) 24%, var(--st-surface))` (luminance ~`0.058`, well under `0.15`), `1px` luminous emerald rim (`color-mix(in srgb, var(--st-accent) 38%, transparent)`), `inset 0 1px 0 rgba(255,255,255,0.12)` top specular edge, `#4ade80` / `--st-accent-surface-ink` (`>6.3:1` AA).
  - Sidebar `.nav-new`: refined height (`38px`), balanced horizontal padding, sleek left-aligned or clean centered pill that harmonizes with sidebar items instead of looking like an oversized banner.
- **`.st-btn--secondary` (Unsloth `btn-fill` + Liquid Glass Wash):**
  - Soft translucent neutral fill (`color-mix(in srgb, var(--st-ink) 5.5%, var(--st-surface))` light; `color-mix(in srgb, var(--st-ink) 8.5%, var(--st-surface))` dark), subtle hairline (`color-mix(in srgb, var(--st-ink) 8%, transparent)`), `inset 0 1px 0 var(--st-specular)` top rim, lifting smoothly on hover (`8.5%` light / `13%` dark) and compressing on press (`scale(0.97)`).
- **`.st-btn--ghost` & `.st-btn--icon`:** Transparent at rest, translucent `--st-fill-hover` capsule wash on hover, zero border clutter.
- **`.st-btn--danger`:** Soft 10% danger wash (`color-mix(in srgb, var(--st-danger) 10%, var(--st-surface))`), subtle 20% danger hairline, `--st-danger-text` label.
- **Pickers (`Select .select__trigger`, `.family-trigger`, `.version-trigger`):** Distinct from buttons — clean `--st-surface` / `--st-surface-2` recessed/elevated field look with a crisp `1px solid var(--st-hairline-strong)` boundary and rotating chevron.

### 2.4 Fluid Chat Streaming, Animations & Simple Information Hierarchy
1. **Liquid Capsule Caret (`.caret`):** Replace the `7×15px` step-blinking block with a `2.5px × 1.05em` rounded pill (`border-radius: var(--st-r-pill)`) in `--st-accent` with a smooth sine-like `st-blink` (`var(--st-ease-in-out)`) fade (`opacity: 1` → `0.22`), plus refined `.typing` dots in `--st-accent` / `--st-ink-muted`.
2. **Streaming Prose Stability & Calm Entrance:** Assistant turns mount with a subtle `4px` decelerated entrance (`st-enter`), code blocks (`st-code`) carry a refined dark glass header bar, and user bubbles (`st-msg--user .st-bubble`) sit in a soft warm-neutral glass-tinted pill (`20px 20px 6px 20px`).
3. **Trace Hierarchy (`--st-trace-ink`):**
   - `activity-history` (`Work log · N` in `Chat.tsx`): **Closed by default** (remove `open={m.streaming}`) so background work steps never shove the streaming answer up and down! Users can click `Work log · N` anytime to inspect steps.
   - `ReasoningBlock` (`.rz`) & `ActivityLine` (`.act`): Rendered in quiet `--st-trace-ink` (`color-mix(in srgb, var(--st-ink-muted) 88%, var(--st-bg))`), brightening to `--st-ink` on hover or when `data-live` is active, with smooth `::details-content` height + opacity reveal and a clean `2px` accent-tinted left guide rail when open.
   - `StatusLine` (`.live-status`): Compact inline pill under the active reply with one gentle pulsing emerald dot, smooth `live-verb` slide-fade on verb transitions, and tabular elapsed/token figures.
4. **Whisper-Quiet Telemetry & Timing:**
   - `.telemetry` below the composer uses compact `24px` ghost pills (`gap: 4px`, muted `12px` tabular numbers, subtle dot separators) so all 4 chips (`tok/s`, `total tokens`, `% of context`, `CPU · GPU · VRAM · RAM`) remain 1-click accessible for their rich popovers without visually competing with the composer.
   - `.response-stats` in `.st-msg__meta` is styled as a clean tabular pill aligned right, quiet at rest (`opacity: 0.72`) and crisp on message hover.
   - `UsageDashboard` welcome starters gain Unsloth Studio-style `.first-chat-starter__icon` circular tinted icon discs.

### 2.5 Zero Unnecessary Error Messages
1. **`ConnectionBar` Grace Window (`App.tsx`):** Delay rendering the `connection === 'connecting'` state by `1800ms` so initial startup and fast reconnects are completely silent; `connection === 'offline'` still renders immediately. Preserve exact `.connbar`, `data-state={connection}`, `role="status"`, and `connbar__stopped` markup for test compatibility.
2. **Toast Deduplication (`store.ts`):** In `pushToast`, if a non-leaving toast with identical `tone`, `title`, and `body` already exists, refresh its auto-dismiss timer and return its `id` instead of stacking duplicates.
3. **Upgraded `ErrorNotice` (`ui.tsx`):** Add optional `onDismiss?: () => void` (renders a subtle `×` `IconBtn`) and add a compact `Copy` button inside `<details className="error-detail">` so users can copy technical diagnostics in one click and dismiss transient notices cleanly.
4. **Non-Error Hardware Pending State (`Models.tsx`):** Replace `<ErrorNotice message="Hardware has not been detected." .../>` when `!hardware` with a calm `<div className="status-notice" role="status">` using `<Icon name="info"/>` instead of a red danger alert.
5. **Models & Secondary Screen Cleanup (`NativeModels.tsx`, `Serving.tsx`, `Skills.tsx`):**
   - Remove the outer `<section className="st-card">` box around `"Connect an API model"` in `NativeModels.tsx`, turning it into a clean `.native-api-link` ghost action row under the `Model files` card (strictly after `</section>` so `tests/ui-r3.test.mjs` lines 71–77 remain 100% intact).
   - Clear `loadedError` whenever the user switches family or model version, and wire `onDismiss` onto transient `ErrorNotice` banners in `NativeModels.tsx`, `Serving.tsx`, and `Skills.tsx`.
   - Tone down `.tasks-note` in `liquid.css` so the `Tasks` header stays clean and uncluttered while keeping `Tasks.tsx` and `annotation-fixes.css` untouched for `tests/ui-r3.test.mjs`.

---

## 3. Parallel Neon Worker Execution Plan & File Ownership

To execute cleanly in parallel with zero merge conflicts, files are strictly partitioned across **4 Neon workers (`Model: "flash"`)**:

| Worker | Role | Exclusive File Ownership |
| --- | --- | --- |
| **Neon Worker 1** | Liquid Glass CSS, Concentric Radii, Buttons, Borders, Shadows, Scrollbars & Audit | `app/host/src/styles/liquid.css`, `app/host/scripts/audit-ui.mjs` |
| **Neon Worker 2** | Chat Streaming UX, Progressive Disclosure, Starter Icon Discs & Telemetry Polish | `app/host/src/screens/Chat.tsx`, `app/host/src/components/UsageDashboard.tsx`, `app/host/src/components/ReasoningBlock.tsx`, `app/host/src/components/StatusLine.tsx`, `app/host/src/components/TelemetryPopover.tsx` |
| **Neon Worker 3** | Calm Error Hygiene, Connection Grace, Toast Deduplication & ErrorNotice Copy/Dismiss | `app/host/src/app/App.tsx`, `app/host/src/components/ui.tsx`, `app/host/src/lib/store.ts`, `app/host/src/screens/Models.tsx` |
| **Neon Worker 4** | Enterprise Screen Fluency (Models, Serving, Skills) & Regression Test Suite | `app/host/src/components/NativeModels.tsx`, `app/host/src/screens/Serving.tsx`, `app/host/src/screens/Skills.tsx`, `app/host/tests/liquid-studio-overhaul.test.mjs` |

### Hard Invariants Every Worker Must Preserve
1. **No new untranslated `tr("...")` string literals** unless already present in `src/locales/*.json` (all 10 locales must pass `python scripts/fr_sync.py check` and `tests/locale-gaps.test.mjs`!). Reuse existing translated keys (`"Copy"`, `"Copied"`, `"Dismiss"`, `"Models"`, etc.) or structural/CSS improvements.
2. **Audit compliance (`npm run audit`):**
   - No raw hex/rgb colors in `liquid.css` (use `var(--st-*)` and `color-mix(...)` only).
   - No gradients on anything except `body` (`mask-image` is allowed for scroll fades).
   - No raw transition durations (`use var(--st-t-micro|control|local|surface|choreo)`), no layout property transitions (`width`, `height`, `margin`, `padding`, `top`, `left`), no unapproved `backdrop-filter` or `box-shadow` selectors unless registered in `audit-ui.mjs`.
3. **Probe compliance (`contrast.mjs`, `measure.mjs`, `luminance.mjs`):**
   - Light & Dark text >= `4.5:1`, focus rings >= `3.0:1`.
   - Dark surfaces `>= 4000px²` relative luminance `<= 0.15`; zero nested `backdrop-filter`.
   - Reading measure `45–75` chars/line across `10px`, `16px`, `22px`.
4. **Pinned Regex Test Contracts:**
   - `App.tsx`: Keep `<div className="connbar" data-state={connection} role="status">`, `offline && hostSeemsStopped(failedRetries) ? <p className="connbar__stopped" role="alert">`, and exact `bootstrap().finally(...)` retry line.
   - `Chat.tsx`: Keep `showNoModelHint({ streaming, canChat, hasText: !!draft.trim(), hasPhotos: photos.length > 0, bareSlash: draft.trim() === '/', isTimeSkip: timeSkipPrompt(draft) !== null })` and `'No model is loaded. Load one in Models to send this message.'` and `role="status"` on the same single source line; keep `<span className="caret"`.
   - `NativeModels.tsx`: Keep `<h2 className="h4">{tr("Model files")}</h2>...<div className="model-files__actions"><Btn...>{tr("Storage settings")}</Btn><Btn onClick={onOtherModels}...>{tr("Other local models\u2026")}</Btn></div></section>` untouched; place `.native-api-link` after `</section>` inside `<aside>` (and do NOT give that `<Btn>` class `other-models`).
   - `TelemetryPopover.tsx`: Keep `const hardware = useStore(s => s.hardware)`, `tr("CPU {0} · GPU {1} · VRAM {2} · RAM {3}"`, `title={tr("System load")}`, `label={tr("CPU load")}`, `label={tr("VRAM used")}`, `label={tr("System RAM")}`.

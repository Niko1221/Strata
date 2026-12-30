# Strata cards

Offline PNG card renderer for Strata benchmark results.

    strata-cards render --result samples/result.json --out out [--style standard|rank|both] [--seed NUMBER]

Renders 2400 × 1260 PNG cards in Strata's white style (`standard.png` and/or `rank.png`) and prints a single JSON line with the saved file paths. Makes zero network calls.

## Ranks

| Top writing speed | Rank |
|---|---|
| below 30 tok/s | Night Shift |
| 30+ | Agent Zero |
| 60+ | Redline |
| 120+ | Afterburner |
| 250+ | Sound Barrier |
| 500+ | Warp Drive |
| 1,000+ | Speed of Light |

## Third-party notices

See `licenses/` for third-party MIT and model icon trademark notices.

# Notes on this run

## Redaction

Local drive paths in `engine.log` were replaced with `<home>`, `<models>` and `<packs>`. The `engine_log` artifact hash in `results.json` was recomputed after redaction, as required by `BENCHMARK_PROTOCOL.md`. All other artifact bytes are unchanged.

`engine.log`: original SHA-256 `fcb065099b81d315af76798d7ad57de05d16b394e979f4ed1c543aee26cdd123`; final sanitized SHA-256 `66f721f8dfa9498ae5fdb58313806a4269847a9749a29774b02fbfc74cafff77`.

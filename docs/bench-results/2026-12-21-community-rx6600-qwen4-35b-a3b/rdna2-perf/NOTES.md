# Compact evidence and redaction notes

The complete per-run directory package is retained locally by the author. This PR uses the compact schema recorded in `campaign.json` under `packaging`.
`responses.jsonl`, `metrics.jsonl`, and `traces.jsonl` preserve the exact UTF-8 text of each original file in `raw`; encoding that string as UTF-8 reproduces the original bytes and SHA-256.
`engine-logs.jsonl` preserves sanitized log text in `sanitized_text`. `raw_sha256` identifies the original private-path log; `sanitized_sha256` identifies the published text. Private user, model, and pack roots were replaced with `<user-profile>`, `<models>`, and `<packs>`.
`payload-template.json` is the exact shared request and is marked binary in `.gitattributes`. JSONL files use LF record separators; CRLF inside evidence strings is escaped by JSON and is not changed by Git.
`trace_started_unix` and the JSONL `started_unix` preserve the original poller start so copying does not change trace-window validation. Output objects in `campaign.json` are checked against the raw SSE by `analyze.py`.
The earlier mmap pilot was excluded and is not part of this package.

| Run | Raw engine log SHA-256 | Sanitized engine log SHA-256 |
|---|---|---|
| block1-control-1 | `c822ceb4a4fbfc8ff52853317d764c3a8882e71c51b5168d65133d1dc544e45e` | `6d83b5c6e52cae87fec79527a85c19e1f7bf68e0d3fa282a8be3ffa428f0ce6b` |
| block1-test-1 | `2e20b1c7d08b90393cb9f5874218e14ad5f48559d73da692511bcb85c63ffa72` | `e74ad9c6a7dcad4e6b2e7125e51971ef922aaa7c521bc75d253c941e5de803ff` |
| block1-test-2 | `e09ce9022249eb41bb68cbca77e0eb4b2c3605ff78e449a3a0be7344f0d02c2a` | `0f08eb71937d8e418a8c997066caa521b5b438d85884053aa2d09bc65c0adc77` |
| block1-control-2 | `b866024268c7bec0b342e3bc8906d31dfa4a87242a3ab39aa06bb6c930addca1` | `8fc23d341bf2e85d893aeb57f47d9adf4008acf7ebe9b401db3653204f91cb18` |
| block2-control-1 | `5645da699bf948c20d24ec98e1c73cea35ab0bde0ce25b9b0fd52a0931f2a00f` | `b977646cd74922ac689ec63eb002e55ccfd705c11f7919d398539436f5870698` |
| block2-test-1 | `39b85822121e0ae94bf0ab1fe6dd059cebd00c93268ccec9f499be4e4c23b120` | `2de94d0e2794bb3669789b441228701d9043208e6f8f4b4b4f7cdd97471933da` |
| block2-test-2 | `001276f43efdaccb8b38519199432deb732c38aefe436b6c1a89ca745d429a20` | `0df11a48f95052fd6c4c3f24f887e6499e02ce29756ecb0cbc711277116092f9` |
| block2-control-2 | `5e29eea62f4f7ed6952142eb5e8e9f9dee884a1596e0d03c2eee1ef67b3e797d` | `55df9c2790e2dd382c54a2e9112336c8544257a3cff8383f356e12b32b2b40a3` |

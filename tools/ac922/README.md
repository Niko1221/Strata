# AC922 / DeepSeek-V4.1-Flash helpers

See [`AC922_DEEPSEEK41.md`](../../docs/AC922_DEEPSEEK41.md) for the model, tested
configuration, build notes and measured settings.

`run_ds41_strata.sh` is the launcher used for the final 6-GPU setup. It validates
the config and binary hash, starts the HTTP server, reports status and exposes a
small smoke test.

The default paths and the expected binary MD5 describe our machine. Set
`DS41_SRC`, `DS41_BIN`, `DS41_CONFIG`, `STRATA_PYTHON`, `PORT` and `BIND_HOST` for
your installation. After rebuilding, set `EXPECTED_BIN_MD5` to the new binary hash
or `ALLOW_BIN_MISMATCH=1`.

The script starts the server with `--no-api-key`; bind it to localhost or firewall
the port if other users share the network.

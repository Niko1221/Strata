# Operator notes (not runner evidence)

These notes were written when preparing the pull request. They are **not** part of `results.json` and do not change the run status.

## Why the run is nonconforming

`strata bench run` recorded:

- `run.status`: `nonconforming`
- `extensions.status_reasons`: the Strata commit is unknown (not a git checkout and no COMMIT file)
- `software.strata_commit` / `software.runner_commit`: null
- `extensions.started_engine`: false (attached with `--url`)
- `configuration.track`: `custom`
- `hardware.background_workloads`: Desktop and speech services running

Do not rewrite those fields to look conforming.

## Local engine package observed on this host

After the run, the host had a Windows CUDA 13 engine component at the usual Strata components location (path redacted here). Matching fields:

| Field | Value |
| --- | --- |
| Package folder name | `0.1.70-windows-x86_64-cuda-cuda13` |
| Reported engine version (in `results.json`) | `0.1.70` |
| `BUILD.json` `version` | `0.1.70` |
| `BUILD.json` `commit` (short, package metadata) | `ebda56cbaa19` |
| `BUILD.json` `cuda` | `13.0` |
| `engine-component.json` `build_id` | `ebda56cbaa19+cuda13.0` |
| `strata.exe` SHA-256 (from `engine-component.json`) | `14be4058eabdffdc9f3ef3b088784a1d239ca9fe5208bc4c5646cff3e4dff2e5` |

Checks performed while preparing this report:

- The short string `ebda56cbaa19` does **not** resolve to a full git object in the local Strata checkout.
- A public GitHub commit search for that prefix returned no hits.
- Therefore it is **not** claimed as `software.strata_commit`.

Because the benchmark did not start the engine, there is no `engine.log` artifact tying the listening process on loopback port 18500 to that exact `strata.exe` hash. The only engine identity in the runner evidence is version `0.1.70` from the server.

## Related failed attempt

Run `20261130T211413Z-d7f6ff55` on the same day failed at `performance-prompt-16k-r1` with `connection_ConnectionResetError`. Its folder is published beside this one.

# Single-request stream driver

`stream_driver.run_trial` starts one child, waits for `READY`, sends an unmeasured warm-up `GEN` and one measured `GEN`, then sends `QUIT` and waits for exit. There is no listener or persistent process. The tests use the bundled [Python fixture](fixture_engine.py) and require no model, GPU or service.

## Use from the assessment directory

Native GEN can send `RESUME 0` before prefill and `REUSED 0` after
prefill. The driver accepts both zero reports and rejects malformed
or nonzero reports at either step. It also checks the DONE reuse count.

The caller provides the preassigned trial, verified engine and model hashes, a mapping from task IDs to prompt token lists, a fixed warm-up list and a callable that decodes visible token IDs to text. The caller controls resource limits, experiment order and log persistence.

```python
from driver.stream_driver import run_trial

row = run_trial(
    trial,
    plan_sha256=plan["plan_sha256"],
    engine_sha256=verified_engine_sha256,
    gguf_sha256=verified_gguf_sha256,
    exe=exe,
    args=args,
    env=env,
    cwd=cwd,
    token_ids=token_ids,
    warmup_ids=warmup_ids,
    decode=tokenizer.decode,
    max_new=max_new,
    timeout_ns=plan["spec"]["timeout_ns"],
    ready_timeout_s=120,
    warmup_tokens=2,
    quit_timeout_s=5,
)
```

- Pass a direct binary path. The driver prepends `--serve` to the common arguments and merges `env` into the child environment. Omit serving, temperature, seed and batching flags. Check the engine's greedy defaults independently. The driver sends plain `GEN` requests without temperature or seed. Use an executable prefix sequence only for the Python test fixture.
- Render the Qwen4 prompt with thinking disabled and a generation suffix ending in `<think></think>` before tokenization. Choose warm-up IDs with a different first token. Only EOS IDs 248044 and 248046 are stripped before decoding. Hidden reasoning, tool invocations or other content boundaries require a separate parser.
- READY, each request and QUIT have separate deadlines. The request budget includes blocked pipe writes and all progress messages. Process creation, external tokenization and the caller's decoder are outside these deadlines. On a protocol failure or deadline, cleanup targets only the directly launched child. Avoid wrappers that spawn descendants. Standard error is discarded.
- Both requests require zero draft acceptance, zero draft offers and zero reuse. `RESUME` is also checked. A `stop` finish must have a terminal EOS. The measured `length` finish yields `truncated`. Retain every result, including rows with `error` or `timeout`, without retrying. Invalid configuration may raise before launch.

## Timing boundaries

`wall_ns` runs from immediately before writing the measured GEN through reading its DONE line. It excludes warm-up, model load, QUIT and text decoding. `decode_ns` is the decimal conversion of DONE's `decode_ms`. Its precision is limited by the source field.

`produced_toks` contains the actual streamed IDs. Their count must match the generated count in DONE. `generated_tokens` and `decode_steps` include the terminal EOS. `visible_tokens` excludes it. The row records `step_basis = emitted_tokens_including_eos`. This yields an apparent time per emitted token. It cannot determine the number or duration of hardware iterations.

Run `python -B -S -X utf8 -m unittest discover -v` from the parent assessment directory to exercise protocol errors, blocked writes, deadlines, child cleanup and direct consumption by the [offline evaluator](../README.md).

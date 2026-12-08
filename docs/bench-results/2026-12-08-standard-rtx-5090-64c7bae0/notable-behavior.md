# Notable behavior (engine 0.1.77, RTX 5090, sm_120)

Sanity checks **I2** and **R4** failed the strict-JSON assertion: with `enable_thinking: true`
and temperature 1.0 the model returned prose around the JSON value. tool_call passed 4/4.
Excerpts from `outputs.jsonl` (`final_answer`, first 300 chars), reported as measured —
nothing re-run (BENCHMARK_PROTOCOL.md).

## sanity-I2
- error field: None
- task (truncated): 
- final_answer (first 300 chars):

    ```json
    [-4, 1, 2, 9]
    ```

## sanity-R4
- error field: None
- task (truncated): 
- final_answer (first 300 chars):

    ```json
    {
      "north": "N-124",
      "south": "S-875"
    }
    ```

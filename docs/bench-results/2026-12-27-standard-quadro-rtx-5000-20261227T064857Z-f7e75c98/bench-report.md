Strata standard benchmark (strata-qwen38-thinking-v1-draft.1)
Status: complete. 21 of 21 required requests finished, 0 failed, 0 skipped. Time after the model loaded: 2 min 29 s.
Machine: Quadro RTX 5000; Intel(R) Core(TM) i7-10750H CPU @ 2.60GHz; 62 GB RAM; Fedora Linux 45 (KDE Plasma Desktop Edition) 7.3.9-300.fc45.x86_64.
Model: qwen4-35b-a3b-ud-iq4-xs, UD-IQ4, context 524288; engine 0.1.94; track custom.

Speed (median, min-max, n; the engine's own prompt and decode timings, the client's first-token time):
  Case        Prompt tok/s                Decode tok/s          TTFT s                   Total s               Capped
  short       n/a                         85.5 (83.0-86.2) n=3  0.46 (0.37-0.51) n=3     6.5 (6.4-6.5) n=3     3/3
  prompt-4k   1395.6 (1377.0-1441.6) n=3  80.7 (77.4-84.9) n=3  2.94 (2.86-2.97) n=3     9.3 (8.9-9.5) n=3     3/3
  prompt-16k  1445.0 (1441.0-1474.1) n=3  76.8 (72.5-77.6) n=3  11.36 (11.13-11.38) n=3  18.0 (18.0-18.2) n=3  3/3
  short is a prompt of about 80 tokens: its prompt rate is dominated by the fixed cost of a request, so it is not shown; read prompt speed from prompt-4k and prompt-16k.
  Capped = requests that reached the 512-token cap, reasoning and answer together. A capped request's total time is the time to the cap, not to an answer, and it has no first-answer time when it was still reasoning.

Sanity checks: 10 of 12 passed (instruction 3/4, retrieval 3/4, tool calls 4/4).
  Not passed: I2: the answer is not one strict JSON value (Expecting value: line 1 column 1 (char 0)); R4: the answer is not one strict JSON value (Expecting value: line 1 column 1 (char 0))

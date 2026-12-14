# DOC_IMPL IMG-FRAMES

- math: кадр f = тот же prompt/cond, seed = seed+f; меняется только шум, поэтому open/encode делятся на N.
- code_map: engine/src/image/qi21_image_main.cpp (--frames, цикл steps/decode/png), terminal/tools/image/animate.py (series()).
- argumentation: open+encode ~3 с на кадр (TE8+DiT); на 6 кадрах это ~18 с из 66; серия сокращает до 45 с.
- algorithm_diagram: algorithm-flow.mmd

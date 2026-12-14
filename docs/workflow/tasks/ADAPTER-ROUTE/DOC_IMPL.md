# DOC_IMPL ADAPTER-ROUTE — Stage B

- math: алгоритмы route selection не изменены; вынесены только env parsing, fused mask, trace flag, fallback policy после готового `bool supported` и mode naming.
- code_map: новый `engine/src/qwen35/q36_route_adapter.cuh`; `q36_engine.cu` подключает header, оставляет alias `RouteMode`, поля и support checks, вызывает adapter functions.
- algorithm_argumentation: selector env читается один раз в core и передаётся в `requested_mode_from_env(const char*)`; mask и trace читаются в прежних точках; support block и `Engine::layer` не изменены.
- algorithm_diagram: algorithm-flow.mmd
- verification: N `CODE_APPROVED_STAGE_B`; verifier 17/17; CUDA build rc=0; CTest 5/5; fast 32k exact parity; full 160k/200k exact parity без severe regression.

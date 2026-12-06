# TASK_IDEA DIVERGENCE-TRACE — #68

- goal: добавить opt-in `--trace-divergence` и воспроизводимый wrapper для одного AB-pair default/fused на одном prompt/SHA; выдавать canonical `input/himage/routed/shared/out` по каждому layer и останавливать candidate на первом mismatch.
- idea_algorithm: CLI flag включает существующий divergence trace независимо от env; trace emitter выдаёт machine-readable JSONL с layer/stage/metadata/hash; wrapper сначала снимает baseline default, затем запускает candidate fused, сравнивает records по порядку и завершает candidate при первом расхождении. Результат — полный JSON/raw bundle.
- idea_diagram: idea-flow.mmd
- constraints: default-off; без shadow-mode и без влияния на обычный runtime; graph остаётся disabled только при включённом trace; не менять kernels/math/route selection/ownership/KV/lifecycle; сохранить существующие env trace semantics; wrapper использует штатный `serve.server --config`, не прямой exe `--serve`.
- expected_effect: точная локализация будущих numerical/route расхождений без повторного ручного разбора логов.
- evidence: main `ffac21ce7a61a9df02cc91687620c19d3b9936c6`; существующие hooks `q36_engine.cu:93-115`, `:1785-1790`, `:3122-3429`, `:3530-3544`, `:5541-5543`; #63 canonical trace evidence в `glm/2026-11-29_session/adapter-extraction`.
- base_sha: `ffac21ce7a61a9df02cc91687620c19d3b9936c6`
- branch: `task/DIVERGENCE-TRACE`

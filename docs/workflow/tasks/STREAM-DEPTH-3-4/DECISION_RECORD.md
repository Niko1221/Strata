# DECISION_RECORD

- decision: `ARCHIVED` / `no_change` / `regress`.
- reason: auto-depth=3/4 не даёт требуемого end-to-end улучшения и нарушает exact parity на 160k/200k. Depth=4 также нарушает fast parity. Controlled probes с фиксированными слотами подтверждают, что ring исправен; причина в placement confound.
- evidence:
  - `glm/2026-11-30_session/stream-depth/acceptance-fast-depth-dirs/summary.json`;
  - `glm/2026-11-30_session/stream-depth/full-depth3/summary.json` SHA `c4f53062dcb8237633f46d20c2d420c15271e9e5778cc4e1594e038bcca5fb8c`;
  - `glm/2026-11-30_session/stream-depth/full-depth3-200k/summary.json` SHA `1d3561bd88f70274dc45b74f4fb08ad15bc16f3e22e0d05db47c21a67244face`;
  - `glm/2026-11-30_session/stream-depth/fixed-slots-13-probe-3/summary.json` SHA `d5dc31286b1737c702edb3a672e261bb633c884f3b73da6e4e015db1c4b280dd`;
  - `glm/2026-11-30_session/stream-depth/fixed-slots-8-160k-probe/summary.json` SHA `1aaa9125d3869040136992222a681b60ec211b7d7fdf092af424d2b909a13b04`.
- feedback: не мержить в main. Task-ветка сохраняется как checkpoint; production-код main не изменяется. Повторная попытка потребует отдельного дизайна, сохраняющего placement/answer parity.

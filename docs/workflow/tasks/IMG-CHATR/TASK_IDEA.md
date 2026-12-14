# TASK_IDEA IMG-CHATR

- goal: ChatR Qwen-Image-2.1 Uncensored (base, step 90000) **BF16 14.23 ГБ** на 8 ГиБ карте: веса
  стримятся блоками (как DIT-STREAM), 35 шагов, CFG 5.0 (по карточке), динамические сигмы.
- idea_algorithm: CFG = два прохода DiT на шаг (uncond "" + cond) с **двумя prefix-кэшами**
  (pk/pv ×2, ключи на слот); velocity = uncond + cfg·(cond−uncond). negative — пустой промпт.
- idea_diagram: idea-flow.mmd
- constraints: BF16 не резидентен (14.2 > 8); стриминг обязателен; CFG удваивает проходы
  (70 DiT на картинку; PCIe ≈14.2 ГБ × 70 ≈ 1 ТБ — минуты на 512²); euler (карточка: er_sde — допущение).
- expected_effect: BF16-качество uncensored на 8 ГиБ; скорость — минуты на 512² (замер).
- base_sha: `8733269f1`
- branch: `task/IMG-CHATR`

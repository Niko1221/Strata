# TASK_IDEA IMG-SLOTS

- goal: слоты streamed DiT и глубина префетча — перебор (2/3/4/6 × ahead 2/3) на Viggle Q8 и Sakura Q8;
  на PCIe-связанных прогонах больше слотов должно убрать простои копий.
- constraints: driver <= 8 ГиБ; результат бит-в-бит.
- expected: >=5 % на целевом окне либо оставить 4/i+2.
- base_sha: ae91c3841; branch: task/IMG-SLOTS

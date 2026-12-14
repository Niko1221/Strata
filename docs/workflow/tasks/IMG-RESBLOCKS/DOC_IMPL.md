# DOC_IMPL IMG-RESBLOCKS

- math: трафик шага = (n_layer - rb)/n_layer от прежнего; память: +rb*slot_bytes к resident и минус
  слоты из бюджета (room = 6 ГиБ - resident).
- code_map: engine/src/image/dit/qi21_dit_stream.cu (res_blocks, block(), issue/wait/done, open-copy).
- argumentation: rb=12 (2.8 ГБ) экономит 37 % трафика; выигрыш виден на сериях (open один раз),
  на одиночной картинке total -3 % из-за загрузки блоков при open.
- algorithm_diagram: algorithm-flow.mmd

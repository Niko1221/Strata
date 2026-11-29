# Windows model preparation in 0.8.12

The model preview failed with `name 'ready_dir' is not defined` when neither a custom source nor a GGUF in the model folder satisfied the first part of the disk check. The failure occurred before any model download or GPU load. The installer now derives the ready-made pack directory from the catalogue entry before inspecting the filesystem.

The packaged Host also reads the original custom source from its saved configuration. The Models screen sends that same file or folder, along with the saved display name, during preview and preparation. This keeps a change of context on the same custom model.

Regression coverage includes empty catalogue directories, a ready-made pack on disk, packaged Host metadata, and the custom-model UI requests at 128K, 256K, 512K and 1M. The control preview is side-effect free. GPU and full-length prompt measurements require real requests.

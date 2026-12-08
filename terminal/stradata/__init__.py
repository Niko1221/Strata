"""Stradata: one command that finds your models, plans how to run them on your graphics cards, and serves them.

`stradata ui` opens the in-terminal app.  It scans a models folder (one sub-folder per model), pairs every model file with
its companions by what is inside them (a Qwen4 `.strata` pack with its PLE table, a picture reader, the draft layer, the
tokenizer), reads the chat template and the sampling settings the model ships with, plans the start for the cards it
finds, and serves an OpenAI / LM Studio compatible endpoint at http://<this machine>:8080/v1 through Strata's own server
(serve/server.py) and engines.  Nothing here replaces the `strata` command: both use the same engines and files.

The modules are small and each does one thing:

    paths       where settings, logs, run configs and prepared tokenizers live
    settings    the persistent settings (global defaults and per-model overrides)
    themes      the colour themes of the in-terminal app (built-in and saved by the user)
    gguf        a complete GGUF header reader (every metadata key, the tensor list)
    strata_file the header and manifest of a .strata file
    discovery   the models folder: files classified by content and grouped into model sets
    hardware    graphics cards, processor and memory, and their live use
    planner     the start of one model on this machine: engine, cards, memory, flags
    engine      the engine program: found, checked, installed from Strata's signed feed
    tokenizer   the tokenizer folder the server reads, made from the model's own files
    fetch       downloads of missing companion files
    runconfig   the plan written as Strata's run config (the file serve/server.py reads)
    supervisor  the server process: started, watched, stopped
    client      the running server's state over HTTP
    tui         the in-terminal app
"""

__version__ = "1.0.0"
APP = "stradata"
TITLE = "Stradata"

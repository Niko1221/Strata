# Real-model benchmarks for the GLM-5.4 engine (glm-loop oracle):
#   1. pi-gt-3.05   : prove pi > 3.05 WITHOUT assuming pi = 3.14159 (reasoning)
#   2. pelican      : the "pelican riding a bicycle" test (SVG, structured output)
#   3. pagoda       : draw a pagoda in SVG (structured output)
# Pipeline: glm4 tokenizer (strata_tokenizer) -> strata-universal (real 185GB model,
# 2 GPUs, greedy) -> detokenize. Each benchmark runs the engine as a subprocess.
import subprocess, sys, pathlib
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "terminal" / "tools"))
import strata_tokenizer as ST

ENGINE = str(ROOT / "build" / "cuda135" / "universal_gguf" / "strata-universal.exe")
MODEL = r"C:\Users\downl\models\glm54-uncensored-iq1m\GLM-5.4-Uncensored-GSQ-RCO-IQ1_M-00001-of-00005.gguf"
OUT = pathlib.Path(r"C:\Users\downl\strata-tools\benchmarks")
OUT.mkdir(exist_ok=True)

BENCH = {
    "pi-gt-3.05": (
        "Prove that pi > 3.05. You may NOT use the value 3.14159 or any memorized decimal "
        "expansion of pi, and you may not assume the value of pi. Give a rigorous argument "
        "from first principles (for example using an inscribed polygon in the unit circle).",
        420,
    ),
    "pelican-bicycle": (
        "Generate an SVG of a pelican riding a bicycle.",
        300,
    ),
    "pagoda": (
        "Generate an SVG drawing of a pagoda. Keep the geometry clean and layered.",
        300,
    ),
}

tk = ST.Tokenizer.from_gguf(MODEL)
print("tokenizer ready: pre =", tk.pre, "vocab =", len(tk.tokens), flush=True)

for name, (prompt, n) in BENCH.items():
    ids = tk.encode(prompt, parse_special=True)
    out_file = OUT / f"{name}.txt"
    print(f"== {name}: prompt {len(ids)} tokens, generating <= {n} ==", flush=True)
    with open(out_file, "w", encoding="utf-8") as fh:
        pass
    cmd = [ENGINE, "--model", MODEL, "--tokens", ",".join(str(i) for i in ids),
           "--n", str(n), "--temp", "0", "--gpus", "0,1", "--ctx", "4096"]
    with open(out_file, "w", encoding="utf-8") as fh:
        proc = subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=14400)
        fh.write(proc.stdout)
        if proc.returncode != 0:
            fh.write(f"\n[engine exit {proc.returncode}]\n{proc.stderr[-2000:]}\n")
    line = ""
    for l in open(out_file, encoding="utf-8", errors="replace"):
        if l.startswith("gen:"):
            line = l.strip()
            break
    ids_out = [int(x) for x in line[4:].split()] if line else []
    text = tk.decode(ids_out) if ids_out else "(no output)"
    (OUT / f"{name}.out.txt").write_text(text, encoding="utf-8")
    print(f"== {name}: {len(ids_out)} tokens generated -> {name}.out.txt", flush=True)
print("BENCHMARKS DONE", flush=True)

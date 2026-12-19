"""make_idx.py <manifest.json> <out.idx>: flat text index of a .strata pack's trunk tensors for the C++ engine.
Lines: 'L <lid>' (all_megatron_layer_ids, in order), 'M <lid>' (moe_layer_ids, in order),
       'T <name> <format> <rows> <cols> <offset> <bytes> <fwht>' (shape [n] -> rows=1, cols=n; rank>2 unsupported)."""
import json, sys
m = json.load(open(sys.argv[1]))
with open(sys.argv[2], "w", newline="\n") as f:
    for l in m["all_megatron_layer_ids"]:
        f.write(f"L {l}\n")
    for l in m["moe_layer_ids"]:
        f.write(f"M {l}\n")
    for t in m["trunk_tensors"]:
        s = t["shape"]
        rows, cols = (1, s[0]) if len(s) == 1 else (s[0], s[1])
        assert len(s) <= 2, t["name"]
        f.write(f"T {t['name']} {t['format']} {rows} {cols} {t['offset']} {t['bytes']} {1 if t.get('fwht128') else 0}\n")
print("wrote", sys.argv[2], len(m["trunk_tensors"]), "tensors")

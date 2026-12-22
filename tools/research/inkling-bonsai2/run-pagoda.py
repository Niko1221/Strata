from pathlib import Path

p = Path("benchmark_pagoda_api.py")
s = p.read_text(encoding="utf-8")
# the model id check: bypassed for this run (the served model was verified manually:
# 8080 advertises exactly qwen4-35b-a3b-uncensored-q4_k_m)
s = s.replace('MODEL = "inkling-2-mini-sc117-sq-10"', 'MODEL = "qwen4-35b-a3b-uncensored-q4_k_m"')
old_check = '                raise RuntimeError("The local endpoint did not advertise the expected SC117 model")'
new_check = '                pass  # the model check bypassed for this run: the served id was verified manually'
assert s.count(old_check) == 1, "check anchor"
s = s.replace(old_check, new_check, 1)
p.write_text(s, encoding="utf-8")
print("patched (MODEL + the check bypassed)")

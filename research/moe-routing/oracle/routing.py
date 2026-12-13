"""Scalar oracle for Ebing and Glavas Eq. 4, tested in both directions.
https://aclanthology.org/2026.emnlp-main.2389/
https://github.com/sgl-project/sglang/issues/57122
Pass routed expert logits only. Do not pass a shared expert or vocabulary logits.
Ties use the lower expert id. This program never loads a model or modifies GGUF.
"""
from math import exp, fsum, isfinite

def routed(logits, active, trained=8):
    """Return calibrated weights, without renormalizing a second time."""
    if not 0 < min(trained,active) <= max(trained,active) <= len(logits):
        raise ValueError("invalid expert count")
    if not all(map(isfinite, logits)):
        raise ValueError("non-finite router logits")
    order = sorted(range(len(logits)), key=logits.__getitem__, reverse=True)
    top = logits[order[0]]
    e = [exp(logits[i]-top) for i in order[:max(active,trained)]]
    denom = fsum(e[:trained])
    return {i:a/denom for i,a in zip(order[:active],e)}

def time_budget(baseline_tokens, changed_tokens):
    """Equal overhead, ignoring prefill. Total decode time falls below this ratio."""
    return baseline_tokens / changed_tokens

if __name__ == '__main__':
    for name, base, changed, before, after in [
        ("high W1", 1029, 847, 843, 743), ("high R7", 984, 847, 811, 743),
        ("xhigh", 1728, 1311, 1432, 1172)]:
        print(f"Reported {name}: token reduction {1-changed/base:.2%}, wall reduction {1-after/before:.2%}, "
              f"equal-overhead break-even step ratio {time_budget(base,changed):.4f}")

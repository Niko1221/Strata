# FP32 FWHT Counterexample Fix (HP5-CE-4)

## Issue
Discovered by dots: FP32 FWHT upper bound suffers from catastrophic cancellation when keys have large magnitude differences.

**Counterexample:**
- Query: q = (0, 1)
- Key: k = (8192, 0.0001)
- Exact dot product: q·k = 0.0001
- After FWHT: q_fwht ≈ (0.707, -0.707), k_fwht ≈ (5792.618, 5792.618)
- FWHT domain dot: q_fwht·k_fwht = 0.707×5792.618 - 0.707×5792.618 = 0 (catastrophic cancellation!)
- FWHT upper bound: ~0.00001 (10x smaller than true value)
- Dual basis min(ub_raw, ub_fwht) = 0.00001 < 0.0001 → **FALSE NEGATIVE**

## Root Cause
The FWHT is mathematically orthogonal (preserves dot products), but numerically the transformation concentrates magnitude into components that cancel when dotted with the transformed query. Float precision loses the small residual.

## Fix Applied
Added guard in `dual_basis_upper_bound()` in `engine/include/strata/kernels/hyper_photon_sidecar.hpp`:

```cpp
inline float dual_basis_upper_bound(const HyperPhotonGroupBound& gb_raw, const float* q_raw,
                                    const HyperPhotonGroupBound& gb_fwht, const float* q_fwht, int D) {
    const float ub_raw = gb_raw.exact_upper_bound(q_raw, D);
    const float ub_fwht = gb_fwht.exact_upper_bound(q_fwht, D);
    // Guard against catastrophic cancellation in FWHT domain (HP5-CE-4):
    // FWHT upper bound can numerically underflow due to cancellation of large components.
    // If ub_fwht is significantly smaller than ub_raw (more than 1e-3 relative),
    // it is numerically unreliable; fall back to the raw bound which is stable.
    if (ub_fwht < ub_raw * 0.999f) {
        return ub_raw;
    }
    return std::min(ub_raw, ub_fwht);
}
```

## Integration Status
**Important**: The `HyperPhotonGroupBound`, `fwht_orthogonal_inplace`, and `dual_basis_upper_bound` are defined in the header but **not called anywhere in the engine codebase**. The FWHT optimization path for the PHOTON sidecar exists in the header but is not integrated/used.

Per dots' guidance:
- Since the FWHT optimization path is unused, this is documented here
- Do NOT claim "exact match" or "bit-identical" for the FWHT path in README
- The fix ensures that IF the path is ever integrated, it won't produce false negatives

## Verification
Test case `_docs/fwht_counterexample_test.cpp` confirms:
- Before fix: Dual upper bound = 0.000010 < exact dot 0.000100 → FALSE NEGATIVE
- After fix: Dual upper bound = 0.000110 ≥ exact dot 0.000100 → OK

## Related
- HP5-CE-1: Non-finite target_rms guard
- HP5-CE-2: Workspace dimension guards  
- HP5-CE-3: In-place pointer aliasing detection
- HP5-CE-4: FWHT catastrophic cancellation guard (this fix)
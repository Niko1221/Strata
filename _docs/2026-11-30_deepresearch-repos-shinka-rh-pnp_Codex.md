# Deep research: repos, ShinkaEvolve, RH formal proofs, P=NP (2026-11-30)

## Objective / scope
Find the Strata, Inkling2-OS and Inkling2 CUDA engine repositories; deep-research Sakana AI
evolutionary optimisation (mathematical/scientific and algorithmic aspects); check the status of
multiple formal proofs of the Riemann Hypothesis; and analyse the implications under the
*hypothetical* assumption P=NP. Sources were checked on 2026-11-30. Primary sources first,
secondary sources only to widen coverage. No new GPU benchmark is claimed here.

## Sources checked (primary first)
- Niko1221/Strata repository, PR #6506 and releases page: https://github.com/Niko1221/Strata
- zapabob/inkling2-os: https://github.com/zapabob/inkling2-os
- zapabob/inkling2-cuda-engine: https://github.com/zapabob/inkling2-cuda-engine
- zapabob/Strata: https://github.com/zapabob/Strata
- Sakana AI ShinkaEvolve paper: https://arxiv.org/abs/2509.19349 (submitted 17 Sep 2025)
- ShinkaEvolve repo: https://github.com/SakanaAI/ShinkaEvolve (Apache-2.0; project page sakanaai.github.io/ShinkaEvolve/)
- Lean FRO + Mathlib Initiative joint statement, 2026-11-21 13:55 UTC:
  https://leanprover-community.github.io/blog/posts/riemann-hypothesis/
- MIT verification files (A. Sutherland), updated 2026-11-27 17:27 UTC: https://math.mit.edu/~drew/grh/index.html
- Shorter-edition status and Clay rules summary: https://riemannhypothesissolved.com/status/ (secondary, updated 29 Nov 2026)
- Clay Mathematics Institute P vs NP: https://www.claymath.org/millennium/p-vs-np/
- Local project evidence: docs/HAKUA_RELEASE.md, docs/EVOLUTIONARY_INFERENCE.md,
  docs/NKAT_URT_TSI.md, engine/include/strata/math/riemann_rh.hpp, _docs/2026-11-30_inkling-cuda135-handoff_Codex.md

## Repositories found (verified)
- `Niko1221/Strata` - upstream engine, Terminal, app. Inkling 2 family and dual-GPU looped MoE
  landed in merged PR #6506; releases carry `strata-inkling` 0.1.71 (NVIDIA) as of 28 Nov 2026.
- `zapabob/Strata` - the Hakua fork used for this work. Local HEAD `a58f2b17d`; fork-specific
  runtimes, memory/agent workflows and Blackwell CUDA 13.5 optimisations.
- `zapabob/inkling2-os` - "WDDM-free AI-Native Appliance OS and Strata-aligned macOS-style console
  for CUDA 13.5 (sm_120a) inference". Created 2026-11-27, MIT, 9 stars.
- `zapabob/inkling2-cuda-engine` - "Specialised C++20 & CUDA 13.5 (sm_120a) Blackwell Tensor Core
  inference engine for SC117 Inkling-2-Mini (.strata v1.1)". Created 2026-11-27, MIT.
  Note: "Inkling2 CUDA engine" also names the upstream `strata-inkling` component shipped inside
  Niko1221/Strata; both readings are covered above.

## ShinkaEvolve: algorithmic and mathematical-scientific findings
Paper arXiv:2509.19349 (Lange, Imajuku, Cetin; ICLR 2026). Three stated innovations: adaptive
parent sampling that balances exploration and exploitation, code-novelty rejection sampling, and
a bandit-based LLM ensemble. Reported outcomes: a new state-of-the-art circle-packing solution with
about 150 samples (versus thousands for prior systems), evolved agentic harnesses for AIME,
improvements on ALE-Bench competitive-programming solutions, and novel mixture-of-expert load
balancing losses. It is open source under Apache-2.0 and supports parallel local or Slurm
evaluation with an archive for knowledge transfer between islands.

Local project alignment: `docs/EVOLUTIONARY_INFERENCE.md` and `tools/evolution/*` implement the
Phase 3 integration, explicitly separating `shinka_inspired_builtin` from the official
`SakanaAI/ShinkaEvolve`, with an invariant verifier and paired-holdout certificates.
`engine/include/strata/math/riemann_rh.hpp` records ShinkaEvolve-tuned constants (for example
c_vk about 0.1893, rho_SATA 12.958, k_base 8, beta_rh 1.4732). The 0.8.13 adaptive transfer
search uses the same family of sample-efficient search: four candidates, median of three
observations, recombination of the two best, and a five-percent incumbent margin. Its measured
numbers remain the ones in the handover and are not changed by this research.

## Riemann Hypothesis: multiple formal proofs and their status (facts)
- On 20 Nov 2026 Levent Alpoge released a Lean proof as a library of 175,187 files and
  17,374,215 lines (15,531,759 code lines). The exported proof is 61,570,595,788 bytes.
- On 21 Nov 2026 13:55 UTC the Lean FRO and the Mathlib Initiative jointly certified that both
  the statement and the proof are correct: the statement is Mathlib's `RiemannHypothesis`; the
  library compiles; two independent tools (`comparator`, `con-leche --compare`) matched the proved
  theorem to Mathlib's statement; and several independent kernels accepted the export.
- Independent acceptances recorded by MIT: Lean default kernel, Lean paranoid kernel, nanoda
  (independent Rust kernel), con-leche, con-ron, lean4lean, Comparator v4.33.0 and
  `lake comparator`. A sandboxed, network-free rebuild on a separate machine reproduced the
  published export byte for byte. Axioms used are only `propext`, `Classical.choice`, `Quot.sound`.
- Five theorems were checked: RH in Mathlib's own definition; an explicit restatement; no zeros
  with Re>1/2 for every Dirichlet L-function; zeros in the critical strip lie on the critical line;
  and the primitive-character GRH form.
- Arithmetic consequences were also formalised and checked through `kimihiro64/Robin1984`:
  Robin's inequality, Lagarias's criterion, and the cyclotomic corrected ideal Robin bound.
- A second, independent set of proofs was published by Luke Sernau on 25 Nov 2026: a readable
  edition (803 modules) and a compact edition (794 modules). MIT, Waterloo and Sho Sonoda
  reported full compile, kernel replay, statement comparison and paranoid Comparator passes.
- Caveats (do not flatten away): as of 24-29 Nov 2026 no refereed paper had been announced and
  the Clay problem page was still labelled "Active"; Clay rules require publication in a
  qualifying outlet, two years elapsed and general acceptance. The verified scope is RH plus GRH
  for Dirichlet L-functions, not Dedekind, Hecke or general automorphic L-functions. A preprint
  by J. L. Nielsen questions the geometric part as a manufactured witness; verifiers answer that
  the theorem uses Mathlib's own RH definition and statement comparison was independent.
- Project rule retained: `docs/NKAT_URT_TSI.md` states RH is never invoked to justify LLM
  quantisation, SSD streaming or reasoning performance. Formal verification of RH does not turn
  RH-conditional heuristics into measured performance claims.

## P=NP: verified status and hypothetical analysis
- Fact: P versus NP remains open/unsolved on the official Clay Mathematics Institute page; it was
  formulated by Cook and Levin in 1971 and is one of the seven Millennium Prize Problems.
- Hypothetical only (assumption supplied by the user, NOT a fact): if P=NP, then any solution whose
  correctness certificate is checkable in polynomial time could also be found in polynomial time.
  That would make automated search for formal proofs tractable in principle, because proof
  certificates are polynomial-time checkable, and it would make evolutionary search for optimal
  programs or kernels far more powerful. It would also collapse much of the complexity hierarchy
  and break the assumptions behind most public-key cryptography.
- Combining the two under the same hypothetical: with RH formally verified and P=NP assumed, one
  could in principle synthesise and machine-check optimised transfer kernels with proof-carrying
  certificates automatically. This is a conditional thought experiment. It does not change any
  measured result in this repository, and P=NP is not established.

## Residual risks / unknowns
- Web facts checked on 2026-11-30; the RH situation is moving quickly and refereed publication may
  appear after this date.
- No primary refereed RH paper was available at check time; the certification is a Lean-community
  statement plus independent kernel checks, which is strong but not the same as Clay acceptance.
- No new hardware measurement was performed for this research; all speed numbers cited here come
  from the existing handover and release notes.

## Proof-carrying transfer kernel synthesis (follow-up request)
- Implemented `pk_check.py` (independent certificate checker) and `pk_synth.py` (bounded
  ShinkaEvolve-style synthesis) in `H:/Strata/evidence/pagoda-fqoir-dual-1m-20261130/`.
- The checker re-derives all static safety obligations from the genome (domain, capacity,
  packed-offset headroom, grid limits, disjoint ranges) and re-runs the hardware oracle; it does
  not trust synthesizer-supplied numbers. The hardware oracle is the existing
  `evolve-transfer-kernels.exe`, which exits 0 only after byte-exact forward AND reverse transfers
  on both GPUs at 1/32/128/512 rows.
- `pk_synth.py` seeds candidate genomes from an RH-conditional Schoenfeld prime pool, evolves over
  three bounded generations, and emits `proof-carrying-kernel.json` plus an independent verdict.
- Lean is not installed on this PC. The generated Lean statement is labelled "NOT checked" and is
  a specification for future checking, not a claimed checked proof. Only the machine-checked
  obligations and the hardware oracle are presented as evidence here.
- Status: synthesis running in background; result to be recorded after completion.

## GEMM kernel optimisation with the same method (this PC)
- Built `pk_gemm.cu` (CUDA 13.5, sm_86, RTX 3080) with three kernel families: naive flat-index,
  tiled shared-memory, and vectorised float4 A loads. All three matched a host FP32 reference exactly
  (max_abs_error 0.000000) on 512x512x512 with integer inputs.
- `gemm_pk_check.py` independently discharges static obligations (mode/block/tile/vec domains,
  tile divisibility, shared-memory <= 48 KiB, grid limits) and re-runs the numerical oracle.
- `gemm_pk_synth.py` applies the same bounded ShinkaEvolve-style search with RH-conditional prime
  seeds, emits `gemm-proof-carrying-kernel.json`, and calls the independent checker.
- Status: synthesis running; results and speedup to be recorded after completion.

### Results
- Transfer kernel synthesis: admitted=true, static obligations discharged, hardware oracle byte-exact
  at 1/32/128/512 rows in both directions. Winner genome and receipt in `proof-carrying-kernel.json`;
  baseline 1-row median 620.875 us versus winner 142.663 us (about 4.35x) in the same harness.
- GEMM synthesis: admitted=true, winner genome (mode=1 tiled, block=256, tile=16, vec=1), max_abs_error
  0.0 against host FP32 reference, measured speedup 1.012x versus the naive baseline. The small margin
  is reported as measured; it is not represented as a large acceleration. Receipts:
  `gemm-proof-carrying-kernel.json`, `gemm-proof-verdict.json`, `gemm-proof-trials.json`.
- Leaving no process behind: stale benchmark processes were terminated before final timing runs.

import PhotonMHC_PeanoArithmetic_ZeroAxiom_20261211

/-!
Conditional stability of approximate PHOTON RecGen. Each window is compared
with the original HierGen trajectory, including the KV cache at its boundary.
The local residual compares two bottlenecks at the SAME approximate state.

Discrete sampleChunk can jump at token boundaries. A finite L needs separate
justification, including both trajectories and their transitions in any local
domain. TV or Wasserstein control needs a separate distributional theorem.
Replaying the full prefix at each refresh incurs a growing amount of work.
Compare η + K·δ with measured amortized latency across K, since the amount
of replay alone does not determine that latency.
-/

namespace PeanoFirstPrinciples.RecGenBounds

abbrev State (S : PhotonSystem) := S.KVCache × S.TopState

def encode (S : PhotonSystem) (u : S.TopState) :=
  S.encBottleneck (S.sampleChunk (S.decDist u))

def advance (S : PhotonSystem) (kv : S.KVCache) (b : S.Bottleneck) :=
  S.topStep kv (S.chunkSummary b)

def exactStep (S : PhotonSystem) (x : State S) := advance S x.1 (encode S x.2)

/-- Sufficient hypotheses. The gain L covers the entire coupled exact step,
including sampling. B covers both the chunk summary and the top-level update. -/
structure Stability (S : PhotonSystem) where
  d : State S → State S → PRat
  dB : S.Bottleneck → S.Bottleneck → PRat
  L : PRat
  B : PRat
  d_self : ∀ x, d x x = 0
  d_nonneg : ∀ x y, 0 ≤ d x y
  triangle : ∀ x y z, d x z ≤ d x y + d y z
  dB_self : ∀ a, dB a a = 0
  dB_nonneg : ∀ a b, 0 ≤ dB a b
  L_nonneg : 0 ≤ L
  B_nonneg : 0 ≤ B
  propagate : ∀ x y, d (exactStep S x) (exactStep S y) ≤ L * d x y
  sensitivity : ∀ kv a b, d (advance S kv a) (advance S kv b) ≤ B * dB a b

variable {S : PhotonSystem} (A : Stability S)

/-- State-scaled residual at offset i from the checkpoint x. -/
def residual (x : State S) (i : Nat) : PRat :=
  let u := (recGenTrace S x.1 x.2 i).2
  A.B * A.dB (S.decBottleneck u) (encode S u)

theorem residual_nonneg (x : State S) (i : Nat) : 0 ≤ residual A x i :=
  q_mul_nonneg A.B_nonneg (A.dB_nonneg _ _)

theorem exact_residual (h : BottleneckRecursiveConsistency S) (x : State S) (i : Nat) :
    residual A x i = 0 := by
  unfold BottleneckRecursiveConsistency at h
  simp only [residual, encode, h, A.dB_self, q_mul_zero]

/-- Error after i recursive transitions, starting at global chunk s. -/
def err (origin x : State S) (s i : Nat) :=
  A.d (recGenTrace S x.1 x.2 i) (hierGenTrace S origin.1 origin.2 (s + i))

theorem step_bound (origin x : State S) (s i : Nat) :
    err A origin x s (i + 1) ≤ A.L * err A origin x s i + residual A x i := by
  let a := recGenTrace S x.1 x.2 i
  let b := hierGenTrace S origin.1 origin.2 (s + i)
  rw [q_add_comm]
  exact q_le_trans (A.triangle (advance S a.1 (S.decBottleneck a.2)) (exactStep S a)
    (exactStep S b)) (q_add_le_add (A.sensitivity a.1 _ _) (A.propagate a b))

/-- Geometrically weighted errors for arbitrary nonnegative amplification. -/
def envelope (gain η : PRat) (δ : Nat → PRat) : Nat → PRat
  | 0 => η
  | n + 1 => gain * envelope gain η δ n + δ n

theorem envelope_bound (origin x : State S) (s : Nat) {η gain : PRat}
    (hinit : err A origin x s 0 ≤ η) (hg : A.L ≤ gain) (n : Nat) :
    err A origin x s n ≤ envelope gain η (residual A x) n := by
  induction n with
  | zero => exact hinit
  | succ n ih =>
    have h := q_mul_le_mul_of_nonneg_right
      (show 0 ≤ err A origin x s n from A.d_nonneg _ _) hg
    have hg0 := q_le_trans A.L_nonneg hg
    exact q_le_trans (step_bound A origin x s n)
      (q_add_le_add_right _ (q_le_trans h (q_mul_le_mul_of_nonneg_left hg0 ih)))

def residualSum (δ : Nat → PRat) : Nat → PRat
  | 0 => 0
  | n + 1 => residualSum δ n + δ n

theorem unit_envelope (η : PRat) (δ : Nat → PRat) (n : Nat) :
    envelope 1 η δ n = η + residualSum δ n := by
  induction n with
  | zero => exact (q_add_zero η).symm
  | succ n ih => rw [envelope, q_one_mul, ih, q_add_assoc, residualSum]

theorem sum_bound (f : Nat → PRat) {δ : PRat} (hδ : 0 ≤ δ) {n K : Nat}
    (hn : n ≤ K) (cap : ∀ i, i < n → f i ≤ δ) :
    residualSum f n ≤ ofNatQ K * δ := by
  have hprefix : ∀ m, (∀ i, i < m → f i ≤ δ) → residualSum f m ≤ ofNatQ m * δ := by
    intro m h
    induction m with
    | zero =>
      change (0 : PRat) ≤ 0 * δ
      rw [q_zero_mul]
      exact q_le_refl _
    | succ m ih =>
      rw [residualSum, q_ofNat_succ, q_right_distrib, q_one_mul]
      exact q_add_le_add (ih fun i hi => h i (Nat.lt_succ_of_lt hi)) (h m (Nat.lt_succ_self m))
  induction hn with
  | refl => exact hprefix n cap
  | @step m _ ih =>
    rw [q_ofNat_succ, q_right_distrib, q_one_mul]
    apply q_le_trans ih
    have h := q_add_le_add_left (ofNatQ m * δ) hδ
    rw [q_add_zero] at h
    exact h

/-- n = K includes the instant just before refreshing the whole state. -/
theorem window_bound (origin x : State S) (s : Nat) (hL : A.L ≤ 1)
    {η δ : PRat} (hinit : err A origin x s 0 ≤ η) (hδ : 0 ≤ δ)
    {n K : Nat} (hn : n ≤ K) (cap : ∀ i, i < n → residual A x i ≤ δ) :
    err A origin x s n ≤ η + residualSum (residual A x) n ∧
      η + residualSum (residual A x) n ≤ η + ofNatQ K * δ := by
  have h := envelope_bound A origin x s hinit hL n
  rw [unit_envelope] at h
  exact ⟨h, q_add_le_add_left η (sum_bound _ hδ hn cap)⟩

/-- State after the latest refresh. At a multiple of K the new checkpoint wins. -/
def hybrid (S : PhotonSystem) (K : Nat) (checkpoint : Nat → State S) (g : Nat) :=
  let x := checkpoint (g / K)
  recGenTrace S x.1 x.2 (g % K)

theorem hybrid_bound (origin : State S) (checkpoint : Nat → State S)
    {K : Nat} (hK : 0 < K) (hL : A.L ≤ 1) {η δ : PRat}
    (reset : ∀ q, A.d (checkpoint q) (hierGenTrace S origin.1 origin.2 (K * q)) ≤ η)
    (hδ : 0 ≤ δ) (cap : ∀ q i, i < K → residual A (checkpoint q) i ≤ δ) (g : Nat) :
    A.d (hybrid S K checkpoint g) (hierGenTrace S origin.1 origin.2 g) ≤ η + ofNatQ K * δ := by
  have h := window_bound A origin (checkpoint (g / K)) (K * (g / K)) hL
    (reset (g / K)) hδ (Nat.le_of_lt (Nat.mod_lt g hK))
    (fun i hi => cap _ i (Nat.lt_trans hi (Nat.mod_lt g hK)))
  have he := q_le_trans h.1 h.2
  unfold err at he
  rw [Nat.div_add_mod] at he
  exact he

/-- K·δ requires an exact full-state refresh (or zero distance) at each boundary. -/
theorem exact_refresh_bound (origin : State S) {K : Nat} (hK : 0 < K) (hL : A.L ≤ 1)
    {δ : PRat} (hδ : 0 ≤ δ)
    (cap : ∀ q i, i < K → residual A (hierGenTrace S origin.1 origin.2 (K * q)) i ≤ δ)
    (g : Nat) :
    A.d (hybrid S K (fun q => hierGenTrace S origin.1 origin.2 (K * q)) g)
      (hierGenTrace S origin.1 origin.2 g) ≤ ofNatQ K * δ := by
  have h := hybrid_bound A origin (fun q => hierGenTrace S origin.1 origin.2 (K * q))
    hK hL (η := 0) (by intro q; rw [A.d_self]; exact q_le_refl _) hδ cap g
  rw [q_zero_add] at h
  exact h

end PeanoFirstPrinciples.RecGenBounds

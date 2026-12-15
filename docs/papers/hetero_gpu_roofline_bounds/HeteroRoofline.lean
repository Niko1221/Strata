/-!
# Physical Performance Bounds for Heterogeneous Consumer-GPU LLM Inference

Machine-checked Lean 4 formalization of the extended sequential heterogeneous
Roofline model (zero external dependencies, zero `sorry`):

  T_min(window) = sum_{i=1}^2 max(F_i / P_i, M_i / B_i) + T_comm + T_ple
  R_upper       = alpha / T_min(window)
  eta_roof      = R_obs / R_upper <= 1

Proved theorems:
1. `hetero_stage_lower_bound`
2. `hetero_seq_roofline_lower_bound`
3. `roofline_efficiency_le_one`
4. `speculative_throughput_monotone`
5. `seq_split_strictly_slower_than_naive_sum`
-/

namespace HeteroRoofline

/-- Exact non-negative rational `num / den` with `den > 0`. -/
structure NNRat where
  num : Nat
  den : Nat
  den_pos : 0 < den

/-- Exact strictly positive rational `num / den` with `num > 0` and `den > 0`. -/
structure PosRat where
  num : Nat
  den : Nat
  num_pos : 0 < num
  den_pos : 0 < den

namespace NNRat

def le (a b : NNRat) : Prop :=
  a.num * b.den ≤ b.num * a.den

def lt (a b : NNRat) : Prop :=
  a.num * b.den < b.num * a.den

def add (a b : NNRat) : NNRat where
  num := a.num * b.den + b.num * a.den
  den := a.den * b.den
  den_pos := Nat.mul_pos a.den_pos b.den_pos

def max (a b : NNRat) : NNRat :=
  if a.num * b.den ≤ b.num * a.den then b else a

def ofPos (p : PosRat) : NNRat where
  num := p.num
  den := p.den
  den_pos := p.den_pos

def divPos (a : NNRat) (b : PosRat) : NNRat where
  num := a.num * b.den
  den := a.den * b.num
  den_pos := Nat.mul_pos a.den_pos b.num_pos

theorem le_refl (a : NNRat) : le a a := Nat.le_refl _

theorem le_trans {a b c : NNRat} (hab : le a b) (hbc : le b c) : le a c := by
  unfold le at *
  have h1 : a.num * b.den * c.den ≤ b.num * a.den * c.den :=
    Nat.mul_le_mul_right c.den hab
  have h2 : b.num * c.den * a.den ≤ c.num * b.den * a.den :=
    Nat.mul_le_mul_right a.den hbc
  have hmid : b.num * a.den * c.den = b.num * c.den * a.den := by
    rw [Nat.mul_assoc, Nat.mul_comm a.den c.den, ← Nat.mul_assoc]
  have h3 : a.num * b.den * c.den ≤ c.num * b.den * a.den :=
    Nat.le_trans h1 (hmid ▸ h2)
  have hlhs : a.num * b.den * c.den = (a.num * c.den) * b.den := by
    rw [Nat.mul_assoc, Nat.mul_comm b.den c.den, ← Nat.mul_assoc]
  have hrhs : c.num * b.den * a.den = (c.num * a.den) * b.den := by
    rw [Nat.mul_assoc, Nat.mul_comm b.den a.den, ← Nat.mul_assoc]
  rw [hlhs, hrhs] at h3
  exact Nat.le_of_mul_le_mul_right h3 b.den_pos

theorem max_le_iff {a b t : NNRat} : le (max a b) t ↔ le a t ∧ le b t := by
  unfold max
  by_cases h : a.num * b.den ≤ b.num * a.den
  · simp [h]
    exact fun hbt => le_trans h hbt
  · simp [h]
    have hba : le b a := Nat.le_of_lt (Nat.lt_of_not_ge h)
    exact fun hat => le_trans hba hat

theorem add_le_add {a b c d : NNRat} (hac : le a c) (hbd : le b d) :
    le (add a b) (add c d) := by
  unfold le add at *
  have h1' : (a.num * b.den) * (c.den * d.den) ≤ (c.num * d.den) * (a.den * b.den) := by
    have := Nat.mul_le_mul_right (b.den * d.den) hac
    have eqL : a.num * c.den * (b.den * d.den) = (a.num * b.den) * (c.den * d.den) := by ac_rfl
    have eqR : c.num * a.den * (b.den * d.den) = (c.num * d.den) * (a.den * b.den) := by ac_rfl
    exact eqL ▸ eqR ▸ this
  have h2' : (b.num * a.den) * (c.den * d.den) ≤ (d.num * c.den) * (a.den * b.den) := by
    have := Nat.mul_le_mul_right (a.den * c.den) hbd
    have eqL : b.num * d.den * (a.den * c.den) = (b.num * a.den) * (c.den * d.den) := by ac_rfl
    have eqR : d.num * b.den * (a.den * c.den) = (d.num * c.den) * (a.den * b.den) := by ac_rfl
    exact eqL ▸ eqR ▸ this
  have hsum := Nat.add_le_add h1' h2'
  rw [← Nat.add_mul, ← Nat.add_mul] at hsum
  exact hsum

end NNRat

namespace PosRat

def add (a b : PosRat) : PosRat where
  num := a.num * b.den + b.num * a.den
  den := a.den * b.den
  num_pos := Nat.add_pos_left (Nat.mul_pos a.num_pos b.den_pos) _
  den_pos := Nat.mul_pos a.den_pos b.den_pos

def div (a b : PosRat) : PosRat where
  num := a.num * b.den
  den := a.den * b.num
  num_pos := Nat.mul_pos a.num_pos b.den_pos
  den_pos := Nat.mul_pos a.den_pos b.num_pos

def le (a b : PosRat) : Prop :=
  a.num * b.den ≤ b.num * a.den

def lt (a b : PosRat) : Prop :=
  a.num * b.den < b.num * a.den

/-- Throughput `R = alpha / T` decreases monotonically as latency `T` increases. -/
theorem div_le_div_of_le_denom {alpha tMin tObs : PosRat}
    (h : le tMin tObs) : le (div alpha tObs) (div alpha tMin) := by
  unfold le div at *
  have h2 := Nat.mul_le_mul_left (alpha.num * alpha.den) h
  have hL : (alpha.num * tObs.den) * (alpha.den * tMin.num) =
      (alpha.num * alpha.den) * (tMin.num * tObs.den) := by ac_rfl
  have hR : (alpha.num * tMin.den) * (alpha.den * tObs.num) =
      (alpha.num * alpha.den) * (tObs.num * tMin.den) := by ac_rfl
  rw [hL, hR]
  exact h2

/-- Throughput `R = alpha / T` increases monotonically with expected accepted tokens `alpha`. -/
theorem div_le_div_of_le_numer {a1 a2 t : PosRat}
    (h : le a1 a2) : le (div a1 t) (div a2 t) := by
  unfold le div at *
  have h1 := Nat.mul_le_mul_right (t.den * t.num) h
  have hL : (a1.num * t.den) * (a2.den * t.num) = (a1.num * a2.den) * (t.den * t.num) := by
    calc (a1.num * t.den) * (a2.den * t.num)
        = a1.num * (t.den * (a2.den * t.num)) := by rw [Nat.mul_assoc]
      _ = a1.num * (a2.den * (t.den * t.num)) := by rw [Nat.mul_left_comm t.den a2.den t.num]
      _ = (a1.num * a2.den) * (t.den * t.num) := by rw [← Nat.mul_assoc]
  have hR : (a2.num * t.den) * (a1.den * t.num) = (a2.num * a1.den) * (t.den * t.num) := by
    calc (a2.num * t.den) * (a1.den * t.num)
        = a2.num * (t.den * (a1.den * t.num)) := by rw [Nat.mul_assoc]
      _ = a2.num * (a1.den * (t.den * t.num)) := by rw [Nat.mul_left_comm t.den a1.den t.num]
      _ = (a2.num * a1.den) * (t.den * t.num) := by rw [← Nat.mul_assoc]
  rw [hL, hR]
  exact h1

/-- Efficiency `eta = R_obs / R_upper <= 1` whenever `R_obs <= R_upper`. -/
theorem div_le_one_of_le {rObs rUpper : PosRat} (h : le rObs rUpper) :
    le (div rObs rUpper) ⟨1, 1, Nat.zero_lt_one, Nat.zero_lt_one⟩ := by
  unfold le div at *
  dsimp only
  rw [Nat.mul_one, Nat.one_mul, Nat.mul_comm rObs.den rUpper.num]
  exact h

end PosRat

/-! ## Core Theorems for Heterogeneous 2-GPU Layer-Split LLM Inference -/

/-- A single GPU stage's Roofline lower bound: `max(F_i / P_i, M_i / B_i)`. -/
def stageFloor (F_i M_i : NNRat) (P_i B_i : PosRat) : NNRat :=
  NNRat.max (NNRat.divPos F_i P_i) (NNRat.divPos M_i B_i)

/-- Theorem 1: Any physical execution time `T_i` bounded below by both compute and
    memory transfer time is bounded below by the stage Roofline floor. -/
theorem hetero_stage_lower_bound
    (F_i M_i T_i : NNRat) (P_i B_i : PosRat)
    (hComp : NNRat.le (NNRat.divPos F_i P_i) T_i)
    (hMem  : NNRat.le (NNRat.divPos M_i B_i) T_i) :
    NNRat.le (stageFloor F_i M_i P_i B_i) T_i :=
  NNRat.max_le_iff.mpr ⟨hComp, hMem⟩

/-- Extended sequential 2-GPU heterogeneous Roofline lower bound `T_min`. -/
def heteroSeqFloor
    (F1 M1 F2 M2 T_comm T_ple : NNRat) (P1 B1 P2 B2 : PosRat) : NNRat :=
  NNRat.add
    (NNRat.add (stageFloor F1 M1 P1 B1) (stageFloor F2 M2 P2 B2))
    (NNRat.add T_comm T_ple)

/-- Theorem 2: Sequential 2-GPU heterogeneous layer-split lower bound. -/
theorem hetero_seq_roofline_lower_bound
    (F1 M1 F2 M2 T1 T2 T_comm T_ple : NNRat) (P1 B1 P2 B2 : PosRat)
    (hC1 : NNRat.le (NNRat.divPos F1 P1) T1)
    (hM1 : NNRat.le (NNRat.divPos M1 B1) T1)
    (hC2 : NNRat.le (NNRat.divPos F2 P2) T2)
    (hM2 : NNRat.le (NNRat.divPos M2 B2) T2) :
    NNRat.le
      (heteroSeqFloor F1 M1 F2 M2 T_comm T_ple P1 B1 P2 B2)
      (NNRat.add (NNRat.add T1 T2) (NNRat.add T_comm T_ple)) := by
  have hs1 := hetero_stage_lower_bound F1 M1 T1 P1 B1 hC1 hM1
  have hs2 := hetero_stage_lower_bound F2 M2 T2 P2 B2 hC2 hM2
  exact NNRat.add_le_add (NNRat.add_le_add hs1 hs2) (NNRat.le_refl _)

/-- Theorem 3: Roofline efficiency `eta_roof = R_obs / R_upper <= 1` whenever
    observed latency `T_obs >= T_min`. -/
theorem roofline_efficiency_le_one
    (alpha tMin tObs : PosRat) (hLat : PosRat.le tMin tObs) :
    PosRat.le
      (PosRat.div (PosRat.div alpha tObs) (PosRat.div alpha tMin))
      ⟨1, 1, Nat.zero_lt_one, Nat.zero_lt_one⟩ :=
  PosRat.div_le_one_of_le (PosRat.div_le_div_of_le_denom hLat)

/-- Theorem 4: Speculative decoding increases the Roofline throughput ceiling
    monotonically with expected accepted tokens `alpha` per window. -/
theorem speculative_throughput_monotone
    (alpha1 alpha2 tMin : PosRat) (hAlpha : PosRat.le alpha1 alpha2) :
    PosRat.le (PosRat.div alpha1 tMin) (PosRat.div alpha2 tMin) :=
  PosRat.div_le_div_of_le_numer hAlpha

/-- Theorem 5: Strict sub-additivity vs. naive bandwidth summation.
    For any 2 GPUs with positive loads `M1, M2 > 0` and positive bandwidths
    `B1, B2 > 0`, sequential memory time `M1/B1 + M2/B2` strictly exceeds
    the naive parallel-sum bound `(M1 + M2) / (B1 + B2)`. -/
theorem seq_split_strictly_slower_than_naive_sum
    (M1 M2 B1 B2 : Nat)
    (hM1 : 0 < M1) (_hM2 : 0 < M2) (_hB1 : 0 < B1) (hB2 : 0 < B2) :
    (M1 + M2) * (B1 * B2) < (M1 * B2 + M2 * B1) * (B1 + B2) := by
  have hPos : 0 < M1 * (B2 * B2) + M2 * (B1 * B1) :=
    Nat.add_pos_left (Nat.mul_pos hM1 (Nat.mul_pos hB2 hB2)) _
  have hExpand :
      (M1 * B2 + M2 * B1) * (B1 + B2) =
      (M1 + M2) * (B1 * B2) + (M1 * (B2 * B2) + M2 * (B1 * B1)) := by
    have e1 : (M1 * B2 + M2 * B1) * (B1 + B2) =
        M1 * B2 * B1 + M1 * B2 * B2 + (M2 * B1 * B1 + M2 * B1 * B2) := by
      rw [Nat.add_mul, Nat.mul_add, Nat.mul_add]
    have e2 : (M1 + M2) * (B1 * B2) = M1 * (B1 * B2) + M2 * (B1 * B2) :=
      Nat.add_mul _ _ _
    have a1 : M1 * B2 * B1 = M1 * (B1 * B2) := by
      rw [Nat.mul_assoc, Nat.mul_comm B2 B1]
    have a2 : M2 * B1 * B2 = M2 * (B1 * B2) := by
      rw [Nat.mul_assoc]
    have a3 : M1 * B2 * B2 = M1 * (B2 * B2) := by
      rw [Nat.mul_assoc]
    have a4 : M2 * B1 * B1 = M2 * (B1 * B1) := by
      rw [Nat.mul_assoc]
    rw [e1, e2, a1, a2, a3, a4]
    omega
  rw [hExpand]
  exact Nat.lt_add_of_pos_right hPos

/-- Extended speculative-width lower bound connecting Paper #2 (Minimum-Reset Certificates)
    to Paper #3 (Heterogeneous GPU Roofline):
      T_min(k) = T_seq(k) + T_draft(k) + T_reset(k) -/
def specWindowFloor
    (F1 M1 F2 M2 T_comm T_ple T_draft T_reset : NNRat) (P1 B1 P2 B2 : PosRat) : NNRat :=
  NNRat.add
    (heteroSeqFloor F1 M1 F2 M2 T_comm T_ple P1 B1 P2 B2)
    (NNRat.add T_draft T_reset)

/-- Theorem 6: Speculative-width window latency lower bound incorporating draft
    overhead `T_draft(k)` and minimum state-restoration work `T_reset(k)` from
    the Minimum-Reset Certificate lower bound `T_reset_lb <= T_reset_obs`. -/
theorem speculative_window_with_reset_lower_bound
    (F1 M1 F2 M2 T1 T2 T_comm T_ple T_draft T_reset_lb T_reset_obs : NNRat)
    (P1 B1 P2 B2 : PosRat)
    (hC1 : NNRat.le (NNRat.divPos F1 P1) T1)
    (hM1 : NNRat.le (NNRat.divPos M1 B1) T1)
    (hC2 : NNRat.le (NNRat.divPos F2 P2) T2)
    (hM2 : NNRat.le (NNRat.divPos M2 B2) T2)
    (hReset : NNRat.le T_reset_lb T_reset_obs) :
    NNRat.le
      (specWindowFloor F1 M1 F2 M2 T_comm T_ple T_draft T_reset_lb P1 B1 P2 B2)
      (NNRat.add
        (NNRat.add (NNRat.add T1 T2) (NNRat.add T_comm T_ple))
        (NNRat.add T_draft T_reset_obs)) := by
  have hSeq := hetero_seq_roofline_lower_bound F1 M1 F2 M2 T1 T2 T_comm T_ple P1 B1 P2 B2 hC1 hM1 hC2 hM2
  have hAux := NNRat.add_le_add (NNRat.le_refl T_draft) hReset
  exact NNRat.add_le_add hSeq hAux

/-- Theorem 7: For speculative width `k`, any observed window time `T_obs(k) >= T_min(k)`
    implies `eta_roof(k) = R_obs(k) / R_upper(k) <= 1` where `R_upper(k) = alpha(k) / T_min(k)`. -/
theorem speculative_width_efficiency_le_one
    (alpha_k tMin_k tObs_k : PosRat) (hLat : PosRat.le tMin_k tObs_k) :
    PosRat.le
      (PosRat.div (PosRat.div alpha_k tObs_k) (PosRat.div alpha_k tMin_k))
      ⟨1, 1, Nat.zero_lt_one, Nat.zero_lt_one⟩ :=
  roofline_efficiency_le_one alpha_k tMin_k tObs_k hLat

/-- System-wide physical lower bound across GPU critical path, CPU, DDR4, SSD, and PCIe.
    Using `max` over unavoidable per-resource work avoids double-counting overlapped async work. -/
def systemFloor
    (T_crit C_cpu M_ddr4 M_ssd M_pcie : NNRat)
    (P_cpu B_ddr4 B_ssd B_pcie : PosRat) : NNRat :=
  NNRat.max T_crit
    (NNRat.max (NNRat.divPos C_cpu P_cpu)
      (NNRat.max (NNRat.divPos M_ddr4 B_ddr4)
        (NNRat.max (NNRat.divPos M_ssd B_ssd) (NNRat.divPos M_pcie B_pcie))))

/-- Theorem 8: System-wide Roofline lower bound incorporating CPU, DDR4, SSD, and PCIe. -/
theorem system_wide_roofline_lower_bound
    (T_crit C_cpu M_ddr4 M_ssd M_pcie T_obs : NNRat)
    (P_cpu B_ddr4 B_ssd B_pcie : PosRat)
    (hCrit : NNRat.le T_crit T_obs)
    (hCpu  : NNRat.le (NNRat.divPos C_cpu P_cpu) T_obs)
    (hDdr4 : NNRat.le (NNRat.divPos M_ddr4 B_ddr4) T_obs)
    (hSsd  : NNRat.le (NNRat.divPos M_ssd B_ssd) T_obs)
    (hPcie : NNRat.le (NNRat.divPos M_pcie B_pcie) T_obs) :
    NNRat.le (systemFloor T_crit C_cpu M_ddr4 M_ssd M_pcie P_cpu B_ddr4 B_ssd B_pcie) T_obs := by
  unfold systemFloor
  rw [NNRat.max_le_iff]
  refine ⟨hCrit, ?_⟩
  rw [NNRat.max_le_iff]
  refine ⟨hCpu, ?_⟩
  rw [NNRat.max_le_iff]
  refine ⟨hDdr4, ?_⟩
  rw [NNRat.max_le_iff]
  exact ⟨hSsd, hPcie⟩

/-- Theorem 9: The system-wide bound always dominates the GPU critical-path bound alone. -/
theorem system_bound_dominates_gpu_critical_path
    (T_crit C_cpu M_ddr4 M_ssd M_pcie : NNRat)
    (P_cpu B_ddr4 B_ssd B_pcie : PosRat) :
    NNRat.le T_crit (systemFloor T_crit C_cpu M_ddr4 M_ssd M_pcie P_cpu B_ddr4 B_ssd B_pcie) := by
  have hRefl := NNRat.le_refl (systemFloor T_crit C_cpu M_ddr4 M_ssd M_pcie P_cpu B_ddr4 B_ssd B_pcie)
  unfold systemFloor at hRefl
  exact (NNRat.max_le_iff.mp hRefl).1

/-- Per-channel load for asymmetric Flex Mode memory (dual-channel traffic `D` split
    evenly across 2 channels + single-channel traffic `S` landing on one channel):
      ch0_time = (D + 2*S) / (2*b),  ch1_time = D / (2*b).
    Here `D, S` are byte counts and `b > 0` is per-channel bandwidth. -/
def asymChannel0Time (D S : Nat) (b : PosRat) : NNRat :=
  NNRat.divPos ⟨D + 2 * S, 1, Nat.zero_lt_one⟩ ⟨2 * b.num, b.den, Nat.mul_pos (by decide) b.num_pos, b.den_pos⟩

def asymChannel1Time (D : Nat) (b : PosRat) : NNRat :=
  NNRat.divPos ⟨D, 1, Nat.zero_lt_one⟩ ⟨2 * b.num, b.den, Nat.mul_pos (by decide) b.num_pos, b.den_pos⟩

/-- Theorem 10: Asymmetric memory-channel lower bound (Flex Mode).
    When dual-channel bytes `D` are interleaved across two channels of bandwidth `b`
    and single-channel bytes `S` fall on one channel, `max((D/2 + S)/b, (D/2)/b)`
    equals `(D + 2*S) / (2*b)` (single-channel bytes carry 2x channel load weight),
    and any execution time `T_ddr4` bounded below by both channels satisfies
    `(D + 2*S) / (2*b) <= T_ddr4`. -/
theorem asymmetric_memory_channel_lower_bound
    (D S : Nat) (b : PosRat) (T_ddr4 : NNRat)
    (hCh0 : NNRat.le (asymChannel0Time D S b) T_ddr4)
    (hCh1 : NNRat.le (asymChannel1Time D b) T_ddr4) :
    NNRat.le (NNRat.max (asymChannel0Time D S b) (asymChannel1Time D b)) T_ddr4 ∧
    NNRat.le (asymChannel0Time D S b) (NNRat.max (asymChannel0Time D S b) (asymChannel1Time D b)) ∧
    NNRat.le (NNRat.max (asymChannel0Time D S b) (asymChannel1Time D b)) (asymChannel0Time D S b) := by
  have h1le0 : NNRat.le (asymChannel1Time D b) (asymChannel0Time D S b) := by
    unfold asymChannel1Time asymChannel0Time NNRat.le NNRat.divPos
    dsimp only
    have hD : D ≤ D + 2 * S := Nat.le_add_right D (2 * S)
    have h1 := Nat.mul_le_mul_right b.den hD
    exact Nat.mul_le_mul_right (1 * (2 * b.num)) h1
  refine ⟨NNRat.max_le_iff.mpr ⟨hCh0, hCh1⟩, ?_, ?_⟩
  · have hRefl := NNRat.le_refl (NNRat.max (asymChannel0Time D S b) (asymChannel1Time D b))
    exact (NNRat.max_le_iff.mp hRefl).1
  · exact NNRat.max_le_iff.mpr ⟨NNRat.le_refl _, h1le0⟩

end HeteroRoofline

#print axioms HeteroRoofline.hetero_stage_lower_bound
#print axioms HeteroRoofline.hetero_seq_roofline_lower_bound
#print axioms HeteroRoofline.roofline_efficiency_le_one
#print axioms HeteroRoofline.speculative_throughput_monotone
#print axioms HeteroRoofline.seq_split_strictly_slower_than_naive_sum
#print axioms HeteroRoofline.speculative_window_with_reset_lower_bound
#print axioms HeteroRoofline.speculative_width_efficiency_le_one
#print axioms HeteroRoofline.system_wide_roofline_lower_bound
#print axioms HeteroRoofline.system_bound_dominates_gpu_critical_path
#print axioms HeteroRoofline.asymmetric_memory_channel_lower_bound


/-
  HyperPhotonTheory.lean (v16 — O(log n) Binary-Search isqrtCeil + Fast Kernel Decide + Zero Lean 4.36 Errors)
  ========================================================================================
  Pure Lean 4 Core (`Init` only — ZERO Mathlib, ZERO `sorry`, ZERO global `axiom`).
  Compiles directly via `C:\Users\downl\.elan\bin\lean.exe HyperPhotonTheory.lean` (Lean 4.29+ / 4.36+).

  Unified First-Principles Chain (Zero Disconnected Axioms, Zero Assumed Hypotheses):
    1. IEEE 754 ULP Grid Rounding (`roundNearestEven`)
         ├─ `roundNearestEven_nearest`   (≤ ½ ULP for ALL signed Int)
         ├─ `roundNearestEven_tie_even`  (ties-to-even for ALL signed Int)
         └─ `binade_grid_implies_relative_rounding`
              PROVES that on any binade `[B, 2B)` with `S * step ≤ 2 * u * B`
              (exact equality for binary32: `2^24 * 2^(e-23) = 2 * 1 * 2^e`),
              `roundNearestEven` satisfies the scalar relative rounding law
              `S * |fl(x) - x| ≤ u * |x|`!
    2. Scalar Relative Rounding
         ├─ `componentwise_to_normSq_bound`  (scalar → L2 norm² rounding)
         └─ `rounded_dot_higham_bound`       (scalar FMA → Higham D-term dot error)
    3. Orthogonal Butterfly Trace (`RoundedButterflyTrace D m S u K`)
         ├─ `butterfly_trace_higham_bound`   (direct induction for arbitrary `K > 0`)
         └─ `trace_fwht_dot_error_derived`   (2-vector FWHT dot forward error via `isqrtCeil`)
    4. Constructive Geometry & C* Non-Orthogonal Residual
         ├─ `buildGroupBound_enclosed`       (constructive AABB + Ball with truncated center)
         ├─ `geomUpperBound_sound`           (computable `isqrtCeil`, zero sqrt hypotheses)
         └─ `cstar_nonorthogonal_gram_bound` (`q^T G q ≤ q^T A q + ‖G-A‖_F ‖q‖²`, no orthogonality)
    5. Master End-to-End Exact Top-K Soundness (`master_hyper_photon_exact_topk_soundness`)
         └─ `master_theorem_nonvacuous_witness` (concrete D=2, n=2, m=1, K=2 `fwht2` instantiation
            proving all Master Theorem hypotheses are jointly consistent & non-vacuous!)
-/

namespace HyperPhoton

/-! ## Layer 0: 第一原理の算術・計算可能上方向平方根・ユークリッド代数（除算なし） -/

def iabs (x : Int) : Int :=
  if 0 ≤ x then x else -x

theorem iabs_nonneg (x : Int) : 0 ≤ iabs x := by
  unfold iabs; split <;> omega

theorem le_iabs_self (x : Int) : x ≤ iabs x := by
  unfold iabs; split <;> omega

theorem neg_le_iabs (x : Int) : -x ≤ iabs x := by
  unfold iabs; split <;> omega

theorem iabs_neg (x : Int) : iabs (-x) = iabs x := by
  unfold iabs; split <;> split <;> omega

theorem iabs_add_le (a b : Int) : iabs (a + b) ≤ iabs a + iabs b := by
  unfold iabs; split <;> split <;> split <;> omega

theorem mul_left_comm_int (a b c : Int) : a * (b * c) = b * (a * c) := by
  rw [← Int.mul_assoc, Int.mul_comm a b, Int.mul_assoc]

theorem natCast_mul_int (a b : Nat) : ((a * b : Nat) : Int) = (a : Int) * (b : Int) := by
  induction a with
  | zero => simp
  | succ a ih =>
    rw [Nat.succ_mul]
    have hadd : ((a * b + b : Nat) : Int) = ((a * b : Nat) : Int) + (b : Int) := by omega
    have ha1 : ((a + 1 : Nat) : Int) = (a : Int) + 1 := by omega
    rw [hadd, ih, ha1, Int.add_mul, Int.one_mul]

theorem iabs_mul (a b : Int) : iabs (a * b) = iabs a * iabs b := by
  unfold iabs
  by_cases ha : 0 ≤ a <;> by_cases hb : 0 ≤ b
  · have hab : 0 ≤ a * b := Int.mul_nonneg ha hb
    simp [ha, hb, hab]
  · have hb' : 0 ≤ -b := by omega
    have hnb : a * b ≤ 0 := by
      have := Int.mul_nonneg ha hb'
      rw [Int.mul_neg] at this; omega
    by_cases hab : 0 ≤ a * b
    · have hz : a * b = 0 := by omega
      have hneg : a * -b = 0 := by rw [Int.mul_neg, hz]; rfl
      simp [ha, hb, hz, hneg]
    · simp [ha, hb, hab, Int.mul_neg]
  · have ha' : 0 ≤ -a := by omega
    have hna : a * b ≤ 0 := by
      have := Int.mul_nonneg ha' hb
      rw [Int.neg_mul] at this; omega
    by_cases hab : 0 ≤ a * b
    · have hz : a * b = 0 := by omega
      have hneg : -a * b = 0 := by rw [Int.neg_mul, hz]; rfl
      simp [ha, hb, hz, hneg]
    · simp [ha, hb, hab, Int.neg_mul]
  · have ha' : 0 ≤ -a := by omega
    have hb' : 0 ≤ -b := by omega
    have hab : 0 ≤ a * b := by
      have := Int.mul_nonneg ha' hb'
      rw [Int.neg_mul, Int.mul_neg, Int.neg_neg] at this
      exact this
    have hmul : -a * -b = a * b := by
      rw [Int.neg_mul, Int.mul_neg, Int.neg_neg]
    simp [ha, hb, hab, hmul]

theorem sq_nonneg_int (x : Int) : 0 ≤ x * x := by
  by_cases hx : 0 ≤ x
  · exact Int.mul_nonneg hx hx
  · have hnx : 0 ≤ -x := by omega
    have := Int.mul_nonneg hnx hnx
    rw [Int.neg_mul, Int.mul_neg, Int.neg_neg] at this
    exact this

theorem iabs_sq (x : Int) : iabs x * iabs x = x * x := by
  unfold iabs; split
  · rfl
  · rw [Int.neg_mul, Int.mul_neg, Int.neg_neg]

def ipow (a : Int) : Nat → Int
  | 0 => 1
  | n + 1 => ipow a n * a

theorem ipow_nonneg {a : Int} (ha : 0 ≤ a) : ∀ n : Nat, 0 ≤ ipow a n
  | 0 => by simp [ipow]
  | n + 1 => Int.mul_nonneg (ipow_nonneg ha n) ha

theorem ipow_pos {a : Int} (ha : 0 < a) : ∀ n : Nat, 0 < ipow a n
  | 0 => by simp [ipow]
  | n + 1 => Int.mul_pos (ipow_pos ha n) ha

theorem ipow_add (a : Int) (m : Nat) : ∀ n : Nat, ipow a (m + n) = ipow a m * ipow a n
  | 0 => by simp [ipow]
  | n + 1 => by
      change ipow a (m + n) * a = ipow a m * (ipow a n * a)
      rw [ipow_add a m n, Int.mul_assoc]

theorem ipow_le_ipow {a b : Int} (ha : 0 ≤ a) (hab : a ≤ b) : ∀ n : Nat, ipow a n ≤ ipow b n
  | 0 => by simp [ipow]
  | n + 1 => by
      simp only [ipow]
      have h1 := Int.mul_le_mul_of_nonneg_right (ipow_le_ipow ha hab n) ha
      have h2 := Int.mul_le_mul_of_nonneg_left hab (ipow_nonneg (Int.le_trans ha hab) n)
      exact Int.le_trans h1 h2

/-- O(log n) 二分探索による計算可能な上方向丸め整数平方根（`decide` で maxRecDepth 回避） -/
def isqrtCeilBin (n : Nat) : Nat → Nat → Nat → Nat
  | 0, _, hi => hi
  | fuel + 1, lo, hi =>
    if hi ≤ lo then hi
    else
      let mid := (lo + hi) / 2
      if n ≤ mid * mid then isqrtCeilBin n fuel lo mid
      else isqrtCeilBin n fuel (mid + 1) hi

theorem isqrtCeilBin_spec (n fuel lo hi : Nat) (h : n ≤ hi * hi) :
    n ≤ isqrtCeilBin n fuel lo hi * isqrtCeilBin n fuel lo hi := by
  induction fuel generalizing lo hi with
  | zero => simp only [isqrtCeilBin]; exact h
  | succ f ih =>
    unfold isqrtCeilBin
    by_cases hle : hi ≤ lo
    · simp only [hle, ↓reduceIte]; exact h
    · simp only [hle, ↓reduceIte]
      by_cases hmid : n ≤ ((lo + hi) / 2) * ((lo + hi) / 2)
      · simp only [hmid, ↓reduceIte]
        exact ih lo ((lo + hi) / 2) hmid
      · simp only [hmid, ↓reduceIte]
        exact ih (((lo + hi) / 2) + 1) hi h

def isqrtCeil (x : Int) : Int :=
  if x ≤ 0 then 0 else (isqrtCeilBin x.toNat 64 0 x.toNat : Int)

theorem isqrtCeil_nonneg (x : Int) : 0 ≤ isqrtCeil x := by
  unfold isqrtCeil; split <;> omega

theorem le_isqrtCeil_sq (x : Int) : x ≤ isqrtCeil x * isqrtCeil x := by
  unfold isqrtCeil
  split
  · omega
  · have hn : x.toNat ≤ x.toNat * x.toNat := by
      cases h : x.toNat with
      | zero => omega
      | succ m =>
        have h1 : 1 ≤ m + 1 := by omega
        have hmul := Nat.mul_le_mul_left (m + 1) h1
        rw [Nat.mul_one] at hmul
        exact hmul
    have hsq := isqrtCeilBin_spec x.toNat 64 0 x.toNat hn
    have hcast : (x.toNat : Int) ≤ (isqrtCeilBin x.toNat 64 0 x.toNat : Int) *
                                   (isqrtCeilBin x.toNat 64 0 x.toNat : Int) := by
      have h1 : (x.toNat : Int) ≤
          ((isqrtCeilBin x.toNat 64 0 x.toNat * isqrtCeilBin x.toNat 64 0 x.toNat : Nat) : Int) :=
        Int.ofNat_le.mpr hsq
      rw [natCast_mul_int] at h1
      exact h1
    omega

def sumFin : (n : Nat) → (Fin n → Int) → Int
  | 0, _ => 0
  | n + 1, f => f ⟨0, Nat.zero_lt_succ n⟩ + sumFin n (fun i => f i.succ)

theorem sumFin_add (n : Nat) (f g : Fin n → Int) :
    sumFin n (fun i => f i + g i) = sumFin n f + sumFin n g := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [sumFin]
    rw [ih (fun i => f i.succ) (fun i => g i.succ)]
    omega

theorem sumFin_sub (n : Nat) (f g : Fin n → Int) :
    sumFin n (fun i => f i - g i) = sumFin n f - sumFin n g := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [sumFin]
    rw [ih (fun i => f i.succ) (fun i => g i.succ)]
    omega

theorem sumFin_mul_left (n : Nat) (c : Int) (f : Fin n → Int) :
    sumFin n (fun i => c * f i) = c * sumFin n f := by
  induction n with
  | zero => simp [sumFin]
  | succ n ih =>
    simp only [sumFin]
    rw [ih (fun i => f i.succ), Int.mul_add]

theorem sumFin_nonneg (n : Nat) (f : Fin n → Int) (h : ∀ i, 0 ≤ f i) :
    0 ≤ sumFin n f := by
  induction n with
  | zero => simp [sumFin]
  | succ n ih =>
    simp only [sumFin]
    have h0 := h ⟨0, Nat.zero_lt_succ n⟩
    have hr := ih (fun i => f i.succ) (fun i => h i.succ)
    omega

theorem sumFin_le_sumFin (n : Nat) (f g : Fin n → Int) (h : ∀ i, f i ≤ g i) :
    sumFin n f ≤ sumFin n g := by
  induction n with
  | zero => simp [sumFin]
  | succ n ih =>
    simp only [sumFin]
    have h0 := h ⟨0, Nat.zero_lt_succ n⟩
    have hr := ih (fun i => f i.succ) (fun i => g i.succ) (fun i => h i.succ)
    omega

theorem sumFin_single_le (n : Nat) (f : Fin n → Int) (h : ∀ i, 0 ≤ f i) (k : Fin n) :
    f k ≤ sumFin n f := by
  induction n with
  | zero => exact Fin.elim0 k
  | succ n ih =>
    simp only [sumFin]
    cases k using Fin.cases with
    | zero =>
      have hr := sumFin_nonneg n (fun i => f i.succ) (fun i => h i.succ)
      have hzero : (0 : Fin (n + 1)) = ⟨0, Nat.zero_lt_succ n⟩ := rfl
      rw [hzero]
      omega
    | succ j =>
      have h0 := h ⟨0, Nat.zero_lt_succ n⟩
      have hj := ih (fun i => f i.succ) (fun i => h i.succ) j
      omega

theorem sumFin_const (n : Nat) (c : Int) :
    sumFin n (fun _ => c) = (n : Int) * c := by
  induction n with
  | zero => simp [sumFin]
  | succ n ih =>
    simp only [sumFin, ih]
    have hcast : ((n + 1 : Nat) : Int) = (n : Int) + 1 := by omega
    rw [hcast, Int.add_mul, Int.one_mul]
    omega

theorem sumFin_comm (m n : Nat) (f : Fin m → Fin n → Int) :
    sumFin m (fun i => sumFin n (fun j => f i j)) =
    sumFin n (fun j => sumFin m (fun i => f i j)) := by
  induction m with
  | zero =>
    simp only [sumFin]
    induction n with
    | zero => rfl
    | succ n ihn =>
      have ihn' := ihn (fun i j => f i j.succ)
      simp only [sumFin]
      omega
  | succ m ih =>
    simp only [sumFin]
    rw [ih (fun i j => f i.succ j)]
    rw [← sumFin_add]

/-- 命名付き部分和（`Nat.rec` モチーフ回避で完全安定） -/
def partialSum {D : Nat} (f : Fin D → Int) : (k : Nat) → k ≤ D → Int
  | 0, _ => 0
  | k + 1, hk => partialSum f k (Nat.le_of_lt hk) + f ⟨k, hk⟩

theorem partialSum_shift {D : Nat} (f : Fin (D + 1) → Int) :
    ∀ (k : Nat) (hk : k + 1 ≤ D + 1) (hk' : k ≤ D),
      partialSum f (k + 1) hk =
      f ⟨0, Nat.zero_lt_succ D⟩ + partialSum (fun i => f i.succ) k hk'
  | 0, hk, _ => by simp [partialSum]
  | k + 1, hk, hk' => by
    have ih := partialSum_shift f k (Nat.le_of_lt hk) (Nat.le_of_lt hk')
    have hsucc : f (⟨k, hk'⟩ : Fin D).succ = f ⟨k + 1, hk⟩ := rfl
    change partialSum f (k + 1) (Nat.le_of_lt hk) + f ⟨k + 1, hk⟩ =
           f ⟨0, Nat.zero_lt_succ D⟩ + (partialSum (fun i => f i.succ) k (Nat.le_of_lt hk') + f (⟨k, hk'⟩ : Fin D).succ)
    rw [ih, hsucc]
    omega

theorem partialSum_full : ∀ (D : Nat) (f : Fin D → Int),
    partialSum f D (Nat.le_refl D) = sumFin D f
  | 0, _ => rfl
  | D + 1, f => by
    simp only [sumFin]
    rw [partialSum_shift f D (Nat.le_refl (D + 1)) (Nat.le_refl D),
        partialSum_full D (fun i => f i.succ)]

def minFin : (n : Nat) → 0 < n → (Fin n → Int) → Int
  | 0, h, _ => absurd h (Nat.lt_irrefl 0)
  | 1, _, f => f ⟨0, Nat.zero_lt_one⟩
  | n + 2, _, f =>
      min (f ⟨0, Nat.zero_lt_succ (n + 1)⟩)
          (minFin (n + 1) (Nat.zero_lt_succ n) (fun i => f i.succ))

def maxFin : (n : Nat) → 0 < n → (Fin n → Int) → Int
  | 0, h, _ => absurd h (Nat.lt_irrefl 0)
  | 1, _, f => f ⟨0, Nat.zero_lt_one⟩
  | n + 2, _, f =>
      max (f ⟨0, Nat.zero_lt_succ (n + 1)⟩)
          (maxFin (n + 1) (Nat.zero_lt_succ n) (fun i => f i.succ))

theorem minFin_le : ∀ (n : Nat) (hn : 0 < n) (f : Fin n → Int) (i : Fin n),
    minFin n hn f ≤ f i
  | 0, h, _, _ => absurd h (Nat.lt_irrefl 0)
  | 1, _, f, i => by
      have hi : i = ⟨0, Nat.zero_lt_one⟩ := Fin.ext (by omega)
      subst hi; exact Int.le_refl _
  | n + 2, _, f, i => by
      simp only [minFin]
      cases i using Fin.cases with
      | zero =>
        have hzero : (0 : Fin (n + 2)) = ⟨0, Nat.zero_lt_succ (n + 1)⟩ := rfl
        rw [hzero]; omega
      | succ j =>
        have hj := minFin_le (n + 1) (Nat.zero_lt_succ n) (fun k => f k.succ) j
        omega

theorem le_maxFin : ∀ (n : Nat) (hn : 0 < n) (f : Fin n → Int) (i : Fin n),
    f i ≤ maxFin n hn f
  | 0, h, _, _ => absurd h (Nat.lt_irrefl 0)
  | 1, _, f, i => by
      have hi : i = ⟨0, Nat.zero_lt_one⟩ := Fin.ext (by omega)
      subst hi; exact Int.le_refl _
  | n + 2, _, f, i => by
      simp only [maxFin]
      cases i using Fin.cases with
      | zero =>
        have hzero : (0 : Fin (n + 2)) = ⟨0, Nat.zero_lt_succ (n + 1)⟩ := rfl
        rw [hzero]; omega
      | succ j =>
        have hj := le_maxFin (n + 1) (Nat.zero_lt_succ n) (fun k => f k.succ) j
        omega

theorem maxFin_nonneg (n : Nat) (hn : 0 < n) (f : Fin n → Int) (h : ∀ i, 0 ≤ f i) :
    0 ≤ maxFin n hn f :=
  Int.le_trans (h ⟨0, hn⟩) (le_maxFin n hn f ⟨0, hn⟩)

def dot {D : Nat} (q k : Fin D → Int) : Int :=
  sumFin D (fun d => q d * k d)

def absDot {D : Nat} (q k : Fin D → Int) : Int :=
  sumFin D (fun d => iabs (q d * k d))

def normSq {D : Nat} (x : Fin D → Int) : Int :=
  sumFin D (fun d => x d * x d)

def vecAdd {D : Nat} (a b : Fin D → Int) : Fin D → Int :=
  fun d => a d + b d

def vecSub {D : Nat} (a b : Fin D → Int) : Fin D → Int :=
  fun d => a d - b d

def vecScale {D : Nat} (s : Int) (x : Fin D → Int) : Fin D → Int :=
  fun d => s * x d

theorem normSq_nonneg {D : Nat} (x : Fin D → Int) : 0 ≤ normSq x :=
  sumFin_nonneg D (fun d => x d * x d) (fun d => sq_nonneg_int (x d))

theorem absDot_nonneg {D : Nat} (q k : Fin D → Int) : 0 ≤ absDot q k :=
  sumFin_nonneg D (fun d => iabs (q d * k d)) (fun _ => iabs_nonneg _)

theorem normSq_scale {D : Nat} (s : Int) (x : Fin D → Int) :
    normSq (vecScale s x) = (s * s) * normSq x := by
  unfold normSq vecScale
  rw [← sumFin_mul_left]
  congr 1; funext d
  rw [Int.mul_assoc, mul_left_comm_int (x d), ← Int.mul_assoc]

theorem dot_scale {D : Nat} (s : Int) (u v : Fin D → Int) :
    dot (vecScale s u) (vecScale s v) = (s * s) * dot u v := by
  unfold dot vecScale
  rw [← sumFin_mul_left]
  congr 1; funext d
  rw [Int.mul_assoc, mul_left_comm_int (u d), ← Int.mul_assoc]

theorem dot_sub_right {D : Nat} (q k c : Fin D → Int) :
    dot q k - dot q c = dot q (vecSub k c) := by
  unfold dot vecSub
  rw [← sumFin_sub]
  congr 1; funext d
  rw [Int.mul_sub]

/-- 除算なしの整数版 Cauchy–Schwarz 不等式: (⟨q, v⟩)² ≤ ‖q‖₂² · ‖v‖₂² -/
theorem cauchy_schwarz_sq {D : Nat} (q v : Fin D → Int) :
    dot q v * dot q v ≤ normSq q * normSq v := by
  let A := normSq q
  let B := dot q v
  have hA : 0 ≤ A := normSq_nonneg q
  by_cases hA0 : A = 0
  · have hq0 : ∀ d : Fin D, q d = 0 := by
      intro d
      have hle : q d * q d ≤ A :=
        sumFin_single_le D (fun i => q i * q i) (fun i => sq_nonneg_int (q i)) d
      have hsq0 : q d * q d = 0 := by have hnn := sq_nonneg_int (q d); omega
      by_cases hqd : q d = 0
      · exact hqd
      · by_cases hpos : 0 < q d
        · have : 0 < q d * q d := Int.mul_pos hpos hpos; omega
        · have hneg : 0 < -q d := by omega
          have : 0 < (-q d) * (-q d) := Int.mul_pos hneg hneg
          rw [Int.neg_mul, Int.mul_neg, Int.neg_neg] at this; omega
    have hB0 : B = 0 := by
      change sumFin D (fun d => q d * v d) = 0
      have hfun : (fun d => q d * v d) = (fun _ => (0 : Int)) := by
        funext d; rw [hq0 d, Int.zero_mul]
      rw [hfun, sumFin_const]; omega
    change B * B ≤ A * normSq v
    rw [hB0, hA0]; omega
  · have hApos : 0 < A := by omega
    have hsum_nn : 0 ≤ sumFin D (fun d => (A * v d - B * q d) * (A * v d - B * q d)) :=
      sumFin_nonneg D _ (fun d => sq_nonneg_int _)
    have hexp :
        sumFin D (fun d => (A * v d - B * q d) * (A * v d - B * q d)) =
          A * (A * normSq v - B * B) := by
      have hterm :
          (fun d => (A * v d - B * q d) * (A * v d - B * q d)) =
          (fun d => (A * A) * (v d * v d) - (2 * A * B) * (q d * v d) + (B * B) * (q d * q d)) := by
        funext d
        have h1 : (A * v d - B * q d) * (A * v d - B * q d) =
            (A * v d) * (A * v d) - (A * v d) * (B * q d) -
            ((B * q d) * (A * v d) - (B * q d) * (B * q d)) := by
          rw [Int.sub_mul, Int.mul_sub, Int.mul_sub]
        have h2 : (A * v d) * (A * v d) = (A * A) * (v d * v d) := by
          rw [Int.mul_assoc, mul_left_comm_int (v d), ← Int.mul_assoc]
        have h3 : (B * q d) * (B * q d) = (B * B) * (q d * q d) := by
          rw [Int.mul_assoc, mul_left_comm_int (q d), ← Int.mul_assoc]
        have h4 : (A * v d) * (B * q d) = (A * B) * (q d * v d) := by
          rw [Int.mul_assoc, mul_left_comm_int (v d), Int.mul_comm (v d) (q d), ← Int.mul_assoc]
        have h5 : (B * q d) * (A * v d) = (A * B) * (q d * v d) := by
          rw [Int.mul_comm (B * q d), h4]
        have h6 : (2 * A * B) * (q d * v d) = (A * B) * (q d * v d) + (A * B) * (q d * v d) := by
          have : 2 * A * B = A * B + A * B := by rw [Int.mul_assoc]; omega
          rw [this, Int.add_mul]
        rw [h1, h2, h3, h4, h5, h6]; omega
      rw [hterm, sumFin_add, sumFin_sub, sumFin_mul_left, sumFin_mul_left, sumFin_mul_left]
      change (A * A) * normSq v - (2 * A * B) * B + (B * B) * A = A * (A * normSq v - B * B)
      have h1 : (A * A) * normSq v = A * (A * normSq v) := Int.mul_assoc A A (normSq v)
      have h2 : (B * B) * A = A * (B * B) := Int.mul_comm (B * B) A
      have h3 : (2 * A * B) * B = A * (B * B) + A * (B * B) := by
        have : 2 * A * B = A * B + A * B := by rw [Int.mul_assoc]; omega
        rw [this, Int.add_mul, Int.mul_assoc]
      rw [h1, h2, h3, Int.mul_sub]; omega
    rw [hexp] at hsum_nn
    by_cases hle : B * B ≤ A * normSq v
    · exact hle
    · have hneg : 0 < B * B - A * normSq v := by omega
      have hprod : 0 < A * (B * B - A * normSq v) := Int.mul_pos hApos hneg
      have hrev : A * (A * normSq v - B * B) = -(A * (B * B - A * normSq v)) := by
        rw [Int.mul_sub, Int.mul_sub]; omega
      omega

theorem dot_le_of_sq_le {x b : Int} (hb : 0 ≤ b) (hsq : x * x ≤ b * b) : x ≤ b := by
  by_cases hle : x ≤ b
  · exact hle
  · have hx : 0 < x := by omega
    have h1 : b * b ≤ b * x := Int.mul_le_mul_of_nonneg_left (by omega) hb
    have h2 : b * x < x * x := by
      have : 0 < (x - b) * x := Int.mul_pos (by omega) hx
      rw [Int.sub_mul] at this; omega
    omega

theorem iabs_le_of_sq_le {x b : Int} (hb : 0 ≤ b) (hsq : x * x ≤ b * b) : iabs x ≤ b := by
  have h1 : x ≤ b := dot_le_of_sq_le hb hsq
  have h2 : -x ≤ b := by
    apply dot_le_of_sq_le hb
    rw [Int.neg_mul, Int.mul_neg, Int.neg_neg]; exact hsq
  unfold iabs; split <;> omega

theorem iabs_dot_le {D : Nat} (u v : Fin D → Int) (bu bv : Int)
    (hbu : 0 ≤ bu) (hbv : 0 ≤ bv)
    (hu : normSq u ≤ bu * bu) (hv : normSq v ≤ bv * bv) :
    iabs (dot u v) ≤ bu * bv := by
  apply iabs_le_of_sq_le (Int.mul_nonneg hbu hbv)
  have hcs := cauchy_schwarz_sq u v
  have h1 : normSq u * normSq v ≤ (bu * bu) * (bv * bv) :=
    Int.le_trans
      (Int.mul_le_mul_of_nonneg_right hu (normSq_nonneg v))
      (Int.mul_le_mul_of_nonneg_left hv (Int.mul_nonneg hbu hbu))
  have h2 : (bu * bu) * (bv * bv) = (bu * bv) * (bu * bv) := by
    rw [Int.mul_assoc, mul_left_comm_int bu bv, ← Int.mul_assoc]
  exact Int.le_trans hcs (h2 ▸ h1)

theorem norm_add_sq_le_mul {D : Nat} (u v : Fin D → Int) (A B M : Int)
    (hA : 0 ≤ A) (hB : 0 ≤ B) (hM : 0 ≤ M)
    (hu : normSq u ≤ (A * A) * M) (hv : normSq v ≤ (B * B) * M) :
    normSq (vecAdd u v) ≤ ((A + B) * (A + B)) * M := by
  have hexp : normSq (vecAdd u v) = normSq u + 2 * dot u v + normSq v := by
    unfold normSq vecAdd dot
    rw [← sumFin_mul_left, ← sumFin_add, ← sumFin_add]
    congr 1; funext d
    rw [Int.add_mul, Int.mul_add, Int.mul_add, Int.mul_comm (v d) (u d)]; omega
  have hdot_sq : dot u v * dot u v ≤ ((A * B) * M) * ((A * B) * M) := by
    have hcs := cauchy_schwarz_sq u v
    have h1 := Int.le_trans
      (Int.mul_le_mul_of_nonneg_right hu (normSq_nonneg v))
      (Int.mul_le_mul_of_nonneg_left hv (Int.mul_nonneg (Int.mul_nonneg hA hA) hM))
    have h2 : ((A * A) * M) * ((B * B) * M) = ((A * B) * M) * ((A * B) * M) := by
      rw [Int.mul_assoc, mul_left_comm_int M (B * B), ← Int.mul_assoc]
      have p1 : (A * A) * (B * B) = (A * B) * (A * B) := by
        rw [Int.mul_assoc, mul_left_comm_int A B, ← Int.mul_assoc]
      rw [p1, Int.mul_assoc, mul_left_comm_int (A * B) M, ← Int.mul_assoc]
    exact Int.le_trans hcs (h2 ▸ h1)
  have hdot : dot u v ≤ (A * B) * M :=
    dot_le_of_sq_le (Int.mul_nonneg (Int.mul_nonneg hA hB) hM) hdot_sq
  have hrhs : ((A + B) * (A + B)) * M = (A * A) * M + 2 * ((A * B) * M) + (B * B) * M := by
    rw [Int.add_mul, Int.mul_add, Int.mul_add, Int.mul_comm B A,
        Int.add_mul, Int.add_mul, Int.add_mul]; omega
  rw [hexp, hrhs]; omega

theorem componentwise_to_normSq_bound {D : Nat} (S u : Int) (delta z : Fin D → Int)
    (hS : 0 < S) (hu : 0 ≤ u)
    (hcomp : ∀ d : Fin D, S * iabs (delta d) ≤ u * iabs (z d)) :
    (S * S) * normSq delta ≤ (u * u) * normSq z := by
  unfold normSq
  rw [← sumFin_mul_left, ← sumFin_mul_left]
  refine sumFin_le_sumFin D _ _ (fun d => ?_)
  have hc := hcomp d
  have hL : 0 ≤ S * iabs (delta d) := Int.mul_nonneg (by omega) (iabs_nonneg _)
  have hsq : (S * iabs (delta d)) * (S * iabs (delta d)) ≤ (u * iabs (z d)) * (u * iabs (z d)) :=
    Int.le_trans
      (Int.mul_le_mul_of_nonneg_left hc hL)
      (Int.mul_le_mul_of_nonneg_right hc (Int.mul_nonneg hu (iabs_nonneg _)))
  have h1 : (S * iabs (delta d)) * (S * iabs (delta d)) = (S * S) * (delta d * delta d) := by
    rw [Int.mul_assoc, mul_left_comm_int (iabs (delta d)) S, ← Int.mul_assoc, iabs_sq]
  have h2 : (u * iabs (z d)) * (u * iabs (z d)) = (u * u) * (z d * z d) := by
    rw [Int.mul_assoc, mul_left_comm_int (iabs (z d)) u, ← Int.mul_assoc, iabs_sq]
  rw [← h1, ← h2]; exact hsq

/--
  成分ごとの FTZ/非正規化数込み丸め公理 `S * |δ_d| ≤ u * |z_d| + S * η` から
  L2 ノルム²誤差 `S² * ‖δ‖² ≤ (u * Z + S * isqrtCeil D * η)²` を導出（`‖z‖² ≤ Z²`）。
-/
theorem componentwise_total_to_normSq_bound {D : Nat} (S u η Z : Int) (delta z : Fin D → Int)
    (hS : 0 < S) (hu : 0 ≤ u) (hη : 0 ≤ η) (hZ : 0 ≤ Z)
    (hz : normSq z ≤ Z * Z)
    (hcomp : ∀ d : Fin D, S * iabs (delta d) ≤ u * iabs (z d) + S * η) :
    (S * S) * normSq delta ≤
      (u * Z + S * (isqrtCeil (D : Int) * η)) * (u * Z + S * (isqrtCeil (D : Int) * η)) := by
  let sqD := isqrtCeil (D : Int)
  have hsqD_nn : 0 ≤ sqD := isqrtCeil_nonneg _
  have hD_le : (D : Int) ≤ sqD * sqD := le_isqrtCeil_sq _
  -- Cauchy-Schwarz on (|z_d|, 1): ∑ |z_d| ≤ Z * sqD
  have hsum_abs_le : sumFin D (fun d => iabs (z d)) ≤ Z * sqD := by
    have hdot_eq : dot (fun d => iabs (z d)) (fun _ => 1) = sumFin D (fun d => iabs (z d)) := by
      unfold dot; congr 1; funext d; rw [Int.mul_one]
    have hns_abs : normSq (fun d => iabs (z d)) = normSq z := by
      unfold normSq; congr 1; funext d; exact iabs_sq (z d)
    have hns_one : normSq (fun _ : Fin D => (1 : Int)) = (D : Int) := by
      unfold normSq; simp [sumFin_const]
    have hcs := iabs_dot_le (fun d => iabs (z d)) (fun _ => 1) Z sqD hZ hsqD_nn
      (hns_abs ▸ hz) (hns_one ▸ hD_le)
    rw [hdot_eq] at hcs
    exact Int.le_trans (le_iabs_self _) hcs
  -- 項ごとの2乗を合計: ∑ (S |δ_d|)² ≤ ∑ (u |z_d| + S η)²
  have hsum_sq : (S * S) * normSq delta ≤
      sumFin D (fun d => (u * iabs (z d) + S * η) * (u * iabs (z d) + S * η)) := by
    unfold normSq; rw [← sumFin_mul_left]
    refine sumFin_le_sumFin D _ _ (fun d => ?_)
    have hc := hcomp d
    have hL : 0 ≤ S * iabs (delta d) := Int.mul_nonneg (by omega) (iabs_nonneg _)
    have hR : 0 ≤ u * iabs (z d) + S * η :=
      Int.add_nonneg (Int.mul_nonneg hu (iabs_nonneg _)) (Int.mul_nonneg (by omega) hη)
    have hsq := Int.le_trans (Int.mul_le_mul_of_nonneg_left hc hL) (Int.mul_le_mul_of_nonneg_right hc hR)
    have h1 : (S * iabs (delta d)) * (S * iabs (delta d)) = (S * S) * (delta d * delta d) := by
      rw [Int.mul_assoc, mul_left_comm_int (iabs (delta d)) S, ← Int.mul_assoc, iabs_sq]
    exact h1 ▸ hsq
  have hexp :
      sumFin D (fun d => (u * iabs (z d) + S * η) * (u * iabs (z d) + S * η)) =
      (u * u) * normSq z + (2 * u * (S * η)) * sumFin D (fun d => iabs (z d)) +
      (D : Int) * ((S * η) * (S * η)) := by
    have hterm :
        (fun d => (u * iabs (z d) + S * η) * (u * iabs (z d) + S * η)) =
        (fun d => (u * u) * (z d * z d) + (2 * u * (S * η)) * iabs (z d) + (S * η) * (S * η)) := by
      funext d
      rw [Int.add_mul, Int.mul_add, Int.mul_add]
      have p1 : (u * iabs (z d)) * (u * iabs (z d)) = (u * u) * (z d * z d) := by
        rw [Int.mul_assoc, mul_left_comm_int (iabs (z d)) u, ← Int.mul_assoc, iabs_sq]
      have p2 : (u * iabs (z d)) * (S * η) = (u * (S * η)) * iabs (z d) := by
        rw [Int.mul_assoc, Int.mul_comm (iabs (z d)) (S * η), ← Int.mul_assoc]
      have p3 : (S * η) * (u * iabs (z d)) = (u * (S * η)) * iabs (z d) := by
        rw [Int.mul_comm (S * η), p2]
      have p4 : (2 * u * (S * η)) * iabs (z d) =
          (u * (S * η)) * iabs (z d) + (u * (S * η)) * iabs (z d) := by
        have : 2 * u * (S * η) = u * (S * η) + u * (S * η) := by rw [Int.mul_assoc]; omega
        rw [this, Int.add_mul]
      rw [p1, p2, p3, p4]; omega
    rw [hterm, sumFin_add, sumFin_add, sumFin_mul_left, sumFin_mul_left, sumFin_const]
    rfl
  have h1 := Int.mul_le_mul_of_nonneg_left hz (Int.mul_nonneg hu hu)
  have h2 := Int.mul_le_mul_of_nonneg_left hsum_abs_le
    (Int.mul_nonneg (Int.mul_nonneg (by omega : 0 ≤ (2 : Int)) hu) (Int.mul_nonneg (by omega : 0 ≤ S) hη))
  have h3 := Int.mul_le_mul_of_nonneg_right hD_le (sq_nonneg_int (S * η))
  have hrhs :
      (u * u) * (Z * Z) + (2 * u * (S * η)) * (Z * sqD) + (sqD * sqD) * ((S * η) * (S * η)) =
      (u * Z + S * (sqD * η)) * (u * Z + S * (sqD * η)) := by
    rw [Int.add_mul, Int.mul_add, Int.mul_add]
    have q1 : (u * Z) * (u * Z) = (u * u) * (Z * Z) := by
      rw [Int.mul_assoc, mul_left_comm_int Z u, ← Int.mul_assoc]
    have q2 : (S * (sqD * η)) * (S * (sqD * η)) = (sqD * sqD) * ((S * η) * (S * η)) := by
      have s1 : S * (sqD * η) = sqD * (S * η) := mul_left_comm_int S sqD η
      rw [s1, Int.mul_assoc, mul_left_comm_int (S * η) sqD, ← Int.mul_assoc]
    have q3 : (u * Z) * (S * (sqD * η)) = (u * (S * η)) * (Z * sqD) := by
      have s1 : S * (sqD * η) = (S * η) * sqD := by rw [Int.mul_comm sqD η, ← Int.mul_assoc]
      rw [s1, Int.mul_assoc, mul_left_comm_int Z (S * η), ← Int.mul_assoc, Int.mul_assoc u (S * η)]
    have q4 : (S * (sqD * η)) * (u * Z) = (u * (S * η)) * (Z * sqD) := by
      rw [Int.mul_comm (S * (sqD * η)), q3]
    have q5 : (2 * u * (S * η)) * (Z * sqD) =
        (u * (S * η)) * (Z * sqD) + (u * (S * η)) * (Z * sqD) := by
      have : 2 * u * (S * η) = u * (S * η) + u * (S * η) := by rw [Int.mul_assoc]; omega
      rw [this, Int.add_mul]
    rw [q1, q2, q3, q4, q5]; omega
  rw [hexp] at hsum_sq
  have hcomb := Int.add_le_add (Int.add_le_add h1 h2) h3
  rw [hrhs] at hcomb
  exact Int.le_trans hsum_sq hcomb

/-! ## Layer 1: 統一第一原理公理（IEEE 754 ULP 格子丸め ⇒ 相対丸め法則 ⇒ トレース） -/

/-- 自然数上の最近接偶数丸め（`Nat.div_add_mod` / `Nat.mod_lt` のみ使用で全 Lean 4 版完全互換） -/
def roundNearestEvenNat (n s : Nat) : Nat :=
  if 2 * (n % s) < s then (n / s) * s
  else if s < 2 * (n % s) then ((n / s) + 1) * s
  else if (n / s) % 2 == 0 then (n / s) * s else ((n / s) + 1) * s

/-- 第一原理 1: IEEE 754 最近接偶数丸め格子（全符号付き整数対応・符号対称 `fl(-x) = -fl(x)`） -/
def roundNearestEven (x step : Int) : Int :=
  if 0 ≤ x then (roundNearestEvenNat x.toNat step.toNat : Int)
  else -(roundNearestEvenNat (-x).toNat step.toNat : Int)

theorem roundNearestEvenNat_nearest (n s : Nat) (hs : 0 < s) :
    2 * iabs ((n : Int) - (roundNearestEvenNat n s : Int)) ≤ (s : Int) := by
  have hdiv : s * (n / s) + n % s = n := Nat.div_add_mod n s
  have hmod : n % s < s := Nat.mod_lt n hs
  have hdivI : (s : Int) * ((n / s : Nat) : Int) + ((n % s : Nat) : Int) = (n : Int) := by
    have hm := natCast_mul_int s (n / s)
    omega
  unfold roundNearestEvenNat
  by_cases h1 : 2 * (n % s) < s
  · simp only [h1, ↓reduceIte]
    have hmul := natCast_mul_int (n / s) s
    have hcomm : ((n / s : Nat) : Int) * (s : Int) = (s : Int) * ((n / s : Nat) : Int) := Int.mul_comm _ _
    unfold iabs; rw [hmul, hcomm]; split <;> omega
  · simp only [h1, ↓reduceIte]
    by_cases h2 : s < 2 * (n % s)
    · simp only [h2, ↓reduceIte]
      have hmul := natCast_mul_int ((n / s) + 1) s
      have hadd1 : (((n / s) + 1 : Nat) : Int) = ((n / s : Nat) : Int) + 1 := by omega
      have hexp : (((n / s) + 1 : Nat) : Int) * (s : Int) = (s : Int) * ((n / s : Nat) : Int) + (s : Int) := by
        rw [hadd1, Int.add_mul, Int.one_mul, Int.mul_comm]
      unfold iabs; rw [hmul, hexp]; split <;> omega
    · simp only [h2, ↓reduceIte]
      by_cases h3 : ((n / s) % 2 == 0) = true
      · simp only [h3, ↓reduceIte]
        have hmul := natCast_mul_int (n / s) s
        have hcomm : ((n / s : Nat) : Int) * (s : Int) = (s : Int) * ((n / s : Nat) : Int) := Int.mul_comm _ _
        unfold iabs; rw [hmul, hcomm]; split <;> omega
      · have h3f : ((n / s) % 2 == 0) = false := by
          cases h : ((n / s) % 2 == 0)
          · rfl
          · exfalso; exact h3 h
        simp only [h3f, Bool.false_eq_true, ↓reduceIte]
        have hmul := natCast_mul_int ((n / s) + 1) s
        have hadd1 : (((n / s) + 1 : Nat) : Int) = ((n / s : Nat) : Int) + 1 := by omega
        have hexp : (((n / s) + 1 : Nat) : Int) * (s : Int) = (s : Int) * ((n / s : Nat) : Int) + (s : Int) := by
          rw [hadd1, Int.add_mul, Int.one_mul, Int.mul_comm]
        unfold iabs; rw [hmul, hexp]; split <;> omega

theorem roundNearestEven_nearest (x step : Int) (hstep : 0 < step) :
    2 * iabs (x - roundNearestEven x step) ≤ step := by
  have hst : (step.toNat : Int) = step := by omega
  have hsp : 0 < step.toNat := by omega
  unfold roundNearestEven
  by_cases hx : 0 ≤ x
  · simp only [hx, ↓reduceIte]
    have hxn : (x.toNat : Int) = x := by omega
    have h := roundNearestEvenNat_nearest x.toNat step.toNat hsp
    rw [hxn, hst] at h; exact h
  · simp only [hx, ↓reduceIte]
    have hxn : ((-x).toNat : Int) = -x := by omega
    have h := roundNearestEvenNat_nearest (-x).toNat step.toNat hsp
    rw [hxn, hst] at h
    have hsym : iabs (x - -(roundNearestEvenNat (-x).toNat step.toNat : Int)) =
        iabs (-x - (roundNearestEvenNat (-x).toNat step.toNat : Int)) := by
      have heq : x - -(roundNearestEvenNat (-x).toNat step.toNat : Int) =
          -(-x - (roundNearestEvenNat (-x).toNat step.toNat : Int)) := by omega
      rw [heq, iabs_neg]
    rw [hsym]; exact h

theorem roundNearestEvenNat_tie_even (m h : Nat) (hh : 0 < h) :
    ∃ k : Nat, roundNearestEvenNat (m * (2 * h) + h) (2 * h) = (2 * k) * (2 * h) := by
  let n := m * (2 * h) + h
  have hdiv : (2 * h) * (n / (2 * h)) + n % (2 * h) = m * (2 * h) + h := Nat.div_add_mod n (2 * h)
  have hmod : n % (2 * h) < 2 * h := Nat.mod_lt n (by omega)
  have hq : n / (2 * h) = m := by
    by_cases hlt : n / (2 * h) < m
    · have : (2 * h) * (n / (2 * h) + 1) ≤ (2 * h) * m := Nat.mul_le_mul_left (2 * h) hlt
      rw [Nat.mul_add, Nat.mul_one, Nat.mul_comm (2 * h) m] at this
      omega
    · by_cases hgt : m < n / (2 * h)
      · have : (2 * h) * (m + 1) ≤ (2 * h) * (n / (2 * h)) := Nat.mul_le_mul_left (2 * h) hgt
        rw [Nat.mul_add, Nat.mul_one, Nat.mul_comm (2 * h) m] at this
        omega
      · omega
  have hr : n % (2 * h) = h := by
    rw [hq, Nat.mul_comm (2 * h) m] at hdiv; omega
  unfold roundNearestEvenNat
  dsimp only [n] at hq hr
  rw [hq, hr]
  have hlt1 : ¬ (2 * h < 2 * h) := by omega
  simp only [hlt1, ↓reduceIte]
  by_cases hev : m % 2 = 0
  · simp only [hev, beq_self_eq_true, ↓reduceIte]
    exact ⟨m / 2, by congr 1; omega⟩
  · have hneq : (m % 2 == 0) = false := by
      cases hb : (m % 2 == 0)
      · rfl
      · exfalso; exact hev (beq_iff_eq.mp hb)
    simp only [hneq, Bool.false_eq_true, ↓reduceIte]
    exact ⟨(m + 1) / 2, by congr 1; omega⟩

theorem roundNearestEven_tie_even (g half : Int) (hh : 0 < half) :
    ∃ k : Int, roundNearestEven (g * (2 * half) + half) (2 * half) = (2 * k) * (2 * half) := by
  have h2h : (2 * half).toNat = 2 * half.toNat := by omega
  have hhh : 0 < half.toNat := by omega
  unfold roundNearestEven
  by_cases hx : 0 ≤ g * (2 * half) + half
  · simp only [hx, ↓reduceIte]
    have hg0 : 0 ≤ g := by
      by_cases h : 0 ≤ g
      · exact h
      · have hle : g ≤ -1 := by omega
        have hm := Int.mul_le_mul_of_nonneg_right hle (by omega : 0 ≤ 2 * half)
        rw [Int.neg_one_mul] at hm; omega
    have hnx : (g * (2 * half) + half).toNat = g.toNat * (2 * half.toNat) + half.toNat := by
      have hg_eq : (g.toNat : Int) = g := by omega
      have h2h_eq : ((2 * half.toNat : Nat) : Int) = 2 * half := by omega
      have hm : ((g.toNat * (2 * half.toNat) : Nat) : Int) = g * (2 * half) := by
        rw [natCast_mul_int, hg_eq, h2h_eq]
      omega
    rw [h2h, hnx]
    rcases roundNearestEvenNat_tie_even g.toNat half.toNat hhh with ⟨k, hk⟩
    rw [hk]
    refine ⟨(k : Int), ?_⟩
    rw [natCast_mul_int, natCast_mul_int]
    have hk2 : ((2 : Nat) : Int) = 2 := rfl
    have hstep : ((2 * half.toNat : Nat) : Int) = 2 * half := by omega
    rw [hk2, hstep]
  · simp only [hx, ↓reduceIte]
    have hg1 : g ≤ -1 := by
      by_cases h : g ≤ -1
      · exact h
      · have hge : 0 ≤ g := by omega
        have hm := Int.mul_nonneg hge (by omega : 0 ≤ 2 * half)
        omega
    have hnx : (-(g * (2 * half) + half)).toNat = ((-g - 1).toNat) * (2 * half.toNat) + half.toNat := by
      have hg_eq : (((-g - 1).toNat : Nat) : Int) = -g - 1 := by omega
      have h2h_eq : ((2 * half.toNat : Nat) : Int) = 2 * half := by omega
      have hm : (((-g - 1).toNat * (2 * half.toNat) : Nat) : Int) = (-g - 1) * (2 * half) := by
        rw [natCast_mul_int, hg_eq, h2h_eq]
      have heq : -(g * (2 * half) + half) = (-g - 1) * (2 * half) + half := by
        rw [Int.sub_mul, Int.neg_mul, Int.one_mul]; omega
      omega
    rw [h2h, hnx]
    rcases roundNearestEvenNat_tie_even (-g - 1).toNat half.toNat hhh with ⟨k, hk⟩
    rw [hk]
    refine ⟨-(k : Int), ?_⟩
    rw [natCast_mul_int, natCast_mul_int]
    have hk2 : ((2 : Nat) : Int) = 2 := rfl
    have hstep : ((2 * half.toNat : Nat) : Int) = 2 * half := by omega
    rw [hk2, hstep, Int.mul_neg 2 (k : Int), Int.neg_mul (2 * (k : Int)) (2 * half)]

/--
  統一橋渡し定理（ULP 格子丸め ⇒ スカラー相対丸め法則）:
  binade 下限 `B > 0` と ULP 幅 `step > 0` が `S * step ≤ 2 * u * B`
  （IEEE 754 binary32 では `S = 2^24, u = 1, B = 2^e, step = 2^(e-23)` で厳密等号）を満たすとき、
  `|x| ≥ B` なる任意の `x` に対し、`roundNearestEven x step` は相対丸め法則
    `S * |roundNearestEven x step - x| ≤ u * |x|`
  を必ず満たす。これにより ULP 格子モデルと Higham 相対誤差モデルが単一公理系へ統合される。
-/
theorem binade_grid_implies_relative_rounding
    (x step B S u : Int)
    (hstep : 0 < step) (hS : 0 < S) (hu : 0 ≤ u)
    (hbinade : S * step ≤ 2 * u * B)
    (hx : B ≤ iabs x) :
    S * iabs (roundNearestEven x step - x) ≤ u * iabs x := by
  have hnear := roundNearestEven_nearest x step hstep
  have hsym : iabs (roundNearestEven x step - x) = iabs (x - roundNearestEven x step) := by
    have : roundNearestEven x step - x = -(x - roundNearestEven x step) := by omega
    rw [this, iabs_neg]
  rw [hsym]
  have h1 : S * (2 * iabs (x - roundNearestEven x step)) ≤ S * step :=
    Int.mul_le_mul_of_nonneg_left hnear (by omega)
  have h2 : 2 * u * B ≤ 2 * u * iabs x :=
    Int.mul_le_mul_of_nonneg_left hx (by omega)
  have h3 := Int.le_trans (Int.le_trans h1 hbinade) h2
  have hL : S * (2 * iabs (x - roundNearestEven x step)) = 2 * (S * iabs (x - roundNearestEven x step)) := by
    rw [mul_left_comm_int]
  have hR : 2 * u * iabs x = 2 * (u * iabs x) := Int.mul_assoc 2 u (iabs x)
  rw [hL, hR] at h3
  omega

/--
  第一原理 1B（正規数＋非正規化数/FTZ 統合丸め法則 — `B ≤ |x|` 制約の反例を完全封鎖）:
  `B ≤ |x|`（正規数領域）では `roundNearestEven` により相対誤差 `u/S` 以下、
  `|x| < B`（非正規化数・アンダーフロー・FTZ 領域）では絶対誤差 `η ≥ 0` 以下（FTZ なら `η = B`、
  段階的アンダーフローなら `η = step_sub / 2`）を満たす任意の丸め関数 `fl` に対し、
  **すべての整数 `x` について例外なく**:
    `S * |fl x - x| ≤ u * |x| + S * η`
  が成り立つ（HIGHAM-CE-2 / FTZ 絶対誤差項の第一原理導出）。
-/
theorem ieee754_total_rounding_law
    (fl : Int → Int) (x step B S u η : Int)
    (hstep : 0 < step) (hS : 0 < S) (hu : 0 ≤ u) (hη : 0 ≤ η)
    (hbinade : S * step ≤ 2 * u * B)
    (hnormal : B ≤ iabs x → fl x = roundNearestEven x step)
    (hsub : iabs x < B → iabs (fl x - x) ≤ η) :
    S * iabs (fl x - x) ≤ u * iabs x + S * η := by
  by_cases hnorm : B ≤ iabs x
  · rw [hnormal hnorm]
    have hrel := binade_grid_implies_relative_rounding x step B S u hstep hS hu hbinade hnorm
    have hSη : 0 ≤ S * η := Int.mul_nonneg (by omega) hη
    omega
  · have hlt : iabs x < B := by omega
    have h1 := Int.mul_le_mul_of_nonneg_left (hsub hlt) (by omega : 0 ≤ S)
    have hux : 0 ≤ u * iabs x := Int.mul_nonneg hu (iabs_nonneg x)
    omega

/-- 公理 2: スケール付き直交変換 -/
structure ScaledOrthogonalMap (D : Nat) where
  apply : (Fin D → Int) → (Fin D → Int)
  scaleSq : Int
  scaleSq_pos : 0 < scaleSq
  inner_scaling : ∀ x y, dot (apply x) (apply y) = scaleSq * dot x y

def fwht2 : ScaledOrthogonalMap 2 where
  apply := fun x i =>
    match i with
    | ⟨0, _⟩ => x ⟨0, by omega⟩ + x ⟨1, by omega⟩
    | ⟨1, _⟩ => x ⟨0, by omega⟩ - x ⟨1, by omega⟩
  scaleSq := 2
  scaleSq_pos := by omega
  inner_scaling := by
    intro x y
    unfold dot sumFin
    change (x ⟨0, by omega⟩ + x ⟨1, by omega⟩) * (y ⟨0, by omega⟩ + y ⟨1, by omega⟩) +
           ((x ⟨0, by omega⟩ - x ⟨1, by omega⟩) * (y ⟨0, by omega⟩ - y ⟨1, by omega⟩) + 0) =
           2 * (x ⟨0, by omega⟩ * y ⟨0, by omega⟩ + (x ⟨1, by omega⟩ * y ⟨1, by omega⟩ + 0))
    rw [Int.add_mul, Int.mul_add, Int.mul_add, Int.sub_mul, Int.mul_sub, Int.mul_sub,
        Int.mul_add, Int.mul_add, Int.mul_zero]
    omega

/-- 公理 3: スカラー成分丸め付き m 段直交バタフライトレース -/
structure RoundedButterflyTrace (D m : Nat) (S u K : Int) where
  stage : Nat → (Fin D → Int) → (Fin D → Int)
  stage_scale : ∀ t v, normSq (stage t v) = K * normSq v
  stage_lin : ∀ t a b, vecSub (stage t a) (stage t b) = stage t (vecSub a b)
  exactState : Nat → (Fin D → Int)
  compState  : Nat → (Fin D → Int)
  delta      : Nat → (Fin D → Int)
  init_eq    : compState 0 = exactState 0
  exact_step : ∀ t, exactState (t + 1) = stage t (exactState t)
  comp_step  : ∀ t, compState (t + 1) = vecAdd (stage t (compState t)) (delta t)
  scalar_round : ∀ t (d : Fin D), S * iabs (delta t d) ≤ u * iabs (stage t (compState t) d)

/-- `fwht2` の厳密反復（`fwht2` は非べき等なので再帰定義することで全段 `t : Nat` で整合） -/
def fwht2Iter (x : Fin 2 → Int) : Nat → (Fin 2 → Int)
  | 0 => x
  | t + 1 => fwht2.apply (fwht2Iter x t)

def fwht2_exact_trace (x : Fin 2 → Int) (S u : Int) (hu : 0 ≤ u) :
    RoundedButterflyTrace 2 1 S u 2 where
  stage := fun _ v => fwht2.apply v
  stage_scale := fun _ v => fwht2.inner_scaling v v
  stage_lin := fun _ a b => by
    funext d; rcases d with ⟨v, hv⟩
    match v, hv with
    | 0, _ => simp [fwht2, vecSub]; omega
    | 1, _ => simp [fwht2, vecSub]; omega
    | _ + 2, h => omega
  exactState := fwht2Iter x
  compState  := fwht2Iter x
  delta      := fun _ _ => 0
  init_eq    := rfl
  exact_step := fun _ => rfl
  comp_step  := fun t => by funext d; simp [fwht2Iter, vecAdd]
  scalar_round := fun _ d => by
    have h0 : iabs 0 = 0 := rfl
    rw [h0, Int.mul_zero]
    exact Int.mul_nonneg hu (iabs_nonneg _)

/-- 公理 4: スカラー FMA 丸め付き内積計算トレース -/
structure RoundedDotTrace (D : Nat) (S u : Int) (a b : Fin D → Int) where
  acc : (k : Nat) → k ≤ D → Int
  err : (k : Nat) → (hk : k < D) → Int
  acc_zero : acc 0 (Nat.zero_le D) = 0
  acc_step : ∀ (k : Nat) (hk : k < D),
    acc (k + 1) hk = acc k (Nat.le_of_lt hk) + a ⟨k, hk⟩ * b ⟨k, hk⟩ + err k hk
  fma_round : ∀ (k : Nat) (hk : k < D),
    S * iabs (err k hk) ≤ u * (iabs (acc k (Nat.le_of_lt hk)) + iabs (a ⟨k, hk⟩ * b ⟨k, hk⟩))

/-- 非空性証人: 無誤差 FMA 内積トレース -/
def exactDotTrace {D : Nat} (S u : Int) (hu : 0 ≤ u) (a b : Fin D → Int) :
    RoundedDotTrace D S u a b where
  acc := partialSum (fun d => a d * b d)
  err := fun _ _ => 0
  acc_zero := rfl
  acc_step := fun k hk => by simp [partialSum]
  fma_round := fun k hk => by
    have h0 : iabs 0 = 0 := rfl
    rw [h0, Int.mul_zero]
    exact Int.mul_nonneg hu (by have := iabs_nonneg (partialSum (fun d => a d * b d) k (Nat.le_of_lt hk)); have := iabs_nonneg (a ⟨k, hk⟩ * b ⟨k, hk⟩); omega)

theorem partialSum_abs_nonneg {D : Nat} (f : Fin D → Int) :
    ∀ (k : Nat) (hk : k ≤ D), 0 ≤ partialSum (fun d => iabs (f d)) k hk
  | 0, _ => by simp [partialSum]
  | k + 1, hk => by
    simp only [partialSum]
    have h1 := partialSum_abs_nonneg f k (Nat.le_of_lt hk)
    have h2 := iabs_nonneg (f ⟨k, hk⟩)
    omega

theorem iabs_partialSum_le {D : Nat} (f : Fin D → Int) :
    ∀ (k : Nat) (hk : k ≤ D),
      iabs (partialSum f k hk) ≤ partialSum (fun d => iabs (f d)) k hk
  | 0, _ => by simp [partialSum, iabs]
  | k + 1, hk => by
    simp only [partialSum]
    have h1 := iabs_add_le (partialSum f k (Nat.le_of_lt hk)) (f ⟨k, hk⟩)
    have h2 := iabs_partialSum_le f k (Nat.le_of_lt hk)
    omega

/-- Higham 内積前方誤差定理（明示的連鎖で `omega` の `set` 展開に依存しない堅牢証明） -/
theorem rounded_dot_higham_bound {D : Nat} {S u : Int} {a b : Fin D → Int}
    (tr : RoundedDotTrace D S u a b) (hS : 0 < S) (hu : 0 ≤ u) :
    ipow S D * iabs (tr.acc D (Nat.le_refl D) - dot a b) ≤
      (ipow (S + u) D - ipow S D) * absDot a b := by
  let f : Fin D → Int := fun d => a d * b d
  let fa : Fin D → Int := fun d => iabs (a d * b d)
  have hgen : ∀ (k : Nat) (hk : k ≤ D),
      ipow S k * iabs (tr.acc k hk - partialSum f k hk) ≤
        (ipow (S + u) k - ipow S k) * partialSum fa k hk := by
    intro k hk
    induction k with
    | zero => simp [ipow, tr.acc_zero, partialSum, iabs]
    | succ k ih =>
      have hk' := Nat.le_of_lt hk
      have ihk := ih hk'
      have hSk_nn : 0 ≤ ipow S k := @ipow_nonneg S (by omega) k
      have hSk_le : ipow S k ≤ ipow (S + u) k := ipow_le_ipow (by omega) (by omega) k
      have hterm_nn := iabs_nonneg (a ⟨k, hk⟩ * b ⟨k, hk⟩)
      have hacc_le : iabs (tr.acc k hk') ≤
          iabs (partialSum f k hk') + iabs (tr.acc k hk' - partialSum f k hk') := by
        have h0 := iabs_add_le (partialSum f k hk') (tr.acc k hk' - partialSum f k hk')
        have heq : partialSum f k hk' + (tr.acc k hk' - partialSum f k hk') = tr.acc k hk' := by omega
        rw [heq] at h0; exact h0
      have hSk_acc : ipow S k * iabs (tr.acc k hk') ≤ ipow (S + u) k * partialSum fa k hk' := by
        have h1 := Int.mul_le_mul_of_nonneg_left hacc_le hSk_nn
        rw [Int.mul_add] at h1
        have h2 := Int.mul_le_mul_of_nonneg_left (iabs_partialSum_le f k hk') hSk_nn
        have hsum12 := Int.add_le_add h2 ihk
        have hcomb : ipow S k * partialSum fa k hk' +
            (ipow (S + u) k - ipow S k) * partialSum fa k hk' =
            ipow (S + u) k * partialSum fa k hk' := by
          rw [← Int.add_mul]; congr 1; omega
        exact Int.le_trans h1 (hcomb ▸ hsum12)
      have herr_sc : ipow S (k + 1) * iabs (tr.err k hk) ≤
          u * (ipow (S + u) k * partialSum fa (k + 1) hk) := by
        simp only [ipow]
        rw [Int.mul_assoc]
        have h1 := Int.mul_le_mul_of_nonneg_left (tr.fma_round k hk) hSk_nn
        have h2 : ipow S k * (u * (iabs (tr.acc k hk') + iabs (a ⟨k, hk⟩ * b ⟨k, hk⟩))) =
            u * (ipow S k * iabs (tr.acc k hk') + ipow S k * iabs (a ⟨k, hk⟩ * b ⟨k, hk⟩)) := by
          rw [mul_left_comm_int (ipow S k) u, Int.mul_add]
        have h3 := Int.mul_le_mul_of_nonneg_right hSk_le hterm_nn
        have h4 : ipow S k * iabs (tr.acc k hk') + ipow S k * iabs (a ⟨k, hk⟩ * b ⟨k, hk⟩) ≤
            ipow (S + u) k * partialSum fa (k + 1) hk := by
          simp only [partialSum, fa]; rw [Int.mul_add]
          exact Int.add_le_add hSk_acc h3
        rw [h2] at h1
        exact Int.le_trans h1 (Int.mul_le_mul_of_nonneg_left h4 hu)
      have hstep_diff :
          tr.acc (k + 1) hk - partialSum f (k + 1) hk =
          (tr.acc k hk' - partialSum f k hk') + tr.err k hk := by
        rw [tr.acc_step k hk]; simp only [partialSum, f]; omega
      have htri := iabs_add_le (tr.acc k hk' - partialSum f k hk') (tr.err k hk)
      rw [← hstep_diff] at htri
      have hmul := Int.mul_le_mul_of_nonneg_left htri (@ipow_nonneg S (by omega) (k + 1))
      rw [Int.mul_add] at hmul
      have hprop : ipow S (k + 1) * iabs (tr.acc k hk' - partialSum f k hk') ≤
          S * ((ipow (S + u) k - ipow S k) * partialSum fa (k + 1) hk) := by
        simp only [ipow]
        rw [Int.mul_comm (ipow S k) S, Int.mul_assoc]
        have h1 := Int.mul_le_mul_of_nonneg_left ihk (by omega : 0 ≤ S)
        have hle_abs : partialSum fa k hk' ≤ partialSum fa (k + 1) hk := by
          simp only [partialSum, fa]; omega
        have h2 := Int.mul_le_mul_of_nonneg_left hle_abs (by omega : 0 ≤ ipow (S + u) k - ipow S k)
        exact Int.le_trans h1 (Int.mul_le_mul_of_nonneg_left h2 (by omega : 0 ≤ S))
      have hsum :
          S * ((ipow (S + u) k - ipow S k) * partialSum fa (k + 1) hk) +
          u * (ipow (S + u) k * partialSum fa (k + 1) hk) =
          (ipow (S + u) (k + 1) - ipow S (k + 1)) * partialSum fa (k + 1) hk := by
        rw [← Int.mul_assoc, ← Int.mul_assoc, ← Int.add_mul]
        congr 1; simp only [ipow]
        rw [Int.mul_sub, Int.mul_add (ipow (S + u) k) S u,
            Int.mul_comm (ipow (S + u) k) S, Int.mul_comm (ipow (S + u) k) u,
            Int.mul_comm (ipow S k) S]
        omega
      exact Int.le_trans hmul (hsum ▸ Int.add_le_add hprop herr_sc)
  have hfull := hgen D (Nat.le_refl D)
  rw [partialSum_full D f, partialSum_full D fa] at hfull
  exact hfull

/--
  公理 4B（非正規化数/FTZ 絶対誤差床 `η ≥ 0` 込み FMA 内積トレース）:
  `ieee754_total_rounding_law` の出力 `S * |err| ≤ u * (|acc| + |a*b|) + S * η` をそのまま受け取る。
-/
structure RoundedDotTraceTotal (D : Nat) (S u η : Int) (a b : Fin D → Int) where
  acc : (k : Nat) → k ≤ D → Int
  err : (k : Nat) → (hk : k < D) → Int
  acc_zero : acc 0 (Nat.zero_le D) = 0
  acc_step : ∀ (k : Nat) (hk : k < D),
    acc (k + 1) hk = acc k (Nat.le_of_lt hk) + a ⟨k, hk⟩ * b ⟨k, hk⟩ + err k hk
  fma_round_total : ∀ (k : Nat) (hk : k < D),
    S * iabs (err k hk) ≤
      u * (iabs (acc k (Nat.le_of_lt hk)) + iabs (a ⟨k, hk⟩ * b ⟨k, hk⟩)) + S * η

/-- 非空性証人（FTZ床 `η ≥ 0` 込み） -/
def exactDotTraceTotal {D : Nat} (S u η : Int) (hS : 0 < S) (hu : 0 ≤ u) (hη : 0 ≤ η)
    (a b : Fin D → Int) : RoundedDotTraceTotal D S u η a b where
  acc := partialSum (fun d => a d * b d)
  err := fun _ _ => 0
  acc_zero := rfl
  acc_step := fun k hk => by simp [partialSum]
  fma_round_total := fun k hk => by
    have h0 : iabs 0 = 0 := rfl
    rw [h0, Int.mul_zero]
    have hsum_nn : 0 ≤ iabs (partialSum (fun d => a d * b d) k (Nat.le_of_lt hk)) + iabs (a ⟨k, hk⟩ * b ⟨k, hk⟩) :=
      Int.add_nonneg (iabs_nonneg _) (iabs_nonneg _)
    have h1 := Int.mul_nonneg hu hsum_nn
    have h2 := Int.mul_nonneg (by omega : 0 ≤ S) hη
    exact Int.add_nonneg h1 h2

/--
  FTZ/非正規化数込み Higham 内積前方誤差定理（第一原理帰納導出）:
    `S^D * |acc_D - ⟨a, b⟩| ≤ ((S + u)^D - S^D) * absDot a b + D * (S + u)^D * η`
  `η = 0` のとき `rounded_dot_higham_bound` に一致し、`η > 0` で FTZ / subnormal 反例を完全封鎖する。
-/
theorem rounded_dot_total_higham_bound {D : Nat} {S u η : Int} {a b : Fin D → Int}
    (tr : RoundedDotTraceTotal D S u η a b) (hS : 0 < S) (hu : 0 ≤ u) (hη : 0 ≤ η) :
    ipow S D * iabs (tr.acc D (Nat.le_refl D) - dot a b) ≤
      (ipow (S + u) D - ipow S D) * absDot a b + ((D : Int) * ipow (S + u) D) * η := by
  let f : Fin D → Int := fun d => a d * b d
  let fa : Fin D → Int := fun d => iabs (a d * b d)
  have hgen : ∀ (k : Nat) (hk : k ≤ D),
      ipow S k * iabs (tr.acc k hk - partialSum f k hk) ≤
        (ipow (S + u) k - ipow S k) * partialSum fa k hk + ((k : Int) * ipow (S + u) k) * η := by
    intro k hk
    induction k with
    | zero => simp [ipow, tr.acc_zero, partialSum, iabs]
    | succ k ih =>
      have hk' := Nat.le_of_lt hk
      have ihk := ih hk'
      have hSk_nn : 0 ≤ ipow S k := @ipow_nonneg S (by omega) k
      have hSk_le : ipow S k ≤ ipow (S + u) k := ipow_le_ipow (by omega) (by omega) k
      have hSk1_le : ipow S (k + 1) ≤ ipow (S + u) (k + 1) := ipow_le_ipow (by omega) (by omega) (k + 1)
      have hterm_nn := iabs_nonneg (a ⟨k, hk⟩ * b ⟨k, hk⟩)
      have hacc_le : iabs (tr.acc k hk') ≤
          iabs (partialSum f k hk') + iabs (tr.acc k hk' - partialSum f k hk') := by
        have h0 := iabs_add_le (partialSum f k hk') (tr.acc k hk' - partialSum f k hk')
        have heq : partialSum f k hk' + (tr.acc k hk' - partialSum f k hk') = tr.acc k hk' := by omega
        rw [heq] at h0; exact h0
      have hSk_acc : ipow S k * iabs (tr.acc k hk') ≤
          ipow (S + u) k * partialSum fa k hk' + ((k : Int) * ipow (S + u) k) * η := by
        have h1 := Int.mul_le_mul_of_nonneg_left hacc_le hSk_nn
        rw [Int.mul_add] at h1
        have h2 := Int.mul_le_mul_of_nonneg_left (iabs_partialSum_le f k hk') hSk_nn
        have hsum12 := Int.add_le_add h2 ihk
        have hcomb : ipow S k * partialSum fa k hk' +
            ((ipow (S + u) k - ipow S k) * partialSum fa k hk' + ((k : Int) * ipow (S + u) k) * η) =
            ipow (S + u) k * partialSum fa k hk' + ((k : Int) * ipow (S + u) k) * η := by
          have : ipow S k * partialSum fa k hk' + (ipow (S + u) k - ipow S k) * partialSum fa k hk' =
              ipow (S + u) k * partialSum fa k hk' := by rw [← Int.add_mul]; congr 1; omega
          omega
        exact Int.le_trans h1 (hcomb ▸ hsum12)
      have herr_sc : ipow S (k + 1) * iabs (tr.err k hk) ≤
          u * (ipow (S + u) k * partialSum fa (k + 1) hk) +
          (u * ((k : Int) * ipow (S + u) k) + ipow S (k + 1)) * η := by
        simp only [ipow]
        rw [Int.mul_assoc]
        have h1 := Int.mul_le_mul_of_nonneg_left (tr.fma_round_total k hk) hSk_nn
        rw [Int.mul_add] at h1
        have h2 : ipow S k * (u * (iabs (tr.acc k hk') + iabs (a ⟨k, hk⟩ * b ⟨k, hk⟩))) =
            u * (ipow S k * iabs (tr.acc k hk') + ipow S k * iabs (a ⟨k, hk⟩ * b ⟨k, hk⟩)) := by
          rw [mul_left_comm_int (ipow S k) u, Int.mul_add]
        have h3 := Int.mul_le_mul_of_nonneg_right hSk_le hterm_nn
        have h4 : ipow S k * iabs (tr.acc k hk') + ipow S k * iabs (a ⟨k, hk⟩ * b ⟨k, hk⟩) ≤
            ipow (S + u) k * partialSum fa (k + 1) hk + ((k : Int) * ipow (S + u) k) * η := by
          have hps : ipow (S + u) k * partialSum fa (k + 1) hk =
              ipow (S + u) k * partialSum fa k hk' + ipow (S + u) k * iabs (a ⟨k, hk⟩ * b ⟨k, hk⟩) := by
            simp only [partialSum, fa]; rw [Int.mul_add]
          rw [hps]
          have hadd := Int.add_le_add hSk_acc h3
          omega
        have h5 := Int.mul_le_mul_of_nonneg_left h4 hu
        have h6 : ipow S k * (S * η) = (ipow S k * S) * η := by rw [Int.mul_assoc]
        have h7 : u * (ipow (S + u) k * partialSum fa (k + 1) hk + ((k : Int) * ipow (S + u) k) * η) +
            (ipow S k * S) * η =
            u * (ipow (S + u) k * partialSum fa (k + 1) hk) +
            (u * ((k : Int) * ipow (S + u) k) + ipow S k * S) * η := by
          rw [Int.mul_add, ← Int.mul_assoc u ((k : Int) * ipow (S + u) k) η, Int.add_assoc, ← Int.add_mul]
        rw [h2, h6] at h1
        have hcomb := Int.le_trans h1 (Int.add_le_add h5 (Int.le_refl ((ipow S k * S) * η)))
        rw [h7] at hcomb
        exact hcomb
      have hstep_diff :
          tr.acc (k + 1) hk - partialSum f (k + 1) hk =
          (tr.acc k hk' - partialSum f k hk') + tr.err k hk := by
        rw [tr.acc_step k hk]; simp only [partialSum, f]; omega
      have htri := iabs_add_le (tr.acc k hk' - partialSum f k hk') (tr.err k hk)
      rw [← hstep_diff] at htri
      have hmul := Int.mul_le_mul_of_nonneg_left htri (@ipow_nonneg S (by omega) (k + 1))
      rw [Int.mul_add] at hmul
      have hprop : ipow S (k + 1) * iabs (tr.acc k hk' - partialSum f k hk') ≤
          S * ((ipow (S + u) k - ipow S k) * partialSum fa (k + 1) hk) +
          (S * ((k : Int) * ipow (S + u) k)) * η := by
        simp only [ipow]
        rw [Int.mul_comm (ipow S k) S, Int.mul_assoc]
        have h1 := Int.mul_le_mul_of_nonneg_left ihk (by omega : 0 ≤ S)
        rw [Int.mul_add] at h1
        have hle_abs : partialSum fa k hk' ≤ partialSum fa (k + 1) hk := by
          simp only [partialSum, fa]; omega
        have h2 := Int.mul_le_mul_of_nonneg_left hle_abs (by omega : 0 ≤ ipow (S + u) k - ipow S k)
        have h3 := Int.mul_le_mul_of_nonneg_left h2 (by omega : 0 ≤ S)
        have h4 : S * (((k : Int) * ipow (S + u) k) * η) = (S * ((k : Int) * ipow (S + u) k)) * η := by
          rw [← Int.mul_assoc]
        rw [h4] at h1
        exact Int.le_trans h1 (Int.add_le_add h3 (Int.le_refl _))
      have hsum_abs :
          S * ((ipow (S + u) k - ipow S k) * partialSum fa (k + 1) hk) +
          u * (ipow (S + u) k * partialSum fa (k + 1) hk) =
          (ipow (S + u) (k + 1) - ipow S (k + 1)) * partialSum fa (k + 1) hk := by
        rw [← Int.mul_assoc, ← Int.mul_assoc, ← Int.add_mul]
        congr 1; simp only [ipow]
        rw [Int.mul_sub, Int.mul_add (ipow (S + u) k) S u,
            Int.mul_comm (ipow (S + u) k) S, Int.mul_comm (ipow (S + u) k) u,
            Int.mul_comm (ipow S k) S]
        omega
      have hsum_eta :
          (S * ((k : Int) * ipow (S + u) k)) * η +
          (u * ((k : Int) * ipow (S + u) k) + ipow S (k + 1)) * η ≤
          (((k + 1 : Nat) : Int) * ipow (S + u) (k + 1)) * η := by
        rw [← Int.add_mul]
        refine Int.mul_le_mul_of_nonneg_right ?_ hη
        have hcoeff : S * ((k : Int) * ipow (S + u) k) + u * ((k : Int) * ipow (S + u) k) =
            (k : Int) * ipow (S + u) (k + 1) := by
          rw [← Int.add_mul]; simp only [ipow]
          rw [mul_left_comm_int (S + u) (k : Int), Int.mul_comm (S + u) (ipow (S + u) k)]
        have hcast : (((k + 1 : Nat) : Int) * ipow (S + u) (k + 1)) =
            (k : Int) * ipow (S + u) (k + 1) + ipow (S + u) (k + 1) := by
          have : ((k + 1 : Nat) : Int) = (k : Int) + 1 := by omega
          rw [this, Int.add_mul, Int.one_mul]
        rw [hcast]; omega
      have htot := Int.add_le_add hprop herr_sc
      have hfinal : ipow S (k + 1) * iabs (tr.acc (k + 1) hk - partialSum f (k + 1) hk) ≤
          (ipow (S + u) (k + 1) - ipow S (k + 1)) * partialSum fa (k + 1) hk +
          (((k + 1 : Nat) : Int) * ipow (S + u) (k + 1)) * η := by
        have hrearr := Int.le_trans hmul htot
        have hsum_comb :
            S * ((ipow (S + u) k - ipow S k) * partialSum fa (k + 1) hk) +
            (S * ((k : Int) * ipow (S + u) k)) * η +
            (u * (ipow (S + u) k * partialSum fa (k + 1) hk) +
             (u * ((k : Int) * ipow (S + u) k) + ipow S (k + 1)) * η) ≤
            (ipow (S + u) (k + 1) - ipow S (k + 1)) * partialSum fa (k + 1) hk +
            (((k + 1 : Nat) : Int) * ipow (S + u) (k + 1)) * η := by
          have hgrp :
              S * ((ipow (S + u) k - ipow S k) * partialSum fa (k + 1) hk) +
              (S * ((k : Int) * ipow (S + u) k)) * η +
              (u * (ipow (S + u) k * partialSum fa (k + 1) hk) +
               (u * ((k : Int) * ipow (S + u) k) + ipow S (k + 1)) * η) =
              (S * ((ipow (S + u) k - ipow S k) * partialSum fa (k + 1) hk) +
               u * (ipow (S + u) k * partialSum fa (k + 1) hk)) +
              ((S * ((k : Int) * ipow (S + u) k)) * η +
               (u * ((k : Int) * ipow (S + u) k) + ipow S (k + 1)) * η) := by omega
          rw [hgrp, hsum_abs]
          exact Int.add_le_add (Int.le_refl _) hsum_eta
        exact Int.le_trans hrearr hsum_comb
      exact hfinal
  have hfull := hgen D (Nat.le_refl D)
  rw [partialSum_full D f, partialSum_full D fa] at hfull
  exact hfull

inductive ExtScore where
  | finite (val : Int)
  | nonFinite

def canPrune (upper cutoff : ExtScore) : Bool :=
  match upper, cutoff with
  | .finite u, .finite τ => decide (u < τ)
  | _, _ => false

/-! ## Layer 2: ピュア PHOTON の限界と FP32 反例・厳密救済 -/

theorem photon_needle_dilution {D n : Nat} (hn : 0 < n)
    (q : Fin D → Int) (keys : Fin n → Fin D → Int) (S ε : Int)
    (hneedle : dot q (keys ⟨0, hn⟩) = S)
    (hbg : ∀ i : Fin n, i ≠ ⟨0, hn⟩ → dot q (keys i) ≤ ε) :
    dot q (fun d => sumFin n (fun i => keys i d)) ≤ S + ((n : Int) - 1) * ε := by
  have hswap :
      dot q (fun d => sumFin n (fun i => keys i d)) =
      sumFin n (fun i => dot q (keys i)) := by
    unfold dot
    have h1 : (fun d => q d * sumFin n (fun i => keys i d)) =
        (fun d => sumFin n (fun i => q d * keys i d)) := by
      funext d; rw [← sumFin_mul_left]
    rw [h1]; exact sumFin_comm D n (fun d i => q d * keys i d)
  rw [hswap]
  cases n with
  | zero => exact absurd hn (Nat.lt_irrefl 0)
  | succ m =>
    simp only [sumFin]; rw [hneedle]
    have hrest :
        sumFin m (fun j => dot q (keys j.succ)) ≤ sumFin m (fun _ => ε) := by
      refine sumFin_le_sumFin m _ _ (fun j => ?_)
      apply hbg j.succ
      intro heq; have hv := congrArg Fin.val heq; simp at hv
    rw [sumFin_const] at hrest
    have hcast : (((m + 1 : Nat) : Int) - 1) = (m : Int) := by omega
    rw [hcast]; omega

theorem photon_needle_false_pruning {D n : Nat} (hn : 0 < n)
    (q : Fin D → Int) (keys : Fin n → Fin D → Int) (S τ : Int)
    (hneedle : dot q (keys ⟨0, hn⟩) = S)
    (hbg : ∀ i : Fin n, i ≠ ⟨0, hn⟩ → dot q (keys i) ≤ 0)
    (htau_hi : τ ≤ S) (htau_lo : S < (n : Int) * τ) :
    τ ≤ dot q (keys ⟨0, hn⟩) ∧
    dot q (fun d => sumFin n (fun i => keys i d)) < (n : Int) * τ := by
  have hdil := photon_needle_dilution hn q keys S 0 hneedle hbg
  rw [Int.mul_zero] at hdil
  exact ⟨by omega, by omega⟩

theorem fwht_fp32_counterexample_and_recovery :
    let S            : Int := 20480000
    let ulp8192      : Int := 20000
    let k0           : Int := 8192 * S
    let k1           : Int := 2048
    let seed         : Int := 1024
    let u_hat        : Int := roundNearestEven (k0 + k1) ulp8192
    let v_hat        : Int := roundNearestEven (k0 - k1) ulp8192
    let rot_dot      : Int := (u_hat - v_hat) / 2
    let true_dot     : Int := 0 * k0 + 1 * k1
    let naive_margin : Int := 205
    let S_mach       : Int := 16777216
    let higham_num   : Int := (ipow (S_mach + 1) 2 - ipow S_mach 2) * (1 * 8192)
    u_hat = k0 ∧ v_hat = k0 ∧ rot_dot = 0 ∧
    true_dot > seed ∧
    (∀ rawBound : Int, min rawBound (rot_dot + naive_margin) < seed) ∧
    (ipow S_mach 2 * true_dot ≤ ipow S_mach 2 * rot_dot + higham_num * S ∧
     ipow S_mach 2 * seed < ipow S_mach 2 * rot_dot + higham_num * S) := by
  intro S ulp8192 k0 k1 seed u_hat v_hat rot_dot true_dot naive_margin S_mach higham_num
  have hu : u_hat = k0 := by decide
  have hv : v_hat = k0 := by decide
  have hrot : rot_dot = 0 := by dsimp only [rot_dot]; rw [hu, hv]; omega
  refine ⟨hu, hv, hrot, ?_, ?_, ?_⟩
  · dsimp only [true_dot, k1, seed]; omega
  · intro rawBound; rw [hrot]; dsimp only [naive_margin, seed]; omega
  · rw [hrot]; dsimp only [true_dot, k1, seed, higham_num, S_mach, S, ipow]; omega

/-! ## Layer 3: HYPER-PHOTON の構成的健全性 -/

structure GroupBound (D : Nat) where
  center : Fin D → Int
  extent : Fin D → Int
  radiusSq : Int
  extent_nonneg : ∀ d, 0 ≤ extent d
  radiusSq_nonneg : 0 ≤ radiusSq

def Enclosed {D : Nat} (gb : GroupBound D) (k : Fin D → Int) : Prop :=
  (∀ d : Fin D, iabs (k d - gb.center d) ≤ gb.extent d) ∧
  (normSq (vecSub k gb.center) ≤ gb.radiusSq)

def buildGroupBound {D n : Nat} (keys : Fin n → Fin D → Int) (hn : 0 < n) : GroupBound D :=
  let lo : Fin D → Int := fun d => minFin n hn (fun i => keys i d)
  let hi : Fin D → Int := fun d => maxFin n hn (fun i => keys i d)
  let c  : Fin D → Int := fun d => (lo d + hi d) / 2
  let e  : Fin D → Int := fun d => max (hi d - c d) (c d - lo d)
  let r2 : Int := maxFin n hn (fun i => normSq (vecSub (keys i) c))
  { center := c
    extent := e
    radiusSq := r2
    extent_nonneg := by
      intro d
      have hlo_hi : lo d ≤ hi d :=
        Int.le_trans (minFin_le n hn (fun i => keys i d) ⟨0, hn⟩)
                     (le_maxFin n hn (fun i => keys i d) ⟨0, hn⟩)
      dsimp only [e, c]; omega
    radiusSq_nonneg :=
      maxFin_nonneg n hn (fun i => normSq (vecSub (keys i) c))
        (fun i => normSq_nonneg (vecSub (keys i) c)) }

theorem buildGroupBound_enclosed {D n : Nat} (keys : Fin n → Fin D → Int) (hn : 0 < n) :
    ∀ i : Fin n, Enclosed (buildGroupBound keys hn) (keys i) := by
  intro i
  constructor
  · intro d
    have hlo : minFin n hn (fun j => keys j d) ≤ keys i d := minFin_le n hn (fun j => keys j d) i
    have hhi : keys i d ≤ maxFin n hn (fun j => keys j d) := le_maxFin n hn (fun j => keys j d) i
    dsimp only [buildGroupBound, iabs]; split <;> omega
  · exact le_maxFin n hn (fun j => normSq (vecSub (keys j) (buildGroupBound keys hn).center)) i

theorem general_antipodal_radius_bound {D : Nat} (gb : GroupBound D) (k : Fin D → Int)
    (hpos : Enclosed gb k) (hneg : Enclosed gb (fun d => -k d)) :
    normSq k ≤ gb.radiusSq := by
  have hpar : normSq (vecSub k gb.center) + normSq (vecSub (fun d => -k d) gb.center) =
      2 * normSq k + 2 * normSq gb.center := by
    unfold normSq vecSub
    rw [← sumFin_add, ← sumFin_mul_left, ← sumFin_mul_left, ← sumFin_add]
    congr 1; funext d
    rw [Int.sub_mul, Int.mul_sub, Int.mul_sub, Int.sub_mul, Int.mul_sub, Int.mul_sub,
        Int.neg_mul, Int.mul_neg, Int.neg_neg, Int.neg_mul, Int.mul_neg,
        Int.mul_comm (gb.center d) (k d)]
    omega
  have hc_nn : 0 ≤ normSq gb.center := normSq_nonneg gb.center
  have h1 := hpos.2; have h2 := hneg.2; omega

def boxErr {D : Nat} (gb : GroupBound D) (q : Fin D → Int) : Int :=
  sumFin D (fun d => iabs (q d) * gb.extent d)

def geomUpperBound {D : Nat} (gb : GroupBound D) (q : Fin D → Int) : Int :=
  dot q gb.center + min (isqrtCeil (normSq q * gb.radiusSq)) (boxErr gb q)

theorem geomUpperBound_sound {D : Nat} (gb : GroupBound D) (q k : Fin D → Int)
    (henc : Enclosed gb k) :
    dot q k ≤ geomUpperBound gb q := by
  unfold geomUpperBound
  have hbox : dot q k ≤ dot q gb.center + boxErr gb q := by
    have hdiff : dot q k - dot q gb.center ≤ boxErr gb q := by
      rw [dot_sub_right]
      unfold dot vecSub boxErr
      refine sumFin_le_sumFin D _ _ (fun d => ?_)
      have h1 : q d * (k d - gb.center d) ≤ iabs (q d * (k d - gb.center d)) := le_iabs_self _
      rw [iabs_mul] at h1
      exact Int.le_trans h1 (Int.mul_le_mul_of_nonneg_left (henc.1 d) (iabs_nonneg (q d)))
    omega
  have hball : dot q k ≤ dot q gb.center + isqrtCeil (normSq q * gb.radiusSq) := by
    have hdiff_sq :
        dot q (vecSub k gb.center) * dot q (vecSub k gb.center) ≤
        isqrtCeil (normSq q * gb.radiusSq) * isqrtCeil (normSq q * gb.radiusSq) := by
      have hcs := cauchy_schwarz_sq q (vecSub k gb.center)
      have hr := Int.mul_le_mul_of_nonneg_left henc.2 (normSq_nonneg q)
      exact Int.le_trans (Int.le_trans hcs hr) (le_isqrtCeil_sq _)
    have hdiff := dot_le_of_sq_le (isqrtCeil_nonneg _) hdiff_sq
    rw [← dot_sub_right] at hdiff; omega
  omega

def quadForm {D : Nat} (M : Fin D → Fin D → Int) (q : Fin D → Int) : Int :=
  sumFin D (fun i => q i * sumFin D (fun j => M i j * q j))

def frobNormSq {D : Nat} (M : Fin D → Fin D → Int) : Int :=
  sumFin D (fun i => sumFin D (fun j => M i j * M i j))

theorem cstar_nonorthogonal_gram_bound {D : Nat}
    (G A : Fin D → Fin D → Int) (q : Fin D → Int) :
    quadForm G q ≤ quadForm A q + isqrtCeil (frobNormSq (fun i j => G i j - A i j)) * normSq q := by
  let Res : Fin D → Fin D → Int := fun i j => G i j - A i j
  let fb := isqrtCeil (frobNormSq Res)
  have hdiff : quadForm G q - quadForm A q = quadForm Res q := by
    unfold quadForm; rw [← sumFin_sub]; congr 1; funext i
    rw [← Int.mul_sub, ← sumFin_sub]; congr 1; congr 1; funext j; rw [← Int.sub_mul]
  let rowDot : Fin D → Int := fun i => sumFin D (fun j => Res i j * q j)
  have hnorm_row : normSq rowDot ≤ frobNormSq Res * normSq q := by
    unfold normSq frobNormSq
    have h1 := sumFin_le_sumFin D (fun i => rowDot i * rowDot i)
                 (fun i => normSq (Res i) * normSq q) (fun i => cauchy_schwarz_sq (Res i) q)
    have h2 : sumFin D (fun i => normSq (Res i) * normSq q) =
        sumFin D (fun i => normSq (Res i)) * normSq q := by
      have hcomm : (fun i => normSq (Res i) * normSq q) = (fun i => normSq q * normSq (Res i)) := by
        funext i; exact Int.mul_comm _ _
      rw [hcomm, sumFin_mul_left, Int.mul_comm]
    exact h2 ▸ h1
  have hbound_sq : quadForm Res q * quadForm Res q ≤ (fb * normSq q) * (fb * normSq q) := by
    have hcs_outer : quadForm Res q * quadForm Res q ≤ normSq q * normSq rowDot :=
      cauchy_schwarz_sq q rowDot
    have h1 := Int.le_trans hcs_outer (Int.mul_le_mul_of_nonneg_left hnorm_row (normSq_nonneg q))
    have h2 := Int.mul_le_mul_of_nonneg_left
      (Int.mul_le_mul_of_nonneg_right (le_isqrtCeil_sq (frobNormSq Res)) (normSq_nonneg q))
      (normSq_nonneg q)
    have h3 : normSq q * ((fb * fb) * normSq q) = (fb * normSq q) * (fb * normSq q) := by
      rw [← Int.mul_assoc, Int.mul_comm (normSq q) (fb * fb),
          Int.mul_assoc, Int.mul_assoc, mul_left_comm_int fb (normSq q), ← Int.mul_assoc]
    exact Int.le_trans (Int.le_trans h1 h2) (by rw [h3]; exact Int.le_refl _)
  have hle := dot_le_of_sq_le (Int.mul_nonneg (isqrtCeil_nonneg _) (normSq_nonneg q)) hbound_sq
  dsimp only [fb, Res] at hle hdiff
  omega

theorem butterfly_trace_higham_bound {D m : Nat} {S u K : Int}
    (tr : RoundedButterflyTrace D m S u K)
    (hS : 0 < S) (hu : 0 ≤ u) (hK : 0 < K) :
    ∀ t : Nat,
      normSq (vecScale (ipow S t) (vecSub (tr.compState t) (tr.exactState t))) ≤
      ((ipow (S + u) t - ipow S t) * (ipow (S + u) t - ipow S t)) *
        (ipow K t * normSq (tr.exactState 0)) := by
  have hexact_norm : ∀ t : Nat, normSq (tr.exactState t) = ipow K t * normSq (tr.exactState 0) := by
    intro t
    induction t with
    | zero => simp [ipow]
    | succ t iht =>
      rw [tr.exact_step t, tr.stage_scale t, iht]
      simp only [ipow]; rw [Int.mul_comm (ipow K t) K, Int.mul_assoc]
  intro t
  induction t with
  | zero =>
    have hzero : vecScale (ipow S 0) (vecSub (tr.compState 0) (tr.exactState 0)) = fun _ => 0 := by
      funext d; simp [vecScale, vecSub, tr.init_eq]
    rw [hzero]
    have hns0 : normSq (fun _ : Fin D => (0 : Int)) = 0 := by unfold normSq; simp [sumFin_const]
    rw [hns0]; simp [ipow]
  | succ t iht =>
    let St := ipow S t
    let Sut := ipow (S + u) t
    let M := ipow K t * normSq (tr.exactState 0)
    have hSt_nn : 0 ≤ St := @ipow_nonneg S (by omega) t
    have hSt_le_Sut : St ≤ Sut := ipow_le_ipow (by omega) (by omega) t
    have hM_nn : 0 ≤ M := Int.mul_nonneg (@ipow_nonneg K (by omega) t) (normSq_nonneg _)
    have hyhat_eq : vecScale St (tr.compState t) =
        vecAdd (vecScale St (tr.exactState t))
               (vecScale St (vecSub (tr.compState t) (tr.exactState t))) := by
      funext d; unfold vecScale vecAdd vecSub; rw [← Int.mul_add]; congr 1; omega
    have hyt_sq : normSq (vecScale St (tr.exactState t)) ≤ (St * St) * M := by
      rw [normSq_scale, hexact_norm t]; exact Int.le_refl _
    have hyhat_sq : normSq (vecScale St (tr.compState t)) ≤ (Sut * Sut) * M := by
      rw [hyhat_eq]
      have htri := norm_add_sq_le_mul _ _ St (Sut - St) M hSt_nn (by omega) hM_nn hyt_sq iht
      have hsum : St + (Sut - St) = Sut := by omega
      rw [hsum] at htri; exact htri
    have hdelta_sq : normSq (vecScale (ipow S (t + 1)) (tr.delta t)) ≤
        ((u * Sut) * (u * Sut)) * (K * M) := by
      rw [normSq_scale]
      have hpow : ipow S (t + 1) * ipow S (t + 1) = (St * St) * (S * S) := by
        simp only [ipow]; rw [Int.mul_assoc, mul_left_comm_int S St, ← Int.mul_assoc]
      rw [hpow, Int.mul_assoc]
      have hcomp_l2 := componentwise_to_normSq_bound S u (tr.delta t) (tr.stage t (tr.compState t))
        hS hu (tr.scalar_round t)
      have hr := Int.mul_le_mul_of_nonneg_left hcomp_l2 (Int.mul_nonneg hSt_nn hSt_nn)
      have hrearr : (St * St) * ((u * u) * normSq (tr.stage t (tr.compState t))) =
          (u * u) * (K * normSq (vecScale St (tr.compState t))) := by
        rw [tr.stage_scale t, normSq_scale, mul_left_comm_int (St * St) (u * u),
            mul_left_comm_int (St * St) K]
      have h2 := Int.mul_le_mul_of_nonneg_left
        (Int.mul_le_mul_of_nonneg_left hyhat_sq (by omega : 0 ≤ K))
        (Int.mul_nonneg hu hu)
      have h3 : (u * u) * (K * ((Sut * Sut) * M)) = ((u * Sut) * (u * Sut)) * (K * M) := by
        rw [mul_left_comm_int K (Sut * Sut), ← Int.mul_assoc, ← Int.mul_assoc]
        have p1 : (u * u) * (Sut * Sut) = (u * Sut) * (u * Sut) := by
          rw [Int.mul_assoc, mul_left_comm_int u Sut, ← Int.mul_assoc]
        rw [p1, Int.mul_assoc]
      exact Int.le_trans hr (by rw [hrearr]; exact h3 ▸ h2)
    have hprop_sq : normSq (vecScale (ipow S (t + 1)) (tr.stage t (vecSub (tr.compState t) (tr.exactState t)))) ≤
        ((S * (Sut - St)) * (S * (Sut - St))) * (K * M) := by
      rw [normSq_scale, tr.stage_scale t]
      have hpow : ipow S (t + 1) * ipow S (t + 1) = (S * S) * (St * St) := by
        dsimp only [St]; simp only [ipow]
        rw [Int.mul_comm (ipow S t) S, Int.mul_assoc, mul_left_comm_int (ipow S t) S, ← Int.mul_assoc]
      rw [hpow, Int.mul_assoc, mul_left_comm_int (St * St) K, ← normSq_scale]
      have h1 := Int.mul_le_mul_of_nonneg_left
        (Int.mul_le_mul_of_nonneg_left iht (by omega : 0 ≤ K))
        (Int.mul_nonneg (by omega : 0 ≤ S) (by omega : 0 ≤ S))
      have h2 : (S * S) * (K * (((Sut - St) * (Sut - St)) * M)) =
          ((S * (Sut - St)) * (S * (Sut - St))) * (K * M) := by
        rw [mul_left_comm_int K ((Sut - St) * (Sut - St)), ← Int.mul_assoc, ← Int.mul_assoc]
        have p1 : (S * S) * ((Sut - St) * (Sut - St)) = (S * (Sut - St)) * (S * (Sut - St)) := by
          rw [Int.mul_assoc, mul_left_comm_int S (Sut - St), ← Int.mul_assoc]
        rw [p1, Int.mul_assoc]
      exact h2 ▸ h1
    have hdecomp : vecScale (ipow S (t + 1)) (vecSub (tr.compState (t + 1)) (tr.exactState (t + 1))) =
        vecAdd (vecScale (ipow S (t + 1)) (tr.stage t (vecSub (tr.compState t) (tr.exactState t))))
               (vecScale (ipow S (t + 1)) (tr.delta t)) := by
      funext d
      have hlin_d := congrFun (tr.stage_lin t (tr.compState t) (tr.exactState t)) d
      rw [tr.comp_step t, tr.exact_step t]
      unfold vecScale vecSub vecAdd at *
      dsimp only
      have hre : tr.stage t (tr.compState t) d + tr.delta t d - tr.stage t (tr.exactState t) d =
          (tr.stage t (tr.compState t) d - tr.stage t (tr.exactState t) d) + tr.delta t d := by omega
      rw [hre, hlin_d, Int.mul_add]
    rw [hdecomp]
    have htri := norm_add_sq_le_mul _ _
      (S * (Sut - St)) (u * Sut) (K * M)
      (Int.mul_nonneg (by omega) (by omega))
      (Int.mul_nonneg hu (Int.le_trans hSt_nn hSt_le_Sut))
      (Int.mul_nonneg (by omega) hM_nn)
      hprop_sq hdelta_sq
    have hsum : S * (Sut - St) + u * Sut = ipow (S + u) (t + 1) - ipow S (t + 1) := by
      dsimp only [St, Sut]
      simp only [ipow]
      rw [Int.mul_sub, Int.mul_add (ipow (S + u) t) S u,
          Int.mul_comm (ipow (S + u) t) S, Int.mul_comm (ipow (S + u) t) u,
          Int.mul_comm (ipow S t) S]
      omega
    have hKM : K * M = ipow K (t + 1) * normSq (tr.exactState 0) := by
      simp only [M, ipow]; rw [Int.mul_comm (ipow K t) K, Int.mul_assoc]
    rw [hsum, hKM] at htri
    exact htri

/--
  公理 3B（FTZ/非正規化数床 `η ≥ 0` 込みの正規直交 m 段バタフライトレース）:
  `ieee754_total_rounding_law` の `S * |delta t d| ≤ u * |stage t (compState t) d| + S * η` を
  直接受け取り、非正規化数・FTZ 領域の反例を完全に封鎖する。
-/
structure RoundedButterflyTraceTotal (D m : Nat) (S u η : Int) where
  stage : Nat → (Fin D → Int) → (Fin D → Int)
  stage_iso : ∀ t v, normSq (stage t v) = normSq v
  stage_lin : ∀ t a b, vecSub (stage t a) (stage t b) = stage t (vecSub a b)
  exactState : Nat → (Fin D → Int)
  compState  : Nat → (Fin D → Int)
  delta      : Nat → (Fin D → Int)
  init_eq    : compState 0 = exactState 0
  exact_step : ∀ t, exactState (t + 1) = stage t (exactState t)
  comp_step  : ∀ t, compState (t + 1) = vecAdd (stage t (compState t)) (delta t)
  scalar_round_total : ∀ t (d : Fin D),
    S * iabs (delta t d) ≤ u * iabs (stage t (compState t) d) + S * η

/--
  FTZ/非正規化数込み Higham m 段バタフライ前方誤差定理（第一原理帰納導出）:
    `‖S^t (compState t - exactState t)‖ ≤ ((S + u)^t - S^t) * normX + t * (S + u)^t * (isqrtCeil D * η)`
-/
theorem butterfly_trace_total_higham_bound {D m : Nat} {S u η : Int}
    (tr : RoundedButterflyTraceTotal D m S u η)
    (hS : 0 < S) (hu : 0 ≤ u) (hη : 0 ≤ η) :
    let normX := isqrtCeil (normSq (tr.exactState 0))
    let etaVec := isqrtCeil (D : Int) * η
    ∀ t : Nat,
      let B := (ipow (S + u) t - ipow S t) * normX + ((t : Int) * ipow (S + u) t) * etaVec
      normSq (vecScale (ipow S t) (vecSub (tr.compState t) (tr.exactState t))) ≤ B * B := by
  intro normX etaVec
  have hX_nn : 0 ≤ normX := isqrtCeil_nonneg _
  have hX_sq : normSq (tr.exactState 0) ≤ normX * normX := le_isqrtCeil_sq _
  have heV_nn : 0 ≤ etaVec := Int.mul_nonneg (isqrtCeil_nonneg _) hη
  have hexact_norm : ∀ t : Nat, normSq (tr.exactState t) ≤ normX * normX := by
    intro t; induction t with
    | zero => exact hX_sq
    | succ t iht => rw [tr.exact_step t, tr.stage_iso t]; exact iht
  intro t
  induction t with
  | zero =>
    have hzero : vecScale (ipow S 0) (vecSub (tr.compState 0) (tr.exactState 0)) = fun _ => 0 := by
      funext d; simp [vecScale, vecSub, tr.init_eq]
    rw [hzero]
    have hns0 : normSq (fun _ : Fin D => (0 : Int)) = 0 := by unfold normSq; simp [sumFin_const]
    rw [hns0]; exact sq_nonneg_int _
  | succ t iht =>
    let St := ipow S t
    let Sut := ipow (S + u) t
    let Bt := (Sut - St) * normX + ((t : Int) * Sut) * etaVec
    have hSt_nn : 0 ≤ St := @ipow_nonneg S (by omega) t
    have hSt_le : St ≤ Sut := ipow_le_ipow (by omega) (by omega) t
    have hSt1_le : ipow S (t + 1) ≤ ipow (S + u) (t + 1) := ipow_le_ipow (by omega) (by omega) (t + 1)
    have hBt_nn : 0 ≤ Bt :=
      Int.add_nonneg (Int.mul_nonneg (by omega) hX_nn)
        (Int.mul_nonneg (Int.mul_nonneg (by omega) (Int.le_trans hSt_nn hSt_le)) heV_nn)
    -- (1) ‖S^t * ŷ_t‖ ≤ Sut * normX + t * Sut * etaVec
    let Zt := Sut * normX + ((t : Int) * Sut) * etaVec
    have hZt_nn : 0 ≤ Zt :=
      Int.add_nonneg (Int.mul_nonneg (Int.le_trans hSt_nn hSt_le) hX_nn)
        (Int.mul_nonneg (Int.mul_nonneg (by omega) (Int.le_trans hSt_nn hSt_le)) heV_nn)
    have hyhat_eq : vecScale St (tr.compState t) =
        vecAdd (vecScale St (tr.exactState t))
               (vecScale St (vecSub (tr.compState t) (tr.exactState t))) := by
      funext d; unfold vecScale vecAdd vecSub; rw [← Int.mul_add]; congr 1; omega
    have hyt_sq : normSq (vecScale St (tr.exactState t)) ≤ (St * normX) * (St * normX) := by
      rw [normSq_scale]
      have h1 := Int.mul_le_mul_of_nonneg_left (hexact_norm t) (Int.mul_nonneg hSt_nn hSt_nn)
      have h2 : (St * St) * (normX * normX) = (St * normX) * (St * normX) := by
        rw [Int.mul_assoc, mul_left_comm_int St normX, ← Int.mul_assoc]
      exact h2 ▸ h1
    have hyhat_sq : normSq (vecScale St (tr.compState t)) ≤ Zt * Zt := by
      rw [hyhat_eq]
      have htri := norm_add_sq_le_mul _ _ (St * normX) Bt 1
        (Int.mul_nonneg hSt_nn hX_nn) hBt_nn (by omega)
        (by rw [Int.mul_one]; exact hyt_sq) (by rw [Int.mul_one]; exact iht)
      rw [Int.mul_one] at htri
      have hsum : St * normX + Bt = Zt := by
        dsimp only [Bt, Zt]
        have : St * normX + (Sut - St) * normX = Sut * normX := by rw [← Int.add_mul]; congr 1; omega
        omega
      rw [hsum] at htri; exact htri
    -- (2) 成分丸め（FTZ床 η 込み）→ ‖S^(t+1) * δ_t‖ ≤ u * Zt + S^(t+1) * etaVec
    have hdelta_sq : normSq (vecScale (ipow S (t + 1)) (tr.delta t)) ≤
        (u * Zt + ipow S (t + 1) * etaVec) * (u * Zt + ipow S (t + 1) * etaVec) := by
      have hcomp_sc : ∀ d : Fin D,
          S * iabs (vecScale St (tr.delta t) d) ≤
          u * iabs (vecScale St (tr.stage t (tr.compState t)) d) + S * (St * η) := by
        intro d
        unfold vecScale
        rw [iabs_mul, iabs_mul]
        have hSt_abs : iabs St = St := by unfold iabs; simp [hSt_nn]
        rw [hSt_abs]
        have h1 := Int.mul_le_mul_of_nonneg_left (tr.scalar_round_total t d) hSt_nn
        rw [Int.mul_add] at h1
        have pL : St * (S * iabs (tr.delta t d)) = S * (St * iabs (tr.delta t d)) := mul_left_comm_int St S _
        have pR1 : St * (u * iabs (tr.stage t (tr.compState t) d)) =
                   u * (St * iabs (tr.stage t (tr.compState t) d)) := mul_left_comm_int St u _
        have pR2 : St * (S * η) = S * (St * η) := mul_left_comm_int St S η
        rw [pL, pR1, pR2] at h1; exact h1
      have hstage_sq : normSq (vecScale St (tr.stage t (tr.compState t))) ≤ Zt * Zt := by
        rw [normSq_scale, tr.stage_iso t, ← normSq_scale]; exact hyhat_sq
      have hct := componentwise_total_to_normSq_bound S u (St * η) Zt
        (vecScale St (tr.delta t)) (vecScale St (tr.stage t (tr.compState t)))
        hS hu (Int.mul_nonneg hSt_nn hη) hZt_nn hstage_sq hcomp_sc
      have hscale_eq : (S * S) * normSq (vecScale St (tr.delta t)) =
          normSq (vecScale (ipow S (t + 1)) (tr.delta t)) := by
        rw [normSq_scale, normSq_scale, ← Int.mul_assoc]
        congr 1; dsimp only [St]; simp only [ipow]
        rw [Int.mul_assoc, mul_left_comm_int S (ipow S t), ← Int.mul_assoc, Int.mul_comm S (ipow S t)]
      have heta_eq : S * (isqrtCeil (D : Int) * (St * η)) = ipow S (t + 1) * etaVec := by
        dsimp only [etaVec]; simp only [ipow]
        rw [mul_left_comm_int (isqrtCeil (D : Int)) St η, ← Int.mul_assoc, Int.mul_comm S St, Int.mul_assoc]
      rw [hscale_eq, heta_eq] at hct
      exact hct
    -- (3) 伝播誤差: ‖S^(t+1) * stage t (ŷ_t - y_t)‖ ≤ S * Bt
    have hprop_sq : normSq (vecScale (ipow S (t + 1)) (tr.stage t (vecSub (tr.compState t) (tr.exactState t)))) ≤
        (S * Bt) * (S * Bt) := by
      rw [normSq_scale, tr.stage_iso t]
      have hpow : ipow S (t + 1) * ipow S (t + 1) = (S * S) * (St * St) := by
        dsimp only [St]; simp only [ipow]
        rw [Int.mul_comm (ipow S t) S, Int.mul_assoc, mul_left_comm_int (ipow S t) S, ← Int.mul_assoc]
      rw [hpow, Int.mul_assoc, ← normSq_scale]
      have h1 := Int.mul_le_mul_of_nonneg_left iht (Int.mul_nonneg (by omega : 0 ≤ S) (by omega : 0 ≤ S))
      have h2 : (S * S) * (Bt * Bt) = (S * Bt) * (S * Bt) := by
        rw [Int.mul_assoc, mul_left_comm_int S Bt, ← Int.mul_assoc]
      exact h2 ▸ h1
    -- (4) 三角不等式で合成して `B_{t+1}` で上から抑える
    have hdecomp : vecScale (ipow S (t + 1)) (vecSub (tr.compState (t + 1)) (tr.exactState (t + 1))) =
        vecAdd (vecScale (ipow S (t + 1)) (tr.stage t (vecSub (tr.compState t) (tr.exactState t))))
               (vecScale (ipow S (t + 1)) (tr.delta t)) := by
      funext d
      have hlin_d := congrFun (tr.stage_lin t (tr.compState t) (tr.exactState t)) d
      rw [tr.comp_step t, tr.exact_step t]
      unfold vecScale vecSub vecAdd at *
      dsimp only
      have hre : tr.stage t (tr.compState t) d + tr.delta t d - tr.stage t (tr.exactState t) d =
          (tr.stage t (tr.compState t) d - tr.stage t (tr.exactState t) d) + tr.delta t d := by omega
      rw [hre, hlin_d, Int.mul_add]
    rw [hdecomp]
    have hR_nn : 0 ≤ u * Zt + ipow S (t + 1) * etaVec :=
      Int.add_nonneg (Int.mul_nonneg hu hZt_nn) (Int.mul_nonneg (@ipow_nonneg S (by omega) (t + 1)) heV_nn)
    have htri := norm_add_sq_le_mul _ _ (S * Bt) (u * Zt + ipow S (t + 1) * etaVec) 1
      (Int.mul_nonneg (by omega) hBt_nn) hR_nn (by omega)
      (by rw [Int.mul_one]; exact hprop_sq) (by rw [Int.mul_one]; exact hdelta_sq)
    rw [Int.mul_one] at htri
    let Bnext := (ipow (S + u) (t + 1) - ipow S (t + 1)) * normX +
                 (((t + 1 : Nat) : Int) * ipow (S + u) (t + 1)) * etaVec
    have hle_next : S * Bt + (u * Zt + ipow S (t + 1) * etaVec) ≤ Bnext := by
      dsimp only [Bt, Zt, Bnext]
      rw [Int.mul_add, Int.mul_add]
      have hXpart : S * ((Sut - St) * normX) + u * (Sut * normX) =
          (ipow (S + u) (t + 1) - ipow S (t + 1)) * normX := by
        rw [← Int.mul_assoc, ← Int.mul_assoc, ← Int.add_mul]; congr 1
        dsimp only [St, Sut]; simp only [ipow]
        rw [Int.mul_sub, Int.mul_add (ipow (S + u) t) S u,
            Int.mul_comm (ipow (S + u) t) S, Int.mul_comm (ipow (S + u) t) u,
            Int.mul_comm (ipow S t) S]
        omega
      have hEpart :
          S * (((t : Int) * Sut) * etaVec) + u * (((t : Int) * Sut) * etaVec) +
          ipow S (t + 1) * etaVec ≤
          (((t + 1 : Nat) : Int) * ipow (S + u) (t + 1)) * etaVec := by
        rw [← Int.mul_assoc S ((t : Int) * Sut) etaVec, ← Int.mul_assoc u ((t : Int) * Sut) etaVec,
            ← Int.add_mul, ← Int.add_mul]
        refine Int.mul_le_mul_of_nonneg_right ?_ heV_nn
        have hc1 : S * ((t : Int) * Sut) + u * ((t : Int) * Sut) = (t : Int) * ipow (S + u) (t + 1) := by
          rw [← Int.add_mul]; simp only [ipow]
          rw [mul_left_comm_int (S + u) (t : Int), Int.mul_comm (S + u) Sut]
        have hcast : (((t + 1 : Nat) : Int) * ipow (S + u) (t + 1)) =
            (t : Int) * ipow (S + u) (t + 1) + ipow (S + u) (t + 1) := by
          have : ((t + 1 : Nat) : Int) = (t : Int) + 1 := by omega
          rw [this, Int.add_mul, Int.one_mul]
        rw [hcast]; omega
      omega
    have hL_nn : 0 ≤ S * Bt + (u * Zt + ipow S (t + 1) * etaVec) :=
      Int.add_nonneg (Int.mul_nonneg (by omega) hBt_nn) hR_nn
    have hsq_le := Int.le_trans
      (Int.mul_le_mul_of_nonneg_left hle_next hL_nn)
      (Int.mul_le_mul_of_nonneg_right hle_next (Int.le_trans hL_nn hle_next))
    exact Int.le_trans htri hsq_le

theorem perturbed_dot_error {D : Nat}
    (Rq Rk q_hat k_hat : Fin D → Int)
    (normQ normK errQ errK : Int)
    (hQ_nn : 0 ≤ normQ) (hK_nn : 0 ≤ normK)
    (heQ_nn : 0 ≤ errQ) (heK_nn : 0 ≤ errK)
    (hQ : normSq Rq ≤ normQ * normQ)
    (hK : normSq Rk ≤ normK * normK)
    (heQ : normSq (vecSub q_hat Rq) ≤ errQ * errQ)
    (heK : normSq (vecSub k_hat Rk) ≤ errK * errK) :
    iabs (dot q_hat k_hat - dot Rq Rk) ≤
      errQ * normK + normQ * errK + errQ * errK := by
  let dq := vecSub q_hat Rq
  let dk := vecSub k_hat Rk
  have hdecomp : dot q_hat k_hat - dot Rq Rk = dot dq Rk + dot Rq dk + dot dq dk := by
    unfold dot; rw [← sumFin_sub, ← sumFin_add, ← sumFin_add]; congr 1; funext d
    change q_hat d * k_hat d - Rq d * Rk d =
      (q_hat d - Rq d) * Rk d + Rq d * (k_hat d - Rk d) + (q_hat d - Rq d) * (k_hat d - Rk d)
    rw [Int.sub_mul, Int.mul_sub, Int.sub_mul, Int.mul_sub, Int.mul_sub]; omega
  rw [hdecomp]
  have htri1 := iabs_add_le (dot dq Rk + dot Rq dk) (dot dq dk)
  have htri2 := iabs_add_le (dot dq Rk) (dot Rq dk)
  have h1 := iabs_dot_le dq Rk errQ normK heQ_nn hK_nn heQ hK
  have h2 := iabs_dot_le Rq dk normQ errK hQ_nn heK_nn hQ heK
  have h3 := iabs_dot_le dq dk errQ errK heQ_nn heK_nn heQ heK
  omega

theorem trace_fwht_dot_error_derived {D m : Nat} {S u K : Int}
    (trQ trK : RoundedButterflyTrace D m S u K)
    (hS : 0 < S) (hu : 0 ≤ u) (hK : 0 < K) :
    let normQ := isqrtCeil (ipow K m * normSq (trQ.exactState 0))
    let normK := isqrtCeil (ipow K m * normSq (trK.exactState 0))
    ipow S (2 * m) * iabs (dot (trQ.compState m) (trK.compState m) -
                           dot (trQ.exactState m) (trK.exactState m)) ≤
      (ipow (S + u) (2 * m) - ipow S (2 * m)) * (normQ * normK) := by
  intro normQ normK
  let Sm := ipow S m
  let Sum := ipow (S + u) m
  have hSm_nn : 0 ≤ Sm := @ipow_nonneg S (by omega) m
  have hSm_le : Sm ≤ Sum := ipow_le_ipow (by omega) (by omega) m
  have hEm_nn : 0 ≤ Sum - Sm := by omega
  have hQ_nn : 0 ≤ normQ := isqrtCeil_nonneg _
  have hK_nn : 0 ≤ normK := isqrtCeil_nonneg _
  have hQ_sq : ipow K m * normSq (trQ.exactState 0) ≤ normQ * normQ := le_isqrtCeil_sq _
  have hK_sq : ipow K m * normSq (trK.exactState 0) ≤ normK * normK := le_isqrtCeil_sq _
  have hQm_norm : normSq (trQ.exactState m) = ipow K m * normSq (trQ.exactState 0) := by
    have hinv : ∀ t, normSq (trQ.exactState t) = ipow K t * normSq (trQ.exactState 0) := by
      intro t; induction t with
      | zero => simp [ipow]
      | succ t ih => rw [trQ.exact_step t, trQ.stage_scale t, ih]; simp only [ipow]; rw [Int.mul_comm (ipow K t) K, Int.mul_assoc]
    exact hinv m
  have hKm_norm : normSq (trK.exactState m) = ipow K m * normSq (trK.exactState 0) := by
    have hinv : ∀ t, normSq (trK.exactState t) = ipow K t * normSq (trK.exactState 0) := by
      intro t; induction t with
      | zero => simp [ipow]
      | succ t ih => rw [trK.exact_step t, trK.stage_scale t, ih]; simp only [ipow]; rw [Int.mul_comm (ipow K t) K, Int.mul_assoc]
    exact hinv m
  have hQ_err_raw := butterfly_trace_higham_bound trQ hS hu hK m
  have hK_err_raw := butterfly_trace_higham_bound trK hS hu hK m
  have hQ_err : normSq (vecScale Sm (vecSub (trQ.compState m) (trQ.exactState m))) ≤
      ((Sum - Sm) * normQ) * ((Sum - Sm) * normQ) := by
    have h1 := Int.le_trans hQ_err_raw
      (Int.mul_le_mul_of_nonneg_left hQ_sq (Int.mul_nonneg hEm_nn hEm_nn))
    have h2 : ((Sum - Sm) * (Sum - Sm)) * (normQ * normQ) =
        ((Sum - Sm) * normQ) * ((Sum - Sm) * normQ) := by
      rw [Int.mul_assoc, mul_left_comm_int (Sum - Sm) normQ, ← Int.mul_assoc]
    exact h2 ▸ h1
  have hK_err : normSq (vecScale Sm (vecSub (trK.compState m) (trK.exactState m))) ≤
      ((Sum - Sm) * normK) * ((Sum - Sm) * normK) := by
    have h1 := Int.le_trans hK_err_raw
      (Int.mul_le_mul_of_nonneg_left hK_sq (Int.mul_nonneg hEm_nn hEm_nn))
    have h2 : ((Sum - Sm) * (Sum - Sm)) * (normK * normK) =
        ((Sum - Sm) * normK) * ((Sum - Sm) * normK) := by
      rw [Int.mul_assoc, mul_left_comm_int (Sum - Sm) normK, ← Int.mul_assoc]
    exact h2 ▸ h1
  have hQm_sc : normSq (vecScale Sm (trQ.exactState m)) ≤ (Sm * normQ) * (Sm * normQ) := by
    rw [normSq_scale, hQm_norm]
    have h1 := Int.mul_le_mul_of_nonneg_left hQ_sq (Int.mul_nonneg hSm_nn hSm_nn)
    have h2 : (Sm * Sm) * (normQ * normQ) = (Sm * normQ) * (Sm * normQ) := by
      rw [Int.mul_assoc, mul_left_comm_int Sm normQ, ← Int.mul_assoc]
    exact h2 ▸ h1
  have hKm_sc : normSq (vecScale Sm (trK.exactState m)) ≤ (Sm * normK) * (Sm * normK) := by
    rw [normSq_scale, hKm_norm]
    have h1 := Int.mul_le_mul_of_nonneg_left hK_sq (Int.mul_nonneg hSm_nn hSm_nn)
    have h2 : (Sm * Sm) * (normK * normK) = (Sm * normK) * (Sm * normK) := by
      rw [Int.mul_assoc, mul_left_comm_int Sm normK, ← Int.mul_assoc]
    exact h2 ▸ h1
  have hsubQ : vecSub (vecScale Sm (trQ.compState m)) (vecScale Sm (trQ.exactState m)) =
      vecScale Sm (vecSub (trQ.compState m) (trQ.exactState m)) := by
    funext d; unfold vecSub vecScale; rw [Int.mul_sub]
  have hsubK : vecSub (vecScale Sm (trK.compState m)) (vecScale Sm (trK.exactState m)) =
      vecScale Sm (vecSub (trK.compState m) (trK.exactState m)) := by
    funext d; unfold vecSub vecScale; rw [Int.mul_sub]
  have hpert := perturbed_dot_error
    (vecScale Sm (trQ.exactState m)) (vecScale Sm (trK.exactState m))
    (vecScale Sm (trQ.compState m))  (vecScale Sm (trK.compState m))
    (Sm * normQ) (Sm * normK) ((Sum - Sm) * normQ) ((Sum - Sm) * normK)
    (Int.mul_nonneg hSm_nn hQ_nn) (Int.mul_nonneg hSm_nn hK_nn)
    (Int.mul_nonneg hEm_nn hQ_nn) (Int.mul_nonneg hEm_nn hK_nn)
    hQm_sc hKm_sc (hsubQ ▸ hQ_err) (hsubK ▸ hK_err)
  have hpowS : ipow S (2 * m) = Sm * Sm := by
    have h2m : 2 * m = m + m := by omega
    rw [h2m]; exact ipow_add S m m
  have hpowSu : ipow (S + u) (2 * m) = Sum * Sum := by
    have h2m : 2 * m = m + m := by omega
    rw [h2m]; exact ipow_add (S + u) m m
  rw [hpowS, hpowSu]
  have hlhs : (Sm * Sm) * iabs (dot (trQ.compState m) (trK.compState m) -
                                 dot (trQ.exactState m) (trK.exactState m)) =
      iabs (dot (vecScale Sm (trQ.compState m)) (vecScale Sm (trK.compState m)) -
            dot (vecScale Sm (trQ.exactState m)) (vecScale Sm (trK.exactState m))) := by
    rw [dot_scale, dot_scale, ← Int.mul_sub, iabs_mul]
    have hnn : iabs (Sm * Sm) = Sm * Sm := by
      unfold iabs; have := Int.mul_nonneg hSm_nn hSm_nn; simp [this]
    rw [hnn]
  have hrhs :
      ((Sum - Sm) * normQ) * (Sm * normK) + (Sm * normQ) * ((Sum - Sm) * normK) +
      ((Sum - Sm) * normQ) * ((Sum - Sm) * normK) =
      (Sum * Sum - Sm * Sm) * (normQ * normK) := by
    have p1 : ((Sum - Sm) * normQ) * (Sm * normK) = ((Sum - Sm) * Sm) * (normQ * normK) := by
      rw [Int.mul_assoc, mul_left_comm_int normQ, ← Int.mul_assoc]
    have p2 : (Sm * normQ) * ((Sum - Sm) * normK) = (Sm * (Sum - Sm)) * (normQ * normK) := by
      rw [Int.mul_assoc, mul_left_comm_int normQ, ← Int.mul_assoc]
    have p3 : ((Sum - Sm) * normQ) * ((Sum - Sm) * normK) = ((Sum - Sm) * (Sum - Sm)) * (normQ * normK) := by
      rw [Int.mul_assoc, mul_left_comm_int normQ, ← Int.mul_assoc]
    rw [p1, p2, p3, ← Int.add_mul, ← Int.add_mul]; congr 1
    rw [Int.sub_mul, Int.mul_sub, Int.sub_mul, Int.mul_sub, Int.mul_sub, Int.mul_comm Sm Sum]; omega
  rw [hlhs, ← hrhs]; exact hpert

/-! ## Layer 4: 統一 Master 定理（FTZ/非正規化数床 `η` 込み）と非ゼロ誤差・FTZ 証人 -/

/-- 証明書付きスケーリング上界の計算可能定義（FTZ/非正規化数床 `η ≥ 0` 込み） -/
def certifiedUpperScaled {D n m : Nat} (hn : 0 < n)
    (R : ScaledOrthogonalMap D) (S u K η : Int)
    (keys : Fin n → Fin D → Int) (q : Fin D → Int)
    (trQ : RoundedButterflyTrace D m S u K)
    (trK : Fin n → RoundedButterflyTrace D m S u K)
    (trDotRaw : RoundedDotTraceTotal D S u η q (buildGroupBound keys hn).center)
    (trDotFwht : RoundedDotTraceTotal D S u η (trQ.compState m)
                   (buildGroupBound (fun i => (trK i).compState m) hn).center) : Int :=
  let gbRaw := buildGroupBound keys hn
  let gbFwht := buildGroupBound (fun i => (trK i).compState m) hn
  let SD := ipow S D
  let SuD := ipow (S + u) D
  let S2m := ipow S (2 * m)
  let Su2m := ipow (S + u) (2 * m)
  let etaTerm := ((D : Int) * SuD) * η
  let dotRaw_cert := SD * trDotRaw.acc D (Nat.le_refl D) + (SuD - SD) * absDot q gbRaw.center + etaTerm
  let dotFwht_cert := SD * trDotFwht.acc D (Nat.le_refl D) +
                      (SuD - SD) * absDot (trQ.compState m) gbFwht.center + etaTerm
  let geomRaw := min (isqrtCeil (normSq q * gbRaw.radiusSq)) (boxErr gbRaw q)
  let geomFwht := min (isqrtCeil (normSq (trQ.compState m) * gbFwht.radiusSq))
                      (boxErr gbFwht (trQ.compState m))
  let normQ := isqrtCeil (ipow K m * normSq (trQ.exactState 0))
  let maxNormK := maxFin n hn (fun i => isqrtCeil (ipow K m * normSq ((trK i).exactState 0)))
  let maxAbsRef := maxFin n hn (fun i => absDot q (keys i))
  let H_margin := (Su2m - S2m) * (normQ * maxNormK)
  let U_raw_W := S2m * R.scaleSq * (dotRaw_cert + SD * geomRaw)
  let U_fwht_W := S2m * (dotFwht_cert + SD * geomFwht) + SD * H_margin
  let ref_margin_W := S2m * R.scaleSq * ((SuD - SD) * maxAbsRef + etaTerm)
  min U_raw_W U_fwht_W + ref_margin_W

theorem master_hyper_photon_exact_topk_soundness {D n m : Nat} (hn : 0 < n)
    (R : ScaledOrthogonalMap D)
    (S u K η : Int)
    (keys : Fin n → Fin D → Int)
    (q : Fin D → Int)
    (trQ : RoundedButterflyTrace D m S u K)
    (trK : Fin n → RoundedButterflyTrace D m S u K)
    (trDotRaw : RoundedDotTraceTotal D S u η q (buildGroupBound keys hn).center)
    (trDotFwht : RoundedDotTraceTotal D S u η (trQ.compState m)
                   (buildGroupBound (fun i => (trK i).compState m) hn).center)
    (trRef : (i : Fin n) → RoundedDotTraceTotal D S u η q (keys i))
    (cutoff : ExtScore)
    (hS : 0 < S) (hu : 0 ≤ u) (hK : 0 < K) (hη : 0 ≤ η)
    (hQ_exact : trQ.exactState m = R.apply q)
    (hK_exact : ∀ i, (trK i).exactState m = R.apply (keys i))
    (hPrune :
      canPrune
        (.finite (certifiedUpperScaled hn R S u K η keys q trQ trK trDotRaw trDotFwht))
        (match cutoff with
         | .finite τ => .finite (ipow S (2 * m) * ipow S D * R.scaleSq * τ)
         | .nonFinite => .nonFinite) = true) :
    ∃ τ : Int, cutoff = .finite τ ∧ ∀ i : Fin n, (trRef i).acc D (Nat.le_refl D) < τ := by
  cases cutoff with
  | nonFinite => simp [canPrune] at hPrune
  | finite τ =>
    refine ⟨τ, rfl, ?_⟩
    intro i
    simp only [canPrune, decide_eq_true_eq] at hPrune
    unfold certifiedUpperScaled at hPrune
    dsimp only at hPrune
    let gbRaw := buildGroupBound keys hn
    let gbFwht := buildGroupBound (fun j => (trK j).compState m) hn
    let SD := ipow S D
    let SuD := ipow (S + u) D
    let S2m := ipow S (2 * m)
    let Su2m := ipow (S + u) (2 * m)
    let W := S2m * SD
    let etaTerm := ((D : Int) * SuD) * η
    let dotRaw_cert := SD * trDotRaw.acc D (Nat.le_refl D) + (SuD - SD) * absDot q gbRaw.center + etaTerm
    let dotFwht_cert := SD * trDotFwht.acc D (Nat.le_refl D) +
                        (SuD - SD) * absDot (trQ.compState m) gbFwht.center + etaTerm
    let geomRaw := min (isqrtCeil (normSq q * gbRaw.radiusSq)) (boxErr gbRaw q)
    let geomFwht := min (isqrtCeil (normSq (trQ.compState m) * gbFwht.radiusSq))
                        (boxErr gbFwht (trQ.compState m))
    let normQ := isqrtCeil (ipow K m * normSq (trQ.exactState 0))
    let normKi := isqrtCeil (ipow K m * normSq ((trK i).exactState 0))
    let maxNormK := maxFin n hn (fun j => isqrtCeil (ipow K m * normSq ((trK j).exactState 0)))
    let maxAbsRef := maxFin n hn (fun j => absDot q (keys j))
    let H_margin := (Su2m - S2m) * (normQ * maxNormK)
    have hSD_pos : 0 < SD := ipow_pos hS D
    have hS2m_pos : 0 < S2m := ipow_pos hS (2 * m)
    have hW_pos : 0 < W := Int.mul_pos hS2m_pos hSD_pos
    have hWR_pos : 0 < W * R.scaleSq := Int.mul_pos hW_pos R.scaleSq_pos
    have hSuD_ge : SD ≤ SuD := ipow_le_ipow (by omega) (by omega) D
    have hSu2m_ge : S2m ≤ Su2m := ipow_le_ipow (by omega) (by omega) (2 * m)
    -- (1) Raw 側上界（FTZ/非正規化数床 η 込み）
    have hRaw_geom := geomUpperBound_sound gbRaw q (keys i) (buildGroupBound_enclosed keys hn i)
    have hRaw_dot_err := rounded_dot_total_higham_bound trDotRaw hS hu hη
    have hRaw_dot_le : SD * dot q gbRaw.center ≤ dotRaw_cert := by
      have h1 : dot q gbRaw.center - trDotRaw.acc D (Nat.le_refl D) ≤
          iabs (trDotRaw.acc D (Nat.le_refl D) - dot q gbRaw.center) := by
        have := neg_le_iabs (trDotRaw.acc D (Nat.le_refl D) - dot q gbRaw.center); omega
      have h2 := Int.mul_le_mul_of_nonneg_left h1 (by omega : 0 ≤ SD)
      rw [Int.mul_sub] at h2
      have h3 := Int.le_trans h2 hRaw_dot_err
      dsimp only [dotRaw_cert, SD, SuD, gbRaw, etaTerm] at h2 h3 ⊢
      omega
    have hRaw_SD : SD * dot q (keys i) ≤ dotRaw_cert + SD * geomRaw := by
      have h1 := Int.mul_le_mul_of_nonneg_left hRaw_geom (by omega : 0 ≤ SD)
      unfold geomUpperBound at h1; rw [Int.mul_add] at h1
      exact Int.le_trans h1 (Int.add_le_add hRaw_dot_le (Int.le_refl _))
    have hRaw_W : (W * R.scaleSq) * dot q (keys i) ≤ S2m * R.scaleSq * (dotRaw_cert + SD * geomRaw) := by
      have h1 := Int.mul_le_mul_of_nonneg_left hRaw_SD
        (Int.mul_nonneg (by omega : 0 ≤ S2m) (Int.le_of_lt R.scaleSq_pos))
      have hrearr : (S2m * R.scaleSq) * (SD * dot q (keys i)) = (W * R.scaleSq) * dot q (keys i) := by
        simp only [W]; rw [← Int.mul_assoc, Int.mul_assoc S2m R.scaleSq SD,
                           Int.mul_comm R.scaleSq SD, ← Int.mul_assoc]
      exact hrearr ▸ h1
    -- (2) FWHT 側上界（FTZ/非正規化数床 η 込み）
    have hFwht_geom := geomUpperBound_sound gbFwht (trQ.compState m) ((trK i).compState m)
      (buildGroupBound_enclosed (fun j => (trK j).compState m) hn i)
    have hFwht_dot_err := rounded_dot_total_higham_bound trDotFwht hS hu hη
    have hFwht_dot_le : SD * dot (trQ.compState m) gbFwht.center ≤ dotFwht_cert := by
      have h1 : dot (trQ.compState m) gbFwht.center - trDotFwht.acc D (Nat.le_refl D) ≤
          iabs (trDotFwht.acc D (Nat.le_refl D) - dot (trQ.compState m) gbFwht.center) := by
        have := neg_le_iabs (trDotFwht.acc D (Nat.le_refl D) - dot (trQ.compState m) gbFwht.center); omega
      have h2 := Int.mul_le_mul_of_nonneg_left h1 (by omega : 0 ≤ SD)
      rw [Int.mul_sub] at h2
      have h3 := Int.le_trans h2 hFwht_dot_err
      dsimp only [dotFwht_cert, SD, SuD, gbFwht, etaTerm] at h2 h3 ⊢
      omega
    have hFwht_SD : SD * dot (trQ.compState m) ((trK i).compState m) ≤ dotFwht_cert + SD * geomFwht := by
      have h1 := Int.mul_le_mul_of_nonneg_left hFwht_geom (by omega : 0 ≤ SD)
      unfold geomUpperBound at h1; rw [Int.mul_add] at h1
      exact Int.le_trans h1 (Int.add_le_add hFwht_dot_le (Int.le_refl _))
    have hHigham_i := trace_fwht_dot_error_derived trQ (trK i) hS hu hK
    have hnormKi_le : normKi ≤ maxNormK :=
      le_maxFin n hn (fun j => isqrtCeil (ipow K m * normSq ((trK j).exactState 0))) i
    have hHigham_max :
        S2m * iabs (dot (trQ.compState m) ((trK i).compState m) -
                    dot (trQ.exactState m) ((trK i).exactState m)) ≤ H_margin := by
      have h1 := Int.mul_le_mul_of_nonneg_left hnormKi_le (isqrtCeil_nonneg (ipow K m * normSq (trQ.exactState 0)))
      have h2 := Int.mul_le_mul_of_nonneg_left h1 (by omega : 0 ≤ Su2m - S2m)
      exact Int.le_trans hHigham_i h2
    have hdiff_le :
        dot (trQ.exactState m) ((trK i).exactState m) -
        dot (trQ.compState m) ((trK i).compState m) ≤
        iabs (dot (trQ.compState m) ((trK i).compState m) -
              dot (trQ.exactState m) ((trK i).exactState m)) := by
      have := neg_le_iabs (dot (trQ.compState m) ((trK i).compState m) -
                           dot (trQ.exactState m) ((trK i).exactState m)); omega
    have hdiff_W :
        W * (dot (trQ.exactState m) ((trK i).exactState m) -
             dot (trQ.compState m) ((trK i).compState m)) ≤ SD * H_margin := by
      have h1 := Int.le_trans (Int.mul_le_mul_of_nonneg_left hdiff_le (by omega : 0 ≤ S2m)) hHigham_max
      have h2 := Int.mul_le_mul_of_nonneg_left h1 (by omega : 0 ≤ SD)
      have hrearr : SD * (S2m * (dot (trQ.exactState m) ((trK i).exactState m) -
                                 dot (trQ.compState m) ((trK i).compState m))) =
                    W * (dot (trQ.exactState m) ((trK i).exactState m) -
                         dot (trQ.compState m) ((trK i).compState m)) := by
        simp only [W]; rw [← Int.mul_assoc, Int.mul_comm SD S2m]
      exact hrearr ▸ h2
    have hFwht_W : (W * R.scaleSq) * dot q (keys i) ≤
        S2m * (dotFwht_cert + SD * geomFwht) + SD * H_margin := by
      have h1 := Int.mul_le_mul_of_nonneg_left hFwht_SD (by omega : 0 ≤ S2m)
      rw [← Int.mul_assoc] at h1
      rw [Int.mul_assoc W R.scaleSq, ← R.inner_scaling q (keys i), ← hQ_exact, ← hK_exact i]
      rw [Int.mul_sub] at hdiff_W
      have hW_eq : S2m * SD = W := rfl
      rw [hW_eq] at h1
      omega
    -- (3) FP32 基準スコア `trRef i` の丸め誤差（FTZ 床 η 込み）
    have hRef_err := rounded_dot_total_higham_bound (trRef i) hS hu hη
    have hRef_le : SD * (trRef i).acc D (Nat.le_refl D) ≤
        SD * dot q (keys i) + ((SuD - SD) * maxAbsRef + etaTerm) := by
      have h1 : (trRef i).acc D (Nat.le_refl D) - dot q (keys i) ≤
          iabs ((trRef i).acc D (Nat.le_refl D) - dot q (keys i)) := le_iabs_self _
      have h2 := Int.mul_le_mul_of_nonneg_left h1 (by omega : 0 ≤ SD)
      rw [Int.mul_sub] at h2
      have h3 := Int.le_trans h2 hRef_err
      have h4 : absDot q (keys i) ≤ maxAbsRef := le_maxFin n hn (fun j => absDot q (keys j)) i
      have h5 := Int.mul_le_mul_of_nonneg_left h4 (by omega : 0 ≤ SuD - SD)
      dsimp only [SD, SuD, maxAbsRef, etaTerm] at h2 h3 h4 h5 ⊢
      omega
    have hRef_W : (W * R.scaleSq) * (trRef i).acc D (Nat.le_refl D) ≤
        (W * R.scaleSq) * dot q (keys i) + S2m * R.scaleSq * ((SuD - SD) * maxAbsRef + etaTerm) := by
      have h1 := Int.mul_le_mul_of_nonneg_left hRef_le
        (Int.mul_nonneg (by omega : 0 ≤ S2m) (Int.le_of_lt R.scaleSq_pos))
      rw [Int.mul_add] at h1
      have hrearr1 : (S2m * R.scaleSq) * (SD * (trRef i).acc D (Nat.le_refl D)) =
          (W * R.scaleSq) * (trRef i).acc D (Nat.le_refl D) := by
        simp only [W]; rw [← Int.mul_assoc, Int.mul_assoc S2m R.scaleSq SD,
                           Int.mul_comm R.scaleSq SD, ← Int.mul_assoc]
      have hrearr2 : (S2m * R.scaleSq) * (SD * dot q (keys i)) =
          (W * R.scaleSq) * dot q (keys i) := by
        simp only [W]; rw [← Int.mul_assoc, Int.mul_assoc S2m R.scaleSq SD,
                           Int.mul_comm R.scaleSq SD, ← Int.mul_assoc]
      rw [hrearr1, hrearr2] at h1; exact h1
    -- (4) 明示連鎖で `scoreRef i < τ` を導出
    have hMin : (W * R.scaleSq) * dot q (keys i) ≤
        min (S2m * R.scaleSq * (dotRaw_cert + SD * geomRaw))
            (S2m * (dotFwht_cert + SD * geomFwht) + SD * H_margin) := by omega
    have hTot : (W * R.scaleSq) * (trRef i).acc D (Nat.le_refl D) ≤
        min (S2m * R.scaleSq * (dotRaw_cert + SD * geomRaw))
            (S2m * (dotFwht_cert + SD * geomFwht) + SD * H_margin) +
        S2m * R.scaleSq * ((SuD - SD) * maxAbsRef + etaTerm) :=
      Int.le_trans hRef_W (Int.add_le_add hMin (Int.le_refl _))
    have hStrict : (W * R.scaleSq) * (trRef i).acc D (Nat.le_refl D) < (W * R.scaleSq) * τ :=
      Int.lt_of_le_of_lt hTot hPrune
    by_cases hlt : (trRef i).acc D (Nat.le_refl D) < τ
    · exact hlt
    · have hge : τ ≤ (trRef i).acc D (Nat.le_refl D) := by omega
      have := Int.mul_le_mul_of_nonneg_left hge (by omega : 0 ≤ W * R.scaleSq)
      omega

theorem topk_pruning_invariance {n K : Nat}
    (groupScores : Fin n → Int)
    (topKScores : Fin K → Int)
    (τ : Int)
    (hTopK : ∀ j : Fin K, τ ≤ topKScores j)
    (hPruned : ∀ i : Fin n, groupScores i < τ) :
    ∀ (i : Fin n) (j : Fin K), groupScores i < topKScores j ∧ groupScores i ≠ topKScores j := by
  intro i j
  have h1 := hPruned i
  have h2 := hTopK j
  exact ⟨by omega, by omega⟩

def fwht2CompNonzero : Nat → (Fin 2 → Int)
  | 0 => fun d => if d.val = 0 then 100 else 0
  | 1 => fun d => if d.val = 0 then 101 else 99
  | t + 2 => fwht2.apply (fwht2CompNonzero (t + 1))

def fwht2_nonzero_rounded_trace (S u : Int) (hu : 0 ≤ u) (hSu : S ≤ u * 100) :
    RoundedButterflyTrace 2 1 S u 2 where
  stage := fun _ v => fwht2.apply v
  stage_scale := fun _ v => fwht2.inner_scaling v v
  stage_lin := fun _ a b => by
    funext d; rcases d with ⟨v, hv⟩
    match v, hv with
    | 0, _ => simp [fwht2, vecSub]; omega
    | 1, _ => simp [fwht2, vecSub]; omega
    | _ + 2, _ => omega
  exactState := fwht2Iter (fun d => if d.val = 0 then 100 else 0)
  compState  := fwht2CompNonzero
  delta      := fun t d => if t = 0 then (if d.val = 0 then 1 else -1) else 0
  init_eq    := rfl
  exact_step := fun _ => rfl
  comp_step  := fun t => by
    cases t with
    | zero =>
      funext d; rcases d with ⟨v, hv⟩
      match v, hv with
      | 0, _ => simp [fwht2CompNonzero, fwht2, vecAdd]
      | 1, _ => simp [fwht2CompNonzero, fwht2, vecAdd]
      | _ + 2, _ => omega
    | succ k =>
      funext d; simp [fwht2CompNonzero, vecAdd]
  scalar_round := fun t d => by
    cases t with
    | zero =>
      rcases d with ⟨v, hv⟩
      match v, hv with
      | 0, _ => simp [fwht2CompNonzero, fwht2, iabs]; omega
      | 1, _ => simp [fwht2CompNonzero, fwht2, iabs]; omega
      | _ + 2, _ => omega
    | succ k =>
      have hk0 : k + 1 ≠ 0 := Nat.succ_ne_zero k
      simp only [hk0, ↓reduceIte]
      have h0 : iabs 0 = 0 := rfl
      rw [h0, Int.mul_zero]
      exact Int.mul_nonneg hu (iabs_nonneg _)

/--
  完全 End-to-End 証人（非ゼロ FWHT 丸め誤差 `delta 0 = (1,-1)` かつ 非ゼロ FTZ 床 `η = 1` 同時成立！）:
  `master_hyper_photon_exact_topk_soundness` ＋ `topk_pruning_invariance` を同時検証する。
-/
theorem master_nonzero_rounding_ftz_topk_witness :
    let q : Fin 2 → Int := fun d => if d.val = 0 then 100 else 0
    let keys : Fin 2 → Fin 2 → Int := fun idx d =>
      if d.val = 0 then (if idx.val = 0 then 1 else 2) else 0
    let trRef : (i : Fin 2) → RoundedDotTraceTotal 2 100 1 1 q (keys i) :=
      fun i => exactDotTraceTotal 100 1 1 (by omega) (by omega) (by omega) q (keys i)
    let topKScores : Fin 2 → Int := fun j => if j.val = 0 then 500 else 600
    ∀ (i j : Fin 2),
      (trRef i).acc 2 (Nat.le_refl 2) < topKScores j ∧
      (trRef i).acc 2 (Nat.le_refl 2) ≠ topKScores j := by
  intro q keys trRef topKScores
  let trQ := fwht2_nonzero_rounded_trace 100 1 (by omega) (by omega)
  let trK : Fin 2 → RoundedButterflyTrace 2 1 100 1 2 :=
    fun i => fwht2_exact_trace (keys i) 100 1 (by omega)
  let trDotRaw := exactDotTraceTotal 100 1 1 (by omega) (by omega) (by omega)
                    q (buildGroupBound keys (by omega)).center
  let trDotFwht := exactDotTraceTotal 100 1 1 (by omega) (by omega) (by omega)
                     (trQ.compState 1) (buildGroupBound (fun i => (trK i).compState 1) (by omega)).center
  have hM := master_hyper_photon_exact_topk_soundness (hn := by omega)
    fwht2 100 1 2 1 keys q trQ trK trDotRaw trDotFwht trRef (.finite 500)
    (by omega) (by omega) (by omega) (by omega) rfl (fun _ => rfl) (by decide)
  rcases hM with ⟨τ, hτ, hlt⟩
  cases hτ
  exact topk_pruning_invariance
    (fun i => (trRef i).acc 2 (Nat.le_refl 2)) topKScores 500
    (fun j => by dsimp only [topKScores]; split <;> omega)
    hlt

/--
  FTZ/非正規化数床 `η ≥ 0` 込みの 2ベクトル FWHT 回転内積前方誤差（`butterfly_trace_total_higham_bound` 直接接続）:
    `S^(2m) * |⟨q_hat, k_hat⟩ - ⟨Rq, Rk⟩| ≤ E_Q * (S^m * normK) + (S^m * normQ) * E_K + E_Q * E_K`
-/
theorem trace_fwht_total_dot_error_derived {D m : Nat} {S u η : Int}
    (trQ trK : RoundedButterflyTraceTotal D m S u η)
    (hS : 0 < S) (hu : 0 ≤ u) (hη : 0 ≤ η) :
    let normQ := isqrtCeil (normSq (trQ.exactState 0))
    let normK := isqrtCeil (normSq (trK.exactState 0))
    let etaVec := isqrtCeil (D : Int) * η
    let Sm := ipow S m
    let Sum := ipow (S + u) m
    let EQ := (Sum - Sm) * normQ + ((m : Int) * Sum) * etaVec
    let EK := (Sum - Sm) * normK + ((m : Int) * Sum) * etaVec
    ipow S (2 * m) * iabs (dot (trQ.compState m) (trK.compState m) -
                           dot (trQ.exactState m) (trK.exactState m)) ≤
      EQ * (Sm * normK) + (Sm * normQ) * EK + EQ * EK := by
  intro normQ normK etaVec Sm Sum EQ EK
  have hSm_nn : 0 ≤ Sm := @ipow_nonneg S (by omega) m
  have hSm_le : Sm ≤ Sum := ipow_le_ipow (by omega) (by omega) m
  have hSum_nn : 0 ≤ Sum := Int.le_trans hSm_nn hSm_le
  have hQ_nn : 0 ≤ normQ := isqrtCeil_nonneg _
  have hK_nn : 0 ≤ normK := isqrtCeil_nonneg _
  have heV_nn : 0 ≤ etaVec := Int.mul_nonneg (isqrtCeil_nonneg _) hη
  have hEQ_nn : 0 ≤ EQ :=
    Int.add_nonneg (Int.mul_nonneg (by omega) hQ_nn) (Int.mul_nonneg (Int.mul_nonneg (by omega) hSum_nn) heV_nn)
  have hEK_nn : 0 ≤ EK :=
    Int.add_nonneg (Int.mul_nonneg (by omega) hK_nn) (Int.mul_nonneg (Int.mul_nonneg (by omega) hSum_nn) heV_nn)
  have hQ_err := butterfly_trace_total_higham_bound trQ hS hu hη m
  have hK_err := butterfly_trace_total_higham_bound trK hS hu hη m
  have hQm_norm : normSq (trQ.exactState m) ≤ normQ * normQ := by
    have hinv : ∀ t, normSq (trQ.exactState t) ≤ normQ * normQ := by
      intro t; induction t with
      | zero => exact le_isqrtCeil_sq _
      | succ t ih => rw [trQ.exact_step t, trQ.stage_iso t]; exact ih
    exact hinv m
  have hKm_norm : normSq (trK.exactState m) ≤ normK * normK := by
    have hinv : ∀ t, normSq (trK.exactState t) ≤ normK * normK := by
      intro t; induction t with
      | zero => exact le_isqrtCeil_sq _
      | succ t ih => rw [trK.exact_step t, trK.stage_iso t]; exact ih
    exact hinv m
  have hQm_sc : normSq (vecScale Sm (trQ.exactState m)) ≤ (Sm * normQ) * (Sm * normQ) := by
    rw [normSq_scale]
    have h1 := Int.mul_le_mul_of_nonneg_left hQm_norm (Int.mul_nonneg hSm_nn hSm_nn)
    have h2 : (Sm * Sm) * (normQ * normQ) = (Sm * normQ) * (Sm * normQ) := by
      rw [Int.mul_assoc, mul_left_comm_int Sm normQ, ← Int.mul_assoc]
    exact h2 ▸ h1
  have hKm_sc : normSq (vecScale Sm (trK.exactState m)) ≤ (Sm * normK) * (Sm * normK) := by
    rw [normSq_scale]
    have h1 := Int.mul_le_mul_of_nonneg_left hKm_norm (Int.mul_nonneg hSm_nn hSm_nn)
    have h2 : (Sm * Sm) * (normK * normK) = (Sm * normK) * (Sm * normK) := by
      rw [Int.mul_assoc, mul_left_comm_int Sm normK, ← Int.mul_assoc]
    exact h2 ▸ h1
  have hsubQ : vecSub (vecScale Sm (trQ.compState m)) (vecScale Sm (trQ.exactState m)) =
      vecScale Sm (vecSub (trQ.compState m) (trQ.exactState m)) := by
    funext d; unfold vecSub vecScale; rw [Int.mul_sub]
  have hsubK : vecSub (vecScale Sm (trK.compState m)) (vecScale Sm (trK.exactState m)) =
      vecScale Sm (vecSub (trK.compState m) (trK.exactState m)) := by
    funext d; unfold vecSub vecScale; rw [Int.mul_sub]
  have hpert := perturbed_dot_error
    (vecScale Sm (trQ.exactState m)) (vecScale Sm (trK.exactState m))
    (vecScale Sm (trQ.compState m))  (vecScale Sm (trK.compState m))
    (Sm * normQ) (Sm * normK) EQ EK
    (Int.mul_nonneg hSm_nn hQ_nn) (Int.mul_nonneg hSm_nn hK_nn)
    hEQ_nn hEK_nn hQm_sc hKm_sc (hsubQ ▸ hQ_err) (hsubK ▸ hK_err)
  have hpowS : ipow S (2 * m) = Sm * Sm := by
    have h2m : 2 * m = m + m := by omega
    rw [h2m]; exact ipow_add S m m
  rw [hpowS]
  have hlhs : (Sm * Sm) * iabs (dot (trQ.compState m) (trK.compState m) -
                                 dot (trQ.exactState m) (trK.exactState m)) =
      iabs (dot (vecScale Sm (trQ.compState m)) (vecScale Sm (trK.compState m)) -
            dot (vecScale Sm (trQ.exactState m)) (vecScale Sm (trK.exactState m))) := by
    rw [dot_scale, dot_scale, ← Int.mul_sub, iabs_mul]
    have hnn : iabs (Sm * Sm) = Sm * Sm := by
      unfold iabs; have := Int.mul_nonneg hSm_nn hSm_nn; simp [this]
    rw [hnn]
  rw [hlhs]; exact hpert

/--
  完全閉包 Total FTZ Master 定理（`master_hyper_photon_total_ftz_exact_topk_soundness`）:
  バタフライ（`RoundedButterflyTraceTotal D m S u η`）と内積（`RoundedDotTraceTotal D S u η`）の
  双方が共通の FTZ/非正規化数床 `η ≥ 0` を持つ完全統合版。断絶した補題ゼロで
  `canPrune = true ⇒ ∃ τ, cutoff = .finite τ ∧ ∀ i, (trRef i).acc D < τ` を導出する。
-/
theorem master_hyper_photon_total_ftz_exact_topk_soundness {D n m : Nat} (hn : 0 < n)
    (R : ScaledOrthogonalMap D)
    (hR1 : R.scaleSq = 1)
    (S u η : Int)
    (keys : Fin n → Fin D → Int)
    (q : Fin D → Int)
    (trQ : RoundedButterflyTraceTotal D m S u η)
    (trK : Fin n → RoundedButterflyTraceTotal D m S u η)
    (trDotRaw : RoundedDotTraceTotal D S u η q (buildGroupBound keys hn).center)
    (trDotFwht : RoundedDotTraceTotal D S u η (trQ.compState m)
                   (buildGroupBound (fun i => (trK i).compState m) hn).center)
    (trRef : (i : Fin n) → RoundedDotTraceTotal D S u η q (keys i))
    (cutoff : ExtScore)
    (hS : 0 < S) (hu : 0 ≤ u) (hη : 0 ≤ η)
    (hQ_exact : trQ.exactState m = R.apply q)
    (hK_exact : ∀ i, (trK i).exactState m = R.apply (keys i))
    (hPrune :
      let gbRaw := buildGroupBound keys hn
      let gbFwht := buildGroupBound (fun i => (trK i).compState m) hn
      let SD := ipow S D
      let SuD := ipow (S + u) D
      let Sm := ipow S m
      let Sum := ipow (S + u) m
      let S2m := ipow S (2 * m)
      let W := S2m * SD
      let etaTerm := ((D : Int) * SuD) * η
      let etaVec := isqrtCeil (D : Int) * η
      let dotRaw_cert := SD * trDotRaw.acc D (Nat.le_refl D) + (SuD - SD) * absDot q gbRaw.center + etaTerm
      let dotFwht_cert := SD * trDotFwht.acc D (Nat.le_refl D) +
                          (SuD - SD) * absDot (trQ.compState m) gbFwht.center + etaTerm
      let geomRaw := min (isqrtCeil (normSq q * gbRaw.radiusSq)) (boxErr gbRaw q)
      let geomFwht := min (isqrtCeil (normSq (trQ.compState m) * gbFwht.radiusSq))
                          (boxErr gbFwht (trQ.compState m))
      let normQ := isqrtCeil (normSq (trQ.exactState 0))
      let maxNormK := maxFin n hn (fun i => isqrtCeil (normSq ((trK i).exactState 0)))
      let maxAbsRef := maxFin n hn (fun i => absDot q (keys i))
      let EQ := (Sum - Sm) * normQ + ((m : Int) * Sum) * etaVec
      let EKmax := (Sum - Sm) * maxNormK + ((m : Int) * Sum) * etaVec
      let H_total := EQ * (Sm * maxNormK) + (Sm * normQ) * EKmax + EQ * EKmax
      let U_raw_W := S2m * (dotRaw_cert + SD * geomRaw)
      let U_fwht_W := S2m * (dotFwht_cert + SD * geomFwht) + SD * H_total
      let ref_margin_W := S2m * ((SuD - SD) * maxAbsRef + etaTerm)
      canPrune (.finite (min U_raw_W U_fwht_W + ref_margin_W))
        (match cutoff with
         | .finite τ => .finite (W * τ)
         | .nonFinite => .nonFinite) = true) :
    ∃ τ : Int, cutoff = .finite τ ∧ ∀ i : Fin n, (trRef i).acc D (Nat.le_refl D) < τ := by
  cases cutoff with
  | nonFinite => simp [canPrune] at hPrune
  | finite τ =>
    refine ⟨τ, rfl, ?_⟩
    intro i
    simp only [canPrune, decide_eq_true_eq] at hPrune
    let gbRaw := buildGroupBound keys hn
    let gbFwht := buildGroupBound (fun j => (trK j).compState m) hn
    let SD := ipow S D
    let SuD := ipow (S + u) D
    let Sm := ipow S m
    let Sum := ipow (S + u) m
    let S2m := ipow S (2 * m)
    let W := S2m * SD
    let etaTerm := ((D : Int) * SuD) * η
    let etaVec := isqrtCeil (D : Int) * η
    let dotRaw_cert := SD * trDotRaw.acc D (Nat.le_refl D) + (SuD - SD) * absDot q gbRaw.center + etaTerm
    let dotFwht_cert := SD * trDotFwht.acc D (Nat.le_refl D) +
                        (SuD - SD) * absDot (trQ.compState m) gbFwht.center + etaTerm
    let geomRaw := min (isqrtCeil (normSq q * gbRaw.radiusSq)) (boxErr gbRaw q)
    let geomFwht := min (isqrtCeil (normSq (trQ.compState m) * gbFwht.radiusSq))
                        (boxErr gbFwht (trQ.compState m))
    let normQ := isqrtCeil (normSq (trQ.exactState 0))
    let normKi := isqrtCeil (normSq ((trK i).exactState 0))
    let maxNormK := maxFin n hn (fun j => isqrtCeil (normSq ((trK j).exactState 0)))
    let maxAbsRef := maxFin n hn (fun j => absDot q (keys j))
    let EQ := (Sum - Sm) * normQ + ((m : Int) * Sum) * etaVec
    let EKi := (Sum - Sm) * normKi + ((m : Int) * Sum) * etaVec
    let EKmax := (Sum - Sm) * maxNormK + ((m : Int) * Sum) * etaVec
    let H_total := EQ * (Sm * maxNormK) + (Sm * normQ) * EKmax + EQ * EKmax
    have hSD_pos : 0 < SD := ipow_pos hS D
    have hS2m_pos : 0 < S2m := ipow_pos hS (2 * m)
    have hW_pos : 0 < W := Int.mul_pos hS2m_pos hSD_pos
    have hSm_nn : 0 ≤ Sm := @ipow_nonneg S (by omega) m
    have hSm_le : Sm ≤ Sum := ipow_le_ipow (by omega) (by omega) m
    have hSuD_ge : SD ≤ SuD := ipow_le_ipow (by omega) (by omega) D
    have hQ_nn : 0 ≤ normQ := isqrtCeil_nonneg _
    have heV_nn : 0 ≤ etaVec := Int.mul_nonneg (isqrtCeil_nonneg _) hη
    have hEQ_nn : 0 ≤ EQ :=
      Int.add_nonneg (Int.mul_nonneg (by omega) hQ_nn)
        (Int.mul_nonneg (Int.mul_nonneg (by omega) (Int.le_trans hSm_nn hSm_le)) heV_nn)
    -- (1) Raw 側
    have hRaw_geom := geomUpperBound_sound gbRaw q (keys i) (buildGroupBound_enclosed keys hn i)
    have hRaw_dot_err := rounded_dot_total_higham_bound trDotRaw hS hu hη
    have hRaw_dot_le : SD * dot q gbRaw.center ≤ dotRaw_cert := by
      have h1 : dot q gbRaw.center - trDotRaw.acc D (Nat.le_refl D) ≤
          iabs (trDotRaw.acc D (Nat.le_refl D) - dot q gbRaw.center) := by
        have := neg_le_iabs (trDotRaw.acc D (Nat.le_refl D) - dot q gbRaw.center); omega
      have h2 := Int.mul_le_mul_of_nonneg_left h1 (by omega : 0 ≤ SD)
      rw [Int.mul_sub] at h2
      have h3 := Int.le_trans h2 hRaw_dot_err
      dsimp only [dotRaw_cert, SD, SuD, gbRaw, etaTerm] at h2 h3 ⊢
      omega
    have hRaw_SD : SD * dot q (keys i) ≤ dotRaw_cert + SD * geomRaw := by
      have h1 := Int.mul_le_mul_of_nonneg_left hRaw_geom (by omega : 0 ≤ SD)
      unfold geomUpperBound at h1; rw [Int.mul_add] at h1
      exact Int.le_trans h1 (Int.add_le_add hRaw_dot_le (Int.le_refl _))
    have hRaw_W : W * dot q (keys i) ≤ S2m * (dotRaw_cert + SD * geomRaw) := by
      have h1 := Int.mul_le_mul_of_nonneg_left hRaw_SD (by omega : 0 ≤ S2m)
      rw [← Int.mul_assoc] at h1; exact h1
    -- (2) FWHT 側（バタフライも FTZ 床 η 込み！）
    have hFwht_geom := geomUpperBound_sound gbFwht (trQ.compState m) ((trK i).compState m)
      (buildGroupBound_enclosed (fun j => (trK j).compState m) hn i)
    have hFwht_dot_err := rounded_dot_total_higham_bound trDotFwht hS hu hη
    have hFwht_dot_le : SD * dot (trQ.compState m) gbFwht.center ≤ dotFwht_cert := by
      have h1 : dot (trQ.compState m) gbFwht.center - trDotFwht.acc D (Nat.le_refl D) ≤
          iabs (trDotFwht.acc D (Nat.le_refl D) - dot (trQ.compState m) gbFwht.center) := by
        have := neg_le_iabs (trDotFwht.acc D (Nat.le_refl D) - dot (trQ.compState m) gbFwht.center); omega
      have h2 := Int.mul_le_mul_of_nonneg_left h1 (by omega : 0 ≤ SD)
      rw [Int.mul_sub] at h2
      have h3 := Int.le_trans h2 hFwht_dot_err
      dsimp only [dotFwht_cert, SD, SuD, gbFwht, etaTerm] at h2 h3 ⊢
      omega
    have hFwht_SD : SD * dot (trQ.compState m) ((trK i).compState m) ≤ dotFwht_cert + SD * geomFwht := by
      have h1 := Int.mul_le_mul_of_nonneg_left hFwht_geom (by omega : 0 ≤ SD)
      unfold geomUpperBound at h1; rw [Int.mul_add] at h1
      exact Int.le_trans h1 (Int.add_le_add hFwht_dot_le (Int.le_refl _))
    have hHigham_i := trace_fwht_total_dot_error_derived trQ (trK i) hS hu hη
    have hnormKi_le : normKi ≤ maxNormK :=
      le_maxFin n hn (fun j => isqrtCeil (normSq ((trK j).exactState 0))) i
    have hEKi_le : EKi ≤ EKmax := by
      have := Int.mul_le_mul_of_nonneg_left hnormKi_le (by omega : 0 ≤ Sum - Sm)
      dsimp only [EKi, EKmax]; omega
    have hHigham_max :
        S2m * iabs (dot (trQ.compState m) ((trK i).compState m) -
                    dot (trQ.exactState m) ((trK i).exactState m)) ≤ H_total := by
      have t1 := Int.mul_le_mul_of_nonneg_left (Int.mul_le_mul_of_nonneg_left hnormKi_le hSm_nn) hEQ_nn
      have t2 := Int.mul_le_mul_of_nonneg_left hEKi_le (Int.mul_nonneg hSm_nn hQ_nn)
      have t3 := Int.mul_le_mul_of_nonneg_left hEKi_le hEQ_nn
      exact Int.le_trans hHigham_i (Int.add_le_add (Int.add_le_add t1 t2) t3)
    have hdiff_le :
        dot (trQ.exactState m) ((trK i).exactState m) -
        dot (trQ.compState m) ((trK i).compState m) ≤
        iabs (dot (trQ.compState m) ((trK i).compState m) -
              dot (trQ.exactState m) ((trK i).exactState m)) := by
      have := neg_le_iabs (dot (trQ.compState m) ((trK i).compState m) -
                           dot (trQ.exactState m) ((trK i).exactState m)); omega
    have hdiff_W :
        W * (dot (trQ.exactState m) ((trK i).exactState m) -
             dot (trQ.compState m) ((trK i).compState m)) ≤ SD * H_total := by
      have h1 := Int.le_trans (Int.mul_le_mul_of_nonneg_left hdiff_le (by omega : 0 ≤ S2m)) hHigham_max
      have h2 := Int.mul_le_mul_of_nonneg_left h1 (by omega : 0 ≤ SD)
      have hrearr : SD * (S2m * (dot (trQ.exactState m) ((trK i).exactState m) -
                                 dot (trQ.compState m) ((trK i).compState m))) =
                    W * (dot (trQ.exactState m) ((trK i).exactState m) -
                         dot (trQ.compState m) ((trK i).compState m)) := by
        simp only [W]; rw [← Int.mul_assoc, Int.mul_comm SD S2m]
      exact hrearr ▸ h2
    have hFwht_W : W * dot q (keys i) ≤ S2m * (dotFwht_cert + SD * geomFwht) + SD * H_total := by
      have h1 := Int.mul_le_mul_of_nonneg_left hFwht_SD (by omega : 0 ≤ S2m)
      rw [← Int.mul_assoc] at h1
      have hR_eq : dot (trQ.exactState m) ((trK i).exactState m) = dot q (keys i) := by
        rw [hQ_exact, hK_exact i, R.inner_scaling, hR1, Int.one_mul]
      rw [hR_eq, Int.mul_sub] at hdiff_W
      have hW_eq : S2m * SD = W := rfl
      rw [hW_eq] at h1
      omega
    -- (3) FP32 基準スコア `trRef i`（FTZ 床 η 込み）
    have hRef_err := rounded_dot_total_higham_bound (trRef i) hS hu hη
    have hRef_le : SD * (trRef i).acc D (Nat.le_refl D) ≤
        SD * dot q (keys i) + ((SuD - SD) * maxAbsRef + etaTerm) := by
      have h1 : (trRef i).acc D (Nat.le_refl D) - dot q (keys i) ≤
          iabs ((trRef i).acc D (Nat.le_refl D) - dot q (keys i)) := le_iabs_self _
      have h2 := Int.mul_le_mul_of_nonneg_left h1 (by omega : 0 ≤ SD)
      rw [Int.mul_sub] at h2
      have h3 := Int.le_trans h2 hRef_err
      have h4 : absDot q (keys i) ≤ maxAbsRef := le_maxFin n hn (fun j => absDot q (keys j)) i
      have h5 := Int.mul_le_mul_of_nonneg_left h4 (by omega : 0 ≤ SuD - SD)
      dsimp only [SD, SuD, maxAbsRef, etaTerm] at h2 h3 h4 h5 ⊢
      omega
    have hRef_W : W * (trRef i).acc D (Nat.le_refl D) ≤
        W * dot q (keys i) + S2m * ((SuD - SD) * maxAbsRef + etaTerm) := by
      have h1 := Int.mul_le_mul_of_nonneg_left hRef_le (by omega : 0 ≤ S2m)
      rw [Int.mul_add, ← Int.mul_assoc, ← Int.mul_assoc] at h1; exact h1
    have hMin : W * dot q (keys i) ≤
        min (S2m * (dotRaw_cert + SD * geomRaw))
            (S2m * (dotFwht_cert + SD * geomFwht) + SD * H_total) := by omega
    have hTot : W * (trRef i).acc D (Nat.le_refl D) ≤
        min (S2m * (dotRaw_cert + SD * geomRaw))
            (S2m * (dotFwht_cert + SD * geomFwht) + SD * H_total) +
        S2m * ((SuD - SD) * maxAbsRef + etaTerm) :=
      Int.le_trans hRef_W (Int.add_le_add hMin (Int.le_refl _))
    have hStrict : W * (trRef i).acc D (Nat.le_refl D) < W * τ :=
      Int.lt_of_le_of_lt hTot hPrune
    by_cases hlt : (trRef i).acc D (Nat.le_refl D) < τ
    · exact hlt
    · have hge : τ ≤ (trRef i).acc D (Nat.le_refl D) := by omega
      have := Int.mul_le_mul_of_nonneg_left hge (by omega : 0 ≤ W)
      omega

/--
  中心化 Gram 行列 `G_{a,b} = ∑_i (k_{i,a} - c_a)(k_{i,b} - c_b)` の定義と、
  非直交 C* 近似行列 `A` によるキー内積厳密上界定理（`cstar_centered_group_upper_bound_sound`）:
    1. `q^T G q = ∑_i (⟨q, k_i - c⟩)² ≥ (⟨q, k_i - c⟩)²`（すべての `i : Fin n`）
    2. `cstar_nonorthogonal_gram_bound` より `q^T G q ≤ q^T A q + isqrtCeil(‖G - A‖_F²) * ‖q‖²`
    3. ゆえに任意の非直交近似行列 `A` に対して
       `⟨q, k_i⟩ ≤ ⟨q, c⟩ + isqrtCeil (q^T A q + isqrtCeil(‖G - A‖_F²) * ‖q‖²)`
       がすべてのキー `i` で成立する（固有ベクトル直交性仮定ゼロ！）。
-/
def centeredGram {D n : Nat} (keys : Fin n → Fin D → Int) (c : Fin D → Int) :
    Fin D → Fin D → Int :=
  fun a b => sumFin n (fun i => (keys i a - c a) * (keys i b - c b))

theorem quadForm_centeredGram_eq_sum_sq {D n : Nat}
    (keys : Fin n → Fin D → Int) (c q : Fin D → Int) :
    quadForm (centeredGram keys c) q =
      sumFin n (fun i => dot q (vecSub (keys i) c) * dot q (vecSub (keys i) c)) := by
  unfold quadForm centeredGram dot vecSub
  -- 内側の和を交換: ∑_b (∑_i d_{i,a} d_{i,b}) q_b = ∑_i d_{i,a} (∑_b q_b d_{i,b})
  have hinner : ∀ a : Fin D,
      q a * sumFin D (fun b => sumFin n (fun i => (keys i a - c a) * (keys i b - c b)) * q b) =
      sumFin n (fun i => (q a * (keys i a - c a)) * sumFin D (fun b => q b * (keys i b - c b))) := by
    intro a
    have h1 : (fun b => sumFin n (fun i => (keys i a - c a) * (keys i b - c b)) * q b) =
        (fun b => sumFin n (fun i => (keys i a - c a) * (q b * (keys i b - c b)))) := by
      funext b
      rw [Int.mul_comm, ← sumFin_mul_left]
      congr 1; funext i
      rw [mul_left_comm_int (q b)]
    rw [h1, sumFin_comm D n, ← sumFin_mul_left]
    congr 1; funext i
    rw [sumFin_mul_left, Int.mul_assoc]
  have houter :
      sumFin D (fun a => q a * sumFin D (fun b => sumFin n (fun i => (keys i a - c a) * (keys i b - c b)) * q b)) =
      sumFin D (fun a => sumFin n (fun i => (q a * (keys i a - c a)) * sumFin D (fun b => q b * (keys i b - c b)))) := by
    congr 1; funext a; exact hinner a
  rw [houter, sumFin_comm D n]
  congr 1; funext i
  have hpull :
      sumFin D (fun a => (q a * (keys i a - c a)) * sumFin D (fun b => q b * (keys i b - c b))) =
      sumFin D (fun a => q a * (keys i a - c a)) * sumFin D (fun b => q b * (keys i b - c b)) := by
    have hcomm :
        (fun a => (q a * (keys i a - c a)) * sumFin D (fun b => q b * (keys i b - c b))) =
        (fun a => sumFin D (fun b => q b * (keys i b - c b)) * (q a * (keys i a - c a))) := by
      funext a; exact Int.mul_comm _ _
    rw [hcomm, sumFin_mul_left, Int.mul_comm]
  exact hpull

theorem cstar_centered_group_upper_bound_sound {D n : Nat}
    (keys : Fin n → Fin D → Int) (c q : Fin D → Int)
    (A : Fin D → Fin D → Int) :
    let G := centeredGram keys c
    let cstarRad := isqrtCeil (quadForm A q + isqrtCeil (frobNormSq (fun a b => G a b - A a b)) * normSq q)
    ∀ i : Fin n, dot q (keys i) ≤ dot q c + cstarRad := by
  intro G cstarRad i
  have hG_eq := quadForm_centeredGram_eq_sum_sq keys c q
  have hsingle :
      dot q (vecSub (keys i) c) * dot q (vecSub (keys i) c) ≤ quadForm G q := by
    rw [hG_eq]
    exact sumFin_single_le n
      (fun j => dot q (vecSub (keys j) c) * dot q (vecSub (keys j) c))
      (fun j => sq_nonneg_int _) i
  have hgram := cstar_nonorthogonal_gram_bound G A q
  have hsq_le :
      dot q (vecSub (keys i) c) * dot q (vecSub (keys i) c) ≤ cstarRad * cstarRad :=
    Int.le_trans (Int.le_trans hsingle hgram) (le_isqrtCeil_sq _)
  have hdiff := dot_le_of_sq_le (isqrtCeil_nonneg _) hsq_le
  rw [← dot_sub_right] at hdiff
  omega

/-- 恒等直交変換（`scaleSq = 1` の具体証人） -/
def idOrthogonal (D : Nat) : ScaledOrthogonalMap D where
  apply := fun x => x
  scaleSq := 1
  scaleSq_pos := by omega
  inner_scaling := fun x y => by rw [Int.one_mul]

/-- 真の非正規化数/FTZ ゼロ信号摂動トレース（`z = (0, 0)` で `delta 0 = (1, -1)`、`η = 1` のみで成立し `η = 0` では成立不能！） -/
def idSubnormalPerturbedTrace (S u : Int) (hS : 0 < S) (hu : 0 ≤ u) :
    RoundedButterflyTraceTotal 2 1 S u 1 where
  stage := fun _ v => v
  stage_iso := fun _ _ => rfl
  stage_lin := fun _ _ _ => rfl
  exactState := fun _ _ => 0
  compState := fun t d => if t = 0 then 0 else (if d.val = 0 then 1 else -1)
  delta := fun t d => if t = 0 then (if d.val = 0 then 1 else -1) else 0
  init_eq := rfl
  exact_step := fun _ => rfl
  comp_step := fun t => by
    cases t with
    | zero =>
      funext d; rcases d with ⟨v, hv⟩
      match v, hv with
      | 0, _ => simp [vecAdd]
      | 1, _ => simp [vecAdd]
      | _ + 2, _ => omega
    | succ k =>
      funext d; rcases d with ⟨v, hv⟩
      match v, hv with
      | 0, _ => simp [vecAdd]
      | 1, _ => simp [vecAdd]
      | _ + 2, _ => omega
  scalar_round_total := fun t d => by
    cases t with
    | zero =>
      rcases d with ⟨v, hv⟩
      match v, hv with
      | 0, _ => simp [iabs]
      | 1, _ => simp [iabs]
      | _ + 2, _ => omega
    | succ k =>
      have hk0 : k + 1 ≠ 0 := Nat.succ_ne_zero k
      simp only [hk0, ↓reduceIte]
      have h0 : iabs 0 = 0 := rfl
      rw [h0, Int.mul_zero]
      exact Int.add_nonneg (Int.mul_nonneg hu (iabs_nonneg _)) (Int.mul_nonneg (by omega) (by omega))

def idExactTotalTrace (x : Fin 2 → Int) (S u η : Int) (hS : 0 < S) (hu : 0 ≤ u) (hη : 0 ≤ η) :
    RoundedButterflyTraceTotal 2 1 S u η where
  stage := fun _ v => v
  stage_iso := fun _ _ => rfl
  stage_lin := fun _ _ _ => rfl
  exactState := fun _ => x
  compState := fun _ => x
  delta := fun _ _ => 0
  init_eq := rfl
  exact_step := fun _ => rfl
  comp_step := fun _ => by funext d; simp [vecAdd]
  scalar_round_total := fun _ d => by
    have h0 : iabs 0 = 0 := rfl
    rw [h0, Int.mul_zero]
    exact Int.add_nonneg (Int.mul_nonneg hu (iabs_nonneg _)) (Int.mul_nonneg (by omega : 0 ≤ S) hη)

/--
  完全閉包 Total FTZ Master 定理の真の非正規化数/FTZ 証人（`master_total_ftz_subnormal_witness`）:
  `q = (0, 0)` 上で `delta 0 = (1, -1)`（純相対丸め `η = 0` では反例となる真のサブノーマル/FTZ摂動）
  を与えても、`η = 1` の `master_hyper_photon_total_ftz_exact_topk_soundness` ＋ `topk_pruning_invariance`
  が破綻せず厳密に Top-K 候補 `{50, 60}` を保存することをカーネル検証する。
-/
theorem master_total_ftz_subnormal_witness :
    let q : Fin 2 → Int := fun _ => 0
    let keys : Fin 2 → Fin 2 → Int := fun idx d =>
      if d.val = 0 then (if idx.val = 0 then 1 else 2) else 0
    let trRef : (i : Fin 2) → RoundedDotTraceTotal 2 100 1 1 q (keys i) :=
      fun i => exactDotTraceTotal 100 1 1 (by omega) (by omega) (by omega) q (keys i)
    let topKScores : Fin 2 → Int := fun j => if j.val = 0 then 50 else 60
    ∀ (i j : Fin 2),
      (trRef i).acc 2 (Nat.le_refl 2) < topKScores j ∧
      (trRef i).acc 2 (Nat.le_refl 2) ≠ topKScores j := by
  intro q keys trRef topKScores
  let trQ := idSubnormalPerturbedTrace 100 1 (by omega) (by omega)
  let trK : Fin 2 → RoundedButterflyTraceTotal 2 1 100 1 1 :=
    fun i => idExactTotalTrace (keys i) 100 1 1 (by omega) (by omega) (by omega)
  let trDotRaw := exactDotTraceTotal 100 1 1 (by omega) (by omega) (by omega)
                    q (buildGroupBound keys (by omega)).center
  let trDotFwht := exactDotTraceTotal 100 1 1 (by omega) (by omega) (by omega)
                     (trQ.compState 1) (buildGroupBound (fun i => (trK i).compState 1) (by omega)).center
  have hM := master_hyper_photon_total_ftz_exact_topk_soundness (hn := by omega)
    (idOrthogonal 2) rfl 100 1 1 keys q trQ trK trDotRaw trDotFwht trRef (.finite 50)
    (by omega) (by omega) (by omega) rfl (fun _ => rfl) (by decide)
  rcases hM with ⟨τ, hτ, hlt⟩
  cases hτ
  exact topk_pruning_invariance
    (fun i => (trRef i).acc 2 (Nat.le_refl 2)) topKScores 50
    (fun j => by dsimp only [topKScores]; split <;> omega)
    hlt

/--
  時間方向キャッシュ包絡定理（`temporal_cache_pruning_sound` — `HYPER_PHOTON_CORRECTIONS.md` 契約）:
  キー内容の snapshot 一致（同一 `keys`）のもとで、前回クエリ `q_prev` の FP32 計算スコア
  `(trPrev i).acc D` から今回クエリ `q_curr` の FP32 基準スコア `(trCurr i).acc D` を抑える際、
  実数上の Lipschitz 変位 `isqrtCeil (‖q_curr - q_prev‖² * max_j ‖k_j‖²)` に加えて、
  **前回・今回双方の FP32 スコア前方誤差（`rounded_dot_total_higham_bound` より導出）**を加算することで、
  `canPrune = true` なら厳密に `(trCurr i).acc D < τ`（偽陰性 0）が成り立つ。
-/
theorem temporal_cache_pruning_sound {D n : Nat} (hn : 0 < n)
    (S u η : Int) (keys : Fin n → Fin D → Int)
    (q_prev q_curr : Fin D → Int)
    (trPrev : (i : Fin n) → RoundedDotTraceTotal D S u η q_prev (keys i))
    (trCurr : (i : Fin n) → RoundedDotTraceTotal D S u η q_curr (keys i))
    (cutoff : ExtScore)
    (hS : 0 < S) (hu : 0 ≤ u) (hη : 0 ≤ η)
    (hPrune :
      let SD := ipow S D
      let SuD := ipow (S + u) D
      let etaTerm := ((D : Int) * SuD) * η
      let maxPrevScore := maxFin n hn (fun i => (trPrev i).acc D (Nat.le_refl D))
      let maxKeyNormSq := maxFin n hn (fun i => normSq (keys i))
      let lipBound := isqrtCeil (normSq (vecSub q_curr q_prev) * maxKeyNormSq)
      let maxAbsPrev := maxFin n hn (fun i => absDot q_prev (keys i))
      let maxAbsCurr := maxFin n hn (fun i => absDot q_curr (keys i))
      let epsPrev := (SuD - SD) * maxAbsPrev + etaTerm
      let epsCurr := (SuD - SD) * maxAbsCurr + etaTerm
      let upper_SD := SD * (maxPrevScore + lipBound) + epsPrev + epsCurr
      canPrune (.finite upper_SD)
        (match cutoff with
         | .finite τ => .finite (SD * τ)
         | .nonFinite => .nonFinite) = true) :
    ∃ τ : Int, cutoff = .finite τ ∧ ∀ i : Fin n, (trCurr i).acc D (Nat.le_refl D) < τ := by
  cases cutoff with
  | nonFinite => simp [canPrune] at hPrune
  | finite τ =>
    refine ⟨τ, rfl, ?_⟩
    intro i
    simp only [canPrune, decide_eq_true_eq] at hPrune
    let SD := ipow S D
    let SuD := ipow (S + u) D
    let etaTerm := ((D : Int) * SuD) * η
    let maxPrevScore := maxFin n hn (fun j => (trPrev j).acc D (Nat.le_refl D))
    let maxKeyNormSq := maxFin n hn (fun j => normSq (keys j))
    let lipBound := isqrtCeil (normSq (vecSub q_curr q_prev) * maxKeyNormSq)
    let maxAbsPrev := maxFin n hn (fun j => absDot q_prev (keys j))
    let maxAbsCurr := maxFin n hn (fun j => absDot q_curr (keys j))
    let epsPrev := (SuD - SD) * maxAbsPrev + etaTerm
    let epsCurr := (SuD - SD) * maxAbsCurr + etaTerm
    have hSD_pos : 0 < SD := ipow_pos hS D
    have hSuD_ge : SD ≤ SuD := ipow_le_ipow (by omega) (by omega) D
    -- (1) 実数上の Lipschitz 変位: ⟨q_curr, k_i⟩ - ⟨q_prev, k_i⟩ ≤ lipBound
    have hlip : dot q_curr (keys i) - dot q_prev (keys i) ≤ lipBound := by
      have hsub : dot q_curr (keys i) - dot q_prev (keys i) = dot (vecSub q_curr q_prev) (keys i) := by
        unfold dot vecSub; rw [← sumFin_sub]; congr 1; funext d; rw [Int.sub_mul]
      rw [hsub]
      have hcs := cauchy_schwarz_sq (vecSub q_curr q_prev) (keys i)
      have hkn := le_maxFin n hn (fun j => normSq (keys j)) i
      have hsq : dot (vecSub q_curr q_prev) (keys i) * dot (vecSub q_curr q_prev) (keys i) ≤
          lipBound * lipBound :=
        Int.le_trans
          (Int.le_trans hcs (Int.mul_le_mul_of_nonneg_left hkn (normSq_nonneg _)))
          (le_isqrtCeil_sq _)
      exact dot_le_of_sq_le (isqrtCeil_nonneg _) hsq
    -- (2) 前回 FP32 スコア誤差: SD * ⟨q_prev, k_i⟩ ≤ SD * maxPrevScore + epsPrev
    have hPrev_err := rounded_dot_total_higham_bound (trPrev i) hS hu hη
    have hPrev_le : SD * dot q_prev (keys i) ≤ SD * maxPrevScore + epsPrev := by
      have h1 : dot q_prev (keys i) - (trPrev i).acc D (Nat.le_refl D) ≤
          iabs ((trPrev i).acc D (Nat.le_refl D) - dot q_prev (keys i)) := by
        have := neg_le_iabs ((trPrev i).acc D (Nat.le_refl D) - dot q_prev (keys i)); omega
      have h2 := Int.mul_le_mul_of_nonneg_left h1 (by omega : 0 ≤ SD)
      rw [Int.mul_sub] at h2
      have h3 := Int.le_trans h2 hPrev_err
      have h4 := Int.mul_le_mul_of_nonneg_left
        (le_maxFin n hn (fun j => (trPrev j).acc D (Nat.le_refl D)) i) (by omega : 0 ≤ SD)
      have h5 := Int.mul_le_mul_of_nonneg_left
        (le_maxFin n hn (fun j => absDot q_prev (keys j)) i) (by omega : 0 ≤ SuD - SD)
      dsimp only [SD, SuD, maxPrevScore, epsPrev, maxAbsPrev, etaTerm] at h2 h3 h4 h5 ⊢
      omega
    -- (3) 今回 FP32 スコア誤差: SD * accCurr ≤ SD * ⟨q_curr, k_i⟩ + epsCurr
    have hCurr_err := rounded_dot_total_higham_bound (trCurr i) hS hu hη
    have hCurr_le : SD * (trCurr i).acc D (Nat.le_refl D) ≤ SD * dot q_curr (keys i) + epsCurr := by
      have h1 : (trCurr i).acc D (Nat.le_refl D) - dot q_curr (keys i) ≤
          iabs ((trCurr i).acc D (Nat.le_refl D) - dot q_curr (keys i)) := le_iabs_self _
      have h2 := Int.mul_le_mul_of_nonneg_left h1 (by omega : 0 ≤ SD)
      rw [Int.mul_sub] at h2
      have h3 := Int.le_trans h2 hCurr_err
      have h4 := Int.mul_le_mul_of_nonneg_left
        (le_maxFin n hn (fun j => absDot q_curr (keys j)) i) (by omega : 0 ≤ SuD - SD)
      dsimp only [SD, SuD, epsCurr, maxAbsCurr, etaTerm] at h2 h3 h4 ⊢
      omega
    -- (4) 合算: SD * accCurr ≤ SD * (maxPrevScore + lipBound) + epsPrev + epsCurr < SD * τ
    have hlip_sc := Int.mul_le_mul_of_nonneg_left hlip (by omega : 0 ≤ SD)
    rw [Int.mul_sub] at hlip_sc
    have hmul_add : SD * (maxPrevScore + lipBound) = SD * maxPrevScore + SD * lipBound := Int.mul_add _ _ _
    have hStrict : SD * (trCurr i).acc D (Nat.le_refl D) < SD * τ := by
      dsimp only [SD, SuD, maxPrevScore, lipBound, maxKeyNormSq, epsPrev, epsCurr, maxAbsPrev, maxAbsCurr, etaTerm] at hPrev_le hCurr_le hlip_sc hmul_add hPrune ⊢
      omega
    by_cases hlt : (trCurr i).acc D (Nat.le_refl D) < τ
    · exact hlt
    · have hge : τ ≤ (trCurr i).acc D (Nat.le_refl D) := by omega
      have := Int.mul_le_mul_of_nonneg_left hge (by omega : 0 ≤ SD)
      omega


/-! ## Layer 5: O(1) / O(D) 前計算上界による `maxAbsRef` の O(nD) 全走査解消（右辺 FP32 丸め誤差込み） -/

theorem maxFin_le_of_forall : ∀ (n : Nat) (hn : 0 < n) (f : Fin n → Int) (M : Int),
    (∀ i : Fin n, f i ≤ M) → maxFin n hn f ≤ M
  | 0, h, _, _, _ => absurd h (Nat.lt_irrefl 0)
  | 1, _, f, M, hall => hall ⟨0, Nat.zero_lt_one⟩
  | n + 2, _, f, M, hall => by
      simp only [maxFin]
      have h0 := hall ⟨0, Nat.zero_lt_succ (n + 1)⟩
      have hrest := maxFin_le_of_forall (n + 1) (Nat.zero_lt_succ n) (fun j => f j.succ) M (fun j => hall j.succ)
      omega

/-- グループ構築時に前計算する成分別最大絶対値ベクトル `a_d = max_i |k_{i,d}|`（クエリ時 O(D) / グループ） -/
def maxAbsKey {D n : Nat} (keys : Fin n → Fin D → Int) (hn : 0 < n) : Fin D → Int :=
  fun d => maxFin n hn (fun i => iabs (keys i d))

theorem maxAbsKey_nonneg {D n : Nat} (keys : Fin n → Fin D → Int) (hn : 0 < n) (d : Fin D) :
    0 ≤ maxAbsKey keys hn d :=
  maxFin_nonneg n hn (fun i => iabs (keys i d)) (fun _ => iabs_nonneg _)

/-- O(D) 前計算上界: `∑_d |q_d k_{i,d}| ≤ ∑_d |q_d| a_d`（`a_d = max_j |k_{j,d}|`） -/
theorem absDot_le_absDot_maxAbsKey {D n : Nat} (keys : Fin n → Fin D → Int) (hn : 0 < n)
    (q : Fin D → Int) (i : Fin n) :
    absDot q (keys i) ≤ absDot q (maxAbsKey keys hn) := by
  unfold absDot
  refine sumFin_le_sumFin D _ _ (fun d => ?_)
  rw [iabs_mul, iabs_mul]
  have ha_nn : 0 ≤ maxAbsKey keys hn d := maxAbsKey_nonneg keys hn d
  have hia : iabs (maxAbsKey keys hn d) = maxAbsKey keys hn d := by unfold iabs; simp [ha_nn]
  rw [hia]
  exact Int.mul_le_mul_of_nonneg_left (le_maxFin n hn (fun j => iabs (keys j d)) i) (iabs_nonneg _)

/-- O(1) 前計算上界: `∑_d |q_d k_{i,d}| ≤ isqrtCeil(‖q‖² · max_j ‖k_j‖²)`（グループあたりスカラー1個のみ） -/
theorem absDot_le_isqrtCeil_maxKeyNormSq {D n : Nat} (keys : Fin n → Fin D → Int) (hn : 0 < n)
    (q : Fin D → Int) (i : Fin n) :
    absDot q (keys i) ≤ isqrtCeil (normSq q * maxFin n hn (fun j => normSq (keys j))) := by
  have h_eq : absDot q (keys i) = dot (fun d => iabs (q d)) (fun d => iabs (keys i d)) := by
    unfold absDot dot; congr 1; funext d; exact iabs_mul (q d) (keys i d)
  have hq_sq : normSq (fun d => iabs (q d)) = normSq q := by
    unfold normSq; congr 1; funext d; exact iabs_sq (q d)
  have hk_sq : normSq (fun d => iabs (keys i d)) = normSq (keys i) := by
    unfold normSq; congr 1; funext d; exact iabs_sq (keys i d)
  have hcs := cauchy_schwarz_sq (fun d => iabs (q d)) (fun d => iabs (keys i d))
  rw [← h_eq, hq_sq, hk_sq] at hcs
  have hmax := le_maxFin n hn (fun j => normSq (keys j)) i
  have hsq : absDot q (keys i) * absDot q (keys i) ≤
      isqrtCeil (normSq q * maxFin n hn (fun j => normSq (keys j))) *
      isqrtCeil (normSq q * maxFin n hn (fun j => normSq (keys j))) :=
    Int.le_trans
      (Int.le_trans hcs (Int.mul_le_mul_of_nonneg_left hmax (normSq_nonneg q)))
      (le_isqrtCeil_sq _)
  exact dot_le_of_sq_le (isqrtCeil_nonneg _) hsq

/--
  右辺 `∑_d |q_d| a_d` 自体の FP32 + FTZ 丸め誤差閉包定理（除算ゼロの厳密整数形）:
  `trAbs` が `∑_d |q_d| a_d`（`a_d ≥ 0`）を FP32 + FTZ 床 `η` で計算したトレースのとき、
    `(2 * S^D - (S + u)^D) * absDot q a ≤ S^D * trAbs.acc D + D * (S + u)^D * η`
  が成立する（実数表現では `absDot q a ≤ (trAbs.acc D + FTZ) / (1 - γ_D)` に相当）。
-/
theorem rounded_absSum_upper_bound {D : Nat} {S u η : Int}
    (q a : Fin D → Int) (ha : ∀ d : Fin D, 0 ≤ a d)
    (trAbs : RoundedDotTraceTotal D S u η (fun d => iabs (q d)) a)
    (hS : 0 < S) (hu : 0 ≤ u) (hη : 0 ≤ η) :
    (2 * ipow S D - ipow (S + u) D) * absDot q a ≤
      ipow S D * trAbs.acc D (Nat.le_refl D) + ((D : Int) * ipow (S + u) D) * η := by
  have hdot_eq : dot (fun d => iabs (q d)) a = absDot q a := by
    unfold dot absDot; congr 1; funext d
    rw [iabs_mul]
    have hia : iabs (a d) = a d := by unfold iabs; simp [ha d]
    rw [hia]
  have habs_eq : absDot (fun d => iabs (q d)) a = absDot q a := by
    unfold absDot; congr 1; funext d
    rw [iabs_mul, iabs_mul]
    have hiq : iabs (iabs (q d)) = iabs (q d) := by
      unfold iabs
      by_cases h : 0 ≤ q d
      · simp [h]
      · simp [h]; omega
    rw [hiq]
  have herr := rounded_dot_total_higham_bound trAbs hS hu hη
  rw [hdot_eq, habs_eq] at herr
  have h1 : absDot q a - trAbs.acc D (Nat.le_refl D) ≤
      iabs (trAbs.acc D (Nat.le_refl D) - absDot q a) := by
    have := neg_le_iabs (trAbs.acc D (Nat.le_refl D) - absDot q a); omega
  have hSD_nn : 0 ≤ ipow S D := @ipow_nonneg S (by omega) D
  have h2 := Int.mul_le_mul_of_nonneg_left h1 hSD_nn
  rw [Int.mul_sub] at h2
  have h3 := Int.le_trans h2 herr
  have h4 : (2 * ipow S D - ipow (S + u) D) * absDot q a =
      ipow S D * absDot q a - (ipow (S + u) D - ipow S D) * absDot q a := by
    rw [Int.sub_mul, Int.sub_mul, Int.mul_assoc]
    have h2m : 2 * (ipow S D * absDot q a) = ipow S D * absDot q a + ipow S D * absDot q a := by omega
    rw [h2m]; omega
  rw [h4]; omega

/--
  Master 定理（O(1) 前計算スカラー `maxKeyNormSq` 版 — クエリ時 O(nD) 走査を完全撤廃）:
  `maxAbsRef := max_i absDot q (keys i)` を O(1) 上界 `isqrtCeil (‖q‖² · max_j ‖k_j‖²)` で置換しても、
  FTZ/非正規化数床 `η` を含む厳密 Top-K 健全性が一切損なわれないことを証明する。
-/
theorem master_hyper_photon_O1_precomputed_exact_topk_soundness {D n m : Nat} (hn : 0 < n)
    (R : ScaledOrthogonalMap D) (hR1 : R.scaleSq = 1)
    (S u η : Int)
    (keys : Fin n → Fin D → Int)
    (q : Fin D → Int)
    (trQ : RoundedButterflyTraceTotal D m S u η)
    (trK : Fin n → RoundedButterflyTraceTotal D m S u η)
    (trDotRaw  : RoundedDotTraceTotal D S u η q (buildGroupBound keys hn).center)
    (trDotFwht : RoundedDotTraceTotal D S u η (trQ.compState m)
                   (buildGroupBound (fun i => (trK i).compState m) hn).center)
    (trRef : (i : Fin n) → RoundedDotTraceTotal D S u η q (keys i))
    (cutoff : ExtScore)
    (hS : 0 < S) (hu : 0 ≤ u) (hη : 0 ≤ η)
    (hQ_exact : trQ.exactState m = R.apply q)
    (hK_exact : ∀ i : Fin n, (trK i).exactState m = R.apply (keys i))
    (hPrune :
      let gbRaw  := buildGroupBound keys hn
      let gbFwht := buildGroupBound (fun i => (trK i).compState m) hn
      let SD   := ipow S D
      let SuD  := ipow (S + u) D
      let Sm   := ipow S m
      let Sum  := ipow (S + u) m
      let S2m  := ipow S (2 * m)
      let etaTerm := ((D : Int) * SuD) * η
      let etaVec  := isqrtCeil (D : Int) * η
      let dotRaw_cert :=
        SD * trDotRaw.acc D (Nat.le_refl D) + (SuD - SD) * absDot q gbRaw.center + etaTerm
      let dotFwht_cert :=
        SD * trDotFwht.acc D (Nat.le_refl D) + (SuD - SD) * absDot (trQ.compState m) gbFwht.center + etaTerm
      let geomRaw  := min (isqrtCeil (normSq q * gbRaw.radiusSq)) (boxErr gbRaw q)
      let geomFwht := min (isqrtCeil (normSq (trQ.compState m) * gbFwht.radiusSq)) (boxErr gbFwht (trQ.compState m))
      let normQ    := isqrtCeil (normSq (trQ.exactState 0))
      let maxNormK := maxFin n hn (fun i => isqrtCeil (normSq ((trK i).exactState 0)))
      let EQ    := (Sum - Sm) * normQ + ((m : Int) * Sum) * etaVec
      let EKmax := (Sum - Sm) * maxNormK + ((m : Int) * Sum) * etaVec
      let H_total := EQ * (Sm * maxNormK) + (Sm * normQ) * EKmax + EQ * EKmax
      let maxAbsRef_O1 := isqrtCeil (normSq q * maxFin n hn (fun j => normSq (keys j)))
      let certifiedUpperO1 :=
        min (S2m * (dotRaw_cert + SD * geomRaw))
            (S2m * (dotFwht_cert + SD * geomFwht) + SD * H_total) +
        S2m * ((SuD - SD) * maxAbsRef_O1 + etaTerm)
      canPrune (.finite certifiedUpperO1)
        (match cutoff with
         | .finite τ => .finite ((S2m * SD) * τ)
         | .nonFinite => .nonFinite) = true) :
    ∃ τ : Int, cutoff = .finite τ ∧ ∀ i : Fin n, (trRef i).acc D (Nat.le_refl D) < τ := by
  cases cutoff with
  | nonFinite => simp [canPrune] at hPrune
  | finite τ =>
    have hmax_le :
        maxFin n hn (fun i => absDot q (keys i)) ≤
        isqrtCeil (normSq q * maxFin n hn (fun j => normSq (keys j))) :=
      maxFin_le_of_forall n hn _ _ (absDot_le_isqrtCeil_maxKeyNormSq keys hn q)
    have hSuD_ge : ipow S D ≤ ipow (S + u) D := ipow_le_ipow (by omega) (by omega) D
    have h1 := Int.mul_le_mul_of_nonneg_left hmax_le (by omega : 0 ≤ ipow (S + u) D - ipow S D)
    have h2 := Int.mul_le_mul_of_nonneg_left
      (Int.add_le_add h1 (Int.le_refl (((D : Int) * ipow (S + u) D) * η)))
      (@ipow_nonneg S (by omega) (2 * m))
    have hPrune_orig :
      let gbRaw  := buildGroupBound keys hn
      let gbFwht := buildGroupBound (fun i => (trK i).compState m) hn
      let SD   := ipow S D
      let SuD  := ipow (S + u) D
      let Sm   := ipow S m
      let Sum  := ipow (S + u) m
      let S2m  := ipow S (2 * m)
      let etaTerm := ((D : Int) * SuD) * η
      let etaVec  := isqrtCeil (D : Int) * η
      let dotRaw_cert :=
        SD * trDotRaw.acc D (Nat.le_refl D) + (SuD - SD) * absDot q gbRaw.center + etaTerm
      let dotFwht_cert :=
        SD * trDotFwht.acc D (Nat.le_refl D) + (SuD - SD) * absDot (trQ.compState m) gbFwht.center + etaTerm
      let geomRaw  := min (isqrtCeil (normSq q * gbRaw.radiusSq)) (boxErr gbRaw q)
      let geomFwht := min (isqrtCeil (normSq (trQ.compState m) * gbFwht.radiusSq)) (boxErr gbFwht (trQ.compState m))
      let normQ    := isqrtCeil (normSq (trQ.exactState 0))
      let maxNormK := maxFin n hn (fun i => isqrtCeil (normSq ((trK i).exactState 0)))
      let EQ    := (Sum - Sm) * normQ + ((m : Int) * Sum) * etaVec
      let EKmax := (Sum - Sm) * maxNormK + ((m : Int) * Sum) * etaVec
      let H_total := EQ * (Sm * maxNormK) + (Sm * normQ) * EKmax + EQ * EKmax
      let maxAbsRef := maxFin n hn (fun i => absDot q (keys i))
      let certifiedUpperTotal :=
        min (S2m * (dotRaw_cert + SD * geomRaw))
            (S2m * (dotFwht_cert + SD * geomFwht) + SD * H_total) +
        S2m * ((SuD - SD) * maxAbsRef + etaTerm)
      canPrune (.finite certifiedUpperTotal) (.finite ((S2m * SD) * τ)) = true := by
      simp only [canPrune, decide_eq_true_eq] at hPrune ⊢
      omega
    exact master_hyper_photon_total_ftz_exact_topk_soundness hn R hR1 S u η keys q
      trQ trK trDotRaw trDotFwht trRef (.finite τ) hS hu hη hQ_exact hK_exact hPrune_orig

/--
  Master 定理（O(D) 前計算ベクトル `a_d = max_i |k_{i,d}|` ＋ 右辺自体の FP32/FTZ 丸め誤差閉包版）:
  `trAbs` により `∑_d |q_d| a_d` を FP32 + FTZ で評価した値 `trAbs.acc D` だけを用いて
  `maxAbsRef` を安全に上から抑え、`2 * S^D - (S + u)^D > 0` の下で厳密 Top-K 健全性を保証する。
-/
theorem master_hyper_photon_OD_rounded_exact_topk_soundness {D n m : Nat} (hn : 0 < n)
    (R : ScaledOrthogonalMap D) (hR1 : R.scaleSq = 1)
    (S u η : Int)
    (keys : Fin n → Fin D → Int)
    (q : Fin D → Int)
    (trQ : RoundedButterflyTraceTotal D m S u η)
    (trK : Fin n → RoundedButterflyTraceTotal D m S u η)
    (trDotRaw  : RoundedDotTraceTotal D S u η q (buildGroupBound keys hn).center)
    (trDotFwht : RoundedDotTraceTotal D S u η (trQ.compState m)
                   (buildGroupBound (fun i => (trK i).compState m) hn).center)
    (trAbs     : RoundedDotTraceTotal D S u η (fun d => iabs (q d)) (maxAbsKey keys hn))
    (trRef : (i : Fin n) → RoundedDotTraceTotal D S u η q (keys i))
    (cutoff : ExtScore)
    (hS : 0 < S) (hu : 0 ≤ u) (hη : 0 ≤ η)
    (hDenom : 0 < 2 * ipow S D - ipow (S + u) D)
    (hQ_exact : trQ.exactState m = R.apply q)
    (hK_exact : ∀ i : Fin n, (trK i).exactState m = R.apply (keys i))
    (hPrune :
      let gbRaw  := buildGroupBound keys hn
      let gbFwht := buildGroupBound (fun i => (trK i).compState m) hn
      let SD   := ipow S D
      let SuD  := ipow (S + u) D
      let Sm   := ipow S m
      let Sum  := ipow (S + u) m
      let S2m  := ipow S (2 * m)
      let Den  := 2 * SD - SuD
      let etaTerm := ((D : Int) * SuD) * η
      let etaVec  := isqrtCeil (D : Int) * η
      let dotRaw_cert :=
        SD * trDotRaw.acc D (Nat.le_refl D) + (SuD - SD) * absDot q gbRaw.center + etaTerm
      let dotFwht_cert :=
        SD * trDotFwht.acc D (Nat.le_refl D) + (SuD - SD) * absDot (trQ.compState m) gbFwht.center + etaTerm
      let geomRaw  := min (isqrtCeil (normSq q * gbRaw.radiusSq)) (boxErr gbRaw q)
      let geomFwht := min (isqrtCeil (normSq (trQ.compState m) * gbFwht.radiusSq)) (boxErr gbFwht (trQ.compState m))
      let normQ    := isqrtCeil (normSq (trQ.exactState 0))
      let maxNormK := maxFin n hn (fun i => isqrtCeil (normSq ((trK i).exactState 0)))
      let EQ    := (Sum - Sm) * normQ + ((m : Int) * Sum) * etaVec
      let EKmax := (Sum - Sm) * maxNormK + ((m : Int) * Sum) * etaVec
      let H_total := EQ * (Sm * maxNormK) + (Sm * normQ) * EKmax + EQ * EKmax
      let absSumCert := SD * trAbs.acc D (Nat.le_refl D) + etaTerm
      let certifiedUpperOD :=
        Den * (min (S2m * (dotRaw_cert + SD * geomRaw))
                   (S2m * (dotFwht_cert + SD * geomFwht) + SD * H_total) +
               S2m * etaTerm) +
        S2m * ((SuD - SD) * absSumCert)
      canPrune (.finite certifiedUpperOD)
        (match cutoff with
         | .finite τ => .finite (Den * ((S2m * SD) * τ))
         | .nonFinite => .nonFinite) = true) :
    ∃ τ : Int, cutoff = .finite τ ∧ ∀ i : Fin n, (trRef i).acc D (Nat.le_refl D) < τ := by
  cases cutoff with
  | nonFinite => simp [canPrune] at hPrune
  | finite τ =>
    let SD  := ipow S D
    let SuD := ipow (S + u) D
    let S2m := ipow S (2 * m)
    let Den := 2 * SD - SuD
    let etaTerm := ((D : Int) * SuD) * η
    have hDen_pos : 0 < Den := hDenom
    have hSuD_ge : SD ≤ SuD := ipow_le_ipow (by omega) (by omega) D
    have hS2m_nn : 0 ≤ S2m := @ipow_nonneg S (by omega) (2 * m)
    have hmax_le :
        maxFin n hn (fun i => absDot q (keys i)) ≤ absDot q (maxAbsKey keys hn) :=
      maxFin_le_of_forall n hn _ _ (absDot_le_absDot_maxAbsKey keys hn q)
    have habs_bnd := rounded_absSum_upper_bound q (maxAbsKey keys hn) (maxAbsKey_nonneg keys hn) trAbs hS hu hη
    have hDen_max :
        Den * maxFin n hn (fun i => absDot q (keys i)) ≤ SD * trAbs.acc D (Nat.le_refl D) + etaTerm :=
      Int.le_trans (Int.mul_le_mul_of_nonneg_left hmax_le (by omega)) habs_bnd
    have h1 := Int.mul_le_mul_of_nonneg_left hDen_max (by omega : 0 ≤ SuD - SD)
    have h2 := Int.mul_le_mul_of_nonneg_left h1 hS2m_nn
    have hrearr :
        S2m * ((SuD - SD) * (Den * maxFin n hn (fun i => absDot q (keys i)))) =
        Den * (S2m * ((SuD - SD) * maxFin n hn (fun i => absDot q (keys i)))) := by
      rw [mul_left_comm_int (SuD - SD) Den, mul_left_comm_int S2m Den]
    rw [hrearr] at h2
    have hPrune_orig :
      let gbRaw  := buildGroupBound keys hn
      let gbFwht := buildGroupBound (fun i => (trK i).compState m) hn
      let Sm   := ipow S m
      let Sum  := ipow (S + u) m
      let etaVec  := isqrtCeil (D : Int) * η
      let dotRaw_cert :=
        SD * trDotRaw.acc D (Nat.le_refl D) + (SuD - SD) * absDot q gbRaw.center + etaTerm
      let dotFwht_cert :=
        SD * trDotFwht.acc D (Nat.le_refl D) + (SuD - SD) * absDot (trQ.compState m) gbFwht.center + etaTerm
      let geomRaw  := min (isqrtCeil (normSq q * gbRaw.radiusSq)) (boxErr gbRaw q)
      let geomFwht := min (isqrtCeil (normSq (trQ.compState m) * gbFwht.radiusSq)) (boxErr gbFwht (trQ.compState m))
      let normQ    := isqrtCeil (normSq (trQ.exactState 0))
      let maxNormK := maxFin n hn (fun i => isqrtCeil (normSq ((trK i).exactState 0)))
      let EQ    := (Sum - Sm) * normQ + ((m : Int) * Sum) * etaVec
      let EKmax := (Sum - Sm) * maxNormK + ((m : Int) * Sum) * etaVec
      let H_total := EQ * (Sm * maxNormK) + (Sm * normQ) * EKmax + EQ * EKmax
      let maxAbsRef := maxFin n hn (fun i => absDot q (keys i))
      let certifiedUpperTotal :=
        min (S2m * (dotRaw_cert + SD * geomRaw))
            (S2m * (dotFwht_cert + SD * geomFwht) + SD * H_total) +
        S2m * ((SuD - SD) * maxAbsRef + etaTerm)
      canPrune (.finite certifiedUpperTotal) (.finite ((S2m * SD) * τ)) = true := by
      simp only [canPrune, decide_eq_true_eq] at hPrune ⊢
      let M := min
        (S2m * ((SD * trDotRaw.acc D (Nat.le_refl D) + (SuD - SD) * absDot q (buildGroupBound keys hn).center + etaTerm) +
                SD * min (isqrtCeil (normSq q * (buildGroupBound keys hn).radiusSq)) (boxErr (buildGroupBound keys hn) q)))
        (S2m * ((SD * trDotFwht.acc D (Nat.le_refl D) + (SuD - SD) * absDot (trQ.compState m) (buildGroupBound (fun i => (trK i).compState m) hn).center + etaTerm) +
                SD * min (isqrtCeil (normSq (trQ.compState m) * (buildGroupBound (fun i => (trK i).compState m) hn).radiusSq))
                         (boxErr (buildGroupBound (fun i => (trK i).compState m) hn) (trQ.compState m))) +
         SD * (((ipow (S + u) m - ipow S m) * isqrtCeil (normSq (trQ.exactState 0)) + ((m : Int) * ipow (S + u) m) * (isqrtCeil (D : Int) * η)) *
                 (ipow S m * maxFin n hn (fun i => isqrtCeil (normSq ((trK i).exactState 0)))) +
               (ipow S m * isqrtCeil (normSq (trQ.exactState 0))) *
                 ((ipow (S + u) m - ipow S m) * maxFin n hn (fun i => isqrtCeil (normSq ((trK i).exactState 0))) + ((m : Int) * ipow (S + u) m) * (isqrtCeil (D : Int) * η)) +
               ((ipow (S + u) m - ipow S m) * isqrtCeil (normSq (trQ.exactState 0)) + ((m : Int) * ipow (S + u) m) * (isqrtCeil (D : Int) * η)) *
                 ((ipow (S + u) m - ipow S m) * maxFin n hn (fun i => isqrtCeil (normSq ((trK i).exactState 0))) + ((m : Int) * ipow (S + u) m) * (isqrtCeil (D : Int) * η))))
      let R1 := S2m * ((SuD - SD) * maxFin n hn (fun i => absDot q (keys i)))
      let R2 := S2m * etaTerm
      have hdist_lhs : Den * (M + (R1 + R2)) = Den * (M + R2) + Den * R1 := by
        rw [Int.mul_add, Int.mul_add, Int.mul_add]; omega
      have hmul_R : S2m * ((SuD - SD) * maxFin n hn (fun i => absDot q (keys i)) + etaTerm) = R1 + R2 :=
        Int.mul_add S2m _ _
      have hStrict_Den : Den * (M + (R1 + R2)) < Den * ((S2m * SD) * τ) := by
        rw [hdist_lhs]
        dsimp only [M, R1, R2, SD, SuD, S2m, Den, etaTerm] at h2 hPrune ⊢
        omega
      by_cases hlt : M + (R1 + R2) < (S2m * SD) * τ
      · rw [hmul_R]; exact hlt
      · have hge : (S2m * SD) * τ ≤ M + (R1 + R2) := by omega
        have := Int.mul_le_mul_of_nonneg_left hge (by omega : 0 ≤ Den)
        omega
    exact master_hyper_photon_total_ftz_exact_topk_soundness hn R hR1 S u η keys q
      trQ trK trDotRaw trDotFwht trRef (.finite τ) hS hu hη hQ_exact hK_exact hPrune_orig

/-- 非空証人 A: O(1) 前計算 `maxKeyNormSq` 版 Master 定理の具体インスタンス -/
theorem master_O1_precomputed_witness :
    let q : Fin 2 → Int := fun _ => 0
    let keys : Fin 2 → Fin 2 → Int := fun idx d =>
      if d.val = 0 then (if idx.val = 0 then 1 else 2) else 0
    let trRef : (i : Fin 2) → RoundedDotTraceTotal 2 100 1 1 q (keys i) :=
      fun i => exactDotTraceTotal 100 1 1 (by omega) (by omega) (by omega) q (keys i)
    let topKScores : Fin 2 → Int := fun j => if j.val = 0 then 50 else 60
    ∀ (i j : Fin 2),
      (trRef i).acc 2 (Nat.le_refl 2) < topKScores j ∧
      (trRef i).acc 2 (Nat.le_refl 2) ≠ topKScores j := by
  intro q keys trRef topKScores
  let trQ := idSubnormalPerturbedTrace 100 1 (by omega) (by omega)
  let trK : Fin 2 → RoundedButterflyTraceTotal 2 1 100 1 1 :=
    fun i => idExactTotalTrace (keys i) 100 1 1 (by omega) (by omega) (by omega)
  let trDotRaw := exactDotTraceTotal 100 1 1 (by omega) (by omega) (by omega)
                    q (buildGroupBound keys (by omega)).center
  let trDotFwht := exactDotTraceTotal 100 1 1 (by omega) (by omega) (by omega)
                     (trQ.compState 1) (buildGroupBound (fun i => (trK i).compState 1) (by omega)).center
  have hM := master_hyper_photon_O1_precomputed_exact_topk_soundness (hn := by omega)
    (idOrthogonal 2) rfl 100 1 1 keys q trQ trK trDotRaw trDotFwht trRef (.finite 50)
    (by omega) (by omega) (by omega) rfl (fun _ => rfl) (by decide)
  rcases hM with ⟨τ, hτ, hlt⟩
  cases hτ
  exact topk_pruning_invariance
    (fun i => (trRef i).acc 2 (Nat.le_refl 2)) topKScores 50
    (fun j => by dsimp only [topKScores]; split <;> omega)
    hlt

/-- 非空証人 B: O(D) 前計算 `a_d` ＋ 右辺 FP32/FTZ 丸め誤差閉包版 Master 定理の具体インスタンス -/
theorem master_OD_rounded_witness :
    let q : Fin 2 → Int := fun _ => 0
    let keys : Fin 2 → Fin 2 → Int := fun idx d =>
      if d.val = 0 then (if idx.val = 0 then 1 else 2) else 0
    let trRef : (i : Fin 2) → RoundedDotTraceTotal 2 100 1 1 q (keys i) :=
      fun i => exactDotTraceTotal 100 1 1 (by omega) (by omega) (by omega) q (keys i)
    let topKScores : Fin 2 → Int := fun j => if j.val = 0 then 50 else 60
    ∀ (i j : Fin 2),
      (trRef i).acc 2 (Nat.le_refl 2) < topKScores j ∧
      (trRef i).acc 2 (Nat.le_refl 2) ≠ topKScores j := by
  intro q keys trRef topKScores
  let trQ := idSubnormalPerturbedTrace 100 1 (by omega) (by omega)
  let trK : Fin 2 → RoundedButterflyTraceTotal 2 1 100 1 1 :=
    fun i => idExactTotalTrace (keys i) 100 1 1 (by omega) (by omega) (by omega)
  let trDotRaw := exactDotTraceTotal 100 1 1 (by omega) (by omega) (by omega)
                    q (buildGroupBound keys (by omega)).center
  let trDotFwht := exactDotTraceTotal 100 1 1 (by omega) (by omega) (by omega)
                     (trQ.compState 1) (buildGroupBound (fun i => (trK i).compState 1) (by omega)).center
  let trAbs := exactDotTraceTotal 100 1 1 (by omega) (by omega) (by omega)
                 (fun d => iabs (q d)) (maxAbsKey keys (by omega))
  have hM := master_hyper_photon_OD_rounded_exact_topk_soundness (hn := by omega)
    (idOrthogonal 2) rfl 100 1 1 keys q trQ trK trDotRaw trDotFwht trAbs trRef (.finite 50)
    (by omega) (by omega) (by omega) (by decide) rfl (fun _ => rfl) (by decide)
  rcases hM with ⟨τ, hτ, hlt⟩
  cases hτ
  exact topk_pruning_invariance
    (fun i => (trRef i).acc 2 (Nat.le_refl 2)) topKScores 50
    (fun j => by dsimp only [topKScores]; split <;> omega)
    hlt


/-! ## Layer 6: マルチヘッド ReLU FTZ 係数 H の反例・閉包、等方プリフィルタ、トロピカル ReLU 双対性 -/

def reluInt (x : Int) : Int := if 0 ≤ x then x else 0

theorem reluInt_nonneg (x : Int) : 0 ≤ reluInt x := by
  unfold reluInt; split <;> omega

theorem reluInt_mono {a b : Int} (h : a ≤ b) : reluInt a ≤ reluInt b := by
  unfold reluInt
  by_cases ha : 0 ≤ a <;> by_cases hb : 0 ≤ b <;> simp only [ha, hb, ↓reduceIte] <;> omega

theorem reluInt_abs_diff_le (a b : Int) : iabs (reluInt a - reluInt b) ≤ iabs (a - b) := by
  unfold reluInt iabs
  by_cases ha : 0 ≤ a <;> by_cases hb : 0 ≤ b <;> simp only [ha, hb, ↓reduceIte]
  · exact Int.le_refl _
  · split <;> split <;> omega
  · split <;> split <;> omega
  · split <;> split <;> omega

theorem iabs_sumFin_le : ∀ (n : Nat) (f : Fin n → Int),
    iabs (sumFin n f) ≤ sumFin n (fun i => iabs (f i))
  | 0, _ => by simp [sumFin, iabs]
  | n + 1, f => by
      simp only [sumFin]
      have ih := iabs_sumFin_le n (fun i => f i.succ)
      have htri := iabs_add_le (f ⟨0, Nat.zero_lt_succ n⟩) (sumFin n (fun i => f i.succ))
      omega

/-- 単一ベクトル版の Cauchy-Schwarz O(1) 絶対値内積上界: `absDot q k ≤ isqrtCeil (‖q‖² · ‖k‖²)` -/
theorem absDot_le_isqrtCeil_single {D : Nat} (q k : Fin D → Int) :
    absDot q k ≤ isqrtCeil (normSq q * normSq k) := by
  have h_eq : absDot q k = dot (fun d => iabs (q d)) (fun d => iabs (k d)) := by
    unfold absDot dot; congr 1; funext d; exact iabs_mul (q d) (k d)
  have hq_sq : normSq (fun d => iabs (q d)) = normSq q := by
    unfold normSq; congr 1; funext d; exact iabs_sq (q d)
  have hk_sq : normSq (fun d => iabs (k d)) = normSq k := by
    unfold normSq; congr 1; funext d; exact iabs_sq (k d)
  have hcs := cauchy_schwarz_sq (fun d => iabs (q d)) (fun d => iabs (k d))
  rw [← h_eq, hq_sq, hk_sq] at hcs
  exact dot_le_of_sq_le (isqrtCeil_nonneg _) (Int.le_trans hcs (le_isqrtCeil_sq _))

def multiHeadReluScore {H D : Nat} (qs : Fin H → Fin D → Int) (k : Fin D → Int) : Int :=
  sumFin H (fun h => reluInt (dot (qs h) k))

/--
  反例定理（マルチヘッド FTZ 床の係数 `H` 欠落反例）:
  `H = 2, D = 1, S = 100, u = 1, η = 1` のゼロ信号 `q_0 = q_1 = k = (0)` 上で、
  各ヘッドが正規の FTZ 丸め法則 `100 * |1 - 0| ≤ 1 * 0 + 100 * 1` を満たしつつ `acc_h = 1` を返すと、
  マルチヘッド ReLU 合計誤差 `S^D * |2 - 0| = 200` は単一ヘッド床 `1 * D * (S+u)^D * η = 101` を破る。
  一方、正しい係数 `H` を掛けた `H * D * (S+u)^D * η = 202` は厳密に上界となる。
-/
theorem multihead_ftz_missing_H_counterexample :
    let H : Nat := 2
    let D : Nat := 1
    let S : Int := 100
    let u : Int := 1
    let η : Int := 1
    let trueScore : Int := 0
    let compScore : Int := 2
    let naiveSingleHeadBound : Int := ((D : Int) * ipow (S + u) D) * η
    let exactMultiHeadBound  : Int := (H : Int) * (((D : Int) * ipow (S + u) D) * η)
    S * iabs (1 - 0) ≤ u * 0 + S * η ∧
    naiveSingleHeadBound < ipow S D * iabs (compScore - trueScore) ∧
    ipow S D * iabs (compScore - trueScore) ≤ exactMultiHeadBound := by
  decide

/--
  マルチヘッド ReLU O(1) スコア誤差閉包定理（係数 `H` 込みでサブノーマル反例を完全封鎖）:
  各ヘッドの FP32+FTZ 内積トレース `trH h` に対し、
    `S^D * |∑_h ReLU(trH_h.acc D) - ∑_h ReLU(⟨q_h, k⟩)|`
    `≤ ((S + u)^D - S^D) * (∑_h isqrtCeil (‖q_h‖² · ‖k‖²)) + H * (D * (S + u)^D * η)`
-/
theorem multihead_relu_o1_score_error_sound {H D : Nat} {S u η : Int}
    (qs : Fin H → Fin D → Int) (k : Fin D → Int)
    (trH : (h : Fin H) → RoundedDotTraceTotal D S u η (qs h) k)
    (hS : 0 < S) (hu : 0 ≤ u) (hη : 0 ≤ η) :
    ipow S D * iabs (sumFin H (fun h => reluInt ((trH h).acc D (Nat.le_refl D))) -
                     multiHeadReluScore qs k) ≤
      (ipow (S + u) D - ipow S D) * sumFin H (fun h => isqrtCeil (normSq (qs h) * normSq k)) +
      (H : Int) * (((D : Int) * ipow (S + u) D) * η) := by
  have hSD_nn : 0 ≤ ipow S D := @ipow_nonneg S (by omega) D
  have hSuD_ge : ipow S D ≤ ipow (S + u) D := ipow_le_ipow (by omega) (by omega) D
  unfold multiHeadReluScore
  rw [← sumFin_sub]
  have htri : iabs (sumFin H (fun h => reluInt ((trH h).acc D (Nat.le_refl D)) - reluInt (dot (qs h) k))) ≤
      sumFin H (fun h => iabs (reluInt ((trH h).acc D (Nat.le_refl D)) - reluInt (dot (qs h) k))) :=
    iabs_sumFin_le H _
  have hsc := Int.mul_le_mul_of_nonneg_left htri hSD_nn
  rw [← sumFin_mul_left] at hsc
  have hper : ∀ h : Fin H,
      ipow S D * iabs (reluInt ((trH h).acc D (Nat.le_refl D)) - reluInt (dot (qs h) k)) ≤
      (ipow (S + u) D - ipow S D) * isqrtCeil (normSq (qs h) * normSq k) +
      ((D : Int) * ipow (S + u) D) * η := by
    intro h
    have h1 := Int.mul_le_mul_of_nonneg_left
      (reluInt_abs_diff_le ((trH h).acc D (Nat.le_refl D)) (dot (qs h) k)) hSD_nn
    have h2 := rounded_dot_total_higham_bound (trH h) hS hu hη
    have h3 := Int.mul_le_mul_of_nonneg_left (absDot_le_isqrtCeil_single (qs h) k) (by omega : 0 ≤ ipow (S + u) D - ipow S D)
    have h4 := Int.le_trans h1 h2
    omega
  have hsum := sumFin_le_sumFin H _ _ hper
  rw [sumFin_add, sumFin_mul_left H (ipow (S + u) D - ipow S D), sumFin_const] at hsum
  exact Int.le_trans hsc hsum

/--
  等方カプセル・プリフィルタ健全性定理（`hyper_photon_spacetime.hpp` の高速プリフィルタに対応）:
  任意の点 `k = c + a · u + r`（`a_min ≤ a ≤ a_max`, `‖r‖ ≤ R_perp`, `‖u‖ ≤ U`, `‖q‖ ≤ Q`）に対し、
    `⟨q, k⟩ ≤ ⟨q, c⟩ + Q * (max |a_min| |a_max| * U + R_perp)`
-/
theorem isotropic_capsule_prefilter_sound {D : Nat}
    (q k c u r : Fin D → Int)
    (a a_min a_max Q U R_perp : Int)
    (hQ_nn : 0 ≤ Q) (hU_nn : 0 ≤ U) (hR_nn : 0 ≤ R_perp)
    (hQ : normSq q ≤ Q * Q) (hU : normSq u ≤ U * U) (hR : normSq r ≤ R_perp * R_perp)
    (ha_lo : a_min ≤ a) (ha_hi : a ≤ a_max)
    (hdecomp : ∀ d : Fin D, k d = c d + a * u d + r d) :
    dot q k ≤ dot q c + Q * (max (iabs a_min) (iabs a_max) * U + R_perp) := by
  have hdot_eq : dot q k = dot q c + a * dot q u + dot q r := by
    unfold dot
    have hf : (fun d => q d * k d) = (fun d => (q d * c d + a * (q d * u d)) + q d * r d) := by
      funext d
      rw [hdecomp d, Int.mul_add, Int.mul_add, mul_left_comm_int (q d) a (u d)]
    rw [hf, sumFin_add, sumFin_add, sumFin_mul_left]
  have hqu_sq : dot q u * dot q u ≤ (Q * U) * (Q * U) := by
    have hcs := cauchy_schwarz_sq q u
    have h1 := Int.mul_le_mul_of_nonneg_right hQ (normSq_nonneg u)
    have h2 := Int.mul_le_mul_of_nonneg_left hU (Int.mul_nonneg hQ_nn hQ_nn)
    have h3 : (Q * Q) * (U * U) = (Q * U) * (Q * U) := by
      rw [Int.mul_assoc, mul_left_comm_int Q U, ← Int.mul_assoc]
    exact Int.le_trans (Int.le_trans hcs (Int.le_trans h1 h2)) (by rw [h3]; exact Int.le_refl _)
  have hqr_sq : dot q r * dot q r ≤ (Q * R_perp) * (Q * R_perp) := by
    have hcs := cauchy_schwarz_sq q r
    have h1 := Int.mul_le_mul_of_nonneg_right hQ (normSq_nonneg r)
    have h2 := Int.mul_le_mul_of_nonneg_left hR (Int.mul_nonneg hQ_nn hQ_nn)
    have h3 : (Q * Q) * (R_perp * R_perp) = (Q * R_perp) * (Q * R_perp) := by
      rw [Int.mul_assoc, mul_left_comm_int Q R_perp, ← Int.mul_assoc]
    exact Int.le_trans (Int.le_trans hcs (Int.le_trans h1 h2)) (by rw [h3]; exact Int.le_refl _)
  have hqu_abs : iabs (dot q u) ≤ Q * U := by
    have h1 := dot_le_of_sq_le (Int.mul_nonneg hQ_nn hU_nn) hqu_sq
    have h2 := dot_le_of_sq_le (Int.mul_nonneg hQ_nn hU_nn) (by rw [Int.neg_mul, Int.mul_neg, Int.neg_neg]; exact hqu_sq)
    unfold iabs; split <;> omega
  have hqr_le : dot q r ≤ Q * R_perp := dot_le_of_sq_le (Int.mul_nonneg hQ_nn hR_nn) hqr_sq
  have ha_le : iabs a ≤ max (iabs a_min) (iabs a_max) := by
    unfold iabs; split <;> split <;> split <;> omega
  have haqu_le : a * dot q u ≤ max (iabs a_min) (iabs a_max) * (Q * U) := by
    have h1 : a * dot q u ≤ iabs (a * dot q u) := le_iabs_self _
    rw [iabs_mul] at h1
    have h2 := Int.mul_le_mul_of_nonneg_right ha_le (iabs_nonneg (dot q u))
    have h3 := Int.mul_le_mul_of_nonneg_left hqu_abs (by have := iabs_nonneg a_min; omega : 0 ≤ max (iabs a_min) (iabs a_max))
    exact Int.le_trans h1 (Int.le_trans h2 h3)
  have hdist : Q * (max (iabs a_min) (iabs a_max) * U + R_perp) =
      max (iabs a_min) (iabs a_max) * (Q * U) + Q * R_perp := by
    rw [Int.mul_add, mul_left_comm_int Q (max (iabs a_min) (iabs a_max)) U]
  rw [hdot_eq, hdist]; omega

/--
  トロピカル ReLU 双対性定理（`hyper_photon_v3_primal_dual.hpp` の線形 H-head 符号付き残差の厳密根拠）:
  任意の `H` ヘッド残差ベクトル `r : Fin H → Fin D → Int` とキー `k = c + δ` に対し、
  `mask*(h) := decide (0 ≤ ⟨r_h, k⟩)` とおくと、
    `∑_h ReLU(⟨r_h, k⟩) ≤ (∑_{h ∈ mask*} ⟨r_h, c⟩) + isqrtCeil (‖∑_{h ∈ mask*} r_h‖² · ‖δ‖²)`
  が常に成立する（すなわち `2^H` 個のマスクに対し 15 回の内積を回す必要はなく、`H` 回の線形内積の和で厳密一致する）。
-/
theorem tropical_relu_linear_signed_residual_sound {H D : Nat}
    (r : Fin H → Fin D → Int) (k c : Fin D → Int) :
    let mask : Fin H → Bool := fun h => decide (0 ≤ dot (r h) k)
    let rSum : Fin D → Int := fun d => sumFin H (fun h => if mask h then r h d else 0)
    sumFin H (fun h => reluInt (dot (r h) k)) ≤
      sumFin H (fun h => if mask h then dot (r h) c else 0) +
      isqrtCeil (normSq rSum * normSq (vecSub k c)) := by
  intro mask rSum
  have hrelu_eq : sumFin H (fun h => reluInt (dot (r h) k)) =
      sumFin H (fun h => if mask h then dot (r h) k else 0) := by
    congr 1; funext h
    unfold reluInt; dsimp only [mask]
    by_cases hp : 0 ≤ dot (r h) k <;> simp [hp]
  have hswap : sumFin H (fun h => if mask h then dot (r h) (vecSub k c) else 0) =
      dot rSum (vecSub k c) := by
    unfold dot rSum
    have h1 : (fun h => if mask h then sumFin D (fun d => r h d * vecSub k c d) else 0) =
              (fun h => sumFin D (fun d => (if mask h then r h d else 0) * vecSub k c d)) := by
      funext h
      by_cases hm : mask h = true
      · simp [hm]
      · have hmf : mask h = false := by
          cases hb : mask h
          · rfl
          · exfalso; exact hm hb
        simp only [hmf, Bool.false_eq_true, ↓reduceIte, Int.zero_mul]
        rw [sumFin_const, Int.mul_zero]
    rw [h1, sumFin_comm]
    congr 1; funext d
    have h2 : (fun h => (if mask h then r h d else 0) * vecSub k c d) =
              (fun h => vecSub k c d * (if mask h then r h d else 0)) := by
      funext h; exact Int.mul_comm _ _
    rw [h2, sumFin_mul_left, Int.mul_comm]
  have hdiff : sumFin H (fun h => if mask h then dot (r h) k else 0) -
      sumFin H (fun h => if mask h then dot (r h) c else 0) =
      dot rSum (vecSub k c) := by
    rw [← sumFin_sub, ← hswap]
    congr 1; funext h
    by_cases hm : mask h = true
    · simp only [hm, ↓reduceIte]
      unfold dot vecSub; rw [← sumFin_sub]; congr 1; funext d; rw [Int.mul_sub]
    · have hmf : mask h = false := by
        cases hb : mask h
        · rfl
        · exfalso; exact hm hb
      simp [hmf]
  have hcs := cauchy_schwarz_sq rSum (vecSub k c)
  have hbound : dot rSum (vecSub k c) ≤ isqrtCeil (normSq rSum * normSq (vecSub k c)) :=
    dot_le_of_sq_le (isqrtCeil_nonneg _) (Int.le_trans hcs (le_isqrtCeil_sq _))
  rw [hrelu_eq]; omega


/-! ## Layer 7: L2 階層光円錐 × Stage 0 自動バイパス × リニア(GDN)/スパース(QSA) ハイブリッド統合の完全形式化 -/

/--
  3層階層木 L2 スーパーグループ包含定理（`v6_append_block_kernel` / `build_l2_group` の三角不等式）:
  L0 キーを一切再読込せず、L1 中心 `c1` と半径 `R1` のみから構成した L2 半径
    `R2 ≥ R1 + isqrtCeil ‖c1 - c2‖²`
  が、元の L0 キー `k` を厳密に包含すること（`‖k - c2‖² ≤ R2²`）を証明する。
-/
theorem l2_triangle_inequality_enclosure {D : Nat}
    (k c1 c2 : Fin D → Int) (R1 R2 : Int)
    (hR1_nn : 0 ≤ R1)
    (hk_in_l1 : normSq (vecSub k c1) ≤ R1 * R1)
    (hR2 : R1 + isqrtCeil (normSq (vecSub c1 c2)) ≤ R2) :
    normSq (vecSub k c2) ≤ R2 * R2 := by
  have hde : vecSub k c2 = vecAdd (vecSub k c1) (vecSub c1 c2) := by
    funext d; unfold vecSub vecAdd; dsimp only; omega
  have hR12 : normSq (vecSub c1 c2) ≤
      isqrtCeil (normSq (vecSub c1 c2)) * isqrtCeil (normSq (vecSub c1 c2)) :=
    le_isqrtCeil_sq _
  have htri := norm_add_sq_le_mul (vecSub k c1) (vecSub c1 c2)
    R1 (isqrtCeil (normSq (vecSub c1 c2))) 1
    hR1_nn (isqrtCeil_nonneg _) (by omega)
    (by rw [Int.mul_one]; exact hk_in_l1)
    (by rw [Int.mul_one]; exact hR12)
  rw [Int.mul_one, ← hde] at htri
  have hsum_nn : 0 ≤ R1 + isqrtCeil (normSq (vecSub c1 c2)) :=
    Int.add_nonneg hR1_nn (isqrtCeil_nonneg _)
  have hR2_nn : 0 ≤ R2 := Int.le_trans hsum_nn hR2
  have hle : (R1 + isqrtCeil (normSq (vecSub c1 c2))) * (R1 + isqrtCeil (normSq (vecSub c1 c2))) ≤ R2 * R2 :=
    Int.le_trans (Int.mul_le_mul_of_nonneg_left hR2 hsum_nn) (Int.mul_le_mul_of_nonneg_right hR2 hR2_nn)
  exact Int.le_trans htri hle

/--
  グループ一様版マルチヘッド ReLU O(1) スコア誤差閉包（`keys i` に対して一様スカラー `maxKeyNormSq` を使用）:
    `S^D * |∑_h ReLU(trH_h.acc D) - ∑_h ReLU(⟨q_h, k_i⟩)|`
    `≤ ((S + u)^D - S^D) * (∑_h isqrtCeil (‖q_h‖² · max_j ‖k_j‖²)) + H * (D * (S + u)^D * η)`
-/
theorem multihead_relu_o1_group_error_sound {H D n : Nat} (hn : 0 < n) {S u η : Int}
    (qs : Fin H → Fin D → Int) (keys : Fin n → Fin D → Int) (i : Fin n)
    (trH : (h : Fin H) → RoundedDotTraceTotal D S u η (qs h) (keys i))
    (hS : 0 < S) (hu : 0 ≤ u) (hη : 0 ≤ η) :
    ipow S D * iabs (sumFin H (fun h => reluInt ((trH h).acc D (Nat.le_refl D))) -
                     multiHeadReluScore qs (keys i)) ≤
      (ipow (S + u) D - ipow S D) *
        sumFin H (fun h => isqrtCeil (normSq (qs h) * maxFin n hn (fun j => normSq (keys j)))) +
      (H : Int) * (((D : Int) * ipow (S + u) D) * η) := by
  have hSD_nn : 0 ≤ ipow S D := @ipow_nonneg S (by omega) D
  have hSuD_ge : ipow S D ≤ ipow (S + u) D := ipow_le_ipow (by omega) (by omega) D
  unfold multiHeadReluScore
  rw [← sumFin_sub]
  have htri : iabs (sumFin H (fun h => reluInt ((trH h).acc D (Nat.le_refl D)) - reluInt (dot (qs h) (keys i)))) ≤
      sumFin H (fun h => iabs (reluInt ((trH h).acc D (Nat.le_refl D)) - reluInt (dot (qs h) (keys i)))) :=
    iabs_sumFin_le H _
  have hsc := Int.mul_le_mul_of_nonneg_left htri hSD_nn
  rw [← sumFin_mul_left] at hsc
  have hper : ∀ h : Fin H,
      ipow S D * iabs (reluInt ((trH h).acc D (Nat.le_refl D)) - reluInt (dot (qs h) (keys i))) ≤
      (ipow (S + u) D - ipow S D) *
        isqrtCeil (normSq (qs h) * maxFin n hn (fun j => normSq (keys j))) +
      ((D : Int) * ipow (S + u) D) * η := by
    intro h
    have h1 := Int.mul_le_mul_of_nonneg_left
      (reluInt_abs_diff_le ((trH h).acc D (Nat.le_refl D)) (dot (qs h) (keys i))) hSD_nn
    have h2 := rounded_dot_total_higham_bound (trH h) hS hu hη
    have h3 := Int.mul_le_mul_of_nonneg_left
      (absDot_le_isqrtCeil_maxKeyNormSq keys hn (qs h) i)
      (by omega : 0 ≤ ipow (S + u) D - ipow S D)
    have h4 := Int.le_trans h1 h2
    omega
  have hsum := sumFin_le_sumFin H _ _ hper
  rw [sumFin_add, sumFin_mul_left H (ipow (S + u) D - ipow S D), sumFin_const] at hsum
  exact Int.le_trans hsc hsum

/--
  Stage 1: L2 光円錐（マルチヘッド 1-Lipschitz Causal Cone ＋ 係数 `H` 付き O(1) FTZ 閉包）Zero-Read 枝刈り定理:
  L2 スーパーグループ内の全キー `keys : Fin n → Fin D → Int` に対し、
  前回クエリ `q_prev` の FP32 マルチヘッド ReLU スコア最大値 `maxPrevScore` と、
  光円錐変位 `dq_sum = ∑_h isqrtCeil(‖q_curr_h - q_prev_h‖² · max_j ‖k_j‖²)`、
  および前回・今回双方のマルチヘッド O(1) FTZ 誤差上界 `epsPrev`, `epsCurr` の和が
  厳密に `S^D * τ` 未満であれば、L0 キーを 1 バイトも読まずに全キーが `< τ` であることを保証する。
-/
theorem l2_lightcone_multihead_pruning_sound {H D n : Nat} (hn : 0 < n)
    (S u η : Int)
    (keys : Fin n → Fin D → Int)
    (q_prev q_curr : Fin H → Fin D → Int)
    (trPrev : (i : Fin n) → (h : Fin H) → RoundedDotTraceTotal D S u η (q_prev h) (keys i))
    (trCurr : (i : Fin n) → (h : Fin H) → RoundedDotTraceTotal D S u η (q_curr h) (keys i))
    (cutoff : ExtScore)
    (hS : 0 < S) (hu : 0 ≤ u) (hη : 0 ≤ η)
    (hPrune :
      let SD := ipow S D
      let SuD := ipow (S + u) D
      let maxKeyNormSq := maxFin n hn (fun j => normSq (keys j))
      let maxPrevScore := maxFin n hn (fun i => sumFin H (fun h => reluInt ((trPrev i h).acc D (Nat.le_refl D))))
      let dqSum := sumFin H (fun h => isqrtCeil (normSq (vecSub (q_curr h) (q_prev h)) * maxKeyNormSq))
      let epsPrev :=
        (SuD - SD) * sumFin H (fun h => isqrtCeil (normSq (q_prev h) * maxKeyNormSq)) +
        (H : Int) * (((D : Int) * SuD) * η)
      let epsCurr :=
        (SuD - SD) * sumFin H (fun h => isqrtCeil (normSq (q_curr h) * maxKeyNormSq)) +
        (H : Int) * (((D : Int) * SuD) * η)
      let upper := SD * (maxPrevScore + dqSum) + epsPrev + epsCurr
      canPrune (.finite upper)
        (match cutoff with
         | .finite τ => .finite (SD * τ)
         | .nonFinite => .nonFinite) = true) :
    ∃ τ : Int, cutoff = .finite τ ∧
      ∀ i : Fin n, sumFin H (fun h => reluInt ((trCurr i h).acc D (Nat.le_refl D))) < τ := by
  cases cutoff with
  | nonFinite => simp [canPrune] at hPrune
  | finite τ =>
    refine ⟨τ, rfl, ?_⟩
    intro i
    simp only [canPrune, decide_eq_true_eq] at hPrune
    let SD := ipow S D
    let SuD := ipow (S + u) D
    let maxKeyNormSq := maxFin n hn (fun j => normSq (keys j))
    let maxPrevScore := maxFin n hn (fun j => sumFin H (fun h => reluInt ((trPrev j h).acc D (Nat.le_refl D))))
    let dqSum := sumFin H (fun h => isqrtCeil (normSq (vecSub (q_curr h) (q_prev h)) * maxKeyNormSq))
    let epsPrev :=
      (SuD - SD) * sumFin H (fun h => isqrtCeil (normSq (q_prev h) * maxKeyNormSq)) +
      (H : Int) * (((D : Int) * SuD) * η)
    let epsCurr :=
      (SuD - SD) * sumFin H (fun h => isqrtCeil (normSq (q_curr h) * maxKeyNormSq)) +
      (H : Int) * (((D : Int) * SuD) * η)
    have hSD_pos : 0 < SD := ipow_pos hS D
    -- (1) マルチヘッド光円錐変位: multiHeadReluScore q_curr k_i - multiHeadReluScore q_prev k_i ≤ dqSum
    have hlip : multiHeadReluScore q_curr (keys i) - multiHeadReluScore q_prev (keys i) ≤ dqSum := by
      unfold multiHeadReluScore
      rw [← sumFin_sub]
      refine sumFin_le_sumFin H _ _ (fun h => ?_)
      have h1 : reluInt (dot (q_curr h) (keys i)) - reluInt (dot (q_prev h) (keys i)) ≤
          iabs (dot (q_curr h) (keys i) - dot (q_prev h) (keys i)) :=
        Int.le_trans (le_iabs_self _) (reluInt_abs_diff_le _ _)
      have hsub : dot (q_curr h) (keys i) - dot (q_prev h) (keys i) =
          dot (vecSub (q_curr h) (q_prev h)) (keys i) := by
        unfold dot vecSub; rw [← sumFin_sub]; congr 1; funext d; rw [Int.sub_mul]
      rw [hsub] at h1
      have hcs := cauchy_schwarz_sq (vecSub (q_curr h) (q_prev h)) (keys i)
      have hkn := le_maxFin n hn (fun j => normSq (keys j)) i
      have hsq : dot (vecSub (q_curr h) (q_prev h)) (keys i) * dot (vecSub (q_curr h) (q_prev h)) (keys i) ≤
          isqrtCeil (normSq (vecSub (q_curr h) (q_prev h)) * maxKeyNormSq) *
          isqrtCeil (normSq (vecSub (q_curr h) (q_prev h)) * maxKeyNormSq) :=
        Int.le_trans
          (Int.le_trans hcs (Int.mul_le_mul_of_nonneg_left hkn (normSq_nonneg _)))
          (le_isqrtCeil_sq _)
      have habs_le : iabs (dot (vecSub (q_curr h) (q_prev h)) (keys i)) ≤
          isqrtCeil (normSq (vecSub (q_curr h) (q_prev h)) * maxKeyNormSq) := by
        have hp := dot_le_of_sq_le (isqrtCeil_nonneg _) hsq
        have hn2 := dot_le_of_sq_le (isqrtCeil_nonneg _)
          (by rw [Int.neg_mul, Int.mul_neg, Int.neg_neg]; exact hsq)
        unfold iabs; split <;> omega
      exact Int.le_trans h1 habs_le
    -- (2) 前回マルチヘッド O(1) 誤差
    have hPrev_err := multihead_relu_o1_group_error_sound hn q_prev keys i (trPrev i) hS hu hη
    have hPrev_le : SD * multiHeadReluScore q_prev (keys i) ≤ SD * maxPrevScore + epsPrev := by
      have h1 : multiHeadReluScore q_prev (keys i) -
          sumFin H (fun h => reluInt ((trPrev i h).acc D (Nat.le_refl D))) ≤
          iabs (sumFin H (fun h => reluInt ((trPrev i h).acc D (Nat.le_refl D))) -
                multiHeadReluScore q_prev (keys i)) := by
        have := neg_le_iabs (sumFin H (fun h => reluInt ((trPrev i h).acc D (Nat.le_refl D))) -
                             multiHeadReluScore q_prev (keys i)); omega
      have h2 := Int.mul_le_mul_of_nonneg_left h1 (by omega : 0 ≤ SD)
      rw [Int.mul_sub] at h2
      have h3 := Int.le_trans h2 hPrev_err
      have h4 := Int.mul_le_mul_of_nonneg_left
        (le_maxFin n hn (fun j => sumFin H (fun h => reluInt ((trPrev j h).acc D (Nat.le_refl D)))) i)
        (by omega : 0 ≤ SD)
      dsimp only [SD, SuD, maxKeyNormSq, maxPrevScore, epsPrev] at h2 h3 h4 ⊢
      omega
    -- (3) 今回マルチヘッド O(1) 誤差
    have hCurr_err := multihead_relu_o1_group_error_sound hn q_curr keys i (trCurr i) hS hu hη
    have hCurr_le :
        SD * sumFin H (fun h => reluInt ((trCurr i h).acc D (Nat.le_refl D))) ≤
        SD * multiHeadReluScore q_curr (keys i) + epsCurr := by
      have h1 : sumFin H (fun h => reluInt ((trCurr i h).acc D (Nat.le_refl D))) -
          multiHeadReluScore q_curr (keys i) ≤
          iabs (sumFin H (fun h => reluInt ((trCurr i h).acc D (Nat.le_refl D))) -
                multiHeadReluScore q_curr (keys i)) := le_iabs_self _
      have h2 := Int.mul_le_mul_of_nonneg_left h1 (by omega : 0 ≤ SD)
      rw [Int.mul_sub] at h2
      have h3 := Int.le_trans h2 hCurr_err
      dsimp only [SD, SuD, maxKeyNormSq, epsCurr] at h2 h3 ⊢
      omega
    -- (4) 合算して `< τ` を導出
    have hlip_sc := Int.mul_le_mul_of_nonneg_left hlip (by omega : 0 ≤ SD)
    rw [Int.mul_sub] at hlip_sc
    have hmul_add : SD * (maxPrevScore + dqSum) = SD * maxPrevScore + SD * dqSum := Int.mul_add _ _ _
    have hStrict : SD * sumFin H (fun h => reluInt ((trCurr i h).acc D (Nat.le_refl D))) < SD * τ := by
      dsimp only [SD, SuD, maxKeyNormSq, maxPrevScore, dqSum, epsPrev, epsCurr] at hPrev_le hCurr_le hlip_sc hmul_add hPrune ⊢
      omega
    by_cases hlt : sumFin H (fun h => reluInt ((trCurr i h).acc D (Nat.le_refl D))) < τ
    · exact hlt
    · have hge : τ ≤ sumFin H (fun h => reluInt ((trCurr i h).acc D (Nat.le_refl D))) := by omega
      have := Int.mul_le_mul_of_nonneg_left hge (by omega : 0 ≤ SD)
      omega

/--
  Stage 0: 自動バイパスゲート健全性定理（`n_bid < 512` または `prune_ratio < 50%` で密 FlashAttention へ切替）:
  どの切替条件 `usePruned : Bool` を採用しても、除外された候補は必ず `< τ` であり、
  Top-K 厳密性（同点順序含む）は不変である。
-/
theorem stage0_auto_bypass_exact_soundness {n K : Nat}
    (usePruned : Bool)
    (keepMask : Fin n → Bool)
    (scores : Fin n → Int) (topKScores : Fin K → Int) (τ : Int)
    (hTopK : ∀ j : Fin K, τ ≤ topKScores j)
    (hPrunedSound : ∀ i : Fin n, keepMask i = false → scores i < τ) :
    let effectiveMask : Fin n → Bool := if usePruned then keepMask else (fun _ => true)
    ∀ (i : Fin n) (j : Fin K), effectiveMask i = false →
      scores i < topKScores j ∧ scores i ≠ topKScores j := by
  intro effectiveMask i j hdrop
  cases usePruned with
  | false => simp [effectiveMask] at hdrop
  | true =>
    simp only [effectiveMask, ↓reduceIte] at hdrop
    have hlt := hPrunedSound i hdrop
    have hge := hTopK j
    omega

/--
  リニアアテンション (GDN 75%) × 光円錐＋厳密スパース (QSA 25%) ハイブリッド全層同一性定理:
  全 `L` 層モデル（`isQsa l = false` が GDN リニア層、`isQsa l = true` が QSA スパース層）において、
  各 QSA 層の光円錐＋スパース出力が密 QSA 出力と一致するならば、
  `L` 層すべての隠れ状態軌跡は密ハイブリッドモデルとビット単位で厳密一致する。
-/
def runHybridLayers {State : Type} (L : Nat)
    (isQsa : Nat → Bool)
    (gdnStep : Nat → State → State)
    (qsaStep : Nat → State → State)
    (init : State) : State :=
  match L with
  | 0 => init
  | l + 1 =>
      let prev := runHybridLayers l isQsa gdnStep qsaStep init
      if isQsa l then qsaStep l prev else gdnStep l prev

theorem hybrid_gdn_qsa_layer_exactness {State : Type} :
    ∀ (L : Nat) (isQsa : Nat → Bool)
      (gdnStep qsaDense qsaPruned : Nat → State → State) (init : State),
      (∀ l : Nat, l < L → isQsa l = true → ∀ s : State, qsaPruned l s = qsaDense l s) →
      runHybridLayers L isQsa gdnStep qsaPruned init =
      runHybridLayers L isQsa gdnStep qsaDense init
  | 0, _, _, _, _, _, _ => rfl
  | l + 1, isQsa, gdnStep, qsaDense, qsaPruned, init, hEq => by
      simp only [runHybridLayers]
      have ih := hybrid_gdn_qsa_layer_exactness l isQsa gdnStep qsaDense qsaPruned init
        (fun k hk hq s => hEq k (Nat.lt_succ_of_lt hk) hq s)
      rw [ih]
      cases hq : isQsa l with
      | false => rfl
      | true => exact hEq l (Nat.lt_succ_self l) hq _

/-- 非空証人: Stage 1 L2 光円錐（H=2 マルチヘッド＋FTZ床 η=1）＋ Stage 0 自動バイパス統合証人 -/
theorem l2_lightcone_multihead_witness :
    let keys : Fin 2 → Fin 2 → Int := fun idx d =>
      if d.val = 0 then (if idx.val = 0 then 1 else 2) else 0
    let q_curr : Fin 2 → Fin 2 → Int := fun _ d => if d.val = 0 then 1 else 0
    let trCurr : (i : Fin 2) → (h : Fin 2) → RoundedDotTraceTotal 2 100 1 1 (q_curr h) (keys i) :=
      fun i h => exactDotTraceTotal 100 1 1 (by omega) (by omega) (by omega) (q_curr h) (keys i)
    let topKScores : Fin 2 → Int := fun j => if j.val = 0 then 50 else 60
    ∀ (i j : Fin 2),
      sumFin 2 (fun h => reluInt ((trCurr i h).acc 2 (Nat.le_refl 2))) < topKScores j ∧
      sumFin 2 (fun h => reluInt ((trCurr i h).acc 2 (Nat.le_refl 2))) ≠ topKScores j := by
  intro keys q_curr trCurr topKScores i j
  let q_prev : Fin 2 → Fin 2 → Int := fun _ _ => 0
  let trPrev : (i : Fin 2) → (h : Fin 2) → RoundedDotTraceTotal 2 100 1 1 (q_prev h) (keys i) :=
    fun ii hh => exactDotTraceTotal 100 1 1 (by omega) (by omega) (by omega) (q_prev hh) (keys ii)
  have hLC := l2_lightcone_multihead_pruning_sound (hn := by omega)
    100 1 1 keys q_prev q_curr trPrev trCurr (.finite 50)
    (by omega) (by omega) (by omega) (by decide)
  rcases hLC with ⟨τ, hτ, hlt⟩
  cases hτ
  exact stage0_auto_bypass_exact_soundness true (fun _ => false)
    (fun ii => sumFin 2 (fun hh => reluInt ((trCurr ii hh).acc 2 (Nat.le_refl 2))))
    topKScores 50
    (fun jj => by dsimp only [topKScores]; split <;> omega)
    (fun ii _ => hlt ii)
    i j rfl


-- ============================================================================
-- 第8層: 有向時間ベクトル光円錐 × リニア GDN × 厳密スパース QSA 統一公理系 (v27)
--   - 第一原理からの内積時間ベクトル分解と符号付き ReLU 劣加法性
--   - 論理飛躍防止の反例 2 件:
--       (1) ReLU 外殻を落とす符号付き増分は反例あり (`reluInt_signed_drop_counterexample`)
--       (2) 等方光円錐が枝刈り不能でも有向時間ベクトル光円錐は厳密枝刈り可能
--           (`isotropic_vs_directional_time_vector_counterexample`)
--   - 主定理: 有向時間ベクトル光円錐 Zero-Read 健全性（FP32 + FTZ 誤差閉包付き）
--   - 統一軌道定理: T ステップ × L 層（GDN リニア＋QSA スパース）時空軌道のビット厳密性
-- ============================================================================

/--
  第一原理補題 1 (時間ベクトル内積分解):
  時間ベクトル `v = vecSub q_curr q_prev`（Δq_t）とクラスタ中心 `c` に対し、
  `⟨q_curr, k⟩ = ⟨q_prev, k⟩ + (⟨v, c⟩ + ⟨v, k - c⟩)` が恒等的に成り立つ。
-/
theorem time_vector_dot_decomp {D : Nat} (q_prev q_curr c k : Fin D → Int) :
    dot q_curr k =
      dot q_prev k + (dot (vecSub q_curr q_prev) c + dot (vecSub q_curr q_prev) (vecSub k c)) := by
  have h1 : dot q_curr k - dot q_prev k = dot (vecSub q_curr q_prev) k := by
    unfold dot vecSub
    rw [← sumFin_sub]
    congr 1; funext d
    rw [Int.sub_mul]
  have h2 : dot (vecSub q_curr q_prev) k - dot (vecSub q_curr q_prev) c =
      dot (vecSub q_curr q_prev) (vecSub k c) :=
    dot_sub_right (vecSub q_curr q_prev) k c
  omega

/--
  第一原理補題 2 (符号付き増分に対する ReLU 劣加法性):
  任意の整数 `a, b` に対し `reluInt (a + b) - reluInt a ≤ reluInt b`。
  `b ≤ 0` のとき右辺は `0` となり、時間ベクトルと逆向きのクラスタは上界が一切緩まない。
-/
theorem reluInt_subadd_signed (a b : Int) :
    reluInt (a + b) - reluInt a ≤ reluInt b := by
  unfold reluInt
  split <;> split <;> split <;> omega

/--
  反例 1 (論理飛躍の防止):
  `reluInt (a + b) - reluInt a ≤ b`（右辺の `reluInt` 外殻を落とした主張）は偽。
  `a = 0, b = -1` で反例が成立する。
-/
theorem reluInt_signed_drop_counterexample :
    ∃ a b : Int, ¬ (reluInt (a + b) - reluInt a ≤ b) :=
  ⟨0, -1, by decide⟩

/--
  第一原理補題 3 (有向時間ベクトル光円錐の単頭・多頭厳密増分上界):
  クラスタ中心 `c` と半径二乗上界 `R_sq`（`∀ i, ‖k_i - c‖² ≤ R_sq`）に対し、
  時間ベクトル `v_h = q_curr h - q_prev h` を用いた多頭 ReLU スコア増分は
  `∑_h reluInt (⟨v_h, c⟩ + isqrtCeil (‖v_h‖² · R_sq))` 以下で抑えられる。
-/
theorem directional_time_vector_multihead_bound {H D n : Nat}
    (keys : Fin n → Fin D → Int)
    (c : Fin D → Int) (R_sq : Int)
    (hRad : ∀ i : Fin n, normSq (vecSub (keys i) c) ≤ R_sq)
    (q_prev q_curr : Fin H → Fin D → Int) (i : Fin n) :
    multiHeadReluScore q_curr (keys i) - multiHeadReluScore q_prev (keys i) ≤
      sumFin H (fun h =>
        reluInt (dot (vecSub (q_curr h) (q_prev h)) c +
          isqrtCeil (normSq (vecSub (q_curr h) (q_prev h)) * R_sq))) := by
  unfold multiHeadReluScore
  rw [← sumFin_sub]
  refine sumFin_le_sumFin H _ _ (fun h => ?_)
  let v := vecSub (q_curr h) (q_prev h)
  have hdecomp : dot (q_curr h) (keys i) =
      dot (q_prev h) (keys i) + (dot v c + dot v (vecSub (keys i) c)) :=
    time_vector_dot_decomp (q_prev h) (q_curr h) c (keys i)
  have hsub : reluInt (dot (q_curr h) (keys i)) - reluInt (dot (q_prev h) (keys i)) ≤
      reluInt (dot v c + dot v (vecSub (keys i) c)) := by
    rw [hdecomp]
    exact reluInt_subadd_signed (dot (q_prev h) (keys i)) (dot v c + dot v (vecSub (keys i) c))
  have hcs := cauchy_schwarz_sq v (vecSub (keys i) c)
  have hsq : dot v (vecSub (keys i) c) * dot v (vecSub (keys i) c) ≤
      isqrtCeil (normSq v * R_sq) * isqrtCeil (normSq v * R_sq) :=
    Int.le_trans
      (Int.le_trans hcs (Int.mul_le_mul_of_nonneg_left (hRad i) (normSq_nonneg v)))
      (le_isqrtCeil_sq _)
  have hdot_le : dot v (vecSub (keys i) c) ≤ isqrtCeil (normSq v * R_sq) :=
    dot_le_of_sq_le (isqrtCeil_nonneg _) hsq
  have hmono : reluInt (dot v c + dot v (vecSub (keys i) c)) ≤
      reluInt (dot v c + isqrtCeil (normSq v * R_sq)) :=
    reluInt_mono (by omega)
  exact Int.le_trans hsub hmono

/--
  主定理 (有向時間ベクトル光円錐 Zero-Read 枝刈り健全性・FP32 + FTZ 誤差閉包付き):
  クラスタ `(c, R_sq)` 内の全キー `keys : Fin n → Fin D → Int` に対し、
  前回最大スコア `maxPrevScore`・有向時間ベクトル増分 `dirDqSum`・
  前回および今回のマルチヘッド O(1) FTZ 誤差上界 `epsPrev, epsCurr` の和が
  `S^D * τ` を厳密に下回れば、L0 キーを 1 バイトも読まずに全キーが `< τ` であることを保証する。
  `cutoff = .nonFinite` は fail-open（枝刈り禁止）として自動処理される。
-/
theorem directional_time_vector_lightcone_pruning_sound {H D n : Nat} (hn : 0 < n)
    (S u η : Int)
    (keys : Fin n → Fin D → Int)
    (c : Fin D → Int) (R_sq : Int)
    (hRad : ∀ i : Fin n, normSq (vecSub (keys i) c) ≤ R_sq)
    (q_prev q_curr : Fin H → Fin D → Int)
    (trPrev : (i : Fin n) → (h : Fin H) → RoundedDotTraceTotal D S u η (q_prev h) (keys i))
    (trCurr : (i : Fin n) → (h : Fin H) → RoundedDotTraceTotal D S u η (q_curr h) (keys i))
    (cutoff : ExtScore)
    (hS : 0 < S) (hu : 0 ≤ u) (hη : 0 ≤ η)
    (hPrune :
      let SD := ipow S D
      let SuD := ipow (S + u) D
      let maxKeyNormSq := maxFin n hn (fun j => normSq (keys j))
      let maxPrevScore := maxFin n hn (fun i => sumFin H (fun h => reluInt ((trPrev i h).acc D (Nat.le_refl D))))
      let dirDqSum := sumFin H (fun h =>
        reluInt (dot (vecSub (q_curr h) (q_prev h)) c +
          isqrtCeil (normSq (vecSub (q_curr h) (q_prev h)) * R_sq)))
      let epsPrev :=
        (SuD - SD) * sumFin H (fun h => isqrtCeil (normSq (q_prev h) * maxKeyNormSq)) +
        (H : Int) * (((D : Int) * SuD) * η)
      let epsCurr :=
        (SuD - SD) * sumFin H (fun h => isqrtCeil (normSq (q_curr h) * maxKeyNormSq)) +
        (H : Int) * (((D : Int) * SuD) * η)
      let upper := SD * (maxPrevScore + dirDqSum) + epsPrev + epsCurr
      canPrune (.finite upper)
        (match cutoff with
         | .finite τ => .finite (SD * τ)
         | .nonFinite => .nonFinite) = true) :
    ∃ τ : Int, cutoff = .finite τ ∧
      ∀ i : Fin n, sumFin H (fun h => reluInt ((trCurr i h).acc D (Nat.le_refl D))) < τ := by
  cases cutoff with
  | nonFinite => simp [canPrune] at hPrune
  | finite τ =>
    refine ⟨τ, rfl, ?_⟩
    intro i
    simp only [canPrune, decide_eq_true_eq] at hPrune
    let SD := ipow S D
    let SuD := ipow (S + u) D
    let maxKeyNormSq := maxFin n hn (fun j => normSq (keys j))
    let maxPrevScore := maxFin n hn (fun j => sumFin H (fun h => reluInt ((trPrev j h).acc D (Nat.le_refl D))))
    let dirDqSum := sumFin H (fun h =>
      reluInt (dot (vecSub (q_curr h) (q_prev h)) c +
        isqrtCeil (normSq (vecSub (q_curr h) (q_prev h)) * R_sq)))
    let epsPrev :=
      (SuD - SD) * sumFin H (fun h => isqrtCeil (normSq (q_prev h) * maxKeyNormSq)) +
      (H : Int) * (((D : Int) * SuD) * η)
    let epsCurr :=
      (SuD - SD) * sumFin H (fun h => isqrtCeil (normSq (q_curr h) * maxKeyNormSq)) +
      (H : Int) * (((D : Int) * SuD) * η)
    have hSD_pos : 0 < SD := ipow_pos hS D
    have hdir : multiHeadReluScore q_curr (keys i) - multiHeadReluScore q_prev (keys i) ≤ dirDqSum :=
      directional_time_vector_multihead_bound keys c R_sq hRad q_prev q_curr i
    have hPrev_err := multihead_relu_o1_group_error_sound hn q_prev keys i (trPrev i) hS hu hη
    have hPrev_le : SD * multiHeadReluScore q_prev (keys i) ≤ SD * maxPrevScore + epsPrev := by
      have h1 : multiHeadReluScore q_prev (keys i) -
          sumFin H (fun h => reluInt ((trPrev i h).acc D (Nat.le_refl D))) ≤
          iabs (sumFin H (fun h => reluInt ((trPrev i h).acc D (Nat.le_refl D))) -
                multiHeadReluScore q_prev (keys i)) := by
        have := neg_le_iabs (sumFin H (fun h => reluInt ((trPrev i h).acc D (Nat.le_refl D))) -
                             multiHeadReluScore q_prev (keys i)); omega
      have h2 := Int.mul_le_mul_of_nonneg_left h1 (by omega : 0 ≤ SD)
      rw [Int.mul_sub] at h2
      have h3 := Int.le_trans h2 hPrev_err
      have h4 := Int.mul_le_mul_of_nonneg_left
        (le_maxFin n hn (fun j => sumFin H (fun h => reluInt ((trPrev j h).acc D (Nat.le_refl D)))) i)
        (by omega : 0 ≤ SD)
      dsimp only [SD, SuD, maxKeyNormSq, maxPrevScore, epsPrev] at h2 h3 h4 ⊢
      omega
    have hCurr_err := multihead_relu_o1_group_error_sound hn q_curr keys i (trCurr i) hS hu hη
    have hCurr_le :
        SD * sumFin H (fun h => reluInt ((trCurr i h).acc D (Nat.le_refl D))) ≤
        SD * multiHeadReluScore q_curr (keys i) + epsCurr := by
      have h1 : sumFin H (fun h => reluInt ((trCurr i h).acc D (Nat.le_refl D))) -
          multiHeadReluScore q_curr (keys i) ≤
          iabs (sumFin H (fun h => reluInt ((trCurr i h).acc D (Nat.le_refl D))) -
                multiHeadReluScore q_curr (keys i)) := le_iabs_self _
      have h2 := Int.mul_le_mul_of_nonneg_left h1 (by omega : 0 ≤ SD)
      rw [Int.mul_sub] at h2
      have h3 := Int.le_trans h2 hCurr_err
      dsimp only [SD, SuD, maxKeyNormSq, epsCurr] at h2 h3 ⊢
      omega
    have hdir_sc := Int.mul_le_mul_of_nonneg_left hdir (by omega : 0 ≤ SD)
    rw [Int.mul_sub] at hdir_sc
    have hmul_add : SD * (maxPrevScore + dirDqSum) = SD * maxPrevScore + SD * dirDqSum := Int.mul_add _ _ _
    have hStrict : SD * sumFin H (fun h => reluInt ((trCurr i h).acc D (Nat.le_refl D))) < SD * τ := by
      dsimp only [SD, SuD, maxKeyNormSq, maxPrevScore, dirDqSum, epsPrev, epsCurr] at hPrev_le hCurr_le hdir_sc hmul_add hPrune ⊢
      omega
    by_cases hlt : sumFin H (fun h => reluInt ((trCurr i h).acc D (Nat.le_refl D))) < τ
    · exact hlt
    · have hge : τ ≤ sumFin H (fun h => reluInt ((trCurr i h).acc D (Nat.le_refl D))) := by omega
      have := Int.mul_le_mul_of_nonneg_left hge (by omega : 0 ≤ SD)
      omega

/--
  反例 2 (等方光円錐の過剰緩和 vs 有向時間ベクトル光円錐の厳密優位性):
  時間ベクトル `v = q_curr - q_prev` がクラスタ中心 `c` と逆向き（`⟨v, c⟩ < 0`）のとき、
  等方光円錐（v26）は枝刈り不能（`canPrune = false`）だが、
  有向時間ベクトル光円錐（v27）は厳密に枝刈り可能（`canPrune = true`）である実例。
-/
theorem isotropic_vs_directional_time_vector_counterexample :
    let c : Fin 1 → Int := fun _ => 10
    let keys : Fin 1 → Fin 1 → Int := fun _ _ => 10
    let q_prev : Fin 1 → Fin 1 → Int := fun _ _ => 2
    let q_curr : Fin 1 → Fin 1 → Int := fun _ _ => 1
    let maxKeyNormSq := maxFin 1 (by omega) (fun j => normSq (keys j))
    let dqIso := sumFin 1 (fun h => isqrtCeil (normSq (vecSub (q_curr h) (q_prev h)) * maxKeyNormSq))
    let dqDir := sumFin 1 (fun h =>
      reluInt (dot (vecSub (q_curr h) (q_prev h)) c +
        isqrtCeil (normSq (vecSub (q_curr h) (q_prev h)) * 0)))
    canPrune (.finite (100 * (20 + dqIso))) (.finite (100 * 25)) = false ∧
    canPrune (.finite (100 * (20 + dqDir))) (.finite (100 * 25)) = true := by
  decide

/--
  統一時空軌道定理 (T ステップ自己回帰 × L 層 GDN リニア × QSA スパース):
  各デコードステップ `t < T` において `L` 層ハイブリッド（GDN リニア層＋QSA スパース層）を適用し、
  次ステップへ時間発展 `advanceStep t` する自己回帰軌道 `runDecodeTrajectory` を定義する。
  各時刻・各 QSA 層の有向時間ベクトル光円錐＋スパース出力が密 QSA 出力と一致するならば、
  全 `T` ステップ × `L` 層の最終状態は密ハイブリッドモデルとビット単位で厳密一致する。
-/
def runDecodeTrajectory {State : Type} (T L : Nat)
    (isQsa : Nat → Bool)
    (gdnStep : Nat → Nat → State → State)
    (qsaStep : Nat → Nat → State → State)
    (advanceStep : Nat → State → State)
    (init : State) : State :=
  match T with
  | 0 => init
  | t + 1 =>
      let prev := runDecodeTrajectory t L isQsa gdnStep qsaStep advanceStep init
      advanceStep t (runHybridLayers L isQsa (gdnStep t) (qsaStep t) prev)

theorem spacetime_gdn_qsa_autoregressive_exactness {State : Type} :
    ∀ (T L : Nat) (isQsa : Nat → Bool)
      (gdnStep qsaDense qsaPruned : Nat → Nat → State → State)
      (advanceStep : Nat → State → State) (init : State),
      (∀ t : Nat, t < T → ∀ l : Nat, l < L → isQsa l = true →
        ∀ s : State, qsaPruned t l s = qsaDense t l s) →
      runDecodeTrajectory T L isQsa gdnStep qsaPruned advanceStep init =
      runDecodeTrajectory T L isQsa gdnStep qsaDense advanceStep init
  | 0, _, _, _, _, _, _, _, _ => rfl
  | t + 1, L, isQsa, gdnStep, qsaDense, qsaPruned, advanceStep, init, hEq => by
      simp only [runDecodeTrajectory]
      have ih := spacetime_gdn_qsa_autoregressive_exactness t L isQsa gdnStep qsaDense qsaPruned advanceStep init
        (fun k hk l hl hq s => hEq k (Nat.lt_succ_of_lt hk) l hl hq s)
      rw [ih]
      congr 1
      exact hybrid_gdn_qsa_layer_exactness L isQsa (gdnStep t) (qsaDense t) (qsaPruned t) _
        (fun l hl hq s => hEq t (Nat.lt_succ_self t) l hl hq s)

/--
  非空証人 (Layer 8 統合証人: H=2, D=2, n=2, S=100, u=1, η=1, R_sq=1):
  FP32 誤差・FTZ 床・非ゼロ半径 `R_sq = 1` をすべて含む現実的パラメータで、
  有向時間ベクトル光円錐の前提が非空に満たされ、Stage 0 自動バイパス経由で
  厳密 Top-K 不変性が導出されることを機械証明する。
-/
theorem directional_time_vector_lightcone_witness :
    let keys : Fin 2 → Fin 2 → Int := fun idx d =>
      if d.val = 0 then (if idx.val = 0 then 10 else 11) else 0
    let q_curr : Fin 2 → Fin 2 → Int := fun _ d => if d.val = 0 then 1 else 0
    let trCurr : (i : Fin 2) → (h : Fin 2) → RoundedDotTraceTotal 2 100 1 1 (q_curr h) (keys i) :=
      fun i h => exactDotTraceTotal 100 1 1 (by omega) (by omega) (by omega) (q_curr h) (keys i)
    let topKScores : Fin 2 → Int := fun j => if j.val = 0 then 60 else 70
    ∀ (i j : Fin 2),
      sumFin 2 (fun h => reluInt ((trCurr i h).acc 2 (Nat.le_refl 2))) < topKScores j ∧
      sumFin 2 (fun h => reluInt ((trCurr i h).acc 2 (Nat.le_refl 2))) ≠ topKScores j := by
  intro keys q_curr trCurr topKScores i j
  let c : Fin 2 → Int := fun d => if d.val = 0 then 10 else 0
  let q_prev : Fin 2 → Fin 2 → Int := fun _ d => if d.val = 0 then 2 else 0
  let trPrev : (i : Fin 2) → (h : Fin 2) → RoundedDotTraceTotal 2 100 1 1 (q_prev h) (keys i) :=
    fun ii hh => exactDotTraceTotal 100 1 1 (by omega) (by omega) (by omega) (q_prev hh) (keys ii)
  have hRad : ∀ ii : Fin 2, normSq (vecSub (keys ii) c) ≤ 1 := by
    intro ⟨v, hv⟩
    match v, hv with
    | 0, _ => dsimp only [keys, c]; decide +revert
    | 1, _ => dsimp only [keys, c]; decide +revert
  have hLC := directional_time_vector_lightcone_pruning_sound (hn := by omega)
    100 1 1 keys c 1 hRad q_prev q_curr trPrev trCurr (.finite 60)
    (by omega) (by omega) (by omega) (by decide)
  rcases hLC with ⟨τ, hτ, hlt⟩
  cases hτ
  exact stage0_auto_bypass_exact_soundness true (fun _ => false)
    (fun ii => sumFin 2 (fun hh => reluInt ((trCurr ii hh).acc 2 (Nat.le_refl 2))))
    topKScores 60
    (fun jj => by dsimp only [topKScores]; split <;> omega)
    (fun ii _ => hlt ii)
    i j rfl

end HyperPhoton

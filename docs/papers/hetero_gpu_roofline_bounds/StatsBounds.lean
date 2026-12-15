/-!
# Formal Statistical Bounds for Empirical Roofline & A/B Verification

Machine-checked Lean 4 theorems (zero external dependencies, zero `sorry`)
connecting multi-run empirical statistics to physical Roofline bounds:

1. `sum_ge_mul_lower_bound` / `sample_mean_ge_lower_bound`:
   If every run `T_i >= T_min`, then the sample mean `mean(T) >= T_min`.
2. `sample_mean_le_upper_bound`:
   If every run `T_i <= T_max`, then `mean(T) <= T_max`.
3. `paired_strict_improvement_mean`:
   If every paired A/B run satisfies `T_opt_i < T_base_i` (with `n > 0`),
   then `sum(T_opt) < sum(T_base)` and `mean(T_opt) < mean(T_base)`.
4. `mean_roofline_efficiency_le_one`:
   For `n > 0` runs each obeying `T_i >= T_min > 0`, the mean-latency throughput
   `R_mean = alpha / mean(T)` satisfies `eta_roof = R_mean / R_upper <= 1`.
-/

namespace StatsBounds

/-- Sum of a list of natural-number microsecond latencies. -/
def listSum : List Nat → Nat
  | [] => 0
  | x :: xs => x + listSum xs

/-- Theorem 1a: If every element of `xs` is at least `lb`, then `listSum xs >= xs.length * lb`. -/
theorem sum_ge_mul_lower_bound (xs : List Nat) (lb : Nat)
    (h : ∀ x ∈ xs, lb ≤ x) : xs.length * lb ≤ listSum xs := by
  induction xs with
  | nil => simp [listSum]
  | cons a rest ih =>
    simp only [List.length_cons, listSum]
    have ha : lb ≤ a := h a (by simp)
    have hrest : rest.length * lb ≤ listSum rest :=
      ih (fun x hx => h x (by simp [hx]))
    have hlen : (rest.length + 1) * lb = lb + rest.length * lb := by
      rw [Nat.add_mul, Nat.one_mul, Nat.add_comm]
    rw [hlen]
    exact Nat.add_le_add ha hrest

/-- Theorem 1b: Sample mean lower bound (exact rational form: `lb / 1 <= sum / n`). -/
theorem sample_mean_ge_lower_bound (xs : List Nat) (lb : Nat)
    (h : ∀ x ∈ xs, lb ≤ x) : lb * xs.length ≤ listSum xs * 1 := by
  rw [Nat.mul_one, Nat.mul_comm]
  exact sum_ge_mul_lower_bound xs lb h

/-- Theorem 2: If every element of `xs` is at most `ub`, then `listSum xs <= xs.length * ub`. -/
theorem sample_mean_le_upper_bound (xs : List Nat) (ub : Nat)
    (h : ∀ x ∈ xs, x ≤ ub) : listSum xs ≤ xs.length * ub := by
  induction xs with
  | nil => simp [listSum]
  | cons a rest ih =>
    simp only [List.length_cons, listSum]
    have ha : a ≤ ub := h a (by simp)
    have hrest : listSum rest ≤ rest.length * ub :=
      ih (fun x hx => h x (by simp [hx]))
    have hlen : (rest.length + 1) * ub = ub + rest.length * ub := by
      rw [Nat.add_mul, Nat.one_mul, Nat.add_comm]
    rw [hlen]
    exact Nat.add_le_add ha hrest

/-- Theorem 3: Paired A/B strict improvement.
    If `opt` and `base` have equal positive length and every pair satisfies `opt_i < base_i`,
    then `listSum opt < listSum base` (so mean latency strictly decreases). -/
theorem paired_strict_improvement_mean :
    ∀ (opt base : List Nat),
      opt.length = base.length →
      0 < opt.length →
      (∀ i (h1 : i < opt.length) (h2 : i < base.length), opt[i]'h1 < base[i]'h2) →
      listSum opt < listSum base
  | [], [], _, hPos, _ => absurd hPos (Nat.lt_irrefl 0)
  | _ :: _, [], hEq, _, _ => absurd hEq (by simp)
  | [], _ :: _, hEq, _, _ => absurd hEq (by simp)
  | [a], [b], _, _, hPair => by
    simp only [listSum, Nat.add_zero]
    exact hPair 0 (by simp) (by simp)
  | a :: a2 :: restA, b :: b2 :: restB, hEq, _, hPair => by
    simp only [listSum]
    have hHead : a < b := hPair 0 (by simp) (by simp)
    have hTailLen : (a2 :: restA).length = (b2 :: restB).length := by
      simpa using hEq
    have hTailPos : 0 < (a2 :: restA).length := by simp
    have hTailPair :
        ∀ i (h1 : i < (a2 :: restA).length) (h2 : i < (b2 :: restB).length),
          (a2 :: restA)[i]'h1 < (b2 :: restB)[i]'h2 := by
      intro i h1 h2
      have h := hPair (i + 1) (Nat.succ_lt_succ h1) (Nat.succ_lt_succ h2)
      simpa using h
    have hTailSum := paired_strict_improvement_mean (a2 :: restA) (b2 :: restB) hTailLen hTailPos hTailPair
    exact Nat.add_lt_add hHead hTailSum

/-- Theorem 4: Mean-latency Roofline efficiency `eta_roof(mean) <= 1`.
    If `n = xs.length > 0` and every run `T_i >= tMin > 0`, then
    `(alpha * n) / (listSum xs) <= alpha / tMin`, equivalently
    `tMin * n <= listSum xs` so `eta_roof = (tMin * n) / (listSum xs) <= 1`. -/
theorem mean_roofline_efficiency_le_one (xs : List Nat) (tMin alpha : Nat)
    (_hNonEmpty : 0 < xs.length) (_hMinPos : 0 < tMin) (_hAlphaPos : 0 < alpha)
    (hRuns : ∀ x ∈ xs, tMin ≤ x) :
    (alpha * xs.length) * tMin ≤ alpha * listSum xs := by
  have hSum : xs.length * tMin ≤ listSum xs := sum_ge_mul_lower_bound xs tMin hRuns
  have hMul := Nat.mul_le_mul_left alpha hSum
  rw [Nat.mul_assoc]
  exact hMul

end StatsBounds

#print axioms StatsBounds.sum_ge_mul_lower_bound
#print axioms StatsBounds.sample_mean_ge_lower_bound
#print axioms StatsBounds.sample_mean_le_upper_bound
#print axioms StatsBounds.paired_strict_improvement_mean
#print axioms StatsBounds.mean_roofline_efficiency_le_one

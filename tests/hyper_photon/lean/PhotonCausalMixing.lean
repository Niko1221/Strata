import PhotonRecGenPeano

/-!
Rows are query times, columns are source times. The first n indices in
each direction form the square under consideration. Entries are natural
numerators. For positive D, division by the common denominator D gives
the rational doubly stochastic case. D = 0 gives the zero matrix.

The triangular mask and both families of sums must hold on the same
time axis. A separate matrix mixing streams at one time has no such mask.
-/

namespace PhotonCausalMixing
open Nat (zero succ)
open PhotonRecGenPeano

/-- An index i in a prefix of length n satisfies succ i ≤ n. -/
def InPrefix (i n : Nat) : Prop := Le (succ i) n

theorem splitLast {i n : Nat} (h : InPrefix i (succ n)) : InPrefix i n ∨ i = n := by
  induction n generalizing i with
  | zero =>
    cases i with
    | zero => exact Or.inr rfl
    | succ i => exact False.elim h
  | succ n ih =>
    cases i with
    | zero => exact Or.inl True.intro
    | succ i =>
      cases ih (i := i) h with
      | inl hi => exact Or.inl hi
      | inr he => exact Or.inr (congrArg succ he)

theorem noRemainder (a d : Nat) : add a d = d → a = zero :=
  Nat.rec (motive := fun k => add a k = k → a = zero)
    (fun h => h) (fun _ ih h => ih (Nat.succ.inj h)) d

theorem zeroTotal (f : Nat → Nat) (n : Nat)
    (h : ∀ i, InPrefix i n → f i = zero) : total f n = zero := by
  induction n with
  | zero => rfl
  | succ n ih =>
    have prev := ih (fun i hi => h i (leTrans hi (leSucc n)))
    change add (total f n) (f n) = zero
    rw [prev, h n (leRefl (succ n))]
    rfl

theorem zeroTerms (f : Nat → Nat) (n : Nat) (h : total f n = zero) :
    ∀ i, InPrefix i n → f i = zero := by
  induction n with
  | zero => exact fun _ hi => False.elim hi
  | succ n ih =>
    change add (total f n) (f n) = zero at h
    have last : f n = zero := by
      cases he : f n with
      | zero => rfl
      | succ k =>
        rw [he] at h
        exact Nat.noConfusion h
    rw [last] at h
    intro i hi
    cases splitLast hi with
    | inl hip => exact ih h i hip
    | inr he => exact (congrArg f he).trans last

/-- The last column fixes the last diagonal entry. The last row then
has zero remaining mass, so deletion of both preserves every earlier
row and column sum. Induction proves the result for every finite size. -/
theorem causalIdentity (A : Nat → Nat → Nat) (D n : Nat)
    (causal : ∀ i j, InPrefix j n → InPrefix i j → A i j = zero)
    (rows : ∀ i, InPrefix i n → total (A i) n = D)
    (cols : ∀ j, InPrefix j n → total (fun i => A i j) n = D) :
    (∀ i, InPrefix i n → A i i = D) ∧
    (∀ i j, InPrefix i n → InPrefix j n → i ≠ j → A i j = zero) := by
  induction n with
  | zero =>
    exact ⟨fun _ hi => False.elim hi, fun _ _ hi => False.elim hi⟩
  | succ n ih =>
    have last : InPrefix n (succ n) := leRefl (succ n)
    have grow {i : Nat} (hi : InPrefix i n) : InPrefix i (succ n) :=
      leTrans hi (leSucc n)
    have upper (i : Nat) (hi : InPrefix i n) : A i n = zero := causal i n last hi
    have diag : A n n = D := by
      have h := cols n last
      change add (total (fun i => A i n) n) (A n n) = D at h
      rw [zeroTotal _ n upper, zeroAdd] at h
      exact h
    have lower : ∀ j, InPrefix j n → A n j = zero := by
      have h := rows n last
      change add (total (A n) n) (A n n) = D at h
      rw [diag] at h
      exact zeroTerms (A n) n (noRemainder _ D h)
    have subRows (i : Nat) (hi : InPrefix i n) : total (A i) n = D := by
      have h := rows i (grow hi)
      change add (total (A i) n) (A i n) = D at h
      rw [upper i hi] at h
      exact h
    have subCols (j : Nat) (hj : InPrefix j n) : total (fun i => A i j) n = D := by
      have h := cols j (grow hj)
      change add (total (fun i => A i j) n) (A n j) = D at h
      rw [lower j hj] at h
      exact h
    have sub := ih (fun i j hj => causal i j (grow hj)) subRows subCols
    constructor
    · intro i hi
      cases splitLast hi with
      | inl hip => exact sub.1 i hip
      | inr he => exact he ▸ diag
    · intro i j hi hj ne
      cases splitLast hi with
      | inl hip =>
        cases splitLast hj with
        | inl hjp => exact sub.2 i j hip hjp ne
        | inr he => exact he ▸ upper i hip
      | inr he =>
        cases splitLast hj with
        | inl hjp => exact he ▸ lower j hjp
        | inr je => exact False.elim (ne (he.trans je.symm))

/-- info: 'PhotonCausalMixing.splitLast' does not depend on any axioms -/
#guard_msgs in
#print axioms splitLast

/-- info: 'PhotonCausalMixing.noRemainder' does not depend on any axioms -/
#guard_msgs in
#print axioms noRemainder

/-- info: 'PhotonCausalMixing.zeroTotal' does not depend on any axioms -/
#guard_msgs in
#print axioms zeroTotal

/-- info: 'PhotonCausalMixing.zeroTerms' does not depend on any axioms -/
#guard_msgs in
#print axioms zeroTerms

/-- info: 'PhotonCausalMixing.causalIdentity' does not depend on any axioms -/
#guard_msgs in
#print axioms causalIdentity

end PhotonCausalMixing

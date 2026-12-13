import PhotonRecGenPeano

/-!
A strict score margin suffices for a unique winner in one decision.
Scores and errors are natural numerators with a common positive denominator.
A common shift of both score tables can remove negative scores. Any rounding
must be covered by the error bounds. The score error is a hypothesis, including
when derived from a state error via a supplied gain. This file proves no gain
for an actual readout and makes no claim about sampling or complete rollouts.
-/

namespace PhotonRecGenMargin
open Nat (zero succ)
open PhotonRecGenPeano

def Strict (a b : Nat) : Prop := Le (succ a) b

theorem cancelRight {a b : Nat} (c : Nat) :
    Le (add a c) (add b c) → Le a b :=
  Nat.rec (motive := fun k => Le (add a k) (add b k) → Le a b)
    (fun h => h) (fun _ ih h => ih h) c

/-- Only the adverse sides of the two error bounds are needed.
The proof adds ε to the approximate rival, then cancels it on both sides. -/
theorem pairwise {u v uHat vHat ε : Nat}
    (winner : Le u (add uHat ε))
    (rival : Le vHat (add v ε))
    (margin : Strict (add v (add ε ε)) u) : Strict vHat uHat := by
  have h : Le (add (succ vHat) ε) (succ (add v (add ε ε))) := by
    rw [succAdd, ← addAssoc]
    exact addRight rival ε
  exact cancelRight ε (leTrans h (leTrans margin winner))

/-- At step n in the refresh window, convert the state error e n to a
score error via a nonnegative integer gain g in the chosen units. A strict
gap against every other candidate suffices, without a tie-breaking rule. -/
theorem windowWinner {Candidate : Type} (score approx : Candidate → Nat) (w : Candidate)
    (e δ : Nat → Nat) (η d K n g : Nat)
    (initial : Le (e zero) η)
    (step : ∀ i, Le (succ i) K → Le (e (succ i)) (add (e i) (δ i)))
    (cap : ∀ i, Le (succ i) K → Le (δ i) d)
    (hn : Le n K)
    (winner : Le (score w) (add (approx w) (mul (e n) g)))
    (rival : ∀ j, j ≠ w → Le (approx j) (add (score j) (mul (e n) g)))
    (margin : let ε := mul (add η (mul K d)) g
              ∀ j, j ≠ w → Strict (add (score j) (add ε ε)) (score w)) :
    ∀ j, j ≠ w → Strict (approx j) (approx w) := by
  have h := window e δ η d K n initial step cap hn
  have bound := mulMono g (leTrans h.1 h.2)
  intro j hj
  exact pairwise (leTrans winner (addMono (leRefl _) bound))
    (leTrans (rival j hj) (addMono (leRefl _) bound)) (margin j hj)

theorem strictIrrefl (a : Nat) : ¬ Strict a a :=
  Nat.rec (motive := fun k => Strict k k → False)
    (fun h => h) (fun _ ih h => ih h) a

/-- For every positive ε, take u = v + 2 ε and both estimates equal to v + ε.
The two adverse errors attain their bounds, yet the estimates tie. -/
theorem thresholdTie (v k : Nat) :
    let ε := succ k
    ∃ u uHat vHat : Nat, Strict v u ∧ u = add v (add ε ε) ∧
      add uHat ε = u ∧ vHat = add v ε ∧ uHat = vHat ∧ ¬ Strict vHat uHat := by
  let ε := succ k
  have gap : Strict v (add v (add ε ε)) :=
    addMono (leRefl v) (show Le (succ zero) (add ε ε) from True.intro)
  exact ⟨add v (add ε ε), add v ε, add v ε, gap, rfl,
    addAssoc v ε ε, rfl, rfl, strictIrrefl _⟩

/-- info: 'PhotonRecGenMargin.cancelRight' does not depend on any axioms -/
#guard_msgs in
#print axioms cancelRight

/-- info: 'PhotonRecGenMargin.pairwise' does not depend on any axioms -/
#guard_msgs in
#print axioms pairwise

/-- info: 'PhotonRecGenMargin.windowWinner' does not depend on any axioms -/
#guard_msgs in
#print axioms windowWinner

/-- info: 'PhotonRecGenMargin.strictIrrefl' does not depend on any axioms -/
#guard_msgs in
#print axioms strictIrrefl

/-- info: 'PhotonRecGenMargin.thresholdTie' does not depend on any axioms -/
#guard_msgs in
#print axioms thresholdTie

end PhotonRecGenMargin

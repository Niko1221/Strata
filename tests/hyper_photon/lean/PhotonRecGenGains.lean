import PhotonRecGenPeano

/-!
Natural gains and exact common-denominator gains for an error envelope.
The recurrence and the boundary estimate are hypotheses. All calculations
use the Peano operations from PhotonRecGenPeano, including the powers used
to clear denominators. No division or floating-point operation is needed.
-/

namespace PhotonRecGenGains
open PhotonRecGenPeano
open Nat (zero succ)

/-- Multiplication by a natural gain preserves order in its second argument. -/
theorem scaleMono (gain : Nat) {a b : Nat} (h : Le a b) :
    Le (mul gain a) (mul gain b) :=
  Nat.rec (motive := fun i => Le (mul i a) (mul i b))
    (leRefl zero) (fun _ ih => addMono ih h) gain

/-- E(0) = η and E(i+1) = L E(i) + B d(i). -/
def envelope (L B η : Nat) (d : Nat → Nat) (n : Nat) : Nat :=
  Nat.rec η (fun i bound => add (mul L bound) (mul B (d i))) n

theorem envelopeBound (e d : Nat → Nat) (L B η n : Nat)
    (initial : Le (e zero) η)
    (step : ∀ i, Le (e (succ i)) (add (mul L (e i)) (mul B (d i)))) :
    Le (e n) (envelope L B η d n) :=
  Nat.rec (motive := fun i => Le (e i) (envelope L B η d i))
    initial (fun i ih =>
      leTrans (step i) (addMono (scaleMono L ih) (leRefl (mul B (d i))))) n

theorem mulOne (a : Nat) : mul a (succ zero) = a :=
  Nat.rec (motive := fun i => mul i (succ zero) = i)
    rfl (fun _ ih => congrArg succ ih) a

theorem addMul (a b c : Nat) :
    mul (add a b) c = add (mul a c) (mul b c) :=
  Nat.rec (motive := fun i => mul (add a i) c = add (mul a c) (mul i c))
    rfl (fun i ih =>
      (congrArg (fun x => add x c) ih).trans (addAssoc (mul a c) (mul i c) c)) b

theorem mulAssoc (a b c : Nat) :
    mul (mul a b) c = mul a (mul b c) :=
  Nat.rec (motive := fun i => mul (mul i b) c = mul i (mul b c))
    rfl (fun i ih =>
      (addMul (mul i b) b c).trans (congrArg (fun x => add x (mul b c)) ih)) a

def power (D n : Nat) : Nat :=
  Nat.rec (succ zero) (fun _ p => mul D p) n

/-- For fixed-point gains L/D and B/D, write D = succ k to ensure D > 0.
The hypothesis is the step inequality multiplied by D. At step n, compare
the integer numerators after multiplying the error bound by D^n. The same
argument works in any common unit for e, d and η. -/
theorem fixedPointBound (e d : Nat → Nat) (k L B η n : Nat)
    (initial : Le (e zero) η)
    (step : ∀ i, Le (mul (e (succ i)) (succ k)) (add (mul L (e i)) (mul B (d i)))) :
    Le (mul (e n) (power (succ k) n))
      (envelope L B η (fun i => mul (d i) (power (succ k) i)) n) := by
  apply envelopeBound (fun i => mul (e i) (power (succ k) i))
  · change Le (mul (e zero) (succ zero)) η
    rw [mulOne]
    exact initial
  · intro i
    have scaled := mulMono (power (succ k) i) (step i)
    rw [addMul, mulAssoc, mulAssoc L, mulAssoc B] at scaled
    exact scaled

/-- info: 'PhotonRecGenGains.scaleMono' does not depend on any axioms -/
#guard_msgs in
#print axioms scaleMono

/-- info: 'PhotonRecGenGains.envelopeBound' does not depend on any axioms -/
#guard_msgs in
#print axioms envelopeBound

/-- info: 'PhotonRecGenGains.mulOne' does not depend on any axioms -/
#guard_msgs in
#print axioms mulOne

/-- info: 'PhotonRecGenGains.addMul' does not depend on any axioms -/
#guard_msgs in
#print axioms addMul

/-- info: 'PhotonRecGenGains.mulAssoc' does not depend on any axioms -/
#guard_msgs in
#print axioms mulAssoc

/-- info: 'PhotonRecGenGains.fixedPointBound' does not depend on any axioms -/
#guard_msgs in
#print axioms fixedPointBound

end PhotonRecGenGains

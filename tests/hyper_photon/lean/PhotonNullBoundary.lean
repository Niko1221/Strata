import PhotonRecGenPeano
import PhotonCausalReach

/-!
One radius-two mask, one deterministic routing rule and one message field.
The graph describes which positions can communicate. The selected predecessor
specifies which edge actually carries the message. The update adds one at the
origin each layer. Thus the outer front stays bounded while the origin grows
without a uniform depth bound. Every finite value is a natural number.

Here "boundary" means the maximal displacement 2n at depth n. The stationary
ray is strictly inside the symmetric speed cone at every positive depth, even
though it lies on the lower edge of the one-sided mask interval. This example
makes no claim about continuum singularities or a particular model.
-/

namespace PhotonNullBoundary
open Nat (zero succ)
open PhotonRecGenPeano
open PhotonCausalReach

def previous (i : Nat) : Nat := Nat.rec zero (fun k _ => k) i

/-- The actual incoming position is max(0, i - 2). -/
def source (i : Nat) : Nat := previous (previous i)

/-- Unit pulse at the origin. -/
def pulse (i : Nat) : Nat := Nat.rec (succ zero) (fun _ _ => zero) i

/-- Start from a unit pulse. Each layer copies the chosen predecessor
and adds a new unit pulse at the origin. -/
def message (n : Nat) : Nat → Nat :=
  Nat.rec (motive := fun _ => Nat → Nat) pulse
    (fun _ m i => add (m (source i)) (pulse i)) n

theorem sourceEdge (i : Nat) : Edge (source i) i := by
  cases i with
  | zero => exact ⟨leRefl zero, leOffset zero two⟩
  | succ k =>
    cases k with
    | zero => exact ⟨True.intro, True.intro⟩
    | succ j => exact ⟨leOffset j two, leRefl (add j two)⟩

/-- Every path followed by the update is also a path in the mask. -/
theorem routedChain (p : Nat → Nat)
    (route : ∀ k, source (p (succ k)) = p k) (n : Nat) :
    Chain n (p zero) (p n) := by
  induction n with
  | zero => rfl
  | succ k ih =>
    have edge := sourceEdge (p (succ k))
    rw [route k] at edge
    exact ⟨p k, ih, edge⟩

theorem boundary (n : Nat) :
    Chain n zero (mul n two) ∧ message n (mul n two) = succ zero := by
  refine ⟨routedChain (fun k => mul k two) (fun _ => rfl) n, ?_⟩
  induction n with
  | zero => rfl
  | succ k ih => exact ih

/-- At every positive depth n = k + 1, displacement 0 is strictly below 2n. -/
theorem interior (k : Nat) :
    Chain (succ k) zero zero ∧ Le (succ zero) (mul (succ k) two) ∧
      message (succ k) zero = succ (succ k) := by
  refine ⟨routedChain (fun _ => zero) (fun _ => rfl) (succ k), True.intro, ?_⟩
  induction k with
  | zero => rfl
  | succ k ih => exact congrArg succ ih

/-- For any proposed bound B the same stationary path exceeds B by depth B + 1. -/
theorem unbounded (B : Nat) :
    ∃ n, Chain n zero zero ∧ Le (succ zero) (mul n two) ∧
      Le (succ B) (message n zero) := by
  have h := interior B
  refine ⟨succ B, h.1, h.2.1, ?_⟩
  rw [h.2.2]
  exact leSucc (succ B)

/-- info: 'PhotonNullBoundary.sourceEdge' does not depend on any axioms -/
#guard_msgs in
#print axioms sourceEdge

/-- info: 'PhotonNullBoundary.routedChain' does not depend on any axioms -/
#guard_msgs in
#print axioms routedChain

/-- info: 'PhotonNullBoundary.boundary' does not depend on any axioms -/
#guard_msgs in
#print axioms boundary

/-- info: 'PhotonNullBoundary.interior' does not depend on any axioms -/
#guard_msgs in
#print axioms interior

/-- info: 'PhotonNullBoundary.unbounded' does not depend on any axioms -/
#guard_msgs in
#print axioms unbounded

end PhotonNullBoundary

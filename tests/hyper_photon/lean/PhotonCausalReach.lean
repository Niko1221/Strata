import PhotonRecGenPeano

/-!
Reachability for a causal mask of radius two, including self-edges.
The first time in an edge is the source, the second is the query.
Only the mask determines these paths. A path need not carry a nonzero
signal in a particular model.
-/

namespace PhotonCausalReach
open Nat (zero succ)
open PhotonRecGenPeano

def two : Nat := succ (succ zero)

def Edge (j i : Nat) : Prop := Le j i ∧ Le i (add j two)

def Chain (n j i : Nat) : Prop :=
  Nat.rec (motive := fun _ => Nat → Prop) (fun t => j = t)
    (fun _ prev t => ∃ k, prev k ∧ Edge k t) n i

theorem leAntisymm {a b : Nat} (ab : Le a b) (ba : Le b a) : a = b := by
  induction a generalizing b with
  | zero =>
    cases b with
    | zero => rfl
    | succ b => exact False.elim ba
  | succ a ih =>
    cases b with
    | zero => exact False.elim ab
    | succ b => exact congrArg succ (ih (b := b) ab ba)

theorem leCases (a b : Nat) : Le a b ∨ Le b a := by
  induction a generalizing b with
  | zero => exact Or.inl True.intro
  | succ a ih =>
    cases b with
    | zero => exact Or.inr True.intro
    | succ b => exact ih b

theorem leOffset (a d : Nat) : Le a (add a d) :=
  Nat.rec (motive := fun t => Le a (add a t)) (leRefl a)
    (fun t ih => leTrans ih (leSucc (add a t))) d

/-- After exactly n layers, the reachable times from j are precisely
the inclusive interval from j through j + 2n. For the reverse direction,
choose the target itself as predecessor when it was already reachable.
Otherwise use the previous interval's right endpoint. -/
theorem chainIff (n j i : Nat) :
    Chain n j i ↔ Le j i ∧ Le i (add j (mul n two)) := by
  induction n generalizing i with
  | zero =>
    change j = i ↔ Le j i ∧ Le i j
    constructor
    · intro h
      rw [h]
      exact ⟨leRefl i, leRefl i⟩
    · exact fun h => leAntisymm h.1 h.2
  | succ n ih =>
    change (∃ k, Chain n j k ∧ Edge k i) ↔
      Le j i ∧ Le i (add j (add (mul n two) two))
    rw [← addAssoc]
    constructor
    · intro h
      obtain ⟨k, prev, edge⟩ := h
      have bounds := (ih k).mp prev
      exact ⟨leTrans bounds.1 edge.1, leTrans edge.2 (addRight bounds.2 two)⟩
    · intro h
      cases leCases i (add j (mul n two)) with
      | inl hi =>
        exact ⟨i, (ih i).mpr ⟨h.1, hi⟩, leRefl i, leOffset i two⟩
      | inr hi =>
        let k := add j (mul n two)
        exact ⟨k, (ih k).mpr ⟨leOffset j (mul n two), leRefl k⟩, hi, h.2⟩

/-- info: 'PhotonCausalReach.leAntisymm' does not depend on any axioms -/
#guard_msgs in
#print axioms leAntisymm

/-- info: 'PhotonCausalReach.leCases' does not depend on any axioms -/
#guard_msgs in
#print axioms leCases

/-- info: 'PhotonCausalReach.leOffset' does not depend on any axioms -/
#guard_msgs in
#print axioms leOffset

/-- info: 'PhotonCausalReach.chainIff' does not depend on any axioms -/
#guard_msgs in
#print axioms chainIff

end PhotonCausalReach

/-!
An independent proof on natural-number numerators. Every quantity is in
the same unit, for instance 1/D with a common positive denominator D.
No field, quotient, classical choice, or imported PHOTON result is needed.
-/

namespace PhotonRecGenPeano
open Nat (zero succ)

def add (a b : Nat) : Nat := Nat.rec a (fun _ s => succ s) b
def mul (n d : Nat) : Nat := Nat.rec zero (fun _ s => add s d) n

/-- 0 ≤ b, no successor ≤ 0, and succ a ≤ succ b exactly when a ≤ b. -/
def Le : Nat → Nat → Prop :=
  Nat.rec (motive := fun _ => Nat → Prop) (fun _ => True)
    (fun _ ih => Nat.rec (motive := fun _ => Prop) False (fun k _ => ih k))

theorem leRefl (a : Nat) : Le a a :=
  Nat.rec (motive := fun n => Le n n) True.intro (fun _ ih => ih) a

theorem leTrans {a b c : Nat} : Le a b → Le b c → Le a c := by
  induction a generalizing b c with
  | zero => exact fun _ _ => True.intro
  | succ a ih =>
    cases b with
    | zero => exact fun h _ => False.elim h
    | succ b =>
      cases c with
      | zero => exact fun _ h => False.elim h
      | succ c => exact ih (b := b) (c := c)

theorem leSucc (a : Nat) : Le a (succ a) :=
  Nat.rec (motive := fun n => Le n (succ n)) True.intro (fun _ ih => ih) a

theorem zeroAdd (b : Nat) : add zero b = b :=
  Nat.rec (motive := fun n => add zero n = n) rfl (fun _ ih => congrArg succ ih) b

theorem succAdd (a b : Nat) : add (succ a) b = succ (add a b) :=
  Nat.rec (motive := fun n => add (succ a) n = succ (add a n))
    rfl (fun _ ih => congrArg succ ih) b

theorem addComm (a b : Nat) : add a b = add b a := by
  induction b with
  | zero => exact (zeroAdd a).symm
  | succ b ih => exact (congrArg succ ih).trans (succAdd b a).symm

theorem addAssoc (a b c : Nat) : add (add a b) c = add a (add b c) :=
  Nat.rec (motive := fun n => add (add a b) n = add a (add b n))
    rfl (fun _ ih => congrArg succ ih) c

theorem addRight {a b : Nat} (h : Le a b) (c : Nat) : Le (add a c) (add b c) :=
  Nat.rec (motive := fun n => Le (add a n) (add b n)) h (fun _ ih => ih) c

theorem addMono {a b c d : Nat} (hab : Le a b) (hcd : Le c d) : Le (add a c) (add b d) := by
  apply leTrans (addRight hab c)
  rw [addComm b c, addComm b d]
  exact addRight hcd b

theorem mulMono {n k : Nat} (d : Nat) : Le n k → Le (mul n d) (mul k d) := by
  induction n generalizing k with
  | zero => exact fun _ => True.intro
  | succ n ih =>
    cases k with
    | zero => exact fun h => False.elim h
    | succ k => exact fun h => addMono (ih (k := k) h) (leRefl d)

def total (δ : Nat → Nat) (n : Nat) : Nat :=
  Nat.rec zero (fun i s => add s (δ i)) n

/-- The index n counts transitions since a refresh, including n = K just
before the next refresh. Only hypotheses on the current window are used. -/
theorem window (e δ : Nat → Nat) (η d K n : Nat)
    (initial : Le (e zero) η)
    (step : ∀ i, Le (succ i) K → Le (e (succ i)) (add (e i) (δ i)))
    (cap : ∀ i, Le (succ i) K → Le (δ i) d)
    (hn : Le n K) :
    Le (e n) (add η (total δ n)) ∧ Le (add η (total δ n)) (add η (mul K d)) := by
  have bounds : Le (e n) (add η (total δ n)) ∧ Le (total δ n) (mul n d) := by
    induction n with
    | zero => exact ⟨initial, leRefl zero⟩
    | succ i ih =>
      have prev := ih (leTrans (leSucc i) hn)
      have h := leTrans (step i hn) (addMono prev.1 (leRefl (δ i)))
      rw [addAssoc] at h
      exact ⟨h, addMono prev.2 (cap i hn)⟩
  exact ⟨bounds.1, addMono (leRefl η) (leTrans bounds.2 (mulMono d hn))⟩

/-- A state includes the KV cache and hidden state. Compare the recursive
successor with the exact update F at the *same* approximate state first.
Each window may have a distinct pair of state trajectories x and y. -/
theorem stateBound {State : Type} (dist : State → State → Nat)
    (F : Nat → State → State) (x y : Nat → State) (δ : Nat → Nat) (η d K n : Nat)
    (tri : ∀ a b c, Le (dist a c) (add (dist a b) (dist b c)))
    (initial : Le (dist (x zero) (y zero)) η)
    (reference : ∀ i, Le (succ i) K → y (succ i) = F i (y i))
    (stable : ∀ i, Le (succ i) K → Le (dist (F i (x i)) (F i (y i))) (dist (x i) (y i)))
    (localError : ∀ i, Le (succ i) K → Le (dist (x (succ i)) (F i (x i))) (δ i))
    (cap : ∀ i, Le (succ i) K → Le (δ i) d) (hn : Le n K) :
    Le (dist (x n) (y n)) (add η (mul K d)) := by
  have step (i : Nat) (hi : Le (succ i) K) :
      Le (dist (x (succ i)) (y (succ i))) (add (dist (x i) (y i)) (δ i)) := by
    rw [reference i hi, addComm]
    exact leTrans (tri _ (F i (x i)) _) (addMono (localError i hi) (stable i hi))
  have h := window (fun i => dist (x i) (y i)) δ η d K n initial step cap hn
  exact leTrans h.1 h.2

theorem exactRefresh (e δ : Nat → Nat) (d K n : Nat)
    (initial : e zero = zero)
    (step : ∀ i, Le (succ i) K → Le (e (succ i)) (add (e i) (δ i)))
    (cap : ∀ i, Le (succ i) K → Le (δ i) d)
    (hn : Le n K) : Le (e n) (mul K d) := by
  have h := window e δ zero d K n (by rw [initial]; exact leRefl zero) step cap hn
  have bound := leTrans h.1 h.2
  rw [zeroAdd] at bound
  exact bound

/-- info: 'PhotonRecGenPeano.window' does not depend on any axioms -/
#guard_msgs in
#print axioms window

/-- info: 'PhotonRecGenPeano.stateBound' does not depend on any axioms -/
#guard_msgs in
#print axioms stateBound

/-- info: 'PhotonRecGenPeano.exactRefresh' does not depend on any axioms -/
#guard_msgs in
#print axioms exactRefresh

end PhotonRecGenPeano

/-!
Constructive row-local KV model over Peano naturals. Addresses are absolute,
ends exclusive. Each key and value has a common per-cell scale. The query and
threshold are fixed for a row. Results include selected IDs (latest first)
and the numerator and denominator of a weighted mean, before division.

The hierarchy can use a separate snapshot. Only visible cells must agree.
All cache equalities are pointwise. This is an integer threshold model,
without a claim about IEEE arithmetic, top-k kernels or device scheduling.
-/
set_option warningAsError true

namespace PhotonKVNoninterference

structure Cell where
  key : Nat
  value : Nat
  scale : Nat

abbrev KV := Nat → Cell

def Agree (n : Nat) (m s : KV) : Prop := ∀ i, i < n → m i = s i

structure Output where
  ids : List Nat
  numerator : Nat
  denominator : Nat

def empty : Output := ⟨[], 0, 0⟩

def score (q : Nat) (c : Cell) : Nat := q * (c.key * c.scale)

def keep (q i : Nat) (c : Cell) (z : Output) : Output :=
  let w := score q c
  ⟨i :: z.ids, z.numerator + w * (c.value * c.scale), z.denominator + w⟩

/-- Test visibility before reading the key, value or scale. Ties are kept. -/
def visit (m : KV) (n q cut i : Nat) (z : Output) : Output :=
  if i < n then
    if score q (m i) < cut then z else keep q i (m i) z
  else z

def scan (m : KV) (n q cut start len : Nat) (z : Output) : Output :=
  Nat.rec z (fun j prev => visit m n q cut (start + j) prev) len

theorem scanStep (m : KV) (n q cut start len : Nat) (z : Output) :
    scan m n q cut start (Nat.succ len) z =
    visit m n q cut (start + len) (scan m n q cut start len z) := rfl

theorem visitHidden (m : KV) (n q cut i : Nat) (z : Output) (h : n ≤ i) :
    visit m n q cut i z = z := by
  unfold visit
  rw [ite_eq_right (Nat.not_lt_of_ge h)]

theorem visitBelow (m : KV) (n q cut i : Nat) (z : Output) (h : score q (m i) < cut) :
    visit m n q cut i z = z := by
  cases Nat.lt_or_ge i n with
  | inl vis =>
    unfold visit
    rw [ite_eq_left vis, ite_eq_left h]
  | inr hidden => exact visitHidden m n q cut i z hidden

theorem scanAgree {m s : KV} {n : Nat} (h : Agree n m s)
    (q cut start len : Nat) (z : Output) :
    scan m n q cut start len z = scan s n q cut start len z := by
  induction len with
  | zero => rfl
  | succ j ih =>
    rw [scanStep, scanStep, ih]
    cases Nat.lt_or_ge (start + j) n with
    | inl vis =>
      unfold visit
      rw [h _ vis]
    | inr hidden =>
      rw [visitHidden m _ _ _ _ _ hidden, visitHidden s _ _ _ _ _ hidden]

theorem scanAppend (m : KV) (n q cut start a b : Nat) (z : Output) :
    scan m n q cut (start + a) b (scan m n q cut start a z) =
    scan m n q cut start (a + b) z := by
  induction b with
  | zero => rfl
  | succ j ih =>
    rw [Nat.add_succ a j, scanStep, scanStep, Nat.add_assoc start a j, ih]

theorem scanClip (m : KV) (n q cut len : Nat) (z : Output) (h : n ≤ len) :
    scan m n q cut 0 len z = scan m n q cut 0 n z := by
  induction h with
  | refl => rfl
  | step h ih =>
    rw [scanStep, Nat.zero_add, visitHidden m _ _ _ _ _ h, ih]

/-- A maximum defined by a decidable comparison. -/
def larger (a b : Nat) : Nat := if a < b then b else a

theorem bothBelow {a b t : Nat} (h : larger a b < t) : a < t ∧ b < t := by
  unfold larger at h
  cases Nat.lt_or_ge a b with
  | inl ab =>
    rw [ite_eq_left ab] at h
    exact ⟨Nat.lt_trans ab h, h⟩
  | inr ba =>
    rw [ite_eq_right (Nat.not_lt_of_ge ba)] at h
    exact ⟨h, Nat.lt_of_le_of_lt ba h⟩

def peak (f : Nat → Nat) (len : Nat) : Nat :=
  Nat.rec 0 (fun i prev => larger prev (f i)) len

theorem peakAgree (f g : Nat → Nat) (len : Nat) (h : ∀ i, i < len → f i = g i) :
    peak f len = peak g len := by
  induction len with
  | zero => rfl
  | succ k ih =>
    change larger (peak f k) (f k) = larger (peak g k) (g k)
    rw [ih (fun i hi => h i (Nat.lt_trans hi (Nat.lt_succ_self k))), h k (Nat.lt_succ_self k)]

def blockPeak (s : KV) (q start width : Nat) : Nat :=
  peak (fun j => score q (s (start + j))) width

def nodePeak (s : KV) (q start width blocks : Nat) : Nat :=
  peak (fun j => blockPeak s q (start + width * j) width) blocks

theorem fullBlock {m s : KV} {n : Nat} (h : Agree n m s)
    (q start width : Nat) (full : start + width ≤ n) :
    blockPeak m q start width = blockPeak s q start width := by
  apply peakAgree
  intro j hj
  exact congrArg (score q) (h _ (Nat.lt_of_lt_of_le (Nat.add_lt_add_left hj start) full))

theorem fullNode {m s : KV} {n : Nat} (h : Agree n m s)
    (q start width blocks : Nat) (full : start + width * blocks ≤ n) :
    nodePeak m q start width blocks = nodePeak s q start width blocks := by
  apply peakAgree
  intro j hj
  apply fullBlock h
  rw [Nat.add_assoc, ← Nat.mul_succ]
  exact Nat.le_trans (Nat.add_le_add_left (Nat.mul_le_mul_left width hj) start) full

/-- Prove that pruning is sound from the calculated maximum, with no bound axiom. -/
theorem lowBlock (m : KV) (n q cut start width : Nat) (z : Output)
    (low : blockPeak m q start width < cut) :
    scan m n q cut start width z = z := by
  induction width with
  | zero => rfl
  | succ j ih =>
    change larger (blockPeak m q start j) (score q (m (start + j))) < cut at low
    have pair := bothBelow low
    rw [scanStep, ih pair.1, visitBelow m _ _ _ _ _ pair.2]

theorem lowNode (m : KV) (n q cut start width blocks : Nat) (z : Output)
    (low : nodePeak m q start width blocks < cut) :
    scan m n q cut start (width * blocks) z = z := by
  induction blocks with
  | zero => rfl
  | succ j ih =>
    change larger (nodePeak m q start width j)
      (blockPeak m q (start + width * j) width) < cut at low
    have pair := bothBelow low
    rw [Nat.mul_succ, ← scanAppend, ih pair.1, lowBlock m _ _ _ _ _ _ pair.2]

/-- Consecutive equal-width intervals. A block contains cells and a node
contains blocks. This recursion visits an interval even when it straddles n. -/
def chunks (run : Nat → Output → Output) (start width count : Nat) (z : Output) : Output :=
  Nat.rec z (fun j prev => run (start + width * j) prev) count

theorem chunksExact (m : KV) (n q cut width : Nat) (run : Nat → Output → Output)
    (step : ∀ i y, run i y = scan m n q cut i width y)
    (start count : Nat) (z : Output) :
    chunks run start width count z = scan m n q cut start (width * count) z := by
  induction count with
  | zero => rfl
  | succ j ih =>
    change run (start + width * j) (chunks run start width j z) = _
    rw [step, ih, Nat.mul_succ width j, scanAppend]

/-- Only a complete block may use the shared key summary. -/
def block (m s : KV) (n q cut width start : Nat) (z : Output) : Output :=
  if start + width ≤ n then
    if blockPeak s q start width < cut then z else scan m n q cut start width z
  else scan m n q cut start width z

theorem partialBlock (m s : KV) (n q cut width start : Nat) (z : Output)
    (cross : n < start + width) :
    block m s n q cut width start z = scan m n q cut start width z := by
  unfold block
  rw [ite_eq_right (Nat.not_le_of_lt cross)]

theorem blockExact {m s : KV} {n : Nat} (h : Agree n m s)
    (q cut width start : Nat) (z : Output) :
    block m s n q cut width start z = scan m n q cut start width z := by
  cases Nat.lt_or_ge n (start + width) with
  | inl cross => exact partialBlock m s n q cut width start z cross
  | inr full =>
    unfold block
    rw [ite_eq_left full, ← fullBlock h q start width full]
    cases Nat.lt_or_ge (blockPeak m q start width) cut with
    | inl low =>
      rw [ite_eq_left low]
      exact (lowBlock m n q cut start width z low).symm
    | inr high => rw [ite_eq_right (Nat.not_lt_of_ge high)]

/-- The partial-node branch bypasses both levels of shared summaries.
The direct scan tests each address before accessing the row's cells. -/
def node (m s : KV) (n q cut width blocks start : Nat) (z : Output) : Output :=
  if start + width * blocks ≤ n then
    if nodePeak s q start width blocks < cut then z
    else chunks (block m s n q cut width) start width blocks z
  else scan m n q cut start (width * blocks) z

/-- No agreement at all is required of s in this branch. -/
theorem partialNode (m s : KV) (n q cut width blocks start : Nat) (z : Output)
    (cross : n < start + width * blocks) :
    node m s n q cut width blocks start z = scan m n q cut start (width * blocks) z := by
  unfold node
  rw [ite_eq_right (Nat.not_le_of_lt cross)]

theorem nodeExact {m s : KV} {n : Nat} (h : Agree n m s)
    (q cut width blocks start : Nat) (z : Output) :
    node m s n q cut width blocks start z = scan m n q cut start (width * blocks) z := by
  cases Nat.lt_or_ge n (start + width * blocks) with
  | inl cross => exact partialNode m s n q cut width blocks start z cross
  | inr full =>
    unfold node
    rw [ite_eq_left full, ← fullNode h q start width blocks full]
    cases Nat.lt_or_ge (nodePeak m q start width blocks) cut with
    | inl low =>
      rw [ite_eq_left low]
      exact (lowNode m n q cut start width blocks z low).symm
    | inr high =>
      rw [ite_eq_right (Nat.not_lt_of_ge high)]
      exact chunksExact m n q cut width _ (blockExact h q cut width) start blocks z

def row (m s : KV) (n q cut width blocks nodes : Nat) : Output :=
  chunks (node m s n q cut width blocks) 0 (width * blocks) nodes empty

/-- The hierarchy agrees with precisely n direct cell visits, including
a final partial node and any unused capacity after that node. -/
theorem rowExact {m s : KV} {n : Nat} (h : Agree n m s)
    (q cut width blocks nodes : Nat) (fits : n ≤ width * blocks * nodes) :
    row m s n q cut width blocks nodes = scan m n q cut 0 n empty := by
  unfold row
  exact (chunksExact m n q cut (width * blocks) _ (nodeExact h q cut width blocks)
    0 nodes empty).trans (scanClip m n q cut _ empty fits)

/-- Two different tails cannot affect the chosen IDs, scaled numerator
or denominator. The second cache can also supply the first row's summaries. -/
theorem rowNoninterference {m s : KV} {n : Nat} (h : Agree n m s)
    (q cut width blocks nodes : Nat) (fits : n ≤ width * blocks * nodes) :
    row m m n q cut width blocks nodes = row s s n q cut width blocks nodes ∧
    row m s n q cut width blocks nodes = scan m n q cut 0 n empty := by
  have hm : Agree n m m := fun _ _ => rfl
  have hs : Agree n s s := fun _ _ => rfl
  refine ⟨?_, rowExact h q cut width blocks nodes fits⟩
  rw [rowExact hm q cut width blocks nodes fits, rowExact hs q cut width blocks nodes fits]
  exact scanAgree h q cut 0 n empty

/-- Candidate rows are indexed by their absolute addresses. Only
[base, base + accepted) is published. The old suffix is left untouched. -/
def commit (old candidate : KV) (base accepted i : Nat) : Cell :=
  if i < base then old i
  else if i < base + accepted then candidate i else old i

theorem commitBefore (old candidate : KV) (base accepted i : Nat) (h : i < base) :
    commit old candidate base accepted i = old i := by
  unfold commit
  rw [ite_eq_left h]

theorem commitInside (old candidate : KV) (base accepted i : Nat)
    (lo : base ≤ i) (hi : i < base + accepted) :
    commit old candidate base accepted i = candidate i := by
  unfold commit
  rw [ite_eq_right (Nat.not_lt_of_ge lo), ite_eq_left hi]

theorem commitAfter (old candidate : KV) (base accepted i : Nat)
    (h : base + accepted ≤ i) :
    commit old candidate base accepted i = old i := by
  have lo := Nat.le_trans (Nat.le_add_right base accepted) h
  unfold commit
  rw [ite_eq_right (Nat.not_lt_of_ge lo), ite_eq_right (Nat.not_lt_of_ge h)]

theorem commitAgree {a b x y : KV} {base accepted : Nat} (past : Agree base a b)
    (taken : ∀ i, base ≤ i → i < base + accepted → x i = y i) :
    Agree (base + accepted) (commit a x base accepted) (commit b y base accepted) := by
  intro i hi
  cases Nat.lt_or_ge i base with
  | inl lo =>
    rw [commitBefore a x _ _ _ lo, commitBefore b y _ _ _ lo]
    exact past i lo
  | inr lo =>
    rw [commitInside a x _ _ _ lo hi, commitInside b y _ _ _ lo hi]
    exact taken i lo hi

/-- Compose two publications with selection and the weighted output.
The old suffix, rejected candidates, the contents of both later writes, and
even the two later lengths are unrestricted. Every earlier row agrees. Its
shared summaries can come from the other run after the later write, yet its
result equals a direct scan of the first run before that write. -/
theorem commitCone {a b x y : KV} {base accepted : Nat} (past : Agree base a b)
    (taken : ∀ i, base ≤ i → i < base + accepted → x i = y i)
    (laterA laterB : KV) (countA countB q cut width blocks nodes : Nat)
    (capacity : base + accepted ≤ width * blocks * nodes) :
    let u := commit a x base accepted
    let v := commit b y base accepted
    let left := commit u laterA (base + accepted) countA
    let right := commit v laterB (base + accepted) countB
    (∀ i, base + accepted ≤ i → u i = a i ∧ v i = b i) ∧
    ∀ n, n ≤ base + accepted →
      row left left n q cut width blocks nodes = row right right n q cut width blocks nodes ∧
      row left right n q cut width blocks nodes = scan u n q cut 0 n empty := by
  intro u v left right
  refine ⟨fun i hi => ⟨commitAfter a x _ _ i hi, commitAfter b y _ _ i hi⟩, ?_⟩
  intro n hn
  have before : Agree n left u :=
    fun i hi => commitBefore u laterA _ _ i (Nat.lt_of_lt_of_le hi hn)
  have shared : Agree n left right := by
    intro i hi
    have hi' := Nat.lt_of_lt_of_le hi hn
    exact (before i hi).trans ((commitAgree past taken i hi').trans
      (commitBefore v laterB _ _ i hi').symm)
  have result := rowNoninterference shared q cut width blocks nodes (Nat.le_trans hn capacity)
  exact ⟨result.1, result.2.trans (scanAgree before q cut 0 n empty)⟩

/- An unsound variant lets a future key set the row's threshold. This is
different from using a sound upper bound only to skip provably empty work. -/
def clean : KV := fun _ => ⟨1, 3, 2⟩
def poisoned : KV := fun i => if i < 1 then clean i else ⟨7, 5, 3⟩

def unsafeThreshold (m : KV) : Output :=
  scan m 1 1 (nodePeak m 1 0 1 2) 0 1 empty

theorem sharedTailWitness :
    Agree 1 clean poisoned ∧
    unsafeThreshold clean = ⟨[0], 12, 2⟩ ∧
    unsafeThreshold poisoned = empty ∧
    (unsafeThreshold clean).ids ≠ (unsafeThreshold poisoned).ids ∧
    row clean clean 1 1 2 1 2 1 = ⟨[0], 12, 2⟩ ∧
    row poisoned poisoned 1 1 2 1 2 1 = ⟨[0], 12, 2⟩ := by
  refine ⟨?_, rfl, rfl, ?_, rfl, rfl⟩
  · intro i hi
    unfold poisoned
    rw [ite_eq_left hi]
  · intro h
    change [0] = ([] : List Nat) at h
    cases h

#print axioms scanStep
#print axioms visitHidden
#print axioms visitBelow
#print axioms scanAgree
#print axioms scanAppend
#print axioms scanClip
#print axioms bothBelow
#print axioms peakAgree
#print axioms fullBlock
#print axioms fullNode
#print axioms lowBlock
#print axioms lowNode
#print axioms chunksExact
#print axioms partialBlock
#print axioms blockExact
#print axioms partialNode
#print axioms nodeExact
#print axioms rowExact
#print axioms rowNoninterference
#print axioms commitBefore
#print axioms commitInside
#print axioms commitAfter
#print axioms commitAgree
#print axioms commitCone
#print axioms sharedTailWitness

end PhotonKVNoninterference

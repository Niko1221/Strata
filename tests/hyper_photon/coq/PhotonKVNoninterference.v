(** An executable, constructive reference for the PHOTON row boundary.

    Addresses and payloads are Peano naturals.  A row sees precisely [0,n_kv).
    Block and node widths are positive; a batch may have computed summaries
    from a longer prefix.  A partial batch slot can hold *any* word, including
    an underestimate.  A partial ROW node bypasses that slot altogether.

    This model uses exact maxima and threshold selection to expose the control
    dependency.  It does not model CUDA memory ordering, rounded bounds, the GPU top-k routine,
    floating-point softmax or equivalence of two inference implementations. *)

From Coq Require Import Arith.PeanoNat Lists.List.
Import ListNotations.

Module PhotonKVNoninterference.

Record Cell := cell { key : nat; value : nat; scale : nat }.
Definition KV := nat -> Cell.

Definition Agree (n_kv : nat) (a b : KV) : Prop :=
  forall i, i < n_kv -> a i = b i.

Record Policy := policy {
  query : nat;
  cutoff : nat;
  block_width_minus_one : nat;
  blocks_per_node_minus_one : nat
}.

Definition width (p : Policy) := S (block_width_minus_one p).
Definition fan (p : Policy) := S (blocks_per_node_minus_one p).
Definition span (p : Policy) := fan p * width p.
Definition score (p : Policy) (c : Cell) := query p * (key c * scale c).

(** Half-open contiguous blocks, grouped into contiguous nodes. *)
Fixpoint blockMax (p : Policy) (a : KV) (i len : nat) {struct len} : nat :=
  match len with
  | 0 => 0
  | S k => Nat.max (score p (a i)) (blockMax p a (S i) k)
  end.

Fixpoint nodeMax (p : Policy) (a : KV) (i blocks : nat) {struct blocks} : nat :=
  match blocks with
  | 0 => 0
  | S r => Nat.max (blockMax p a i (width p))
                   (nodeMax p a (i + width p) r)
  end.

Lemma blockMax_prefix p n a b :
  Agree n a b -> forall len i, i + len <= n ->
  blockMax p a i len = blockMax p b i len.
Proof.
  intros H len. induction len as [|k IH]; intros i E; [reflexivity|].
  rewrite Nat.add_succ_r in E.
  cbn [blockMax]. rewrite (H i), (IH (S i)); try reflexivity.
  - exact E.
  - eapply Nat.le_trans; [apply le_n_S, Nat.le_add_r | exact E].
Qed.

Lemma nodeMax_prefix p n a b :
  Agree n a b -> forall blocks i, i + blocks * width p <= n ->
  nodeMax p a i blocks = nodeMax p b i blocks.
Proof.
  intros H blocks. induction blocks as [|r IH]; intros i E; [reflexivity|].
  cbn [Nat.mul] in E. rewrite Nat.add_assoc in E.
  cbn [nodeMax]. rewrite (IH (i + width p) E).
  rewrite (blockMax_prefix p n a b H (width p) i); [reflexivity|].
  eapply Nat.le_trans; [apply Nat.le_add_r | exact E].
Qed.

Record Batch := batch {
  last_end : nat;
  incomplete : nat -> nat
}.

(** Materialization at the last row may include future keys.  None represents
    the direct fine path, not a fabricated numeric bound. *)
Definition shared (p : Policy) (a : KV) (s : Batch) (i : nat) :=
  if i + span p <=? last_end s then nodeMax p a i (fan p)
  else incomplete s i.

Definition guarded (p : Policy) (a : KV) (s : Batch) (n i : nat) :=
  if i + span p <=? n then Some (shared p a s i) else None.

Lemma guarded_partial p a s n i :
  n < i + span p -> guarded p a s n i = None.
Proof.
  intros L. unfold guarded. rewrite (proj2 (Nat.leb_gt _ _) L). reflexivity.
Qed.

Lemma guarded_full p a s n i :
  n <= last_end s -> i + span p <= n ->
  guarded p a s n i = Some (nodeMax p a i (fan p)).
Proof.
  intros E F. unfold guarded, shared.
  rewrite (proj2 (Nat.leb_le _ _) F).
  rewrite (proj2 (Nat.leb_le _ _) (Nat.le_trans _ _ _ F E)). reflexivity.
Qed.

Theorem guarded_prefix p n a b s t :
  Agree n a b -> n <= last_end s -> n <= last_end t ->
  forall i, guarded p a s n i = guarded p b t n i.
Proof.
  intros H E F i. destruct (Nat.leb_spec0 (i + span p) n) as [L|L].
  - rewrite (guarded_full p a s n i E L), (guarded_full p b t n i F L).
    now rewrite (nodeMax_prefix p n a b H (fan p) i L).
  - apply Nat.nle_gt in L. now rewrite !guarded_partial by exact L.
Qed.

(** Direct scan.  Check visibility before touching a cell, including scale. *)
Fixpoint inspect (p : Policy) (a : KV) (n i len : nat) {struct len} : list nat :=
  match len with
  | 0 => []
  | S k =>
      if i <? n then
        if cutoff p <=? score p (a i)
        then i :: inspect p a n (S i) k
        else inspect p a n (S i) k
      else []
  end.

Lemma inspect_past p a n i len :
  n <= i -> inspect p a n i len = [].
Proof.
  intros L. destruct len; [reflexivity|].
  cbn [inspect]. now rewrite (proj2 (Nat.ltb_ge _ _) L).
Qed.

Lemma inspect_split p a n m k : forall i,
  inspect p a n i (m + k) =
  inspect p a n i m ++ inspect p a n (i + m) k.
Proof.
  induction m as [|m IH]; intros i.
  - now rewrite Nat.add_0_r.
  - rewrite Nat.add_succ_r. cbn [Nat.add inspect].
    destruct (Nat.ltb_spec0 i n) as [L|L].
    + rewrite (IH (S i)). destruct (cutoff p <=? score p (a i)); reflexivity.
    + symmetry. apply inspect_past. apply Nat.nlt_ge in L.
      eapply Nat.le_trans; [exact L|].
      eapply Nat.le_trans; [apply Nat.le_add_r|apply Nat.le_succ_diag_r].
Qed.

Lemma inspect_visible p a n len : forall i,
  Forall (fun j => j < n) (inspect p a n i len).
Proof.
  induction len as [|k IH]; intros i; [constructor|].
  cbn [inspect]. destruct (Nat.ltb_spec0 i n) as [L|L]; [|constructor].
  destruct (cutoff p <=? score p (a i)); [constructor; [exact L|]|]; apply IH.
Qed.

Lemma inspect_prefix p n a b :
  Agree n a b -> forall len i, inspect p a n i len = inspect p b n i len.
Proof.
  intros E len. induction len as [|k IH]; intros i; [reflexivity|].
  cbn [inspect]. destruct (Nat.ltb_spec0 i n) as [L|L]; [|reflexivity].
  now rewrite (E i L), (IH (S i)).
Qed.

(** Pruning must be justified, not postulated. *)
Lemma block_pruned p a n len : forall i,
  blockMax p a i len < cutoff p -> inspect p a n i len = [].
Proof.
  induction len as [|k IH]; intros i M; [reflexivity|].
  cbn [blockMax] in M. cbn [inspect]. destruct (i <? n); [|reflexivity].
  assert (L : score p (a i) < cutoff p) by
    (eapply Nat.le_lt_trans; [apply Nat.le_max_l|exact M]).
  rewrite (proj2 (Nat.leb_gt _ _) L). apply IH.
  eapply Nat.le_lt_trans; [apply Nat.le_max_r|exact M].
Qed.

Lemma node_pruned p a n blocks : forall i,
  nodeMax p a i blocks < cutoff p -> inspect p a n i (blocks * width p) = [].
Proof.
  induction blocks as [|r IH]; intros i M; [reflexivity|].
  cbn [nodeMax] in M. cbn [Nat.mul]. rewrite inspect_split.
  rewrite block_pruned.
  - apply IH. eapply Nat.le_lt_trans; [apply Nat.le_max_r|exact M].
  - eapply Nat.le_lt_trans; [apply Nat.le_max_l|exact M].
Qed.

Definition visit (p : Policy) (a : KV) (s : Batch) (n i : nat) :=
  match guarded p a s n i with
  | Some upper => if upper <? cutoff p then [] else inspect p a n i (span p)
  | None => inspect p a n i (span p)
  end.

Theorem visit_exact p a s n i :
  n <= last_end s -> visit p a s n i = inspect p a n i (span p).
Proof.
  intros E. unfold visit. destruct (Nat.leb_spec0 (i + span p) n) as [L|L].
  - rewrite (guarded_full p a s n i E L).
    destruct (Nat.ltb_spec0 (nodeMax p a i (fan p)) (cutoff p)) as [M|M].
    + symmetry. now apply node_pruned.
    + reflexivity.
  - apply Nat.nle_gt in L. now rewrite guarded_partial by exact L.
Qed.

(** Visiting n nodes is a sufficient fuel bound for n cells.  Stop as soon
    as the start of a node is outside this row. *)
Fixpoint walk (p : Policy) (a : KV) (s : Batch) (n i fuel : nat) {struct fuel} :=
  match fuel with
  | 0 => []
  | S remaining =>
      if i <? n then
        visit p a s n i ++ walk p a s n (i + span p) remaining
      else []
  end.

Lemma walk_exact p a s n :
  n <= last_end s -> forall fuel i,
  walk p a s n i fuel = inspect p a n i (fuel * span p).
Proof.
  intros E fuel. induction fuel as [|fuel IH]; intros i; [reflexivity|].
  cbn [walk]. destruct (Nat.ltb_spec0 i n) as [L|L].
  - cbn [Nat.mul]. now rewrite inspect_split, (visit_exact p a s n i E), IH.
  - symmetry. apply inspect_past. now apply Nat.nlt_ge.
Qed.

Lemma row_coverage p n : n <= n * span p.
Proof.
  rewrite <- (Nat.mul_1_r n) at 1. apply Nat.mul_le_mono_l.
  unfold span, fan, width. cbn [Nat.mul Nat.add]. apply le_n_S, Nat.le_0_l.
Qed.

Definition select (p : Policy) (a : KV) (s : Batch) (n : nat) :=
  walk p a s n 0 n.

Theorem select_exact p a s n :
  n <= last_end s -> select p a s n = inspect p a n 0 n.
Proof.
  intros E. unfold select. rewrite walk_exact by exact E.
  replace (n * span p) with (n + (n * span p - n)).
  - rewrite inspect_split, inspect_past with (i := 0 + n) by apply Nat.le_refl.
    apply app_nil_r.
  - rewrite Nat.add_comm. now apply Nat.sub_add, row_coverage.
Qed.

Theorem select_visible p a s n :
  n <= last_end s -> Forall (fun j => j < n) (select p a s n).
Proof.
  intros E. rewrite select_exact by exact E. apply inspect_visible.
Qed.

Theorem select_prefix p n a b s t :
  Agree n a b -> n <= last_end s -> n <= last_end t ->
  select p a s n = select p b t n.
Proof.
  intros H E F. rewrite (select_exact p a s n E), (select_exact p b t n F).
  now apply inspect_prefix.
Qed.

(** An exact weighted numerator and denominator.  The key scale affects
    eligibility and weight.  The value is also read with its scale. *)
Fixpoint mass (p : Policy) (a : KV) (ids : list nat) : nat * nat :=
  match ids with
  | [] => (0, 0)
  | i :: rest =>
      let c := a i in
      let weight := score p c in
      let '(num, den) := mass p a rest in
      (weight * (value c * scale c) + num, weight + den)
  end.

Lemma mass_prefix p n a b ids :
  Agree n a b -> Forall (fun i => i < n) ids ->
  mass p a ids = mass p b ids.
Proof.
  intros E V. induction V as [|i rest L V IH]; [reflexivity|].
  cbn [mass]. now rewrite (E i L), IH.
Qed.

Definition row (p : Policy) (a : KV) (s : Batch) (n : nat) :=
  let ids := select p a s n in (ids, mass p a ids).

Theorem row_prefix p n a b s t :
  Agree n a b -> n <= last_end s -> n <= last_end t ->
  row p a s n = row p b t n.
Proof.
  intros H E F. unfold row.
  rewrite <- (select_prefix p n a b s t H E F).
  now rewrite (mass_prefix p n a b _ H (select_visible p a s n E)).
Qed.

(** A verifier produces a candidate cell for every absolute address.
    Publish exactly the accepted prefix, one cell per Peano successor. *)
Fixpoint commit (old candidates : KV) (base accepted : nat)
    {struct accepted} : KV :=
  match accepted with
  | 0 => old
  | S k => fun i =>
      if i =? base + k then candidates i else commit old candidates base k i
  end.

Lemma commit_outside old candidates base k : forall i,
  i < base \/ base + k <= i ->
  commit old candidates base k i = old i.
Proof.
  induction k as [|k IH]; intros i O; [reflexivity|].
  rewrite Nat.add_succ_r in O.
  cbn [commit]. destruct (Nat.eqb_spec i (base + k)) as [E|E].
  - subst i. exfalso. destruct O as [L|L].
    + exact (Nat.lt_irrefl base (Nat.le_lt_trans _ _ _ (Nat.le_add_r base k) L)).
    + exact (Nat.lt_irrefl (base + k) L).
  - apply IH. destruct O as [L|L]; [now left|].
    right. now apply Nat.lt_le_incl.
Qed.

Lemma commit_inside old candidates base k : forall i,
  base <= i -> i < base + k ->
  commit old candidates base k i = candidates i.
Proof.
  induction k as [|k IH]; intros i B E.
  - rewrite Nat.add_0_r in E. exfalso. exact (Nat.lt_irrefl base (Nat.le_lt_trans _ _ _ B E)).
  - rewrite Nat.add_succ_r in E. apply le_S_n in E.
    cbn [commit]. destruct (Nat.eqb_spec i (base + k)) as [L|L]; [reflexivity|].
    apply IH; [exact B|]. destruct (proj1 (Nat.lt_eq_cases i (base + k)) E) as [D|D].
    + exact D.
    + contradiction.
Qed.

Lemma commit_agree old old' a b base k :
  Agree base old old' ->
  (forall i, base <= i -> i < base + k -> a i = b i) ->
  Agree (base + k) (commit old a base k) (commit old' b base k).
Proof.
  intros H E i L. destruct (Nat.ltb_spec0 i base) as [B|B].
  - rewrite !commit_outside by now left. now apply H.
  - apply Nat.nlt_ge in B. rewrite !commit_inside by assumption. now apply E.
Qed.

(** A different query policy at each row is allowed.  A local projection
    sees only its position, selected addresses and exact two sums.  There
    is no assumption relating the projected cells of the two executions. *)
Definition Answer := (list nat * (nat * nat))%type.
Definition Project := nat -> Answer -> Cell.

Definition proposed (pol : nat -> Policy) (project : Project)
    (view : KV) (s : Batch) : KV :=
  fun i => project i (row (pol i) view s (S i)).

Definition publish (pol : nat -> Policy) (project : Project)
    (old view : KV) (s : Batch) (base k : nat) :=
  commit old (proposed pol project view s) base k.

Lemma restrict_prefix n m a b :
  m <= n -> Agree n a b -> Agree m a b.
Proof.
  intros L H i E. apply H. eapply Nat.lt_le_trans; eassumption.
Qed.

Lemma proposed_prefix pol project n a b s t :
  Agree n a b -> n <= last_end s -> n <= last_end t ->
  Agree n (proposed pol project a s) (proposed pol project b t).
Proof.
  intros H E F i L. unfold proposed. f_equal.
  apply row_prefix with (n := S i).
  - exact (restrict_prefix n (S i) a b L H).
  - exact (Nat.le_trans _ _ _ L E).
  - exact (Nat.le_trans _ _ _ L F).
Qed.

(** The two batches may have different lengths and arbitrary, unrelated
    incomplete summaries.  The old caches may also differ after [base].
    The result covers every next row that can legally read the new prefix. *)
Theorem committed_noninterference pol project old old' a b s t base k :
  Agree base old old' ->
  Agree (base + k) a b ->
  base + k <= last_end s -> base + k <= last_end t ->
  let x := publish pol project old a s base k in
  let y := publish pol project old' b t base k in
  (forall i, i < base \/ base + k <= i -> x i = old i /\ y i = old' i) /\
  Agree (base + k) x y /\
  (forall p m u v, m <= base + k -> m <= last_end u -> m <= last_end v ->
     row p x u m = row p y v m).
Proof.
  intros O H E F x y.
  assert (C : Agree (base + k) x y).
  { unfold x, y, publish. apply commit_agree; [exact O|].
    intros i _ L. exact (proposed_prefix pol project (base + k) a b s t H E F i L). }
  split.
  - intros i L. unfold x, y, publish. split; now apply commit_outside.
  - split; [exact C|]. intros p m u v L U V.
    exact (row_prefix p m x y u v (restrict_prefix _ _ x y L C) U V).
Qed.

(** With the same old state, even the uncommitted addresses are equal.
    This is pointwise equality; function extensionality is unnecessary. *)
Theorem rejected_tail_erased pol project old a b s t base k :
  Agree (base + k) a b ->
  base + k <= last_end s -> base + k <= last_end t ->
  forall i, publish pol project old a s base k i =
            publish pol project old b t base k i.
Proof.
  intros H E F i.
  assert (O : Agree base old old) by (intros j _; reflexivity).
  destruct (committed_noninterference pol project old old a b s t base k O H E F)
    as [outside [inside _]].
  destruct (Nat.ltb_spec0 i (base + k)) as [L|L].
  - exact (inside i L).
  - apply Nat.nlt_ge in L. destruct (outside i (or_intror L)) as [X Y].
    now rewrite X, Y.
Qed.

(** Concrete witnesses, with two one-cell blocks in one node.  Only
    address 0 is visible.  Changing just the scale at address 1 changes
    the unguarded maximum from 2 to 3. *)
Definition toyPolicy := policy 1 2 0 1.
Definition toyKV (future_scale : nat) : KV :=
  fun i => match i with
           | 0 => cell 2 3 1
           | S _ => cell 1 7 future_scale
           end.
Definition twoRows := batch 2 (fun _ => 0).
Definition oneRow := batch 1 (fun _ => 0).

(** Negative control 1: use a last-row maximum as this row's threshold.
    Even a mathematically exact maximum then leaks the future. *)
Definition unsafe_threshold (a : KV) :=
  let threshold := shared toyPolicy a twoRows 0 in
  inspect (policy 1 threshold 0 1) a 1 0 2.

Theorem unguarded_scale_counterexample :
  Agree 1 (toyKV 1) (toyKV 3) /\
  shared toyPolicy (toyKV 1) twoRows 0 = 2 /\
  shared toyPolicy (toyKV 3) twoRows 0 = 3 /\
  unsafe_threshold (toyKV 1) = [0] /\
  unsafe_threshold (toyKV 3) = [] /\
  row toyPolicy (toyKV 1) twoRows 1 = ([0], (6, 2)) /\
  row toyPolicy (toyKV 3) twoRows 1 = ([0], (6, 2)).
Proof.
  split.
  - intros [|i] L; [reflexivity|]. apply le_S_n in L. inversion L.
  - repeat split; reflexivity.
Qed.

(** Negative control 2: at the same fixed threshold a stale zero upper
    bound wrongly prunes a winner.  The shared slot becomes populated on
    the next row.  This models an unsafe read, not a CUDA rounding claim. *)
Definition unsafe_prune (s : Batch) :=
  if shared toyPolicy (toyKV 1) s 0 <? cutoff toyPolicy then []
  else inspect toyPolicy (toyKV 1) 1 0 2.

Theorem unguarded_slot_counterexample :
  unsafe_prune oneRow = [] /\ unsafe_prune twoRows = [0] /\
  guarded toyPolicy (toyKV 1) oneRow 1 0 = None /\
  guarded toyPolicy (toyKV 1) twoRows 1 0 = None /\
  select toyPolicy (toyKV 1) oneRow 1 = [0] /\
  select toyPolicy (toyKV 1) twoRows 1 = [0].
Proof. repeat split; reflexivity. Qed.

(** A visible scale is part of the hypothesis for a reason. *)
Theorem visible_scale_matters :
  row toyPolicy (fun _ => cell 1 3 1) oneRow 1 = ([], (0, 0)) /\
  row toyPolicy (fun _ => cell 1 3 2) oneRow 1 = ([0], (12, 2)).
Proof. split; reflexivity. Qed.

(** Data-dependent thresholds and exact rank refinement.  The reference
    order is descending scaled score, then ascending absolute address.
    Output IDs are enumerated in address order, not in rank order. *)
Definition before (p : Policy) (a : KV) (j i : nat) : bool :=
  let x := score p (a j) in
  let y := score p (a i) in
  if y <? x then true else if x =? y then j <? i else false.

Lemma tie_break p a j i :
  score p (a j) = score p (a i) -> before p a j i = (j <? i).
Proof.
  intros H. unfold before. now rewrite H, Nat.ltb_irrefl, Nat.eqb_refl.
Qed.

Fixpoint rank (p : Policy) (a : KV) (limit i : nat) {struct limit} :=
  match limit with
  | 0 => 0
  | S j => if before p a j i then S (rank p a j i) else rank p a j i
  end.

Lemma rank_prefix p n a b :
  Agree n a b -> forall i, i < n -> forall limit, limit <= n ->
  rank p a limit i = rank p b limit i.
Proof.
  intros H i E limit. induction limit as [|j IH]; intros L; [reflexivity|].
  cbn [rank]. unfold before.
  rewrite (H i E), (H j L), IH; [reflexivity|]. now apply Nat.lt_le_incl.
Qed.

(** Seed the minimum above every visible score.  At K = 0 no candidate
    survives.  Otherwise take the minimum score among ranks below K. *)
Fixpoint boundary (p : Policy) (a : KV) (n k limit : nat) {struct limit} :=
  match limit with
  | 0 => S (blockMax p a 0 n)
  | S j =>
      let prev := boundary p a n k j in
      if rank p a n j <? k then Nat.min (score p (a j)) prev else prev
  end.

Lemma boundary_prefix p n k a b :
  Agree n a b -> forall limit, limit <= n ->
  boundary p a n k limit = boundary p b n k limit.
Proof.
  intros H limit. induction limit as [|j IH]; intros L; cbn [boundary].
  - now rewrite (blockMax_prefix p n a b H n 0 (Nat.le_refl n)).
  - rewrite (rank_prefix p n a b H j L n (Nat.le_refl n)), (H j L).
    now rewrite (IH (Nat.lt_le_incl j n L)).
Qed.

Lemma boundary_keeps p a n k i :
  rank p a n i < k -> forall limit, i < limit ->
  boundary p a n k limit <= score p (a i).
Proof.
  intros R limit. induction limit as [|j IH]; intros E; [inversion E|].
  apply le_S_n in E. cbn [boundary].
  destruct (proj1 (Nat.lt_eq_cases i j) E) as [L|L].
  - destruct (rank p a n j <? k); [|exact (IH L)].
    eapply Nat.le_trans; [apply Nat.le_min_r|exact (IH L)].
  - subst j. rewrite (proj2 (Nat.ltb_lt _ _) R). apply Nat.le_min_l.
Qed.

Definition tuned (p : Policy) (a : KV) (n k : nat) :=
  policy (query p) (boundary p a n k n)
         (block_width_minus_one p) (blocks_per_node_minus_one p).

Definition topIDs (p : Policy) (a : KV) (s : Batch) (n k : nat) :=
  filter (fun i => rank p a n i <? k) (select (tuned p a n k) a s n).

Definition topRow (p : Policy) (a : KV) (s : Batch) (n k : nat) : Answer :=
  let ids := topIDs p a s n k in (ids, mass p a ids).

(** Refinement is exact even when several visible cells tie at the boundary. *)
Lemma refine_scan p a n k len :
  forall i, i + len <= n ->
  filter (fun j => rank p a n j <? k) (inspect (tuned p a n k) a n i len) =
  filter (fun j => rank p a n j <? k) (seq i len).
Proof.
  induction len as [|len IH]; intros i E; [reflexivity|].
  rewrite Nat.add_succ_r in E.
  assert (L : i < n) by
    (eapply Nat.le_trans; [apply le_n_S, Nat.le_add_r|exact E]).
  cbn [inspect seq]. rewrite (proj2 (Nat.ltb_lt _ _) L).
  destruct (Nat.leb_spec0 (cutoff (tuned p a n k))
                          (score (tuned p a n k) (a i))) as [T|T].
  - cbn [filter]. now rewrite (IH (S i) E).
  - assert (R : (rank p a n i <? k) = false).
    { apply Nat.ltb_ge. apply Nat.nlt_ge. intros better.
      apply T. exact (boundary_keeps p a n k i better n L). }
    cbn [filter]. rewrite R. exact (IH (S i) E).
Qed.

Theorem topIDs_exact p n k a s :
  n <= last_end s ->
  topIDs p a s n k = filter (fun i => rank p a n i <? k) (seq 0 n).
Proof.
  intros E. unfold topIDs. rewrite select_exact by exact E.
  apply refine_scan. apply Nat.le_refl.
Qed.

Theorem topIDs_member p n k a s i :
  n <= last_end s ->
  (In i (topIDs p a s n k) <-> i < n /\ rank p a n i < k).
Proof.
  intros E. rewrite topIDs_exact by exact E.
  rewrite filter_In, in_seq, Nat.ltb_lt. cbn [Nat.add].
  split.
  - intros [[_ L] R]. now split.
  - intros [L R]. split; [split; [apply Nat.le_0_l|exact L]|exact R].
Qed.

Lemma topIDs_prefix p n k a b s t :
  Agree n a b -> n <= last_end s -> n <= last_end t ->
  topIDs p a s n k = topIDs p b t n k.
Proof.
  intros H E F. rewrite (topIDs_exact p n k a s E), (topIDs_exact p n k b t F).
  apply filter_ext_in. intros i I. apply in_seq in I. destruct I as [_ L].
  now rewrite (rank_prefix p n a b H i L n (Nat.le_refl n)).
Qed.

Theorem topRow_prefix p n k a b s t :
  Agree n a b -> n <= last_end s -> n <= last_end t ->
  topRow p a s n k = topRow p b t n k.
Proof.
  intros H E F. unfold topRow. rewrite <- (topIDs_prefix p n k a b s t H E F).
  f_equal. apply (mass_prefix p n a b _ H).
  apply Forall_forall. intros i I.
  exact (proj1 (proj1 (topIDs_member p n k a s i E) I)).
Qed.

Theorem ranked_control_and_output p n k a b s t :
  Agree n a b -> n <= last_end s -> n <= last_end t ->
  tuned p a n k = tuned p b n k /\
  (forall i, guarded (tuned p a n k) a s n i = guarded (tuned p b n k) b t n i) /\
  topRow p a s n k = topRow p b t n k.
Proof.
  intros H E F.
  assert (C : tuned p a n k = tuned p b n k).
  { unfold tuned. now rewrite (boundary_prefix p n k a b H n (Nat.le_refl n)). }
  split; [exact C|]. split.
  - rewrite C. now apply guarded_prefix.
  - now apply topRow_prefix.
Qed.

(** Compose two input-dependent selections through a prefix publication.
    Queries, requested K and projections may vary with absolute row index.
    Every candidate row computes its own ranks from its own visible prefix. *)
Definition rankedCells (pol : nat -> Policy) (quota : nat -> nat)
    (project : Project) (view : KV) (s : Batch) : KV :=
  fun i => project i (topRow (pol i) view s (S i) (quota i)).

Theorem ranked_commit_cone pol quota project old old' a b s t base accepted :
  Agree base old old' ->
  Agree (base + accepted) a b ->
  base + accepted <= last_end s -> base + accepted <= last_end t ->
  let x := commit old (rankedCells pol quota project a s) base accepted in
  let y := commit old' (rankedCells pol quota project b t) base accepted in
  Agree (base + accepted) x y /\
  (forall p n k u v, n <= base + accepted ->
     n <= last_end u -> n <= last_end v ->
     tuned p x n k = tuned p y n k /\
     (forall i, guarded (tuned p x n k) x u n i = guarded (tuned p y n k) y v n i) /\
     topRow p x u n k = topRow p y v n k).
Proof.
  intros O H E F x y.
  assert (C : Agree (base + accepted) x y).
  { unfold x, y. apply commit_agree; [exact O|].
    intros i _ L. unfold rankedCells. f_equal.
    apply topRow_prefix.
    - exact (restrict_prefix _ (S i) a b L H).
    - exact (Nat.le_trans _ _ _ L E).
    - exact (Nat.le_trans _ _ _ L F). }
  split; [exact C|]. intros p n k u v L U V.
  exact (ranked_control_and_output p n k x y u v (restrict_prefix _ _ x y L C) U V).
Qed.

(** Visible scores [2;6;6], followed by a hidden score of 99.
    The threshold alone would retain both tied candidates. *)
Definition tied (future : nat) : KV :=
  fun i => match i with
           | 0 => cell 2 1 1
           | 1 => cell 3 5 2
           | 2 => cell 6 7 1
           | _ => cell future 9 1
           end.
Definition threeRows := batch 3 (fun _ => 0).
Definition fourRows := batch 4 (fun _ => 0).

Theorem tied_top_one :
  boundary toyPolicy (tied 99) 3 1 3 = 6 /\
  rank toyPolicy (tied 99) 3 0 = 2 /\
  rank toyPolicy (tied 99) 3 1 = 0 /\
  rank toyPolicy (tied 99) 3 2 = 1 /\
  select (tuned toyPolicy (tied 99) 3 1) (tied 99) fourRows 3 = [1; 2] /\
  topRow toyPolicy (tied 99) fourRows 3 1 = ([1], (60, 6)) /\
  topRow toyPolicy (tied 0) threeRows 3 1 = ([1], (60, 6)) /\
  topRow toyPolicy (tied 99) fourRows 3 0 = ([], (0, 0)) /\
  topIDs toyPolicy (tied 99) fourRows 3 2 = [1; 2] /\
  topIDs toyPolicy (tied 99) fourRows 3 4 = [0; 1; 2].
Proof. repeat split; reflexivity. Qed.

End PhotonKVNoninterference.

Print Assumptions PhotonKVNoninterference.blockMax_prefix.
Print Assumptions PhotonKVNoninterference.nodeMax_prefix.
Print Assumptions PhotonKVNoninterference.guarded_partial.
Print Assumptions PhotonKVNoninterference.guarded_full.
Print Assumptions PhotonKVNoninterference.guarded_prefix.
Print Assumptions PhotonKVNoninterference.inspect_past.
Print Assumptions PhotonKVNoninterference.inspect_split.
Print Assumptions PhotonKVNoninterference.inspect_visible.
Print Assumptions PhotonKVNoninterference.inspect_prefix.
Print Assumptions PhotonKVNoninterference.block_pruned.
Print Assumptions PhotonKVNoninterference.node_pruned.
Print Assumptions PhotonKVNoninterference.visit_exact.
Print Assumptions PhotonKVNoninterference.walk_exact.
Print Assumptions PhotonKVNoninterference.row_coverage.
Print Assumptions PhotonKVNoninterference.select_exact.
Print Assumptions PhotonKVNoninterference.select_visible.
Print Assumptions PhotonKVNoninterference.select_prefix.
Print Assumptions PhotonKVNoninterference.mass_prefix.
Print Assumptions PhotonKVNoninterference.row_prefix.
Print Assumptions PhotonKVNoninterference.commit_outside.
Print Assumptions PhotonKVNoninterference.commit_inside.
Print Assumptions PhotonKVNoninterference.commit_agree.
Print Assumptions PhotonKVNoninterference.restrict_prefix.
Print Assumptions PhotonKVNoninterference.proposed_prefix.
Print Assumptions PhotonKVNoninterference.committed_noninterference.
Print Assumptions PhotonKVNoninterference.rejected_tail_erased.
Print Assumptions PhotonKVNoninterference.unguarded_scale_counterexample.
Print Assumptions PhotonKVNoninterference.unguarded_slot_counterexample.
Print Assumptions PhotonKVNoninterference.visible_scale_matters.
Print Assumptions PhotonKVNoninterference.tie_break.
Print Assumptions PhotonKVNoninterference.rank_prefix.
Print Assumptions PhotonKVNoninterference.boundary_prefix.
Print Assumptions PhotonKVNoninterference.boundary_keeps.
Print Assumptions PhotonKVNoninterference.refine_scan.
Print Assumptions PhotonKVNoninterference.topIDs_exact.
Print Assumptions PhotonKVNoninterference.topIDs_member.
Print Assumptions PhotonKVNoninterference.topIDs_prefix.
Print Assumptions PhotonKVNoninterference.topRow_prefix.
Print Assumptions PhotonKVNoninterference.ranked_control_and_output.
Print Assumptions PhotonKVNoninterference.ranked_commit_cone.
Print Assumptions PhotonKVNoninterference.tied_top_one.

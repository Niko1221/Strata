---- MODULE Dsv41VmmSmoothSlots ----
EXTENDS Naturals, Integers, Sequences, FiniteSets

CONSTANTS
    Slots,                 \* Concurrent slot set, e.g. {1, 2, 3}
    SLABS_POOL,            \* Physical VMM KV slab pool (scaled from DS4_VMM_KV_MB=1400)
    SHARED_SLABS,          \* Shared CoW prefix slabs (1)
    SHORT_SLABS,           \* Private slabs for 52K burst conversation (2)
    MAX_SLABS,             \* Private slabs for 524K max-context conversation (6)
    SHORT_PIECES,          \* Prefill pieces for 52K prompt (piece=4096 scale -> 1)
    MAX_PIECES,            \* Prefill pieces for 524K prompt (big_piece=16384 scale -> 3)
    DECODE_LEN,            \* Decode tokens per turn (3 > MAX_DECODE_ROUNDS to exercise preemption)
    MAX_DECODE_ROUNDS,     \* DS4_PREEMPT_SCHED decode_rounds=2
    MAX_WAIT_TICKS,        \* DS4_PREEMPT_SCHED max_wait=4000ms aging threshold (3 ticks)
    MAX_WAIT_BOUND,        \* Hard upper bound on wait ticks for any admitted reader (6 ticks)
    STARVED_POOL_MUTANT,   \* TRUE: under-provisioned pool without eviction/upfront admission bound
    PREFILL_STARVE_MUTANT  \* TRUE: unbounded decode rounds starving prefill

VARIABLES
    slot_state,     \* [Slots -> {"FREE", "IDLE_CACHED", "WAITING_ADMIT", "READING", "DECODING"}]
    slot_kind,      \* [Slots -> {"NONE", "K52", "K524"}]
    priv_slabs,     \* [Slots -> 0..MAX_SLABS]
    has_cow,        \* [Slots -> BOOLEAN]
    rem_pieces,     \* [Slots -> 0..MAX_PIECES]
    rem_decode,     \* [Slots -> 0..DECODE_LEN]
    wait_ticks,     \* [Slots -> 0..(MAX_WAIT_BOUND + 2)]
    lru_order,      \* Seq(Slots) of IDLE_CACHED slots, LRU at head, MRU at tail
    free_slabs,     \* Physical free slabs remaining in DS4_VMM_KV pool
    decode_streak   \* Consecutive decode rounds since last prefill piece

vars == <<slot_state, slot_kind, priv_slabs, has_cow, rem_pieces,
          rem_decode, wait_ticks, lru_order, free_slabs, decode_streak>>

\* Recursive sum of private slabs across a finite set of slots
RECURSIVE SumPriv(_)
SumPriv(S) ==
    IF S = {} THEN 0
    ELSE LET x == CHOOSE y \in S : TRUE
         IN priv_slabs[x] + SumPriv(S \ {x})

CowRefCnt == Cardinality({s \in Slots : has_cow[s]})
CowPhysical == IF CowRefCnt > 0 THEN SHARED_SLABS ELSE 0
TotalPriv == SumPriv(Slots)

NeedPriv(kind) == IF kind = "K524" THEN MAX_SLABS ELSE SHORT_SLABS
NeedTotal(s) ==
    (NeedPriv(slot_kind[s]) - priv_slabs[s]) +
    (IF ~has_cow[s] /\ CowRefCnt = 0 THEN SHARED_SLABS ELSE 0)

AnyReader == \E r \in Slots : slot_state[r] = "READING"
AnyDecoder == \E d \in Slots : slot_state[d] = "DECODING"
AnyWaiting == \E w \in Slots : slot_state[w] = "WAITING_ADMIT"

RECURSIVE RemoveSlot(_, _)
RemoveSlot(seq, target) ==
    IF seq = << >> THEN << >>
    ELSE IF Head(seq) = target THEN RemoveSlot(Tail(seq), target)
    ELSE << Head(seq) >> \o RemoveSlot(Tail(seq), target)

\* DS4_PREEMPT_SCHED reader ordering (`reader_before` in ds4_main.cpp):
\* 1) Aged readers (wait_ticks >= MAX_WAIT_TICKS) outrank non-aged (oldest wait_ticks, lowest id)
\* 2) Shorter remaining pieces (52K) outrank big prefill (524K) (highest wait_ticks, lowest id)
IsAged(s) == wait_ticks[s] >= MAX_WAIT_TICKS

ReaderHigherPrio(a, b) ==
    IF IsAged(a) # IsAged(b) THEN IsAged(a)
    ELSE IF IsAged(a) /\ IsAged(b) THEN
        (wait_ticks[a] > wait_ticks[b]) \/ (wait_ticks[a] = wait_ticks[b] /\ a < b)
    ELSE IF rem_pieces[a] # rem_pieces[b] THEN
        rem_pieces[a] < rem_pieces[b]
    ELSE
        (wait_ticks[a] > wait_ticks[b]) \/ (wait_ticks[a] = wait_ticks[b] /\ a < b)

BestReader(s) ==
    /\ slot_state[s] = "READING"
    /\ \A other \in Slots :
           (other # s /\ slot_state[other] = "READING") => ReaderHigherPrio(s, other)

\* Pass 1: oldest LRU idle slot with priv_slabs > 0; Pass 2: oldest LRU idle with reclaimable CoW
HasPrivIdle == \E i \in 1..Len(lru_order) : priv_slabs[lru_order[i]] > 0
FirstPrivIdleIdx == CHOOSE i \in 1..Len(lru_order) :
    priv_slabs[lru_order[i]] > 0 /\ \A j \in 1..(i - 1) : priv_slabs[lru_order[j]] = 0

CanReclaimSharedIdle(s) ==
    has_cow[s] /\ \A a \in Slots : (slot_state[a] \in {"READING", "DECODING"}) => ~has_cow[a]

HasSharedIdle == \E i \in 1..Len(lru_order) : CanReclaimSharedIdle(lru_order[i])
FirstSharedIdleIdx == CHOOSE i \in 1..Len(lru_order) :
    CanReclaimSharedIdle(lru_order[i]) /\ \A j \in 1..(i - 1) : ~CanReclaimSharedIdle(lru_order[j])

Init ==
    /\ slot_state = [s \in Slots |-> "FREE"]
    /\ slot_kind = [s \in Slots |-> "NONE"]
    /\ priv_slabs = [s \in Slots |-> 0]
    /\ has_cow = [s \in Slots |-> FALSE]
    /\ rem_pieces = [s \in Slots |-> 0]
    /\ rem_decode = [s \in Slots |-> 0]
    /\ wait_ticks = [s \in Slots |-> 0]
    /\ lru_order = << >>
    /\ free_slabs = SLABS_POOL
    /\ decode_streak = 0

\* Action 1: New cold request arrives on a FREE slot (either 52K burst or 524K max-context).
ArriveCold(s, kind) ==
    /\ slot_state[s] = "FREE"
    /\ kind \in {"K52", "K524"}
    /\ slot_state' = [slot_state EXCEPT ![s] = "WAITING_ADMIT"]
    /\ slot_kind' = [slot_kind EXCEPT ![s] = kind]
    /\ UNCHANGED <<priv_slabs, has_cow, rem_pieces, rem_decode, wait_ticks, lru_order, free_slabs, decode_streak>>

\* Action 2: Warm multi-turn continuation on an IDLE_CACHED slot (reuses existing CoW + private slabs!).
ArriveWarmTurn(s) ==
    /\ slot_state[s] = "IDLE_CACHED"
    /\ slot_state' = [slot_state EXCEPT ![s] = "READING"]
    /\ rem_pieces' = [rem_pieces EXCEPT ![s] = 1]
    /\ wait_ticks' = [wait_ticks EXCEPT ![s] = 0]
    /\ lru_order' = RemoveSlot(lru_order, s)
    /\ UNCHANGED <<slot_kind, priv_slabs, has_cow, rem_decode, free_slabs, decode_streak>>

\* Action 3: LRU idle-slot eviction when a waiting request needs more slabs than free_slabs.
EvictLruIdle ==
    /\ ~STARVED_POOL_MUTANT
    /\ AnyWaiting
    /\ \E w \in Slots : slot_state[w] = "WAITING_ADMIT" /\ free_slabs < NeedTotal(w)
    /\ Len(lru_order) > 0
    /\ (HasPrivIdle \/ HasSharedIdle)
    /\ LET idx == IF HasPrivIdle THEN FirstPrivIdleIdx ELSE FirstSharedIdleIdx
           v == lru_order[idx]
           freed_cow == IF has_cow[v] /\ CowRefCnt = 1 THEN SHARED_SLABS ELSE 0
       IN /\ slot_state' = [slot_state EXCEPT ![v] = "FREE"]
          /\ slot_kind' = [slot_kind EXCEPT ![v] = "NONE"]
          /\ priv_slabs' = [priv_slabs EXCEPT ![v] = 0]
          /\ has_cow' = [has_cow EXCEPT ![v] = FALSE]
          /\ lru_order' = RemoveSlot(lru_order, v)
          /\ free_slabs' = free_slabs + priv_slabs[v] + freed_cow
          /\ UNCHANGED <<rem_pieces, rem_decode, wait_ticks, decode_streak>>

\* Action 4a (Clean): Upfront all-or-nothing DS4_VMM_KV admission check (vmm_can_admit).
AdmitClean(s) ==
    /\ ~STARVED_POOL_MUTANT
    /\ slot_state[s] = "WAITING_ADMIT"
    /\ LET need == NeedTotal(s)
       IN /\ free_slabs >= need
          /\ free_slabs' = free_slabs - need
          /\ priv_slabs' = [priv_slabs EXCEPT ![s] = NeedPriv(slot_kind[s])]
          /\ has_cow' = [has_cow EXCEPT ![s] = TRUE]
          /\ slot_state' = [slot_state EXCEPT ![s] = "READING"]
          /\ rem_pieces' = [rem_pieces EXCEPT ![s] = IF slot_kind[s] = "K524" THEN MAX_PIECES ELSE SHORT_PIECES]
          /\ wait_ticks' = [wait_ticks EXCEPT ![s] = 0]
          /\ UNCHANGED <<slot_kind, rem_decode, lru_order, decode_streak>>

\* Action 4b (Broken Mutant only): Incremental hold-and-wait slab grab without admission bound/eviction.
MutantPartialGrabSlab(s) ==
    /\ STARVED_POOL_MUTANT
    /\ slot_state[s] = "WAITING_ADMIT"
    /\ free_slabs >= 1
    /\ IF priv_slabs[s] + 1 < NeedPriv(slot_kind[s]) THEN
           /\ priv_slabs' = [priv_slabs EXCEPT ![s] = @ + 1]
           /\ free_slabs' = free_slabs - 1
           /\ UNCHANGED <<slot_state, slot_kind, has_cow, rem_pieces, rem_decode, wait_ticks, lru_order, decode_streak>>
       ELSE
           LET cow_cost == IF ~has_cow[s] /\ CowRefCnt = 0 THEN SHARED_SLABS ELSE 0
           IN /\ free_slabs >= 1 + cow_cost
              /\ priv_slabs' = [priv_slabs EXCEPT ![s] = @ + 1]
              /\ has_cow' = [has_cow EXCEPT ![s] = TRUE]
              /\ free_slabs' = free_slabs - (1 + cow_cost)
              /\ slot_state' = [slot_state EXCEPT ![s] = "READING"]
              /\ rem_pieces' = [rem_pieces EXCEPT ![s] = IF slot_kind[s] = "K524" THEN MAX_PIECES ELSE SHORT_PIECES]
              /\ wait_ticks' = [wait_ticks EXCEPT ![s] = 0]
              /\ UNCHANGED <<slot_kind, rem_decode, lru_order, decode_streak>>

\* Action 5: Run one DS4_PREEMPT_SCHED prefill piece for the highest-priority reader.
SchedPrefillPiece(s) ==
    /\ BestReader(s)
    /\ LET finished == (rem_pieces[s] = 1)
       IN /\ rem_pieces' = [rem_pieces EXCEPT ![s] = @ - 1]
          /\ slot_state' = [slot_state EXCEPT ![s] = IF finished THEN "DECODING" ELSE "READING"]
          /\ rem_decode' = [rem_decode EXCEPT ![s] = IF finished THEN DECODE_LEN ELSE @]
          /\ decode_streak' = 0
          /\ wait_ticks' = [r \in Slots |->
                 IF r = s THEN 0
                 ELSE IF slot_state[r] = "READING" THEN
                     IF wait_ticks[r] < MAX_WAIT_BOUND + 1 THEN wait_ticks[r] + 1 ELSE wait_ticks[r]
                 ELSE wait_ticks[r]]
          /\ UNCHANGED <<slot_kind, priv_slabs, has_cow, lru_order, free_slabs>>

\* Action 6: Run one decode round across all DECODING slots.
\* Clean DS4_PREEMPT_SCHED caps consecutive decode rounds at MAX_DECODE_ROUNDS (2) and yields to aged readers.
SchedDecodeRound ==
    /\ AnyDecoder
    /\ IF ~PREFILL_STARVE_MUTANT /\ AnyReader THEN
           /\ decode_streak < MAX_DECODE_ROUNDS
           /\ \A r \in Slots : slot_state[r] = "READING" => ~IsAged(r)
       ELSE TRUE
    /\ LET finishing == {d \in Slots : slot_state[d] = "DECODING" /\ rem_decode[d] = 1}
           \* Deterministically append finished slots in slot-id order to lru_order
           RECURSIVE AppendFin(_, _)
           AppendFin(seq, S) ==
               IF S = {} THEN seq
               ELSE LET m == CHOOSE x \in S : \A y \in S : x <= y
                    IN AppendFin(Append(seq, m), S \ {m})
       IN /\ rem_decode' = [s \in Slots |-> IF slot_state[s] = "DECODING" THEN rem_decode[s] - 1 ELSE rem_decode[s]]
          /\ slot_state' = [s \in Slots |-> IF s \in finishing THEN "IDLE_CACHED" ELSE slot_state[s]]
          /\ lru_order' = AppendFin(lru_order, finishing)
          /\ decode_streak' = IF AnyReader THEN
                                  (IF decode_streak < MAX_DECODE_ROUNDS + 2 THEN decode_streak + 1 ELSE decode_streak)
                              ELSE 0
          /\ wait_ticks' = [r \in Slots |->
                 IF slot_state[r] = "READING" THEN
                     IF wait_ticks[r] < MAX_WAIT_BOUND + 1 THEN wait_ticks[r] + 1 ELSE wait_ticks[r]
                 ELSE wait_ticks[r]]
          /\ UNCHANGED <<slot_kind, priv_slabs, has_cow, rem_pieces, free_slabs>>

\* Action 7: Idle cached slot closes cleanly (disconnect / TTL expiry), releasing its slabs.
CloseIdle(s) ==
    /\ slot_state[s] = "IDLE_CACHED"
    /\ LET freed_cow == IF has_cow[s] /\ CowRefCnt = 1 THEN SHARED_SLABS ELSE 0
       IN /\ slot_state' = [slot_state EXCEPT ![s] = "FREE"]
          /\ slot_kind' = [slot_kind EXCEPT ![s] = "NONE"]
          /\ priv_slabs' = [priv_slabs EXCEPT ![s] = 0]
          /\ has_cow' = [has_cow EXCEPT ![s] = FALSE]
          /\ lru_order' = RemoveSlot(lru_order, s)
          /\ free_slabs' = free_slabs + priv_slabs[s] + freed_cow
          /\ UNCHANGED <<rem_pieces, rem_decode, wait_ticks, decode_streak>>

SchedStep ==
    \/ SchedDecodeRound
    \/ \E s \in Slots : SchedPrefillPiece(s)

AdmitOrEvictStep ==
    \/ EvictLruIdle
    \/ \E s \in Slots : AdmitClean(s)
    \/ \E s \in Slots : MutantPartialGrabSlab(s)

Next ==
    \/ \E s \in Slots, k \in {"K52", "K524"} : ArriveCold(s, k)
    \/ \E s \in Slots : ArriveWarmTurn(s)
    \/ EvictLruIdle
    \/ \E s \in Slots : AdmitClean(s)
    \/ \E s \in Slots : MutantPartialGrabSlab(s)
    \/ \E s \in Slots : SchedPrefillPiece(s)
    \/ SchedDecodeRound
    \/ \E s \in Slots : CloseIdle(s)

Spec ==
    /\ Init
    /\ [][Next]_vars
    /\ WF_vars(SchedStep)
    /\ WF_vars(AdmitOrEvictStep)

\* ======================== INVARIANTS ========================

NoSlabOverAllocation ==
    /\ free_slabs >= 0
    /\ TotalPriv + CowPhysical <= SLABS_POOL

NoSlabLeak ==
    /\ free_slabs + TotalPriv + CowPhysical = SLABS_POOL
    /\ (\A s \in Slots : slot_state[s] = "FREE") => (free_slabs = SLABS_POOL /\ CowRefCnt = 0)

\* Every non-idle state must keep at least one productive scheduler/admission/eviction action enabled
\* (explicit companion to TLC's global deadlock check).
NoDeadlock ==
    (AnyWaiting \/ AnyReader \/ AnyDecoder) =>
        (AnyReader \/ AnyDecoder \/
         (\E w \in Slots : slot_state[w] = "WAITING_ADMIT" /\
              ((~STARVED_POOL_MUTANT /\ free_slabs >= NeedTotal(w)) \/
               (STARVED_POOL_MUTANT /\ free_slabs >= 1))) \/
         (~STARVED_POOL_MUTANT /\ Len(lru_order) > 0 /\ (HasPrivIdle \/ HasSharedIdle)))

BoundedPrefillProgressSafety ==
    /\ (AnyReader => decode_streak <= MAX_DECODE_ROUNDS)
    /\ \A s \in Slots : (slot_state[s] = "READING") => (wait_ticks[s] <= MAX_WAIT_BOUND)

\* Temporal liveness: every admitted reader finishes prefill in bounded rounds (no starvation).
BoundedPrefillProgress ==
    \A s \in Slots : (slot_state[s] = "READING") ~> (slot_state[s] # "READING")

====

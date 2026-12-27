---- MODULE LockFreeTokenizerPromptCache ----
EXTENDS Naturals, Sequences, FiniteSets

CONSTANTS
    Threads,        \* Set of concurrent worker thread IDs, e.g. {1, 2}
    Convs,          \* Set of active conversation IDs, e.g. {1, 2, 3, 4, 5}
    MaxTurn,        \* Max turns per conversation (>= 2)
    Keep,           \* PromptEncoder keep capacity (clean: >= 2*Cardinality(Convs); mutant_keep4: 4)
    MutateInPlace   \* Clean: FALSE (atomic list replacement); mutant_inplace: TRUE

VARIABLES
    entries,              \* Current immutable sequence of cache entries
    phase,                \* [Threads -> {"Idle", "Scanning", "Encoding", "Done"}]
    req_conv,             \* [Threads -> Convs]
    req_turn,             \* [Threads -> 1..MaxTurn]
    req_plain,            \* [Threads -> {0, 1}]  (0=normal, 1=plain span covers boundary 1)
    req_store,            \* [Threads -> BOOLEAN] (FALSE = token-count only)
    snap,                 \* [Threads -> Seq(Entry)] snapshot read by thread
    snap_live_ref,        \* [Threads -> BOOLEAN] TRUE while Scanning holds live ref to entries
    matched_entry,        \* [Threads -> Entry \cup {"NONE"}]
    result,               \* [Threads -> Seq(Token)]
    conv_stored,          \* [Convs -> BOOLEAN] conversation has stored and not been forgotten
    conv_turn,            \* [Convs -> 0..MaxTurn]
    reads_done,           \* 0..2: bounds store=False token-count probes while testing all interleavings
    forgot_done,          \* BOOLEAN: tracks that ForgetConv exercised (bounds churn)
    data_race             \* BOOLEAN: TRUE if live entries mutated in-place while a reader scans it

vars == <<entries, phase, req_conv, req_turn, req_plain, req_store,
          snap, snap_live_ref, matched_entry, result, conv_stored, conv_turn, reads_done, forgot_done, data_race>>

\* Pure mathematical reference tokenizer (immutable BPE + special-token & plain-span semantics).
\* Segment 1 depends on plain-span mode p; Segment 2 is appended on turn 2.
RefEncode(c, t, p) ==
    IF t = 1 THEN << [conv |-> c, seg |-> 1, plain |-> p] >>
    ELSE << [conv |-> c, seg |-> 1, plain |-> p], [conv |-> c, seg |-> 2, plain |-> 0] >>

\* Lock-free BPE tail encoder starting after boundary `cut_turn` (0 = cold encode).
EncodeTail(c, cut_turn, t, p) ==
    IF cut_turn = 0 THEN RefEncode(c, t, p)
    ELSE IF cut_turn = t THEN << >>
    ELSE << [conv |-> c, seg |-> 2, plain |-> 0] >>

\* Valid prefix match under PromptEncoder's exact special-token boundary + plain_agree_until rule:
\* Plain spans must agree below the cut boundary (e.plain = p), same conversation, e.turn <= t.
IsValidPrefixMatch(e, c, t, p) ==
    e.conv = c /\ e.plain = p /\ e.turn <= t

NoEntry == [conv |-> 0, turn |-> 0, plain |-> 0, ids |-> << >>]

\* Select best matching entry (largest cut boundary e.turn) from snapshot `s`.
RECURSIVE BestMatchRec(_, _, _, _, _)
BestMatchRec(s, idx, c, t, p) ==
    IF idx > Len(s) THEN NoEntry
    ELSE
        LET cur == s[idx]
            rest == BestMatchRec(s, idx + 1, c, t, p)
        IN IF IsValidPrefixMatch(cur, c, t, p) THEN
               IF rest = NoEntry \/ cur.turn >= rest.turn THEN cur ELSE rest
           ELSE rest

BestMatch(s, c, t, p) == BestMatchRec(s, 1, c, t, p)

\* Filter out exact entry `old` from sequence `s` (models `[e for e in self.entries if e is not old]`).
RECURSIVE RemoveEntry(_, _)
RemoveEntry(s, old) ==
    IF s = << >> THEN << >>
    ELSE IF Head(s) = old THEN RemoveEntry(Tail(s), old)
    ELSE << Head(s) >> \o RemoveEntry(Tail(s), old)

\* Filter out entries matching given `ids` (models `forget(ids)`).
RECURSIVE RemoveByIds(_, _)
RemoveByIds(s, target_ids) ==
    IF s = << >> THEN << >>
    ELSE IF Head(s).ids = target_ids THEN RemoveByIds(Tail(s), target_ids)
    ELSE << Head(s) >> \o RemoveByIds(Tail(s), target_ids)

Truncate(s, k) ==
    IF Len(s) <= k THEN s ELSE SubSeq(s, 1, k)

Init ==
    /\ entries = << >>
    /\ phase = [t \in Threads |-> "Idle"]
    /\ req_conv = [t \in Threads |-> 1]
    /\ req_turn = [t \in Threads |-> 1]
    /\ req_plain = [t \in Threads |-> 0]
    /\ req_store = [t \in Threads |-> TRUE]
    /\ snap = [t \in Threads |-> << >>]
    /\ snap_live_ref = [t \in Threads |-> FALSE]
    /\ matched_entry = [t \in Threads |-> NoEntry]
    /\ result = [t \in Threads |-> << >>]
    /\ conv_stored = [c \in Convs |-> FALSE]
    /\ conv_turn = [c \in Convs |-> 0]
    /\ reads_done = 0
    /\ forgot_done = FALSE
    /\ data_race = FALSE

\* Action 1: Thread starts a request (mutating turn store=TRUE or concurrent token-count store=FALSE).
BeginRequest(t, c, turn, p, store) ==
    /\ phase[t] = "Idle"
    /\ IF store THEN
           /\ ~(\E u \in Threads : phase[u] # "Idle" /\ req_store[u] /\ req_conv[u] = c)
           /\ IF c = 1 THEN
                  /\ conv_turn[1] < MaxTurn
                  /\ turn = conv_turn[1] + 1
                  /\ p = IF turn = 1 THEN 0 ELSE 1   \* Turn 2 toggles plain span to test plain_agree_until
              ELSE IF c = 2 THEN
                  /\ conv_turn[2] < MaxTurn
                  /\ turn = conv_turn[2] + 1
                  /\ p = 0                           \* Turn 2 reuses Turn 1 prefix
              ELSE
                  \* Canonical admission order for background convs 3..5 avoids 5! symmetry blowup
                  /\ conv_turn[c] = 0
                  /\ (c = 3 \/ conv_turn[c - 1] >= 1)
                  /\ turn = 1
                  /\ p = 0
           /\ UNCHANGED reads_done
       ELSE
           \* Concurrent store=False token counts (both p=0 hit and p=1 plain-span mismatch)
           /\ reads_done < 2
           /\ conv_stored[1]
           /\ c = 1
           /\ turn = 1
           /\ p = reads_done
           /\ reads_done' = reads_done + 1
    /\ phase' = [phase EXCEPT ![t] = "Scanning"]
    /\ req_conv' = [req_conv EXCEPT ![t] = c]
    /\ req_turn' = [req_turn EXCEPT ![t] = turn]
    /\ req_plain' = [req_plain EXCEPT ![t] = p]
    /\ req_store' = [req_store EXCEPT ![t] = store]
    /\ snap' = [snap EXCEPT ![t] = entries]
    /\ snap_live_ref' = [snap_live_ref EXCEPT ![t] = TRUE]
    /\ matched_entry' = [matched_entry EXCEPT ![t] = NoEntry]
    /\ UNCHANGED <<entries, result, conv_stored, conv_turn, forgot_done, data_race>>

\* Action 2: Thread finishes scanning its snapshot, drops the snapshot ref, and enters lock-free BPE.
ScanSnapshot(t) ==
    /\ phase[t] = "Scanning"
    /\ LET m == BestMatch(snap[t], req_conv[t], req_turn[t], req_plain[t])
       IN /\ matched_entry' = [matched_entry EXCEPT ![t] = m]
          /\ phase' = [phase EXCEPT ![t] = "Encoding"]
          /\ snap' = [snap EXCEPT ![t] = << >>]
          /\ snap_live_ref' = [snap_live_ref EXCEPT ![t] = FALSE]
          /\ UNCHANGED <<entries, req_conv, req_turn, req_plain, req_store, result, conv_stored, conv_turn, reads_done, forgot_done, data_race>>

\* Action 3: Thread completes lock-free BPE encoding and publishes (if store=TRUE).
CompleteEncode(t) ==
    /\ phase[t] = "Encoding"
    /\ LET c == req_conv[t]
           turn == req_turn[t]
           p == req_plain[t]
           m == matched_entry[t]
           cut == IF m = NoEntry THEN 0 ELSE m.turn
           prefix_ids == IF m = NoEntry THEN << >> ELSE m.ids
           out_ids == prefix_ids \o EncodeTail(c, cut, turn, p)
           new_entry == [conv |-> c, turn |-> turn, plain |-> p, ids |-> out_ids]
           old_to_drop == IF m # NoEntry THEN m ELSE NoEntry
           filtered == IF old_to_drop = NoEntry THEN entries ELSE RemoveEntry(entries, old_to_drop)
           new_entries == Truncate(<< new_entry >> \o filtered, Keep)
           other_scanning_live == \E u \in Threads : u # t /\ phase[u] = "Scanning" /\ snap_live_ref[u]
       IN /\ result' = [result EXCEPT ![t] = out_ids]
          /\ phase' = [phase EXCEPT ![t] = "Done"]
          /\ IF req_store[t] THEN
                 /\ entries' = new_entries
                 /\ conv_stored' = [conv_stored EXCEPT ![c] = TRUE]
                 /\ conv_turn' = [conv_turn EXCEPT ![c] = IF turn > @ THEN turn ELSE @]
                 /\ IF MutateInPlace THEN
                        /\ data_race' = (data_race \/ other_scanning_live)
                        /\ UNCHANGED snap_live_ref
                    ELSE
                        \* Clean copy-on-write list replacement: old list untouched, live ref moves to new object
                        /\ data_race' = data_race
                        /\ snap_live_ref' = [u \in Threads |-> FALSE]
             ELSE
                 /\ UNCHANGED <<entries, conv_stored, conv_turn, data_race, snap_live_ref>>
          /\ UNCHANGED <<req_conv, req_turn, req_plain, req_store, snap, matched_entry, reads_done, forgot_done>>

\* Action 4: Thread finishes and returns to Idle (clears per-thread scratch state).
FinishRequest(t) ==
    /\ phase[t] = "Done"
    /\ phase' = [phase EXCEPT ![t] = "Idle"]
    /\ req_conv' = [req_conv EXCEPT ![t] = 1]
    /\ req_turn' = [req_turn EXCEPT ![t] = 1]
    /\ req_plain' = [req_plain EXCEPT ![t] = 0]
    /\ req_store' = [req_store EXCEPT ![t] = TRUE]
    /\ snap' = [snap EXCEPT ![t] = << >>]
    /\ matched_entry' = [matched_entry EXCEPT ![t] = NoEntry]
    /\ result' = [result EXCEPT ![t] = << >>]
    /\ UNCHANGED <<entries, snap_live_ref, conv_stored, conv_turn, reads_done, forgot_done, data_race>>

\* Action 5: Explicit forget(ids) removes a refused prompt for conversation 1.
ForgetConv(c) ==
    /\ c = 1
    /\ ~forgot_done
    /\ conv_turn[1] = MaxTurn
    /\ conv_stored[c]
    /\ ~(\E u \in Threads : phase[u] # "Idle" /\ req_conv[u] = c)
    /\ \E i \in 1..Len(entries) :
           /\ entries[i].conv = c
           /\ LET target_ids == entries[i].ids
                  new_entries == RemoveByIds(entries, target_ids)
                  any_scanning_live == \E u \in Threads : phase[u] = "Scanning" /\ snap_live_ref[u]
              IN /\ entries' = new_entries
                 /\ conv_stored' = [conv_stored EXCEPT ![c] = \E j \in 1..Len(new_entries) : new_entries[j].conv = c]
                 /\ forgot_done' = TRUE
                 /\ IF MutateInPlace THEN
                        /\ data_race' = (data_race \/ any_scanning_live)
                        /\ UNCHANGED snap_live_ref
                    ELSE
                        /\ data_race' = data_race
                        /\ snap_live_ref' = [u \in Threads |-> FALSE]
    /\ UNCHANGED <<phase, req_conv, req_turn, req_plain, req_store, snap, matched_entry, result, conv_turn, reads_done>>

\* Terminal stutter once bounded workload completes and all threads are idle (avoids spurious TLC deadlock).
AllWorkComplete ==
    /\ \A t \in Threads : phase[t] = "Idle"
    /\ conv_turn[1] = MaxTurn
    /\ conv_turn[2] = MaxTurn
    /\ \A c \in (Convs \ {1, 2}) : conv_turn[c] = 1
    /\ reads_done = 2
    /\ forgot_done = TRUE

TerminalStutter ==
    /\ AllWorkComplete
    /\ UNCHANGED vars

Next ==
    \/ \E t \in Threads, c \in Convs, turn \in 1..MaxTurn, p \in {0, 1}, store \in BOOLEAN :
           BeginRequest(t, c, turn, p, store)
    \/ \E t \in Threads : ScanSnapshot(t)
    \/ \E t \in Threads : CompleteEncode(t)
    \/ \E t \in Threads : FinishRequest(t)
    \/ \E c \in Convs : ForgetConv(c)
    \/ TerminalStutter

ThreadStep(t) == ScanSnapshot(t) \/ CompleteEncode(t) \/ FinishRequest(t)

Spec ==
    /\ Init
    /\ [][Next]_vars
    /\ \A t \in Threads : WF_vars(ThreadStep(t))

\* ======================== INVARIANTS ========================

NoDataRaceOnSharedImmutableState ==
    ~data_race

ExactTokenParityWithReference ==
    \A t \in Threads :
        (phase[t] = "Done") =>
            result[t] = RefEncode(req_conv[t], req_turn[t], req_plain[t])

ZeroCacheThrashWhenActiveLeqKeep ==
    \A c \in Convs :
        conv_stored[c] => (\E i \in 1..Len(entries) : entries[i].conv = c)

BoundedCacheSizeLeqKeep ==
    Len(entries) <= Keep

\* Liveness: every started request eventually completes
RequestEventuallyCompletes ==
    \A t \in Threads : (phase[t] = "Scanning") ~> (phase[t] = "Done")

====

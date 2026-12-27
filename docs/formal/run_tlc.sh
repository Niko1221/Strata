#!/usr/bin/env bash
set -euo pipefail

FORMAL_DIR="$(cd "$(dirname "$0")" && pwd)"
TLA_JAR="${TLA_JAR:-}"
if [[ -z "$TLA_JAR" ]]; then
    for cand in \
        "$FORMAL_DIR/tla2tools.jar" \
        "$HOME/formal/tla2tools.jar" \
        /usr/local/share/tla/tla2tools.jar \
        /usr/share/java/tla2tools.jar; do
        if [[ -f "$cand" ]]; then
            TLA_JAR="$cand"
            break
        fi
    done
fi
if [[ -z "$TLA_JAR" || ! -f "$TLA_JAR" ]]; then
    echo "ERROR: tla2tools.jar not found. Set TLA_JAR=/path/to/tla2tools.jar" >&2
    exit 2
fi
WORKERS="${TLC_WORKERS:-8}"
META_BASE="${TLC_METADIR:-$(mktemp -d)}"
trap "rm -rf \"$META_BASE\"" EXIT

run_case() {
    local label="$1"
    local spec="$2"
    local cfg="$3"
    local expect="$4"
    local expect_pat="$5"
    local log="$META_BASE/${label}.tlc.log"
    local mdir="$META_BASE/${label}"
    rm -rf "$mdir"

    echo "=== TLC [$label] (expect=$expect) ==="
    set +e
    java -XX:+UseParallelGC -Xmx4G -cp "$TLA_JAR" tlc2.TLC \
        -workers "$WORKERS" -cleanup -metadir "$mdir" \
        -config "$FORMAL_DIR/$cfg" "$FORMAL_DIR/$spec" >"$log" 2>&1
    local rc=$?
    set -e

    local states viol
    states=$(grep -E "states generated" "$log" | tail -n 1 || true)
    viol=$(grep -E "Error: (Invariant|Temporal|Deadlock)|Model checking completed" "$log" | head -n 3 || true)

    echo "  rc=$rc"
    echo "  $states"
    echo "  $viol"

    if [[ "$expect" == "pass" && "$rc" -ne 0 ]]; then
        echo "FAIL: expected $label to PASS, got rc=$rc"
        return 1
    fi
    if [[ "$expect" == "fail" && "$rc" -eq 0 ]]; then
        echo "FAIL: expected mutant $label to FAIL, but it PASSED!"
        return 1
    fi
    if ! grep -qE "$expect_pat" "$log"; then
        echo "FAIL: $label did not match expected pattern: $expect_pat"
        tail -n 20 "$log"
        return 1
    fi
    return 0
}

FAILS=0
run_case "clean_LockFreeTokenizerPromptCache" "LockFreeTokenizerPromptCache.tla" "LockFreeTokenizerPromptCache.cfg" "pass" "Model checking completed\. No error has been found\." || FAILS=$((FAILS+1))
run_case "mutant_keep4_thrash"              "LockFreeTokenizerPromptCache.tla" "mutant_keep4_thrash.cfg"          "fail" "Invariant ZeroCacheThrashWhenActiveLeqKeep is violated\." || FAILS=$((FAILS+1))
run_case "mutant_inplace_mutate"            "LockFreeTokenizerPromptCache.tla" "mutant_inplace_mutate.cfg"        "fail" "Invariant NoDataRaceOnSharedImmutableState is violated\." || FAILS=$((FAILS+1))

echo "=== SUMMARY: FAILS=$FAILS ==="
exit "$FAILS"

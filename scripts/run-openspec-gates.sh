#!/usr/bin/env bash
# // spec: fw-gate-suite-01
# The AIGGP openspec gate suite, in manifest order. Every gate must
# terminate with its uniform gate-report line; a failing gate marks the
# run failed and the runner keeps going, so one red never hides the rest.
set -uo pipefail
root="${1:-.}"
rc=0
fail() { echo "gate-suite: $1 FAILED" >&2; rc=1; }

# pattern-scan
node "$root/.devgate/scripts/guardrails-scan.mjs" || fail pattern-scan

# semantic-scan
node "$root/.devgate/scripts/semantic-scan.mjs" || fail semantic-scan

# secret-scan
bash "$root/.devgate/scripts/secret-scan.sh" --repo "$root" --tree || fail secret-scan

# silent-success
bash "$root/.devgate/scripts/silent-success-scan.sh" || fail silent-success

# regression
python3 "$root/.devgate/scripts/regression_check.py" --all || fail regression

# artifact-hygiene
python3 "$root/.devgate/scripts/artifact_hygiene.py" --repo "$root" --audit || fail artifact-hygiene

# baseline-ownership
python3 "$root/.devgate/scripts/baseline_ownership_check.py" || fail baseline-ownership

# boundary
python3 "$root/.devgate/scripts/check_boundary.py" --repo "$root" || fail boundary

# charset
python3 "$root/.devgate/scripts/check_charset.py" --repo "$root" || fail charset

# corruption
python3 "$root/.devgate/scripts/check_corruption.py" --repo "$root" || fail corruption

# encoding
python3 "$root/.devgate/scripts/check_encoding.py" --repo "$root" || fail encoding

# exec-bits
python3 "$root/.devgate/scripts/check_exec_bits.py" || fail exec-bits

# manifest-join
python3 "$root/.devgate/scripts/check_manifest_join.py" --repo "$root" || fail manifest-join

# version-truth
python3 "$root/.devgate/scripts/check_version_truth.py" --repo "$root" || fail version-truth

# failure-registry
python3 "$root/.devgate/scripts/failure_registry_check.py" || fail failure-registry

# not-run-monitor
python3 "$root/.devgate/scripts/not_run_monitor.py" --report gate-fleet.tsv || fail not-run-monitor

# negative-controls
python3 "$root/.devgate/scripts/negative_controls.py" || fail negative-controls

# rules-check
python3 "$root/.devgate/scripts/rules_check.py" || fail rules-check

# allowlist-health
python3 "$root/.devgate/scripts/allowlist_health.py" || fail allowlist-health

# evidence-claim
python3 "$root/.devgate/scripts/evidence_claim_check.py" --root "$root" --allow docs/evidence-claim-allowlist.txt || fail evidence-claim

# id-inventory
python3 "$root/.devgate/scripts/spec_id_inventory.py" || fail id-inventory

# checksums
python3 "$root/.devgate/scripts/gen-checksums.py" verify || fail checksums

exit $rc

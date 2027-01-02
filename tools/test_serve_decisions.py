import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parent / "bench"))
from serve_decisions import PROBE_SCHEMA, ProbeTable, compare, read_probe  # noqa: E402


def write_tsv(path, rows, *, tree="03bfd7fa6", profile="multi", axes="path,requested", schema=PROBE_SCHEMA):
    lines = []
    if schema is not None:
        lines.append(f"# schema={schema}\tgit_tree={tree}\tprofile={profile}\taxes={axes}")
    lines.append("path\trequested\tresident\tdecode_rows\tresult")
    for p, n, r, w, res in rows:
        lines.append(f"{p}\t{n}\t{r}\t{w}\t{res}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


class Changes(unittest.TestCase):
    def test_changed_paths_and_minimal_witness(self):
        baseline = {(p, n): (n, n, "ok") for n in range(1, 6) for p in ("a", "b")}
        first, second = dict(baseline), dict(baseline)
        first["b", 5] = (5, 3, "split")
        first["a", 4] = (4, 2, "split")
        second["a", 5] = (0, 0, "insufficient decode rows")
        result = compare([baseline, first, second], audit_seed="seed-1")
        self.assertEqual(result["selection_mode"], "exact")
        self.assertFalse(result["cpu_unsettleable"])
        self.assertEqual(set(result["requests"]), {4, 5})
        self.assertEqual(result["differences"][0]["b"]["first"], 5)
        self.assertEqual(result["differences"][1]["a"]["before"], (5, 5, "ok"))
        self.assertNotIn("b", result["differences"][1])
        self.assertEqual(len(result["audit_requests"]), 2)
        self.assertTrue(set(result["audit_requests"]).isdisjoint(set(result["requests"])))
        self.assertIsNotNone(result["negative_control"])
        neg = result["negative_control"]
        self.assertEqual(first[neg["path"], neg["requested"]], baseline[neg["path"], neg["requested"]])

        same = compare([baseline, baseline], audit_seed="seed-1")
        self.assertFalse(same["requests"])
        self.assertEqual(same["selection_mode"], "exact")

        del first["a", 1]
        with self.assertRaises(ValueError):
            compare([baseline, first])

    def test_fail_closed_headers_ragged_and_mismatched_axes(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Missing metadata header fails closed by default.
            p_nohdr = root / "nohdr.tsv"
            write_tsv(p_nohdr, [("x", 1, 1, 1, "ok")], schema=None)
            with self.assertRaises(ValueError):
                read_probe(p_nohdr)
            self.assertEqual(len(read_probe(p_nohdr, require_header=False).rows), 1)

            # Wrong schema fails closed.
            p_badschema = root / "badschema.tsv"
            write_tsv(p_badschema, [("x", 1, 1, 1, "ok")], schema="strata-decision-table-v99")
            with self.assertRaises(ValueError):
                read_probe(p_badschema)

            # Duplicate row fails closed.
            p_dup = root / "dup.tsv"
            write_tsv(p_dup, [("x", 1, 1, 1, "ok"), ("x", 1, 1, 1, "ok")])
            with self.assertRaises(ValueError):
                read_probe(p_dup)

            # Ragged row fails closed.
            p_rag = root / "rag.tsv"
            p_rag.write_text(
                f"# schema={PROBE_SCHEMA}\tgit_tree=abc\tprofile=multi\taxes=path,requested\n"
                "path\trequested\tresident\tdecode_rows\tresult\n"
                "x\t1\t1\tok\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                read_probe(p_rag)

            # Mismatched axes or profiles fail closed across base vs candidate.
            p_a = root / "a.tsv"
            p_b = root / "b.tsv"
            p_c = root / "c.tsv"
            write_tsv(p_a, [("x", 1, 1, 1, "ok")], tree="aaa", axes="path,requested", profile="multi")
            write_tsv(p_b, [("x", 1, 1, 1, "ok")], tree="bbb", axes="bogus,nonsense", profile="multi")
            write_tsv(p_c, [("x", 1, 1, 1, "ok")], tree="ccc", axes="path,requested", profile="stock")
            # B6a: bogus axes rejected at read_probe() time
            with self.assertRaises(ValueError):
                read_probe(p_b)
            # Profile mismatch fails closed at compare() time
            with self.assertRaises(ValueError):
                compare([read_probe(p_a), read_probe(p_c)])

            # B6a: inconsistent row counts and ok/split/rejection semantics fail closed
            for label, bad_row in [
                ("resident > requested", ("x", 1, 999, 1, "ok")),
                ("decode_rows > resident", ("x", 4, 2, 3, "ok")),
                ("ok with zero resident", ("x", 4, 0, 0, "ok")),
                ("ok with split counts", ("x", 4, 4, 2, "ok")),
                ("split with equal counts", ("x", 4, 4, 4, "split")),
                ("rejection with nonzero resident", ("x", 4, 2, 0, "rejected")),
            ]:
                with self.subTest(label=label):
                    p_bad = root / f"bad_{label.replace(' ', '_')}.tsv"
                    write_tsv(p_bad, [bad_row])
                    with self.assertRaises(ValueError):
                        read_probe(p_bad)

    def test_exhaustive_fallback_for_kernel_zero_diff_budget_and_invalidated_domain(self):
        base_rows = {(p, n): (n, n, "ok") for n in range(1, 21) for p in ("qwen", "ncx")}
        base = ProbeTable({"schema": PROBE_SCHEMA, "git_tree": "base111", "profile": "multi", "axes": "path,requested"}, base_rows)
        same_cand = ProbeTable({"schema": PROBE_SCHEMA, "git_tree": "cand222", "profile": "multi", "axes": "path,requested"}, dict(base_rows))

        # H5 kernel-only performance change: zero L2 decision diffs on .cu file -> cpu_unsettleable + exhaustive_fallback!
        h5 = compare([base, same_cand], diff_files=["engine/src/kernels/cuda/vhead_bitplane.cu"])
        self.assertTrue(h5["cpu_unsettleable"])
        self.assertEqual(h5["selection_mode"], "exhaustive_fallback")
        self.assertEqual(h5["requests"], tuple(range(1, 21)))
        self.assertEqual(h5["audit_requests"], ())
        self.assertTrue(any("unmodeled" in r for r in h5["fallback_reasons"]))
        self.assertTrue(any("zero L2 decision diff" in r for r in h5["fallback_reasons"]))

        # Docs-only change with zero L2 diffs does NOT trigger cpu_unsettleable.
        docs = compare([base, same_cand], diff_files=["docs/COMMUNITY_BENCHMARKS.md"])
        self.assertFalse(docs["cpu_unsettleable"])
        self.assertEqual(docs["selection_mode"], "exact")
        self.assertEqual(docs["requests"], ())
        self.assertEqual(len(docs["audit_requests"]), 2)  # max(2, ceil(0.10 * 20)) == 2

        # B4: unexercised headers (kqp_switches.hpp, runtime_config.hpp, batch_window_planner.hpp,
        # pcie_share_rule.hpp, rtx30_serving_policy.hpp) and app/** mixed with a modeled planner
        # header MUST still trigger cpu_unsettleable + exhaustive_fallback!
        changed_rows = dict(base_rows)
        changed_rows["qwen", 3] = (3, 2, "split")
        cand = ProbeTable({"schema": PROBE_SCHEMA, "git_tree": "cand333", "profile": "multi", "axes": "path,requested"}, changed_rows)
        for unmodeled_file in (
            "engine/include/strata/core/kqp_switches.hpp",
            "engine/include/strata/core/rtx30_serving_policy.hpp",
            "engine/include/strata/program/batch_window_planner.hpp",
            "engine/include/strata/core/pcie_share_rule.hpp",
            "engine/include/strata/program/runtime_config.hpp",
            "app/host/server/nemochonk.mjs",
        ):
            with self.subTest(unmodeled=unmodeled_file):
                mixed = compare(
                    [base, cand],
                    diff_files=["engine/include/strata/execution/engine_builder.hpp", unmodeled_file],
                )
                self.assertTrue(mixed["cpu_unsettleable"])
                self.assertEqual(mixed["selection_mode"], "exhaustive_fallback")
                self.assertIn(unmodeled_file, mixed["diff_classification"]["unmodeled_paths"])

        # B5: invalidated_domains WITHOUT diff_files must fail closed to exhaustive_fallback!
        inv_no_diff = compare([base, cand], invalidated_domains=["contract_planner"])
        self.assertEqual(inv_no_diff["selection_mode"], "exhaustive_fallback")
        self.assertEqual(inv_no_diff["requests"], tuple(range(1, 21)))
        self.assertTrue(any("diff_files omitted" in r for r in inv_no_diff["fallback_reasons"]))

        # Invalidated planner domain WITH diff_files also forces exhaustive fallback.
        inv = compare([base, cand], diff_files=["engine/include/strata/execution/engine_builder.hpp"],
                      invalidated_domains=["contract_planner"])
        self.assertEqual(inv["selection_mode"], "exhaustive_fallback")
        self.assertEqual(inv["requests"], tuple(range(1, 21)))

        # B6d: multi-candidate audit_seed hashes ALL trees (changing candidate 1 changes seed even if candidate 2 matches).
        cand_a = ProbeTable({"schema": PROBE_SCHEMA, "git_tree": "treeA", "profile": "multi", "axes": "path,requested"}, changed_rows)
        cand_b = ProbeTable({"schema": PROBE_SCHEMA, "git_tree": "treeB", "profile": "multi", "axes": "path,requested"}, changed_rows)
        cand_c = ProbeTable({"schema": PROBE_SCHEMA, "git_tree": "treeC", "profile": "multi", "axes": "path,requested"}, changed_rows)
        mc1 = compare([base, cand_a, cand_c])
        mc2 = compare([base, cand_b, cand_c])
        self.assertNotEqual(mc1["audit_seed"], mc2["audit_seed"])

        # Search-budget overflow forces automatic exhaustive fallback.
        multi_diff = dict(base_rows)
        for n in range(1, 12):
            multi_diff["qwen", n] = (n, 1, "split")
            multi_diff["ncx", n] = (0, 0, "rejected")
        cand_budget = ProbeTable({"schema": PROBE_SCHEMA, "git_tree": "cand444", "profile": "multi", "axes": "path,requested"}, multi_diff)
        ovf = compare([base, cand_budget], budget=1)
        self.assertEqual(ovf["selection_mode"], "exhaustive_fallback")
        self.assertEqual(ovf["requests"], tuple(range(1, 21)))

    def test_deterministic_audit_sample_scaling(self):
        base_rows = {("qwen", n): (n, n, "ok") for n in range(1, 66)}
        cand_rows = dict(base_rows)
        cand_rows["qwen", 3] = (3, 2, "split")
        r1 = compare([base_rows, cand_rows], audit_seed="sha-abc")
        r2 = compare([base_rows, cand_rows], audit_seed="sha-abc")
        r3 = compare([base_rows, cand_rows], audit_seed="sha-xyz")
        # 64 remaining out-of-set -> ceil(0.10 * 64) == 7
        self.assertEqual(len(r1["audit_requests"]), 7)
        self.assertEqual(r1["audit_requests"], r2["audit_requests"])
        self.assertNotEqual(r1["audit_requests"], r3["audit_requests"])
        self.assertNotIn(3, r1["audit_requests"])


if __name__ == "__main__":
    unittest.main()

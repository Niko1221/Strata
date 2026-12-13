"""Compile the constructive subset separately. Fail on any unexpected axiom."""

import argparse
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess

UNITS = {
    "PhotonRecGenPeano": 13,
    "PhotonRecGenGains": 6,
    "PhotonRecGenMargin": 5,
    "PhotonCausalMixing": 5,
    "PhotonCausalReach": 4,
    "PhotonNullBoundary": 5,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lean", default="lean")
    parser.add_argument("--outdir", type=Path, required=True)
    args = parser.parse_args()
    lean = shutil.which(args.lean)
    if not lean:
        raise FileNotFoundError(args.lean)
    work = args.outdir.resolve()
    work.mkdir(exist_ok=False, parents=True)
    env = dict(os.environ, LEAN_PATH=str(work))
    log = []
    names = []
    checks = []

    def compile_step(*argv):
        result = subprocess.run([lean, *argv], env=env, cwd=work, text=True, encoding="utf-8",
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False)
        log.append("lean " + " ".join(argv) + "\n" + result.stdout + f"exit {result.returncode}")
        (work / "replay.log").write_text("\n".join(log) + "\n", encoding="utf-8", newline="\n")
        result.check_returncode()
        return result.stdout

    if "version 4.36.0," not in compile_step("--version"):
        raise RuntimeError("Use the pinned Lean 4.36.0")
    for unit, count in UNITS.items():
        file = unit + ".lean"
        b = Path(__file__).resolve().with_name(file).read_bytes().replace(b"\r\n", b"\n")
        text = b.decode("utf-8")
        found = re.findall(r"^theorem\s+(\w+)", text, flags=re.M)
        imports = re.findall(r"^import\s+(.+)", text, flags=re.M)
        required = [] if unit == "PhotonRecGenPeano" else ["PhotonRecGenPeano"]
        if unit == "PhotonNullBoundary":
            required.append("PhotonCausalReach")
        if imports != required:
            raise ValueError(f"Unexpected imports in {file}")
        if len(found) != count or len(set(found)) != count:
            raise ValueError(f"Review the theorem inventory of {file}")
        names.extend(f"{unit}.{k}" for k in found)
        (work / file).write_bytes(b)
        checks.append(hashlib.sha256(b).hexdigest() + "  " + file)
        if compile_step("-j", "5", "--root=.", "-o", unit + ".olean", file).strip():
            raise ValueError(f"Unexpected compiler messages in {file}")

    audit = "\n".join([f"import {unit}" for unit in UNITS] + [f"#print axioms {n}" for n in names]) + "\n"
    (work / "Audit.lean").write_text(audit, encoding="utf-8", newline="\n")
    (work / "SHA256SUMS").write_text("\n".join(checks) + "\n", encoding="utf-8", newline="\n")
    lines = compile_step("-j", "5", "--root=.", "Audit.lean").splitlines()
    if lines != [f"'{n}' does not depend on any axioms" for n in names]:
        raise ValueError("Audit output differs from the required empty dependency sets")
    print(f"Lean 4.36.0 accepted {len(names)} named results. All reported empty axiom dependencies.")


if __name__ == "__main__":
    main()

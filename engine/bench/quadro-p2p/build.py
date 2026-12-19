"""Build the measured two-GPU variant beside an existing CUDA Ninja build."""
import argparse
from pathlib import Path
import shlex
import shutil
import subprocess

here = Path(__file__).resolve().parent
engine = here.parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("build", type=Path, help="Strata CUDA build directory")
parser.add_argument("output", type=Path, help="new directory for the experimental binary")
args = parser.parse_args()
build = args.build.resolve()
out = args.output.resolve()
subprocess.run(["ninja", "-C", build, "strata"], check=True)
commands = subprocess.check_output(
    ["ninja", "-t", "commands", "strata"], cwd=build, text=True
).splitlines()
sources = [engine / "src/program/generate.cpp", engine / "src/prefill/prefill.cpp"]
out.mkdir()
for src in sources:
    shutil.copyfile(src, out / src.name)
shutil.copyfile(here / "window.hpp", out / "window.hpp")
subprocess.run(
    ["patch", "--batch", "--forward", "--fuzz=0", "-p4", "-i", here / "handoff.patch"],
    cwd=out, check=True,
)

# Use the original target's includes, architecture and optimization flags.
objects = []
for src in sources:
    command, = [c for c in commands if c.endswith(" -c " + str(src))]
    compile_args = shlex.split(command)
    obj = out / (src.stem + ".o")
    compile_args[-1] = str(out / src.name)
    compile_args.extend(["-iquote", str(src.parent)])
    for flag in ("-o", "-MF", "-MT"):
        compile_args[compile_args.index(flag) + 1] = str(
            obj.with_suffix(".d") if flag == "-MF" else obj
        )
    subprocess.run(compile_args, cwd=build, check=True)
    objects.append(str(obj))

# The explicit prefill object takes precedence over the static archive member.
link = shlex.split(commands[-1].split(" && ")[1])
index = link.index("-o")
if link[index + 1] != "strata" or not link[index - 1].endswith("/generate.cpp.o"):
    raise RuntimeError("Unexpected Ninja link command for strata")
link[index + 1] = str(out / "strata")
link[index - 1:index] = objects
link = [arg for arg in link if not arg.startswith("-Wl,--dependency-file=")]
link.append("-lcuda")
subprocess.run(link, cwd=build, check=True)

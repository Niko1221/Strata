"""Assemble the verified Manim renders into a bilingual, wide-format PDF."""

from hashlib import sha256
import json
from pathlib import Path
import sys

from reportlab.pdfgen.canvas import Canvas


def export(source: Path, destination: Path):
    manifest = json.loads((source / "render.json").read_bytes())
    slugs = ["refresh", "pareto", "paired"]
    extension = source / "paths_render.json"
    if extension.exists():
        extra = json.loads(extension.read_bytes())
        manifest["figures"].update(extra["figures"])
        slugs.extend(["cone", "mhc", "architecture"])
    inputs = [source / f"recgen_{i}_{slug}_{lang}.png"
              for lang in ("ja", "en")
              for i, slug in enumerate(slugs, 1)]
    for path in inputs:
        if sha256(path.read_bytes()).hexdigest() != manifest["figures"][path.name]:
            raise ValueError(f"Unexpected figure bytes for {path.name}")
    with destination.open("xb") as output:
        pdf = Canvas(output, pagesize=(960, 540), invariant=1, pageCompression=1)
        pdf.setTitle("RecGen | Periodic refresh and paired timing controls | JA + EN")
        pdf.setCreator("Manim Community 0.19.0 and ReportLab")
        pdf.setAuthor("Strata / RecGen")
        for path in inputs:
            pdf.bookmarkPage(path.stem)
            _, index, title, lang = path.stem.split("_")
            pdf.addOutlineEntry(f"{lang.upper()}  {index}  {title.title()}", path.stem)
            pdf.drawImage(str(path), 0, 0, width=960, height=540)
            pdf.showPage()
        pdf.save()


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("Usage: figures_pdf.py RENDER_DIR NEW_FILE.pdf")
    export(Path(sys.argv[1]), Path(sys.argv[2]))

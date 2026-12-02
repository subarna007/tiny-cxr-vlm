"""Build an arXiv upload for this paper.

Run from anywhere:  python paper/make_arxiv.py
It copies paper.tex, every file it \\input's and every figure it includes into
paper/arxiv/ (no paths outside the folder), compiles that copy on its own to
check it works, and writes paper/arxiv_upload.tar.gz to upload to arXiv.
"""
import re
import shutil
import subprocess
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "arxiv"
GRAPHIC_EXT = ["", ".pdf", ".png", ".jpg", ".jpeg"]


def graphic_dirs(tex):
    dirs = [HERE]
    m = re.search(r"\\graphicspath\{((?:\{[^}]*\})+)\}", tex)
    if m:
        dirs += [(HERE / d).resolve() for d in re.findall(r"\{([^}]*)\}", m.group(1))]
    return dirs


def find(name, dirs, exts):
    for d in dirs:
        for e in exts:
            p = (d / (name + e)).resolve()
            if p.is_file():
                return p
    raise FileNotFoundError(name)


def process(tex, dirs, copied):
    """Copy inputs and figures; return tex with paths rewritten to arxiv/ layout."""
    def repl_input(m):
        src = find(m.group(1), [HERE], ["", ".tex"])
        dest = "inc_" + src.name if src.parent != HERE else src.name
        sub = process(src.read_text(), dirs, copied)
        (OUT / dest).write_text(sub)
        return "\\input{" + dest + "}"

    tex = re.sub(r"\\input\{([^}]+)\}", repl_input, tex)

    def repl_fig(m):
        src = find(m.group(2), dirs, GRAPHIC_EXT)
        dest = "figs/" + src.name
        if dest not in copied:
            (OUT / "figs").mkdir(exist_ok=True)
            shutil.copy2(src, OUT / dest)
            copied.add(dest)
        return "\\includegraphics" + (m.group(1) or "") + "{" + dest + "}"

    tex = re.sub(r"\\includegraphics(\[[^\]]*\])?\{([^}]+)\}", repl_fig, tex)
    tex = re.sub(r"\\graphicspath\{(?:\{[^}]*\})+\}\n?", "", tex)
    return tex


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir()
    tex = (HERE / "paper.tex").read_text()
    body = process(tex, graphic_dirs(tex), set())
    (OUT / "paper.tex").write_text(body)
    for _ in range(2):
        r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "paper.tex"],
                           cwd=OUT, capture_output=True, text=True)
    if r.returncode != 0 or not (OUT / "paper.pdf").exists():
        print(r.stdout[-3000:])
        raise SystemExit("arXiv copy did not compile")
    for junk in OUT.glob("paper.*"):
        if junk.suffix in {".aux", ".log", ".out", ".pdf"}:
            junk.unlink()
    tar = HERE / "arxiv_upload.tar.gz"
    with tarfile.open(tar, "w:gz") as tf:
        for p in sorted(OUT.rglob("*")):
            tf.add(p, arcname=str(p.relative_to(OUT)))
    print(f"OK: {tar} ({tar.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()

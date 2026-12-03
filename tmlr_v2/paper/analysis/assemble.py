"""Inline generated tables into main_src.tex -> main.tex (one self-contained file) and lint it.
Usage: python -I assemble.py"""
import os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.dirname(HERE)
src = open(os.path.join(PAPER, "main_src.tex"), encoding="utf-8").read()


def fill(m):
    return open(os.path.join(HERE, "tables", m.group(1) + ".tex"), encoding="utf-8").read().rstrip("\n")


out = re.sub(r"%%TABLE:(\w+)%%", fill, src)
open(os.path.join(PAPER, "main.tex"), "w", encoding="utf-8").write(out)

# ---- lint: refs, citations, figures, braces, stray non-ASCII
problems = []
labels = set(re.findall(r"\\label\{([^}]+)\}", out))
for r in re.findall(r"\\(?:ref|eqref)\{([^}]+)\}", out):
    if r not in labels:
        problems.append(f"undefined ref {r}")
bib = set(re.findall(r"\\bibitem\[[^\]]*\]\{([^}]+)\}", out))
cited = set()
for grp in re.findall(r"\\cite[pt]?\{([^}]+)\}", out):
    cited.update(k.strip() for k in grp.split(","))
problems += [f"undefined citation {c}" for c in sorted(cited - bib)]
problems += [f"uncited bibitem {b}" for b in sorted(bib - cited)]
for g in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", out):
    if not os.path.exists(os.path.join(PAPER, "figures", g)):
        problems.append(f"missing figure {g}")
body = re.sub(r"\\[{}%$&#_]", "", out)
body = re.sub(r"(?<!\\)%.*", "", body)
if body.count("{") != body.count("}"):
    problems.append(f"brace mismatch {{={body.count('{')} }}={body.count('}')}")
for i, line in enumerate(out.splitlines(), 1):
    for ch in line:
        if ord(ch) > 127:
            problems.append(f"non-ASCII {ch!r} on line {i}")
            break
envs = re.findall(r"\\(begin|end)\{(\w+\*?)\}", out)
stack = []
for kind, name in envs:
    if kind == "begin":
        stack.append(name)
    elif not stack or stack.pop() != name:
        problems.append(f"environment mismatch at \\end{{{name}}}")
print(f"main.tex: {len(out.splitlines())} lines, {len(labels)} labels, {len(bib)} references, {len(cited)} cited")
print("\n".join(problems) if problems else "lint: no problems")
sys.exit(1 if problems else 0)

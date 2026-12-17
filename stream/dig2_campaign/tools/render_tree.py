#!/usr/bin/env python3
"""Render a Mermaid decision tree (the subset used by assets/decision_tree_template.mmd) to PNG with Graphviz.

  render_tree.py decision_tree.mmd [decision_tree.png] [--dpi 110]

Understood syntax: `flowchart TB|LR`, `subgraph ID["title"] ... end`, nodes `ID["label"]:::class` (label may use
<br/>), edges `A --> B` and `A -->|text| B`. Classes: go (green), same (yellow), stop (red), run (blue); a node
without a class is drawn grey. Needs the `dot` program (Graphviz). The same .mmd renders natively in Notion and
GitHub, so the text file stays the single source."""

import argparse
import re
import subprocess
import sys
from pathlib import Path

FILL = {
    "go": ("#b7e1b0", "#2e7d32"),
    "same": ("#fff3a0", "#b59f00"),
    "stop": ("#f4a6a6", "#c62828"),
    "run": ("#bcd7f5", "#1565c0"),
    None: ("#eeeeee", "#757575"),
}
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("mmd")
ap.add_argument("png", nargs="?")
ap.add_argument("--dpi", type=int, default=110)
a = ap.parse_args()
src = Path(a.mmd)
png = Path(a.png) if a.png else src.with_suffix(".png")
esc = lambda s: s.replace("\\", "\\\\").replace('"', '\\"').replace("<br/>", "\\n").replace("<br>", "\\n")
out = [
    "digraph T {",
    "rankdir=TB; newrank=true; nodesep=0.25; ranksep=0.45;",
    'node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11, margin="0.12,0.08"];',
    'edge [color="#555555", fontname="Helvetica", fontsize=9];',
]
nodes, edges, counts = set(), 0, {}
for line in src.read_text().splitlines():
    s = line.strip()
    if not s or s.startswith(("%%", "classDef", "class ", "linkStyle", "style ")):
        continue
    if m := re.match(r"(?:flowchart|graph)\s+(\w+)", s):
        out[1] = out[1].replace("rankdir=TB", f"rankdir={'LR' if m.group(1) in ('LR', 'RL') else 'TB'}")
        continue
    if m := re.match(r'subgraph\s+(\w+)\s*\["(.*)"\]', s):
        out.append(
            f'subgraph cluster_{m.group(1)} {{ label="{esc(m.group(2))}"; fontname="Helvetica-Bold"; fontsize=13; '
            'style="rounded"; color="#999999";'
        )
        continue
    if m := re.match(r"subgraph\s+(\w+)", s):
        out.append(f'subgraph cluster_{m.group(1)} {{ label="{m.group(1)}"; style="rounded"; color="#999999";')
        continue
    if s == "end":
        out.append("}")
        continue
    if m := re.match(r'(\w+)\s*\["(.*)"\](?::::(\w+))?\s*$', s):
        cls = m.group(3) if m.group(3) in FILL else None
        fill, border = FILL[cls]
        nodes.add(m.group(1))
        counts[cls] = counts.get(cls, 0) + 1
        out.append(f'{m.group(1)} [label="{esc(m.group(2))}", fillcolor="{fill}", color="{border}"];')
        continue
    if "-->" in s:
        for m in re.finditer(r"(\w+)\s*-->\s*(?:\|([^|]*)\|\s*)?(?=(\w+))", s):
            lab = f' [label="{esc(m.group(2))}"]' if m.group(2) else ""
            out.append(f"{m.group(1)} -> {m.group(3)}{lab};")
            edges += 1
        continue
    print("not understood, skipped:", s[:80], file=sys.stderr)
out.append("}")
dot = png.with_suffix(".dot")
dot.write_text("\n".join(out))
try:
    subprocess.run(["dot", "-Tpng", f"-Gdpi={a.dpi}", str(dot), "-o", str(png)], check=True)
except FileNotFoundError:
    sys.exit("Graphviz `dot` not found. Install graphviz, or paste the .mmd into a Mermaid renderer.")
print(
    f"{png}: {len(nodes)} nodes, {edges} edges;",
    ", ".join(f"{k or 'no class'} {v}" for k, v in sorted(counts.items(), key=str)),
)

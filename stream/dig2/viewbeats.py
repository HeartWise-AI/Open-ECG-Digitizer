import sys

import layout
import matplotlib
import numpy as np
import parse

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

LE = layout.LEADS


def show(k, path, flip=None, mode="row"):
    o, p = layout.solve_page(k, flip, mode=mode)
    px, py, rows = p["px"], p["py"], p["rows"]
    W = p["S"].shape[1]
    groups, A = parse.group_rows(rows, px, py, W)
    fig, ax = plt.subplots(3, 4, figsize=(13, 7), sharex=True)
    import layout as L

    # recompute cells for the chosen hypotheses
    for gi, g in enumerate(o["groups"]):
        pass
    res = getattr(L, "_last", None)
    for i, l in enumerate(LE):
        a = ax[i % 3][i // 3]
        r = o["leads"].get(l)
        a.set_title(
            f"{l} " + ("-" if r is None else f"J {r['st'][0]:.2f} J60 {r['st'][60]:.2f} n{r['n']} {r['hyp']}"),
            fontsize=8,
        )
        if r is None:
            continue
        m = r["mb"]
        for s in m["stack"]:
            a.plot(m["t"], s, color="0.75", lw=0.6)
        a.plot(m["t"], m["b"], "k", lw=1)
        a.axvline(r["on"], color="g", lw=0.7)
        a.axvline(r["j"], color="r", lw=0.7)
        a.axhline(0, color="b", lw=0.3)
    fig.suptitle(
        f"{k} px {px:.1f} gain {o['gain']} {o['gain_src']} speed {o['speed']} "
        + str([(g.get("hyp"), g.get("nq"), [round(x, 2) for x in g.get("resid", [])]) for g in o["groups"]])[:140],
        fontsize=9,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)


if __name__ == "__main__":
    for k in sys.argv[1:]:
        show(k, f"probe/{k}_beats.png")

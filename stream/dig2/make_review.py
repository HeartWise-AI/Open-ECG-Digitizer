"""Local visual review: median-beat panels for a random sample per tier (no page text in these images)."""

import html
import warnings

import pandas as pd
import viewbeats

warnings.filterwarnings("ignore")
E = pd.read_csv("results/ecg_level.csv", low_memory=False)
E = E[E.timepoint.isin(["baseline", "post_fibrinolysis", "post_cath"])]
cards = []
for t, n in (("A", 12), ("B", 8), ("C", 12)):
    for _, r in E[E.tier == t].sample(n, random_state=11).iterrows():
        viewbeats.show(
            r.key, f"results/review/{r.key}.png", bool(r.flip), r["mode"] if isinstance(r["mode"], str) else "row"
        )
        cards.append(
            f'<figure><img loading="lazy" src="{r.key}.png" alt="median beats {r.key}"><figcaption>Tier {t} · {r.key} · {r.timepoint} · {html.escape(str(r.hyps))} · limb fit {r.limb_fit} · HR {r.hr_print}/{r.hr_meas:.0f}</figcaption></figure>'
        )
open("results/review/index.html", "w").write(
    '<!DOCTYPE html><html lang="en"><meta charset="utf-8"><title>dig2 median-beat review</title><style>body{font:14px system-ui;margin:16px;background:#f4f4f2;color:#17191c}figure{margin:0 0 18px;background:#fff;padding:8px;border:1px solid #ddd;border-radius:8px}img{max-width:100%}figcaption{font-size:13px;color:#444;margin-top:4px}.g{display:grid;grid-template-columns:repeat(auto-fill,minmax(620px,1fr));gap:14px}</style><h1>dig2 median-beat review</h1><p>Grey: single beats. Black: median beat. Green: QRS onset. Red: QRS end. Title of each panel: ST at J and J+60 in mV.</p><div class="g">'
    + "".join(cards)
    + "</div></html>"
)
print("review cards", len(cards))

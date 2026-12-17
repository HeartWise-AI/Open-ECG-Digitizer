#!/usr/bin/env python3
"""Compare several models on the same cases with cluster (patient) bootstrap intervals and paired differences.

Every model is scored on the cases that all models and the labels have in common, so the rows of the result are
comparable. Intervals resample clusters (patients), not rows. Differences against the reference model are paired:
the same resampled cases are used for both models.

Inputs
  --labels FILE          parquet or csv with the id column, the cluster column and one label column per target
  --model NAME=FILE      parquet or csv with the id column and one prediction column per target (repeat per model)
  --targets a,b,c        target names; label and prediction columns are built from the patterns
  --label-pattern        default "{target}"          e.g. "{target}_stenosis"
  --pred-pattern         default "{target}"          e.g. "{target}_sev"; override per model with --pred-pattern NAME=PATTERN
  --metric               pearson | spearman | icc | auroc | auprc | mae   (comma-separated list allowed)
  --binarize X           label >= X is positive (auroc / auprc); --binarize-target T=X overrides one target
  --reference NAME       paired differences are model - reference
  --margin M             non-inferiority margin on the macro metric (default 0). Verdicts: superior (interval of the
                         difference above 0), non-inferior (interval excludes a deficit larger than M), inferior
                         (worse by more than M), inconclusive (interval too wide to say)
  --count-above X        also report how many targets exceed X (e.g. 0.5 for "r > .5 on every segment")
  --micro                also report the metric pooled over all targets (auroc / auprc)

Example
  compare_models.py --labels test_labels.parquet --id-col uid --cluster-col patient_id \
      --targets prox_lad,mid_lad --label-pattern "{target}_stenosis" --pred-pattern "{target}_sev" \
      --metric pearson,icc --model baseline=base.parquet --model v2=v2.parquet --reference baseline \
      --margin 0.01 --bootstrap 1000 --out compare.json
"""

import argparse
import json
import sys
import warnings

import numpy as np
import pandas as pd

HIGHER_IS_BETTER = {"pearson": True, "spearman": True, "icc": True, "auroc": True, "auprc": True, "mae": False}


def read(path):
    return pd.read_parquet(path) if str(path).endswith((".parquet", ".pq")) else pd.read_csv(path)


def icc21(x, y):
    """ICC(2,1): two-way random effects, absolute agreement, single measurement."""
    d = np.stack([x, y], 1)
    n, k = d.shape
    gm = d.mean()
    msr = k * ((d.mean(1) - gm) ** 2).sum() / (n - 1)
    msc = n * ((d.mean(0) - gm) ** 2).sum() / (k - 1)
    mse = ((d - d.mean(1, keepdims=True) - d.mean(0, keepdims=True) + gm) ** 2).sum() / ((n - 1) * (k - 1))
    return (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)


def score(metric, y, p, cut):
    """One metric on one target; NaN when it is undefined (too few cases, constant input, one class)."""
    ok = np.isfinite(y) & np.isfinite(p)
    y, p = y[ok], p[ok]
    if len(y) < 3:
        return np.nan
    if metric in ("auroc", "auprc"):
        from sklearn.metrics import average_precision_score, roc_auc_score

        yb = y >= cut if cut is not None else y > 0
        if yb.all() or not yb.any():
            return np.nan
        return roc_auc_score(yb, p) if metric == "auroc" else average_precision_score(yb, p)
    if metric == "mae":
        return float(np.abs(y - p).mean())
    if y.std() == 0 or p.std() == 0:
        return np.nan
    if metric == "pearson":
        return float(np.corrcoef(y, p)[0, 1])
    if metric == "spearman":
        return float(np.corrcoef(pd.Series(y).rank().to_numpy(), pd.Series(p).rank().to_numpy())[0, 1])
    return float(icc21(p, y))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--id-col", default="id")
    ap.add_argument("--cluster-col")
    ap.add_argument("--targets", required=True)
    ap.add_argument("--label-pattern", default="{target}")
    ap.add_argument("--pred-pattern", action="append", default=[])
    ap.add_argument("--metric", default="auroc")
    ap.add_argument("--binarize", type=float)
    ap.add_argument("--binarize-target", action="append", default=[])
    ap.add_argument("--model", action="append", required=True)
    ap.add_argument("--reference")
    ap.add_argument("--margin", type=float, default=0.0)
    ap.add_argument("--count-above", type=float)
    ap.add_argument("--micro", action="store_true")
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out")
    a = ap.parse_args()
    warnings.filterwarnings("ignore")

    targets = [t.strip() for t in a.targets.split(",") if t.strip()]
    metrics = [m.strip() for m in a.metric.split(",")]
    for m in metrics:
        if m not in HIGHER_IS_BETTER:
            sys.exit(f"unknown metric {m}")
    cuts = {t: a.binarize for t in targets}
    cuts.update({k: float(v) for k, v in (s.split("=", 1) for s in a.binarize_target)})
    pat = {"": "{target}"}
    for s in a.pred_pattern:
        name, _, p = s.rpartition("=") if "=" in s else ("", "", s)
        pat[name] = p
    models = dict(s.split("=", 1) for s in a.model)
    if a.reference and a.reference not in models:
        sys.exit(f"reference {a.reference} is not one of the models")

    lab = read(a.labels).drop_duplicates(a.id_col).set_index(a.id_col)
    preds = {n: read(f).drop_duplicates(a.id_col).set_index(a.id_col) for n, f in models.items()}
    ids = lab.index
    for n, d in preds.items():
        ids = ids.intersection(d.index)
    if len(ids) == 0:
        sys.exit("no case is common to the labels and all models")
    dropped = {n: int(len(d) - len(ids)) for n, d in preds.items()}
    lab = lab.loc[ids]
    Y = lab[[a.label_pattern.format(target=t) for t in targets]].to_numpy(float)
    P = {
        n: d.loc[ids, [pat.get(n, pat[""]).format(target=t) for t in targets]].to_numpy(float) for n, d in preds.items()
    }
    cl = lab[a.cluster_col].to_numpy() if a.cluster_col else np.arange(len(ids))

    def table(rows):
        """metric -> model -> per-target values (+ macro, optional micro and count)."""
        out = {}
        for m in metrics:
            for n in models:
                per = np.array([score(m, Y[rows, j], P[n][rows, j], cuts[t]) for j, t in enumerate(targets)])
                v = {"macro": np.nanmean(per) if np.isfinite(per).any() else np.nan, "per": per}
                if a.micro and m in ("auroc", "auprc"):
                    yb = np.concatenate(
                        [
                            (Y[rows, j] >= cuts[t]) if cuts[t] is not None else (Y[rows, j] > 0)
                            for j, t in enumerate(targets)
                        ]
                    ).astype(float)
                    yb[np.concatenate([~np.isfinite(Y[rows, j]) for j in range(len(targets))])] = np.nan
                    v["micro"] = score(m, yb, np.concatenate([P[n][rows, j] for j in range(len(targets))]), 0.5)
                if a.count_above is not None:
                    v["count"] = float((per > a.count_above).sum())
                out[(m, n)] = v
        return out

    point = table(np.arange(len(ids)))
    uc, inv = np.unique(cl, return_inverse=True)
    members = [np.flatnonzero(inv == i) for i in range(len(uc))]
    rng = np.random.default_rng(a.seed)
    boots = [table(np.concatenate([members[i] for i in rng.integers(0, len(uc), len(uc))])) for _ in range(a.bootstrap)]

    def ci(f):
        x = np.array([f(b) for b in boots], float)
        return (
            [float(v) for v in np.nanpercentile(x, [2.5, 97.5], axis=0).T.reshape(-1)]
            if x.ndim == 1
            else np.nanpercentile(x, [2.5, 97.5], axis=0)
        )

    res = {
        "n_cases": int(len(ids)),
        "n_clusters": int(len(uc)),
        "targets": targets,
        "bootstrap": a.bootstrap,
        "seed": a.seed,
        "cases_dropped_per_model": dropped,
        "reference": a.reference,
        "margin": a.margin,
        "metrics": {},
    }
    for m in metrics:
        sign = 1 if HIGHER_IS_BETTER[m] else -1
        block = {}
        for n in models:
            v = point[(m, n)]
            r = {
                "macro": float(v["macro"]),
                "macro_ci95": ci(lambda b: b[(m, n)]["macro"]),
                "per_target": {t: float(x) for t, x in zip(targets, v["per"])},
            }
            for k in ("micro", "count"):
                if k in v:
                    r[k] = float(v[k])
                    r[k + "_ci95"] = ci(lambda b: b[(m, n)][k])
            if a.reference and n != a.reference:
                ref = a.reference
                d = float(v["macro"] - point[(m, ref)]["macro"])
                lo, hi = ci(lambda b: b[(m, n)]["macro"] - b[(m, ref)]["macro"])
                blo, bhi = (lo, hi) if sign == 1 else (-hi, -lo)  # interval of "better by"
                # superior: better with the interval above 0. non-inferior: the interval excludes a deficit larger than
                # the margin (a small significant deficit inside the margin is still non-inferior). inferior: worse by
                # more than the margin. inconclusive: the interval is too wide to say.
                verdict = (
                    "superior"
                    if blo > 0
                    else (
                        "non-inferior (worse, within margin)"
                        if blo > -a.margin and bhi < 0
                        else "non-inferior" if blo > -a.margin else "inferior" if bhi < -a.margin else "inconclusive"
                    )
                )
                pl, ph = ci(lambda b: b[(m, n)]["per"] - b[(m, ref)]["per"])
                r["vs_reference"] = {
                    "macro_diff": d,
                    "macro_diff_ci95": [lo, hi],
                    "verdict": verdict,
                    "per_target_diff": {
                        t: [float(x - y), float(l), float(h)]
                        for t, x, y, l, h in zip(targets, v["per"], point[(m, ref)]["per"], pl, ph)
                    },
                }
                if "micro" in v:
                    r["vs_reference"]["micro_diff"] = float(v["micro"] - point[(m, ref)]["micro"])
                    r["vs_reference"]["micro_diff_ci95"] = ci(lambda b: b[(m, n)]["micro"] - b[(m, ref)]["micro"])
            block[n] = r
        res["metrics"][m] = block

    print(
        f"{len(ids)} cases in {len(uc)} clusters common to all models; {a.bootstrap} cluster bootstraps, seed {a.seed}"
    )
    if any(dropped.values()):
        print("cases not common to all models (dropped):", dropped)
    for m, block in res["metrics"].items():
        rows = []
        for n, r in block.items():
            row = {"model": n, f"macro {m}": f"{r['macro']:.3f} [{r['macro_ci95'][0]:.3f}, {r['macro_ci95'][1]:.3f}]"}
            if "micro" in r:
                row[f"micro {m}"] = f"{r['micro']:.3f} [{r['micro_ci95'][0]:.3f}, {r['micro_ci95'][1]:.3f}]"
            if "count" in r:
                row[f"targets > {a.count_above:g}"] = (
                    f"{int(r['count'])}/{len(targets)} [{r['count_ci95'][0]:.0f}, {r['count_ci95'][1]:.0f}]"
                )
            if "vs_reference" in r:
                v = r["vs_reference"]
                row[f"vs {a.reference}"] = (
                    f"{v['macro_diff']:+.3f} [{v['macro_diff_ci95'][0]:+.3f}, {v['macro_diff_ci95'][1]:+.3f}]"
                )
                row["verdict"] = v["verdict"]
            rows.append(row)
        print(f"\n{m}" + ("" if HIGHER_IS_BETTER[m] else " (lower is better)"))
        print(pd.DataFrame(rows).fillna("").to_string(index=False))
        print(pd.DataFrame({n: r["per_target"] for n, r in block.items()}).round(3).to_string())
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)
        print("\nwrote", a.out)


if __name__ == "__main__":
    main()

"""Patient-level ST resolution. Primary (STREAM-2 definition): STR in the lead with maximum baseline ST elevation; responder if >= 50%.
Also: sum-STR (all leads with baseline STE >= 0.1 mV) and maximum residual ST elevation on the post ECG. ST point selectable.
"""

import sys

import numpy as np
import pandas as pd

ANT = ["I", "aVL", "V1", "V2", "V3", "V4", "V5", "V6"]


def ecg_ok(E, min_leads=8):
    return E[(E.n_leads >= min_leads)]


def pick(E, L, tp):
    """best ECG per patient at a timepoint: most leads, then lowest residual."""
    d = E[E.timepoint == tp].sort_values(["n_leads", "resid"], ascending=[False, True], na_position="last")
    return d.drop_duplicates("patient_key")[["patient_key", "key", "n_leads"]]


def str_table(E, L, post="post_fibrinolysis", point="st60", min_ste=0.1, min_leads=8):
    Eo = ecg_ok(E, min_leads)
    b = pick(Eo, L, "baseline")
    p = pick(Eo, L, post)
    m = b.merge(p, on="patient_key", suffixes=("_b", "_p"))
    W = L.pivot_table(index="key", columns="lead", values=point)
    rows = []
    for _, r in m.iterrows():
        if r.key_b not in W.index or r.key_p not in W.index:
            continue
        sb, sp = W.loc[r.key_b], W.loc[r.key_p]
        both = sb.notna() & sp.notna()
        cand = sb[both & (sb.index != "aVR")]
        if len(cand) == 0:
            continue
        l = cand.idxmax()
        st0 = cand.max()
        rec = dict(
            patient_key=r.patient_key,
            key_b=r.key_b,
            key_p=r.key_p,
            max_lead=l,
            ste_b=st0,
            ste_p=sp[l],
            max_resid=sp[sb.index != "aVR"].max(),
            n_common=int(both.sum()),
        )
        if st0 >= min_ste:
            rec["str_max"] = 100 * (st0 - sp[l]) / st0
            s_leads = cand[cand >= min_ste].index
            sb_sum = sb[s_leads].clip(lower=0).sum()
            sp_sum = sp[s_leads].clip(lower=0).sum()
            rec["str_sum"] = 100 * (sb_sum - sp_sum) / sb_sum if sb_sum > 0 else np.nan
        rows.append(rec)
    return pd.DataFrame(rows)

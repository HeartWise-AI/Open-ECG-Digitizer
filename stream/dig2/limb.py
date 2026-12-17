"""Limb-lead consensus. Six limb leads = two independent signals (x = I, y = II). RANSAC over lead pairs on median beats:
inliers fit the model, outliers are flagged and their ST is rebuilt from the inliers."""

import itertools

import numpy as np

C = {"I": (1, 0), "II": (0, 1), "III": (-1, 1), "aVR": (-0.5, -0.5), "aVL": (1, -0.5), "aVF": (-0.5, 1)}


def consensus(beats, t0, thr=0.35):
    """beats: dict lead -> array (mm). Returns dict(inliers, outliers, x, y) or None."""
    L = [l for l in C if l in beats]
    if len(L) < 3:
        return None
    n = len(beats[L[0]])
    t = t0 + 0.002 * np.arange(n)
    w = ((t > -0.28) & (t < -0.06)) | ((t > 0.08) & (t < 0.45))
    B = {}
    for l in L:
        b = beats[l].astype(np.float32)[w]
        B[l] = b - np.nanmedian(b)
    fin = np.all([np.isfinite(B[l]) for l in L], axis=0) if len(L) else None
    # leads with too little data are left out of the fit
    use = [l for l in L if np.isfinite(B[l]).mean() > 0.6]
    if len(use) < 3:
        return None

    def rel(l, xx, yy):
        p = C[l][0] * xx + C[l][1] * yy
        e = B[l] - p
        ok = np.isfinite(e)
        if ok.sum() < 30:
            return 9.0
        return float(np.sqrt((e[ok] ** 2).mean()) / (np.sqrt((B[l][ok] ** 2).mean()) + 0.3))

    best = None
    for p, q in itertools.combinations(use, 2):
        M = np.array([C[p], C[q]], float)
        if abs(np.linalg.det(M)) < 0.2:
            continue
        Mi = np.linalg.inv(M)
        xx = Mi[0, 0] * B[p] + Mi[0, 1] * B[q]
        yy = Mi[1, 0] * B[p] + Mi[1, 1] * B[q]
        r = {l: rel(l, xx, yy) for l in use if l not in (p, q)}
        inl = [l for l, v in r.items() if v < thr]
        # a pair alone proves nothing: score counts only the leads it explains
        sc = (len(inl), -float(np.sum([r[l] for l in inl])) if inl else 0.0)
        if best is None or sc > best[0]:
            best = (sc, [p, q] + inl, xx, yy)
    if best is None or best[0][0] < 1:
        return dict(inliers=[], outliers=use, n_fit=0)
    inl = best[1]
    A = np.array([C[l] for l in inl], float)
    Y = np.array([np.nan_to_num(B[l]) for l in inl])
    xy = np.linalg.lstsq(A, Y, rcond=None)[0]
    r = {l: rel(l, xy[0], xy[1]) for l in use}
    inl = [l for l in use if r[l] < thr]
    return dict(
        inliers=inl,
        outliers=[l for l in use if l not in inl],
        n_fit=len(inl),
        rel={k: round(v, 3) for k, v in r.items()},
    )


def rebuild(st, inl):
    """st: dict lead -> ST value. Least-squares x, y from inlier leads; returns dict lead -> rebuilt value for all six."""
    use = [l for l in inl if l in st and np.isfinite(st[l])]
    if len(use) < 2:
        return {}
    A = np.array([C[l] for l in use], float)
    Y = np.array([st[l] for l in use], float)
    if np.linalg.matrix_rank(A) < 2:
        return {}
    xy = np.linalg.lstsq(A, Y, rcond=None)[0]
    return {l: float(C[l][0] * xy[0] + C[l][1] * xy[1]) for l in C}

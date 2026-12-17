"""Core page parser: dense maps -> scale, row tracks, sub-pixel trace per row. No page template."""

import json
import os

import numpy as np
from scipy import ndimage as ndi
from scipy.signal import find_peaks

M = "/volume/str_ai_alberta/dig2/maps"


def load(key, flip=False, rot=0):
    d = json.load(open(f"{M}/{key}.json"))
    if os.path.exists(f"{M}/{key}.png"):
        import cv2

        im = cv2.imread(f"{M}/{key}.png")
        S, G, T = im[..., 0], im[..., 1], im[..., 2]
    else:
        z = np.load(f"{M}/{key}.npz")
        S, G, T = z["sig"], z["grid"], z["text"]
    if flip:
        S, G, T = S[::-1, ::-1], G[::-1, ::-1], T[::-1, ::-1]
    if rot:
        S, G, T = np.rot90(S, rot), np.rot90(G, rot), np.rot90(T, rot)
    return np.ascontiguousarray(S), np.ascontiguousarray(G), np.ascontiguousarray(T), d


def _ac_axis(G, axis, tile=512):
    """mean autocorrelation of per-tile grid profiles along axis (0: y pitch, 1: x pitch)."""
    H, W = G.shape
    g = G.astype(np.float32) / 255
    acc = None
    n = 0
    L = 512
    for y in range(0, H - tile + 1, tile // 2):
        for x in range(0, W - tile + 1, tile // 2):
            t = g[y : y + tile, x : x + tile]
            if t.mean() < 0.01:
                continue
            p = t.sum(1 - axis)
            p = p - ndi.uniform_filter1d(p, 101)
            f = np.fft.rfft(p * np.hanning(len(p)), 2 * tile)
            a = np.fft.irfft(np.abs(f) ** 2)[: L // 1]
            if a[0] > 0:
                a = a / a[0]
                acc = a if acc is None else acc + a
                n += 1
    return (acc / n, n) if n else (None, 0)


def pitch(G):
    """returns px per mm in x and y, and a quality value in 0..1 (autocorrelation at the 5 mm lag).
    Prior: the long side of the page is 230-330 mm, so 5 mm is close to long_side/60."""
    out = []
    q = []
    prior = max(G.shape) / 297.0 * 5
    for axis in (1, 0):
        a, n = _ac_axis(G, axis)
        if a is None:
            out.append(np.nan)
            q.append(0.0)
            continue
        lo, hi = 25, 95
        pk, _ = find_peaks(a[: hi + 5], prominence=0.01)
        pk = pk[(pk >= lo) & (pk <= hi)]
        pk2 = pk[(pk >= 0.72 * prior) & (pk <= 1.40 * prior)]
        if len(pk2):
            pk = pk2
        if len(pk) == 0:
            out.append(np.nan)
            q.append(0.0)
            continue
        mx = a[pk].max()
        strong = pk[a[pk] >= (0.85 * mx if mx > 0 else mx)]
        l = strong.min() if len(strong) else pk[np.argmax(a[pk])]
        # refine on the 4th multiple, where one pixel of error counts 4 times less
        m = 4 * l
        w = max(3, int(0.06 * m))
        seg = a[max(m - w, 1) : m + w + 1]
        lr = (max(m - w, 1) + int(np.argmax(seg))) / 4 if len(seg) else float(l)
        out.append(lr / 5.0)
        q.append(float(a[l]))
    if abs(out[0] - out[1]) / max(out[0], out[1], 1e-6) > 0.06 and min(q) < 0.8 * max(q):
        b = out[0] if q[0] >= q[1] else out[1]  # square grid: keep the axis with the cleaner lattice
        out = [b, b]
    return out[0], out[1], min(q)


def clean(S, thr=90, min_area=25):
    B = S > thr
    lab, n = ndi.label(B, structure=np.ones((3, 3)))
    if n == 0:
        return B
    a = ndi.sum(B, lab, np.arange(1, n + 1))
    keep = np.zeros(n + 1, bool)
    keep[1:] = a >= min_area
    return keep[lab]


def row_tracks(B, ppm):
    """find row centre lines from local density of trace pixels. Returns list of (xs, ys)."""
    H, W = B.shape
    win = int(20 * ppm)
    step = int(5 * ppm)
    sig = 1.0 * ppm
    cols = []
    cs = np.concatenate([np.zeros((H, 1), np.int32), np.cumsum(B, 1, dtype=np.int32)], 1)
    tracks = []  # dict(xs, ys, last)
    for x0 in range(0, max(W - win, 1), step):
        h = (cs[:, min(x0 + win, W)] - cs[:, x0]).astype(np.float32)
        hs = ndi.gaussian_filter1d(h, sig)
        pk, pr = find_peaks(hs, height=0.03 * win, distance=int(6 * ppm), prominence=0.02 * win)
        xc = x0 + win / 2
        used = set()
        for y in pk[np.argsort(-hs[pk])]:
            best = None
            bd = 3.0 * ppm
            for ti, t in enumerate(tracks):
                if ti in used or xc - t["xs"][-1] > 3 * step:
                    continue
                d = abs(t["ys"][-1] - y)
                if d < bd:
                    bd = d
                    best = ti
            if best is None:
                tracks.append(dict(xs=[xc], ys=[float(y)]))
                used.add(len(tracks) - 1)
            else:
                tracks[best]["xs"].append(xc)
                tracks[best]["ys"].append(float(y))
                used.add(best)
    out = [t for t in tracks if t["xs"][-1] - t["xs"][0] >= 12 * ppm]
    return out


def runs_in_col(col, thr):
    m = col > thr
    if not m.any():
        return []
    d = np.diff(np.concatenate([[0], m.view(np.int8), [0]]))
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0] - 1))


def trace_row(S, xs, cs, up, dn, ppm, thr=45, gap_cols=None):
    """Follow the trace along a row. xs: column range, cs: row centre per column, up/dn: band half-sizes (px) per column.
    Dynamic programming over vertical runs. Returns y (float, NaN if none), ytop, ybot per column."""
    n = len(xs)
    gap_cols = gap_cols or int(2.0 * ppm)
    R = []  # per column list of (a, b, weight, centroid)
    for i, x in enumerate(xs):
        y0 = max(int(cs[i] - up[i]), 0)
        y1 = min(int(cs[i] + dn[i]) + 1, S.shape[0])
        col = S[y0:y1, x]
        rr = []
        for a, b in runs_in_col(col, thr):
            w = col[a : b + 1].astype(np.float32)
            c = float((np.arange(a, b + 1) * w).sum() / w.sum()) + y0
            rr.append((a + y0, b + y0, min(float(w.sum()) / 255, 3 * ppm), c))
        R.append(rr)
    score = [[0.0] * len(r) for r in R]
    back = [[None] * len(r) for r in R]
    bestprev = []  # list of (i, j, score) for recent columns
    for i in range(n):
        for j, (a, b, w, c) in enumerate(R[i]):
            near = -0.05 * abs(c - cs[i]) / ppm
            bs = 0.0
            bk = None
            for ii in range(max(0, i - gap_cols), i):
                dx = i - ii - 1
                for jj, (a2, b2, w2, c2) in enumerate(R[ii]):
                    gy = max(a - b2, a2 - b, 0)
                    pen = 0.02 * gy + 0.1 * dx
                    if gy > 0.3 * ppm + 3 * dx * 2 + 6:
                        continue
                    v = score[ii][jj] - pen
                    if v > bs:
                        bs = v
                        bk = (ii, jj)
            score[i][j] = bs + w + near
            back[i][j] = bk
    y = np.full(n, np.nan, np.float32)
    yt = y.copy()
    yb = y.copy()
    # keep every chain: best end in the free columns, walk back, then continue to the left of that chain
    hi = n - 1
    while hi >= 0:
        be = None
        bv = 0.0
        for i in range(hi, -1, -1):
            for j in range(len(R[i])):
                if score[i][j] > bv:
                    bv = score[i][j]
                    be = (i, j)
        if be is None:
            break
        first = be[0]
        right = be[0]
        while be is not None:
            i, j = be
            a, b, w, c = R[i][j]
            y[i] = c
            yt[i] = a
            yb[i] = b
            first = i
            be = back[i][j]
        # chains found earlier may start to the right of 'right'; move on to the left of this chain
        hi = first - 1
        # a later pass must not reuse scores that began inside this chain: restart scores left of it are already independent
    return y, yt, yb


def rows_from_tracks(tr, H, W, ppm, extend=True):
    """per-track column arrays + band limits from neighbouring tracks."""
    out = []
    grid_x = np.arange(W)
    C = []
    for t in tr:
        c = np.interp(grid_x, t["xs"], t["ys"], left=np.nan, right=np.nan)
        C.append(c)
    C = [c for c in C if np.isfinite(c).any()]  # a one-point track has no column inside the page grid
    C = np.array(C) if C else np.zeros((0, W))
    order = np.argsort(np.nanmedian(C, axis=1)) if len(C) else []
    spans = [(np.where(~np.isnan(c))[0][[0, -1]], np.nanmedian(c)) for c in C]
    for k in order:
        c = C[k]
        ok = ~np.isnan(c)
        x0, x1 = np.where(ok)[0][[0, -1]]
        # a row usually spans like its neighbours: search there too (the tracker may have started late)
        for (a_, b_), ym in (spans if extend else []):
            ov = min(x1, b_) - max(x0, a_)
            if ov > 0.5 * min(x1 - x0, b_ - a_) and abs(ym - np.nanmedian(c)) < 80 * ppm:
                if a_ < x0 and x0 - a_ < 200 * ppm:
                    x0 = a_
                if b_ > x1 and b_ - x1 < 200 * ppm:
                    x1 = b_
        x0 = max(int(x0 - 12 * ppm), 0)
        x1 = min(int(x1 + 12 * ppm), W - 1)
        xs = np.arange(x0, x1 + 1)
        cc = np.interp(xs, grid_x[ok], c[ok])
        others = np.delete(C, k, axis=0)[:, xs] if len(C) > 1 else np.zeros((0, len(xs)))
        d = others - cc
        above = np.where(d < 0, -d, np.inf).min(axis=0) if len(others) else np.full(len(xs), np.inf)
        below = np.where(d > 0, d, np.inf).min(axis=0) if len(others) else np.full(len(xs), np.inf)
        up = np.minimum(np.nan_to_num(above, nan=np.inf) * 0.60, 30 * ppm)
        dn = np.minimum(np.nan_to_num(below, nan=np.inf) * 0.60, 30 * ppm)
        out.append(dict(xs=xs, c=cc, up=up, dn=dn))
    return out


def parse_rows(key, flip=False):
    S, G, T, d = load(key, flip)
    px, py, q = pitch(G)
    ppm = np.nanmean([px, py]) if not np.isnan([px, py]).all() else 10.0
    B = clean(S)
    tr = row_tracks(B, ppm)
    rows = rows_from_tracks(tr, *S.shape, ppm)
    for r in rows:
        r["y"], r["yt"], r["yb"] = trace_row(S, r["xs"], r["c"], r["up"], r["dn"], ppm)
    return dict(S=S, G=G, T=T, meta=d, px=px, py=py, q=q, ppm=ppm, rows=rows)


# ---------- merge split tracks, reject non-ECG rows ----------
def merge_tracks(tr, ppm, gap_mm=15.0, dy_mm=7.0):
    tr = sorted(tr, key=lambda t: t["xs"][0])
    out = []
    for t in tr:
        best = None
        bd = 1e9
        for o in out:
            gap = t["xs"][0] - o["xs"][-1]
            if -4 * ppm <= gap <= gap_mm * ppm:
                d = abs(np.median(t["ys"][:3]) - np.median(o["ys"][-3:]))
                if d < dy_mm * ppm and d < bd:
                    best = o
                    bd = d
        if best is None:
            out.append(dict(xs=list(t["xs"]), ys=list(t["ys"])))
        else:
            keep = [i for i, x in enumerate(t["xs"]) if x > best["xs"][-1]]
            best["xs"] += [t["xs"][i] for i in keep]
            best["ys"] += [t["ys"][i] for i in keep]
    return out


# ---------- QRS detection on one row ----------
def qrs_row(r, px, py):
    """returns column indices of QRS complexes on a traced row (row dict with y, yt, yb)."""
    y, yt, yb = r["y"], r["yt"], r["yb"]
    ok = np.isfinite(y)
    if ok.sum() < 20 * px:
        return np.array([], int)
    idx = np.arange(len(y))
    yi = np.interp(idx, idx[ok], y[ok])
    ext = np.nan_to_num((yb - yt), nan=0.0) / py  # vertical stroke height, mm
    dy = np.abs(np.gradient(ndi.gaussian_filter1d(yi, 0.15 * px))) * px / py  # slope, mm per mm
    v = np.maximum(ext, 0.6 * dy)
    v = ndi.gaussian_filter1d(v, 0.3 * px)
    w = int(40 * px)
    lm = ndi.maximum_filter1d(v, w)
    thr = np.maximum(0.40 * lm, 0.8)
    pk, _ = find_peaks(v, distance=int(7.0 * px))
    return pk[v[pk] > thr[pk]]


def is_ecg_row(r, px, py):
    q = qrs_row(r, px, py)
    L = len(r["y"]) / px
    return len(q) >= max(2, 0.012 * L) and np.isfinite(r["y"]).mean() > 0.4, q


def lattice_peak(G, target, tol=0.08):
    """is there a grid autocorrelation peak near the lag `target` (5 mm in px)? Returns the lag or None."""
    a, n = _ac_axis(G, 1)
    if a is None:
        return None
    pk, _ = find_peaks(a[: min(len(a), 130)], prominence=0.005)
    pk = pk[np.abs(pk - target) <= tol * target]
    return float(pk[np.argmax(a[pk])]) if len(pk) else None


def _slice(r, a, b):
    o = {k: r[k][a:b] for k in ("xs", "c", "up", "dn", "y", "yt", "yb")}
    return o


def split_gaps(r, px, py, gap_mm=3.0, jump_mm=4.0):
    """cut a traced row at real gaps and at vertical steps across a break; trim each part to its traced span."""
    ok = np.where(np.isfinite(r["y"]))[0]
    if len(ok) < 2:
        return []
    cuts = [0]
    d = np.diff(ok)
    for i in np.where(d > 1)[0]:
        g = d[i] / px
        j = abs(r["y"][ok[i + 1]] - r["y"][ok[i]]) / py
        if g >= gap_mm or (g >= 0.8 and j >= jump_mm):
            cuts.append(i + 1)
    cuts.append(len(ok))
    return [_slice(r, ok[cuts[i]], ok[cuts[i + 1] - 1] + 1) for i in range(len(cuts) - 1)]


def _beat_at(r, c, px, py, speed):
    y = r["y"]
    n = len(y)
    w0, w1 = int(c - 0.08 * px * speed), int(c + 0.36 * px * speed)
    if w0 < 0 or w1 >= n:
        return None
    v = y[w0:w1].astype(np.float64)
    if np.isfinite(v).mean() < 0.7:
        return None
    i = np.arange(len(v))
    ok = np.isfinite(v)
    v = np.interp(i, i[ok], v[ok])
    return -(v - np.median(v)) / py


def split_changes(r, px, py, speed=25.0):
    """two leads on one strip: cut where the beat shape changes for good. Returns a list of parts."""
    q = r.get("q", np.array([], int))
    if len(q) < 4 or len(r["y"]) < 70 * px:
        return [r]
    B = [(c, _beat_at(r, c, px, py, speed)) for c in q]
    B = [(c, b) for c, b in B if b is not None]
    if len(B) < 4:
        return [r]
    n = min(len(b) for _, b in B)
    M = np.array([b[:n] for _, b in B])
    best = None
    for j in range(2, len(B) - 1):
        L, R_ = np.median(M[:j], 0), np.median(M[j:], 0)
        d = np.sqrt(((L - R_) ** 2).mean()) / max(np.sqrt((L**2).mean()), np.sqrt((R_**2).mean()), 0.25)
        if best is None or d > best[0]:
            best = (d, j)
    if best is None or best[0] < 0.75:
        return [r]
    j = best[1]
    cut = (B[j - 1][0] + B[j][0]) // 2
    a = _slice(r, 0, cut)
    b = _slice(r, cut, len(r["y"]))
    a["q"] = q[q < cut]
    b["q"] = q[q >= cut] - cut
    return split_changes(a, px, py, speed) + split_changes(b, px, py, speed)


ROW_MODEL = (
    None  # optional callable(key, flip, rot, rows, ppm): replaces r["y"] in place (campaign T2 row trace follower)
)


def parse_page(key, flip=False, thr_cov=0.4, rot=0, px_force=None, mode="row"):
    S, G, T, d = load(key, flip, rot)
    px, py, q = pitch(G)
    if px_force:
        px = py = px_force
    if np.isnan(px) and np.isnan(py):
        px = py = 10.0
    elif np.isnan(px):
        px = py
    elif np.isnan(py):
        py = px
    if abs(px - py) / max(px, py) > 0.08:  # low-quality axis: trust the stronger square-grid assumption
        px = py = max(px, py) if min(px, py) < 6 else (px + py) / 2
    ppm = (px + py) / 2
    B = clean(S)
    if mode == "seg":
        tr = merge_tracks(row_tracks(B, ppm), ppm, 6.0, 2.5)
        rows = rows_from_tracks(tr, *S.shape, ppm, extend=False)
    else:
        tr = merge_tracks(row_tracks(B, ppm), ppm)
        rows = rows_from_tracks(tr, *S.shape, ppm)
    keep = []
    for r in rows:
        r["y"], r["yt"], r["yb"] = trace_row(S, r["xs"], r["c"], r["up"], r["dn"], ppm)
    if ROW_MODEL is not None and rows:
        ROW_MODEL(key, flip, rot, rows, ppm)
    for r in rows:
        if mode == "seg":
            for g in split_gaps(r, px, py):
                if len(g["y"]) < 20 * px:
                    continue
                g["q"] = qrs_row(g, px, py)
                for h in split_changes(g, px, py):
                    if len(h["y"]) >= 20 * px and len(h["q"]) >= 2:
                        keep.append(h)
        else:
            ok, qs = is_ecg_row(r, px, py)
            if ok:
                r["q"] = qs
                keep.append(r)
    return dict(S=S, G=G, T=T, meta=d, px=px, py=py, q=q, ppm=ppm, rows=keep)


# ---------- median beat and ST on one lead segment ----------
def median_beat(r, i0, i1, px, py, speed=25.0, pre=0.30, post=0.60, dt=0.002):
    """lead segment = columns i0..i1 of row r. Returns t (s), beat (mm, up positive, median-centred), n beats, spread."""
    y = r["y"]
    q = r["q"][(r["q"] >= i0) & (r["q"] < i1)]
    if len(q) == 0:
        return None
    cps = px * speed  # columns per second
    t = np.arange(-pre, post, dt)
    # align each beat on its steepest point inside the QRS
    stack = []
    idx = np.arange(len(y))
    ok = np.isfinite(y)
    yi = np.interp(idx, idx[ok], y[ok])
    for c in q:
        lo = max(int(c - 0.06 * cps), 0)
        hi = min(int(c + 0.06 * cps), len(y) - 1)
        g = np.abs(np.gradient(ndi.gaussian_filter1d(yi[lo : hi + 1], 0.1 * px)))
        c0 = lo + int(np.argmax(g)) if len(g) else c
        cols = c0 + t * cps
        v = np.interp(cols, idx, np.where(ok, y, np.nan))
        v[(cols < i0) | (cols >= i1)] = np.nan
        stack.append(-v / py)
    A = np.array(stack)
    with np.errstate(all="ignore"):
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            med = np.nanmedian(A, axis=0)
            # remove per-beat offset on the pre-QRS part so that drift does not blur the median
            base = np.nanmedian(A[:, (t > -0.12) & (t < -0.04)], axis=1, keepdims=True)
            A2 = A - base
            med = np.nanmedian(A2, axis=0)
            sp = np.nanmedian(np.abs(A2 - med), axis=0)
            cnt = np.isfinite(A2).sum(0)
    return dict(t=t, b=med, sp=sp, cnt=cnt, n=len(q), stack=A2)


def fiducials(mb, thr_frac=0.08, floor=14.0):
    """QRS onset and J on a median beat. Slope in mm/s. Returns onset_t, j_t or None."""
    t, b = mb["t"], mb["b"]
    dt = t[1] - t[0]
    ok = np.isfinite(b)
    if ok.sum() < 0.5 * len(b):
        return None
    bi = np.interp(t, t[ok], b[ok])
    s = np.abs(np.gradient(ndi.gaussian_filter1d(bi, 0.004 / dt), dt))
    z = np.argmin(np.abs(t))
    w = (t > -0.06) & (t < 0.09)
    pk = np.where(w)[0][np.argmax(s[w])]
    thr = max(thr_frac * s[pk], floor)
    need = max(int(0.010 / dt), 1)
    on = pk
    while on > need and not (s[on - need : on] < thr).all():
        on -= 1
    j = pk
    n = len(t)
    while j < n - need - 1 and not (s[j : j + need] < thr).all():
        j += 1
    return float(t[max(on - need // 2, 0)]), float(t[min(j + need // 2, n - 1)])


def st_values(mb, on, j, points=(0.0, 0.02, 0.04, 0.06, 0.08)):
    t, b = mb["t"], mb["b"]
    w = (t > on - 0.030) & (t < on - 0.008)
    base = np.nanmedian(b[w])
    out = {}
    for p in points:
        k = np.argmin(np.abs(t - (j + p)))
        lo, hi = max(k - 2, 0), k + 3
        out[int(round(p * 1000))] = float(np.nanmedian(b[lo:hi]) - base)
    return out, float(base)


# ---------- group-level QRS: rows printed at the same time share their beats ----------
def row_activity(r, px, py, W):
    """fast-activity signal of a row on page columns (length W): vertical strokes and steep slope, NaN-safe."""
    y, yt, yb = r["y"], r["yt"], r["yb"]
    ok = np.isfinite(y)
    idx = np.arange(len(y))
    yi = np.interp(idx, idx[ok], y[ok])
    ext = np.nan_to_num(yb - yt, nan=0.0) / py
    hp = yi - ndi.gaussian_filter1d(yi, 1.6 * px)  # remove ST-T: ~60 ms high-pass at 25 mm/s
    dy = np.abs(np.gradient(ndi.gaussian_filter1d(hp, 0.12 * px))) * px / py
    v = ndi.gaussian_filter1d(np.maximum(ext, 0.7 * dy), 0.3 * px)
    out = np.zeros(W, np.float32)
    out[r["xs"]] = v
    return out


def group_rows(rows, px, py, W):
    n = len(rows)
    A = [row_activity(r, px, py, W) for r in rows]
    par = list(range(n))

    def f(a):
        while par[a] != a:
            a = par[a]
        return a

    for i in range(n):
        for j in range(i + 1, n):
            lo = max(rows[i]["xs"][0], rows[j]["xs"][0])
            hi = min(rows[i]["xs"][-1], rows[j]["xs"][-1])
            if hi - lo < 30 * px:
                continue
            a, b = A[i][lo:hi], A[j][lo:hi]
            if a.std() < 1e-6 or b.std() < 1e-6:
                continue
            # activity peaks must coincide: correlate after normalising each row by a local max
            la = a / (ndi.maximum_filter1d(a, int(40 * px)) + 0.3)
            lb = b / (ndi.maximum_filter1d(b, int(40 * px)) + 0.3)
            if np.corrcoef(la, lb)[0, 1] > 0.35:
                par[f(i)] = f(j)
    g = {}
    for i in range(n):
        g.setdefault(f(i), []).append(i)
    G_ = list(g.values())
    # second pass: groups printed at the same time have the same beats
    changed = True
    while changed and len(G_) > 1:
        changed = False
        Qs = [group_qrs(A, m, px)[0] for m in G_]
        for a_ in range(len(G_)):
            for b_ in range(a_ + 1, len(G_)):
                qa, qb = Qs[a_], Qs[b_]
                ra = [rows[i]["xs"] for i in G_[a_]]
                rb = [rows[i]["xs"] for i in G_[b_]]
                lo = max(min(x[0] for x in ra), min(x[0] for x in rb))
                hi = min(max(x[-1] for x in ra), max(x[-1] for x in rb))
                if hi - lo < 30 * px:
                    continue
                qa = qa[(qa >= lo) & (qa <= hi)]
                qb = qb[(qb >= lo) & (qb <= hi)]
                if len(qa) < 3 or len(qb) < 3:
                    continue
                d = np.abs(qa[:, None] - qb[None, :]).min(1) <= 2.0 * px
                d2 = np.abs(qb[:, None] - qa[None, :]).min(1) <= 2.0 * px
                if d.mean() >= 0.75 and d2.mean() >= 0.75:
                    G_[a_] = G_[a_] + G_[b_]
                    del G_[b_]
                    changed = True
                    break
            if changed:
                break
    return G_, A


def rr_autocorr(L, cps):
    """RR estimate (columns) from the autocorrelation of the fused activity. Returns (rr, strength) or (None, 0)."""
    nz = np.where(L > 0)[0]
    if len(nz) < 1.5 * cps:
        return None, 0.0
    x = L[nz[0] : nz[-1] + 1]
    x = x - x.mean()
    n = len(x)
    a = np.fft.irfft(np.abs(np.fft.rfft(x, 2 * n)) ** 2)[: min(int(2.4 * cps), n - 1)]
    if a[0] <= 0:
        return None, 0.0
    a = a / a[0]
    lo = int(0.28 * cps)
    pk, _ = find_peaks(a[lo:], prominence=0.04)
    if len(pk) == 0:
        return None, 0.0
    pk = pk + lo
    if a[pk].max() <= 0:
        return None, 0.0
    c = pk[a[pk] >= 0.75 * a[pk].max()]
    return float(c[0]), float(a[c[0]])


def group_qrs(A, members, px, speed=25.0, hr=None):
    """fused QRS columns for a group of simultaneous rows. Beats must fit the rhythm: RR from printed HR and autocorrelation."""
    L = np.zeros_like(A[members[0]])
    for i in members:
        a = A[i]
        L += a / (ndi.maximum_filter1d(a, int(40 * px)) + 0.5)
    L /= max(len(members), 1)
    L = ndi.gaussian_filter1d(L, 0.3 * px)
    cps = px * speed
    pk, _ = find_peaks(L, distance=int(0.20 * cps), height=0.15)
    if len(pk) == 0:
        return pk, L
    ref = np.median(np.sort(L[pk])[-max(len(pk) // 2, 1) :])
    pk = pk[L[pk] > 0.40 * ref]
    ra, st = rr_autocorr(L, cps)
    rr = None
    if hr:
        rh = 60.0 / hr * cps
        rr = rh if (ra is None or st < 0.4 or abs(ra - rh) <= 0.25 * rh) else ra
    elif ra is not None and st >= 0.25:
        rr = ra
    md = 0.62 * rr if rr else 0.26 * cps
    keep = []
    for p in pk[np.argsort(-L[pk])]:
        if all(abs(p - q) >= md for q in keep):
            keep.append(p)
    out = np.array(sorted(keep), int)
    if rr is None and len(out) > 1:
        o2 = []
        for p in out:  # no rhythm estimate: T-wave rejection only
            if o2 and 0.18 * cps < p - o2[-1] < 0.46 * cps and L[p] < 0.7 * L[o2[-1]]:
                continue
            o2.append(p)
        out = np.array(o2, int)
    return out, L


def lead_beats(r, Q, xa, xb, px, py, speed=25.0, pre=0.30, post=0.60, dt=0.002):
    """median beat of the part of row r between page columns xa..xb, on the group's QRS columns Q."""
    x0 = r["xs"][0]
    y = r["y"]
    n = len(y)
    idx = np.arange(n) + x0
    ok = np.isfinite(y)
    if ok.sum() < 5:
        return None
    cps = px * speed
    t = np.arange(-pre, post, dt)
    st = []
    for c in Q:
        if not (xa <= c < xb):
            continue
        cols = c + t * cps
        v = np.interp(cols, idx[ok], y[ok])
        # gaps stay gaps: no interpolation across more than 1 mm
        gi = np.searchsorted(idx[ok], cols)
        gi = np.clip(gi, 1, ok.sum() - 1)
        gap = idx[ok][gi] - idx[ok][gi - 1]
        v[gap > 1.0 * px] = np.nan
        v[(cols < xa) | (cols >= xb) | (cols < idx[ok][0]) | (cols > idx[ok][-1])] = np.nan
        qz = np.abs(t) < 0.04
        if np.isfinite(v[qz]).mean() < 0.5:  # a beat needs its QRS on the trace
            continue
        st.append(-v / py)
    if not st:
        return None
    A = np.array(st)
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        base = np.nanmedian(A[:, (t > -0.11) & (t < -0.05)], axis=1, keepdims=True)
        base = np.where(np.isfinite(base), base, np.nanmedian(base))
        A2 = A - base
        med = np.nanmedian(A2, axis=0)
        sp = np.nanmedian(np.abs(A2 - med), axis=0)
    return dict(t=t, b=med, sp=sp, cnt=np.isfinite(A2).sum(0), n=A.shape[0], stack=A2)


def global_fiducials(mbs, thr_frac=0.10, floor=0.06):
    """QRS onset and offset from all leads of one time column (sum of normalised slopes)."""
    t = mbs[0]["t"]
    dt = t[1] - t[0]
    g = np.zeros_like(t)
    n = 0
    for m in mbs:
        ok = np.isfinite(m["b"])
        if ok.sum() < 0.5 * len(t):
            continue
        bi = np.interp(t, t[ok], m["b"][ok])
        s = np.abs(np.gradient(ndi.gaussian_filter1d(bi, 0.003 / dt), dt))
        w = (t > -0.08) & (t < 0.12)
        g += s / (s[w].max() + 1e-6)
        n += 1
    if n == 0:
        return None
    g /= n
    w = np.where((t > -0.08) & (t < 0.12))[0]
    pk = w[np.argmax(g[w])]
    thr = max(thr_frac * g[pk], floor)
    need = max(int(0.010 / dt), 1)
    on = pk
    while on > need and not (g[on - need : on] < thr).all():
        on -= 1
    j = pk
    while j < len(t) - need - 1 and not (g[j : j + need] < thr).all():
        j += 1
    return float(t[on]), float(t[j])

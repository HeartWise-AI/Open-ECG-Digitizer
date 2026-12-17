"""Pipeline-independent digitizer scorer.

Input per record:
  true  : array (12, N) in mV at fs_true (lead order LEADS)
  dig   : dict lead -> (fs, 1-D array in mV, NaN where nothing was read). Any time origin: each lead is aligned to
          the true lead by cross-correlation, because page layouts place leads at different times.
Per lead it reports alignment lag, Pearson r, SNR (dB), lead identity (best-matching true lead), and ST at J and J+60
read on BOTH signals with the SAME beats, the SAME J (from the true 12-lead) and the SAME PR baseline window.
So the ST error is digitization error only, not disagreement about where J is.
"""

import numpy as np
from scipy import ndimage as ndi
from scipy.signal import find_peaks, resample_poly

LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
ST_OK_MV = 0.05


def _resample(x, fs_in, fs_out):
    """resample a NaN-gapped signal by linear interpolation onto the fs_out grid (keeps NaN gaps)."""
    n = len(x)
    t_in = np.arange(n) / fs_in
    t_out = np.arange(int(np.floor((n - 1) / fs_in * fs_out)) + 1) / fs_out
    ok = np.isfinite(x)
    if ok.sum() < 2:
        return np.full(len(t_out), np.nan)
    y = np.interp(t_out, t_in[ok], x[ok])
    # restore gaps longer than 2 input samples
    idx = np.searchsorted(t_in[ok], t_out).clip(1, ok.sum() - 1)
    gap = t_in[ok][idx] - t_in[ok][idx - 1]
    y[gap > 2.5 / fs_in] = np.nan
    y[(t_out < t_in[ok][0]) | (t_out > t_in[ok][-1])] = np.nan
    return y


def _segments(x, min_len):
    """finite runs of x with at least min_len samples: list of (start, stop)."""
    ok = np.isfinite(x).astype(np.int8)
    d = np.diff(np.concatenate([[0], ok, [0]]))
    a, b = np.where(d == 1)[0], np.where(d == -1)[0]
    return [(i, j) for i, j in zip(a, b) if j - i >= min_len]


def best_window(seg, ref):
    """(lag, rho, a, b): when the read stretch is longer than the truth (page margin, small time-base error),
    use the sub-window seg[a:b] (90% of the truth length) that matches best. Otherwise a, b = 0, len(seg)."""
    n, m = len(seg), len(ref)
    if n <= m:
        k, r = _best_lag(seg, ref)
        return k, r, 0, n
    m2 = int(0.9 * m)
    best = (None, -2.0, 0, m2)
    for a in range(0, n - m2 + 1, max(1, (n - m2) // 60)):
        k, r = _best_lag(seg[a : a + m2], ref)
        if k is not None and r > best[1]:
            best = (k, r, a, a + m2)
    return best


def _best_lag(seg, ref, max_lag=None):
    """lag L (samples) so that seg[k] ~ ref[k + L]; normalised cross-correlation over full overlap."""
    s = seg - seg.mean()
    n = len(s)
    m = len(ref)
    if n > m or n < 10:
        return None, -1.0
    best = (None, -2.0)
    # FFT correlation of s against every window of ref
    r = ref - 0.0
    c = np.correlate(r, s, mode="valid")  # length m - n + 1
    cs = np.concatenate([[0], np.cumsum(r)])
    cs2 = np.concatenate([[0], np.cumsum(r * r)])
    w_sum = cs[n:] - cs[:-n]
    w_sq = cs2[n:] - cs2[:-n]
    w_var = np.maximum(w_sq - w_sum**2 / n, 1e-12)
    rho = c / (np.sqrt(w_var) * np.sqrt((s * s).sum()) + 1e-12)
    k = int(np.argmax(rho))
    return k, float(rho[k])


def true_fiducials(true, fs):
    """R peaks and global QRS onset / J (seconds relative to R) from the true 12-lead."""
    x = np.nan_to_num(true)
    act = np.abs(np.diff(x, axis=1)).sum(0)
    act = ndi.gaussian_filter1d(act, 0.01 * fs)
    pk, _ = find_peaks(act, distance=int(0.30 * fs), height=0.35 * np.percentile(act, 99.5))
    pre, post = int(0.30 * fs), int(0.60 * fs)
    pk = pk[(pk > pre) & (pk < x.shape[1] - post)]
    if len(pk) < 2:
        return pk, None, None
    # re-centre each R on the max of activity, then median beats -> global onset and offset
    B = np.stack([x[:, p - pre : p + post] for p in pk])  # beats, leads, time
    med = np.median(B, 0)
    sl = np.abs(np.gradient(ndi.gaussian_filter1d(med, 0.003 * fs, axis=1), axis=1)) * fs
    g = (sl / (sl[:, pre - int(0.08 * fs) : pre + int(0.12 * fs)].max(1, keepdims=True) + 1e-9)).mean(0)
    w = np.arange(pre - int(0.08 * fs), pre + int(0.12 * fs))
    pkk = w[np.argmax(g[w])]
    thr = max(0.10 * g[pkk], 0.06)
    need = max(int(0.010 * fs), 1)
    on = pkk
    while on > need and not (g[on - need : on] < thr).all():
        on -= 1
    j = pkk
    while j < len(g) - need - 1 and not (g[j : j + need] < thr).all():
        j += 1
    return pk, (on - pre) / fs, (j - pre) / fs


def _st(sig, fs, beats, on, j, offs=(0.0, 0.06)):
    """ST at J+off minus PR baseline, on the median of the given beats (beats = R sample indices into sig)."""
    pre, post = int(0.30 * fs), int(0.60 * fs)
    W = [sig[p - pre : p + post] for p in beats if p - pre >= 0 and p + post <= len(sig)]
    if not W:
        return {}, 0
    W = np.array(W)
    keep = np.isfinite(W[:, pre + int(on * fs) - int(0.03 * fs) : pre + int((j + 0.07) * fs)]).all(1)
    W = W[keep]
    if len(W) == 0:
        return {}, 0
    med = np.nanmedian(W, 0)
    b0, b1 = pre + int((on - 0.030) * fs), pre + int((on - 0.008) * fs)
    base = np.nanmedian(med[b0:b1])
    out = {}
    for o in offs:
        k = pre + int(round((j + o) * fs))
        out[int(round(o * 1000))] = float(np.nanmedian(med[max(k - 2, 0) : k + 3]) - base)
    return out, len(W)


def score_record(true, fs_true, dig, min_seconds=1.2):
    """Returns a list of per-lead dicts (one per lead in LEADS)."""
    R, on, j = true_fiducials(true, fs_true)
    rows = []
    for li, L in enumerate(LEADS):
        rec = dict(lead=L, present=False)
        if L in dig and dig[L] is not None:
            fs_d, x = dig[L]
            x = np.asarray(x, float)
            y = _resample(x, fs_d, fs_true) if fs_d != fs_true else x
            segs = _segments(y, int(min_seconds * fs_true))
            if segs:
                a, b = max(segs, key=lambda s: s[1] - s[0])  # longest read stretch of this lead
                seg = y[a:b]
                lag, rho, wa, wb = best_window(seg, true[li])
                seg = seg[wa:wb]
                b = a + wb
                a = a + wa
                if lag is not None:
                    rec.update(present=True, seconds=(b - a) / fs_true, r=rho)
                    t = true[li, lag : lag + len(seg)]
                    d = seg - np.median(seg) + np.median(t)  # remove a constant offset only
                    rec["snr_db"] = float(10 * np.log10((t - t.mean()).var() / max(((t - d) ** 2).mean(), 1e-12)))
                    # identity: which true lead matches this trace best
                    best = (L, rho)
                    for lj, L2 in enumerate(LEADS):
                        if lj == li:
                            continue
                        _, r2, _, _ = best_window(seg, true[lj])
                        if r2 > best[1]:
                            best = (L2, r2)
                    rec["id_lead"] = best[0]
                    rec["id_ok"] = best[0] == L or rho >= best[1] - 0.02
                    # ST on the same beats: R peaks that fall inside the read stretch
                    if on is not None:
                        full = np.full(true.shape[1], np.nan)
                        full[lag : lag + len(seg)] = seg
                        bt = [p for p in R if lag + int(0.3 * fs_true) <= p <= lag + len(seg) - int(0.6 * fs_true)]
                        st_t, n_t = _st(true[li], fs_true, bt, on, j)
                        st_d, n_d = _st(full, fs_true, bt, on, j)
                        if st_t and st_d:
                            rec.update(
                                n_beats=n_d,
                                st60_true=st_t[60],
                                st60_dig=st_d[60],
                                st0_true=st_t[0],
                                st0_dig=st_d[0],
                                err60=st_d[60] - st_t[60],
                                err0=st_d[0] - st_t[0],
                            )
                        # secondary (PRIMARY-b): re-align each digitized beat on its truth beat (+-100 ms) before reading ST,
                        # so a non-uniform time base (photo curvature) does not move J+60 into the wrong part of the beat
                        # global time-scale fit (0.90-1.10) for the secondary metric only
                        fullb, bscore = full, rho
                        for sc_ in np.arange(0.90, 1.1001, 0.01):
                            if abs(sc_ - 1) < 1e-6:
                                continue
                            ss = np.interp(np.arange(0, len(seg) - 1, sc_), np.arange(len(seg)), seg)
                            if len(ss) >= true.shape[1]:
                                ss = ss[: true.shape[1] - 1]
                            k2, r2 = _best_lag(ss, true[li])
                            if k2 is not None and r2 > bscore:
                                bscore = r2
                                fullb = np.full(true.shape[1], np.nan)
                                fullb[k2 : k2 + len(ss)] = ss
                        bt_d = []
                        hw, ml = int(0.15 * fs_true), int(0.10 * fs_true)
                        okb = np.isfinite(fullb)
                        bt = [
                            p
                            for p in R
                            if p - int(0.3 * fs_true) >= 0
                            and p + int(0.6 * fs_true) <= len(fullb)
                            and okb[p - int(0.3 * fs_true) : p + int(0.6 * fs_true)].all()
                        ] or bt
                        full_saved, full = full, fullb
                        for p_ in bt:
                            tw = true[li, p_ - hw : p_ + hw]
                            best = (0, -2.0)
                            for dl in range(-ml, ml + 1, max(1, int(0.004 * fs_true))):
                                dw = full[p_ + dl - hw : p_ + dl + hw]
                                if len(dw) != len(tw) or not np.isfinite(dw).all():
                                    continue
                                c = np.corrcoef(dw, tw)[0, 1]
                                if np.isfinite(c) and c > best[1]:
                                    best = (dl, c)
                            if best[1] > 0.5:
                                bt_d.append(p_ + best[0])
                        st_db = None
                        if bt_d:
                            pre_, post_ = int(0.30 * fs_true), int(0.60 * fs_true)
                            Wd = np.array(
                                [full[q - pre_ : q + post_] for q in bt_d if q - pre_ >= 0 and q + post_ <= len(full)]
                            )
                            Wt = np.array(
                                [
                                    true[li, p_ - pre_ : p_ + post_]
                                    for p_, q in zip(bt, bt_d)
                                    if q - pre_ >= 0 and q + post_ <= len(full)
                                ]
                            )
                            if len(Wd):
                                md = np.nanmedian(Wd, 0)
                                mt = np.median(Wt, 0)
                                b0, b1 = pre_ + int((on - 0.030) * fs_true), pre_ + int((on - 0.008) * fs_true)
                                k = pre_ + int(round((j + 0.06) * fs_true))
                                st_db = float(np.nanmedian(md[k - 2 : k + 3]) - np.nanmedian(md[b0:b1]))
                                st_tb = float(np.median(mt[k - 2 : k + 3]) - np.median(mt[b0:b1]))
                                rec.update(err60b=st_db - st_tb, n_beats_b=len(Wd))
                        full = full_saved
        rows.append(rec)
    return rows


def page_summary(rows):
    pres = [r for r in rows if r["present"]]
    ok_id = [r for r in pres if r.get("id_ok")]
    st = [r for r in ok_id if "err60" in r]
    return dict(
        n_present=len(pres),
        n_id_ok=len(ok_id),
        n_st=len(st),
        n_st_ok=sum(abs(r["err60"]) <= ST_OK_MV for r in st),
        full_page=len(ok_id) >= 11,
    )

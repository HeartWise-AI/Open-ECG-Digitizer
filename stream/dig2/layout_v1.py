"""Page solver: rows -> groups -> lead cells, by hypothesis scoring (labels + limb-lead physics). No fixed page template."""

import json
import os
import re
import warnings

import labels as LB
import numpy as np
import parse
from scipy import ndimage as ndi

LEADS = LB.LEADS
OCR = "/volume/str_ai_alberta/dig2/ocr"


# ---------- calibration pulse ----------
def find_pulses(r, px, py):
    """rectangular pulses on a row: two tall strokes with a flat top. Returns list of (i0, i1, height_mm)."""
    ext = np.nan_to_num(r["yb"] - r["yt"], nan=0.0) / py
    y = r["y"]
    n = len(y)
    m = ext > 3.0
    lab, k = ndi.label(m)
    st = []
    for sl in ndi.find_objects(lab):
        a, b = sl[0].start, sl[0].stop
        if b - a <= 1.2 * px:
            st.append((a, b, float(ext[a:b].max()), float(np.nanmin(r["yt"][a:b])), float(np.nanmax(r["yb"][a:b]))))
    out = []
    for i in range(len(st)):
        for j in range(i + 1, min(i + 4, len(st))):
            a, b = st[i], st[j]
            gap = (b[0] - a[1]) / px
            if not (1.5 <= gap <= 8.0) or abs(a[2] - b[2]) > 0.3 * max(a[2], b[2]):
                continue
            mid = y[a[1] : b[0]]
            mid = mid[np.isfinite(mid)]
            if len(mid) < 0.4 * (b[0] - a[1]) or np.std(mid) > 0.45 * py:
                continue
            top, bot = min(a[3], b[3]), max(a[4], b[4])
            flat = np.median(mid)
            if min(abs(flat - top), abs(flat - bot)) > 1.2 * py:
                continue
            out.append((max(a[0] - int(1.0 * px), 0), min(b[1] + int(1.0 * px), n - 1), (a[2] + b[2]) / 2))
    return out


def pulse_img(C, r, px, py):
    """calibration pulse near row ends, from the combined trace+text map C (uint8). Returns list of (x0, x1, height_mm) in page columns."""
    H, W = C.shape
    res = []
    ok = np.where(np.isfinite(r["y"]))[0]
    if len(ok) == 0:
        return res
    for xe, sgn in ((r["xs"][ok[0]], 1), (r["xs"][ok[-1]], -1)):
        lo = int(max(xe - (16 * px if sgn > 0 else 10 * px), 0))
        hi = int(min(xe + (10 * px if sgn > 0 else 16 * px), W - 1))
        c = float(np.interp(xe, r["xs"], r["c"]))
        y0 = int(max(c - 16 * py, 0))
        y1 = int(min(c + 16 * py, H - 1))
        if hi - lo < 4 or y1 - y0 < 8:
            continue
        B = C[y0:y1, lo:hi] > 100
        st = []
        for x in range(B.shape[1]):
            m = B[:, x]
            if m.sum() < 3.5 * py:
                continue
            d = np.diff(np.concatenate([[0], m.view(np.int8), [0]]))
            a = np.where(d == 1)[0]
            b = np.where(d == -1)[0]
            k = np.argmax(b - a)
            if b[k] - a[k] >= 3.5 * py:
                st.append((x, a[k], b[k]))
        if len(st) < 2:
            continue
        # merge neighbouring columns into strokes
        strokes = []
        for x, a, b in st:
            if strokes and x - strokes[-1][1] <= 2:
                s_ = strokes[-1]
                s_[1] = x
                s_[2] = min(s_[2], a)
                s_[3] = max(s_[3], b)
            else:
                strokes.append([x, x, a, b])
        strokes = [s_ for s_ in strokes if s_[1] - s_[0] <= 1.2 * px]
        for i in range(len(strokes)):
            for j in range(i + 1, min(i + 3, len(strokes))):
                a, b = strokes[i], strokes[j]
                gap = (b[0] - a[1]) / px
                ha, hb = (a[3] - a[2]) / py, (b[3] - b[2]) / py
                if 1.5 <= gap <= 8.0 and abs(ha - hb) <= 0.2 * max(ha, hb) and abs(a[2] - b[2]) <= 1.0 * py:
                    # flat top: a horizontal line joins the two strokes at their upper end
                    top = B[max(a[2] - 2, 0) : a[2] + 3, a[1] : b[0]].any(0).mean()
                    if top > 0.7:
                        res.append((lo + a[0], lo + b[1], (ha + hb) / 2))
    return res


def mask_pulses(rows, px, py, C=None):
    H = []
    for r in rows:
        pp = find_pulses(r, px, py)
        r["pulses"] = pp
        for a, b, h in pp:
            r["y"][a:b] = np.nan
            r["yt"][a:b] = np.nan
            r["yb"][a:b] = np.nan
            H.append(h)
        if C is not None:
            for a, b, h in pulse_img(C, r, px, py):
                H.append(h)
                i0 = int(np.clip(a - 1.0 * px - r["xs"][0], 0, len(r["y"])))
                i1 = int(np.clip(b + 1.0 * px - r["xs"][0], 0, len(r["y"])))
                r["y"][i0:i1] = np.nan
                r["yt"][i0:i1] = np.nan
                r["yb"][i0:i1] = np.nan
    return H


def gain_from(H, text_gain):
    """mm per mV. Printed value first. Pulse height (5, 10, 20) when no text; 5 or 20 need at least 2 pulses."""
    h = float(np.median(H)) if H else None
    if text_gain:
        return float(text_gain), "text", h
    if h is not None:
        for g in (10.0, 5.0, 20.0):
            if abs(h - g) <= 0.18 * g and (g == 10.0 or (len(H) >= 3 and np.std(H) < 0.1 * g)):
                return g, "pulse", h
    return 10.0, "default", h


# ---------- label evidence ----------
def evidence(key, flip, meta, W, H):
    ev = []
    f = f"{OCR}/{key}.json"
    speed = gain = None
    ocr_score = 0.0
    if os.path.exists(f):
        o = json.load(open(f))
        sc = LB.orient_score(o)
        ocr_score = sc["r180"] - sc["r0"] if flip else sc["r0"] - sc["r180"]
        B = o["r180"] if flip else o["r0"]
        for b in B:
            n = LB.norm(b[4])
            if n:
                x0, y0, x1, y1 = b[:4]
                if flip:
                    x0, y0, x1, y1 = 1 - x1, 1 - y1, 1 - x0, 1 - y0
                ev.append((n, x0 * W, (y0 + y1) / 2 * H, 1.0 * b[5], "ocr"))
        txt = " ".join(b[4] for b in B)
        m = LB.RX_SPEED.search(txt)
        if m:
            speed = float((m.group(1) or m.group(2)).replace(",", "."))
        m = LB.RX_GAIN.search(txt)
        if m:
            gain = float(m.group(1))
        else:
            m = LB.RX_MULT.search(txt)
            if m and float(m.group(1).replace(",", ".")) in (0.5, 1.0, 2.0):
                gain = 10.0 * float(m.group(1).replace(",", "."))
    D = meta.get("dets")
    mf = bool(meta.get("flip", False))
    if D is None:
        D = meta.get("r180" if flip else "r0", [])
        mf = flip
    for n, x0, y0, x1, y1, a, p in D:
        if a < 60 or p < 0.75:
            continue
        if mf != flip:
            continue  # names are unreadable in the other orientation
        ev.append((n, float(x0), (y0 + y1) / 2, 0.5 * p, "unet"))
    return ev, speed, gain, ocr_score


# ---------- hypotheses ----------
T34 = [["I", "aVR", "V1", "V4"], ["II", "aVL", "V2", "V5"], ["III", "aVF", "V3", "V6"]]
T62 = [["I", "V1"], ["II", "V2"], ["III", "V3"], ["aVR", "V4"], ["aVL", "V5"], ["aVF", "V6"]]
C62 = [["aVL", "V1"], ["I", "V2"], ["-aVR", "V3"], ["II", "V4"], ["aVF", "V5"], ["III", "V6"]]
T121 = [[l] for l in LEADS]
C121 = [[l] for l in ["aVL", "I", "-aVR", "II", "aVF", "III", "V1", "V2", "V3", "V4", "V5", "V6"]]
T32 = [["I", "aVR"], ["II", "aVL"], ["III", "aVF"]]
T32b = [["V1", "V4"], ["V2", "V5"], ["V3", "V6"]]
TRI = [["I", "II", "III"], ["aVR", "aVL", "aVF"], ["V1", "V2", "V3"], ["V4", "V5", "V6"]]
SIX = [
    ["I", "II", "III", "aVR", "aVL", "aVF"],
    ["V1", "V2", "V3", "V4", "V5", "V6"],
    ["aVL", "I", "-aVR", "II", "aVF", "III"],
]


def hypotheses(m, Lmm=250.0):
    """(name, K columns, table rows) for a group of m rows. Rows beyond the table are rhythm rows (3x4: up to 3; 6x2, 12x1: 1)."""
    h = []
    if 3 <= m <= 6 and Lmm >= 150:
        h.append(("3x4", 4, T34))
    if m == 3 and Lmm < 150:
        h.append(("3x2limb", 2, T32))
        h.append(("3x2chest", 2, T32b))
    if 6 <= m <= 7:
        h.append(("6x2", 2, T62))
        h.append(("6x2cab", 2, C62))
    if 12 <= m <= 13:
        h.append(("12x1", 1, T121))
        h.append(("12x1cab", 1, C121))
    if m == 3:
        for i, t in enumerate(TRI):
            h.append((f"tri{i}", 1, [[l] for l in t]))
    if m == 6:
        for i, t in enumerate(SIX):
            h.append((f"six{i}", 1, [[l] for l in t]))
    return h


def resid(a, b, c, sign):
    """Relative residual of a + sign*b - c on median beats (limb-lead identities)."""
    t = (a["t"] > -0.25) & (a["t"] < 0.45)
    best = None
    for la in (-8, -4, 0, 4, 8):  # rows of a glued piece can sit a few ms apart
        for lc in (-8, -4, 0, 4, 8):
            x, y, z = np.roll(a["b"], la)[t], b["b"][t], np.roll(c["b"], lc)[t]
            ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
            if ok.sum() < 60:
                continue
            x_, y_, z_ = x[ok] - np.median(x[ok]), y[ok] - np.median(y[ok]), z[ok] - np.median(z[ok])
            e = x_ + sign * y_ - z_
            d = np.sqrt((x_**2).mean()) + np.sqrt((y_**2).mean()) + np.sqrt((z_**2).mean())
            r = float(np.sqrt((e**2).mean()) / max(d / 3, 0.15))
            best = r if best is None else min(best, r)
    return best


def physics(cells):
    """cells: name -> median beat. Returns list of residuals (small = the leads fit their identity)."""
    r = []
    g = cells.get
    if g("I") and g("II") and g("III"):
        r.append(resid(g("I"), g("III"), g("II"), +1))
    if g("aVR") and g("aVL") and g("aVF"):
        z = dict(t=g("aVR")["t"], b=np.zeros_like(g("aVR")["b"]))
        r.append(resid(g("aVR"), g("aVL"), dict(t=z["t"], b=-g("aVF")["b"]), +1))
    if g("I") and g("II") and g("aVR"):
        r.append(resid(g("I"), g("II"), dict(t=g("aVR")["t"], b=-2 * g("aVR")["b"]), +1))
    return [x for x in r if x is not None]


def build_cells(rows, members, Q, edges, K, px, py, speed):
    cells = {}
    for ri, i in enumerate(members):
        for c in range(K):
            cells[(ri, c)] = parse.lead_beats(rows[i], Q, edges[c], edges[c + 1], px, py, speed)
    return cells


def shape_change(a, b):
    if a is None or b is None:
        return None
    t = (a["t"] > -0.08) & (a["t"] < 0.40)
    x, y = a["b"][t], b["b"][t]
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 40:
        return None
    x = x[ok] - np.median(x[ok])
    y = y[ok] - np.median(y[ok])
    return float(np.sqrt(((x - y) ** 2).mean()) / max(np.sqrt((x**2).mean()), np.sqrt((y**2).mean()), 0.2))


def score_hyp(h, rows, members, Q, x0, x1, ev, px, py, speed):
    name, K, tab = h
    edges = [x0 + (x1 - x0) * i / K for i in range(K + 1)]
    m = len(members)
    nt = len(tab)
    L = (x1 - x0) / px
    # time check: a K-column split needs columns of at least 1.8 s
    if K > 1 and L / K / speed < 1.8:
        return -1e9, None
    cells = build_cells(rows, members[:nt], Q, edges, K, px, py, speed)
    named = {}
    for ri in range(min(nt, m)):
        for c in range(K):
            if cells.get((ri, c)) is not None:
                nm = tab[ri][c]
                if nm.startswith("-"):  # printed inverted: flip it here so that the name and the sign are true
                    cc = cells[(ri, c)]
                    cc = dict(cc, b=-cc["b"], stack=-cc["stack"])
                    cells[(ri, c)] = cc
                    nm = nm[1:]
                named[nm] = cells[(ri, c)]
    s = 0.0
    hits = 0
    miss = 0
    # label evidence on the table part
    for n, lx, ly, w, src in ev:
        best = None
        bd = 1e9
        for ri in range(min(nt, m)):
            r = rows[members[ri]]
            if not (r["xs"][0] - 8 * px <= lx <= r["xs"][-1] + 2 * px):
                continue
            k = int(np.clip(lx - r["xs"][0], 0, len(r["c"]) - 1))
            d = abs(ly - (r["c"][k] - 5 * py))
            if d < bd:
                bd = d
                best = ri
        if best is None or bd > 12 * py:
            continue
        c = int(np.clip((lx + 3 * px - x0) / (x1 - x0) * K, 0, K - 1))
        if tab[best][c].lstrip("-") == n:
            s += 2.0 * w
            hits += 1
        else:
            s -= 0.7 * w
            miss += 1
    R = physics(named)
    if "cab" in name and (not R or float(np.median(R)) > 0.6):
        return -1e9, None  # Cabrera order needs physics support
    for r_ in R:
        s += 2.5 * (0.45 - min(r_, 1.5))
    # columns must show a real change of lead
    if K > 1:
        ch = []
        for ri in range(min(nt, m)):
            for c in range(K - 1):
                d = shape_change(cells.get((ri, c)), cells.get((ri, c + 1)))
                if d is not None:
                    ch.append(d)
        if ch:
            s += 3.0 * (np.median(ch) - 0.45)
    elif L >= 150:
        ed = [x0 + (x1 - x0) * i / 4 for i in range(5)]
        ch = []
        for ri in range(min(nt, m)):
            cc = [parse.lead_beats(rows[members[ri]], Q, ed[c], ed[c + 1], px, py, speed) for c in range(4)]
            for c in range(3):
                d_ = shape_change(cc[c], cc[c + 1])
                if d_ is not None:
                    ch.append(d_)
        if ch:
            s -= 3.0 * (np.percentile(ch, 80) - 0.45)
    s += 0.05 * len(named)
    if name == "3x4" and L >= 190:
        s += 2.0  # three long rows are nearly always 3x4
    if name.startswith("tri") and L >= 190:
        s -= 1.0
    return s, dict(name=name, K=K, edges=edges, tab=tab, cells=cells, named=named, hits=hits, miss=miss, resid=R)


def solve_page(key, flip=None, speed_default=25.0, rot=0, px_force=None, speed_force=None):
    meta = json.load(open(f"{parse.M}/{key}.json"))
    if flip is None:
        flip = bool(meta.get("flip", False))
    p = parse.parse_page(key, flip, rot=rot, px_force=px_force)
    px, py, rows = p["px"], p["py"], p["rows"]
    H, W = p["S"].shape
    ev, speed, tgain, ocr_score = evidence(key, flip, p["meta"], W, H)
    if rot:
        ev = []
    speed_text = speed
    speed = speed_force or speed or speed_default
    Hs = mask_pulses(rows, px, py, np.maximum(p["S"], p["T"]))
    gain, gsrc, hmm = gain_from(Hs, tgain)
    out = dict(
        key=key,
        flip=flip,
        rot=rot,
        px=px,
        py=py,
        grid_q=p["q"],
        n_rows=len(rows),
        speed=speed,
        gain=gain,
        gain_src=gsrc,
        pulse_mm=hmm,
        ocr_margin=ocr_score,
        leads={},
        groups=[],
    )
    if not rows:
        return out, p
    groups, A = parse.group_rows(rows, px, py, W)
    groups = sorted(groups, key=lambda m_: -sum(len(rows[i]["y"]) for i in m_))
    hr = printed_hr(key, flip)
    out["hr_hint"] = hr
    # printed HR against RR in pixels: a factor near 2 means 50 mm/s, a smaller gap means a wrong grid pitch
    if hr and px_force is None and speed_force is None:
        big = groups[0]
        ra, stg = parse.rr_autocorr(sum(A[i] / (A[i].max() + 1e-6) for i in big) / len(big), px * speed)
        if ra is not None and stg >= 0.25:
            px_hr = ra * hr / 60.0 / speed
            ratio = px_hr / px
            if 1.75 <= ratio <= 2.25 and speed_text is None:
                o2, p2 = solve_page(key, flip, speed_default, rot, None, 50.0)
                o2["speed_src"] = "hr"
                return o2, p2
            if abs(ratio - 1) > 0.15 and 0.55 < ratio < 1.75:
                if parse.lattice_peak(p["G"], 5 * px_hr) is not None:
                    o2, p2 = solve_page(key, flip, speed_default, rot, px_hr, speed)
                    o2["px_src"] = "hr"
                    return o2, p2
    for mem in groups:
        mem = sorted(mem, key=lambda i: np.median(rows[i]["c"]))
        Q, Lf = parse.group_qrs(A, mem, px, speed, hr)
        if len(Q) >= 4:
            rr0 = np.median(np.diff(Q))
            xs0 = min(rows[i]["xs"][0] for i in mem)
            xs1 = max(rows[i]["xs"][-1] for i in mem)
            if Q[0] - xs0 < 12 * px and abs((Q[1] - Q[0]) - rr0) > 0.2 * rr0:
                Q = Q[1:]
            if xs1 - Q[-1] < 12 * px and abs((Q[-1] - Q[-2]) - rr0) > 0.2 * rr0:
                Q = Q[:-1]
        if len(Q) < 2:
            out["groups"].append(dict(rows=mem, hyp=None, nq=len(Q)))
            continue
        ok_cols = [(i, np.where(np.isfinite(rows[i]["y"]))[0]) for i in mem]
        ok_cols = [(i, c) for i, c in ok_cols if len(c)]
        if not ok_cols:
            out["groups"].append(dict(rows=mem, hyp=None, nq=len(Q)))
            continue
        x0 = int(np.median([rows[i]["xs"][c[0]] for i, c in ok_cols]))
        x1 = int(np.median([rows[i]["xs"][c[-1]] for i, c in ok_cols]))
        best = (-1e9, None)
        for h in hypotheses(len(mem), (x1 - x0) / px):
            s, d = score_hyp(h, rows, mem, Q, x0, x1, ev, px, py, speed)
            if s > best[0]:
                best = (s, d)
        s, d = best
        if d is not None and d["name"][:3] in ("tri", "six", "3x2") and d["hits"] < 2:
            ok_phys = bool(d["resid"]) and float(np.median(d["resid"])) < 0.45
            if not ok_phys:
                d = None
        rr = np.diff(Q) / (px * speed)
        g = dict(
            rows=mem,
            nq=len(Q),
            rr=float(np.median(rr)),
            x0=x0,
            x1=x1,
            score=float(s) if d else None,
            hyp=d["name"] if d else None,
            hits=d["hits"] if d else 0,
            miss=d["miss"] if d else 0,
            resid=d["resid"] if d else [],
        )
        out["groups"].append(g)
        if d is None:
            continue
        # fiducials per time column, ST per lead
        for c in range(d["K"]):
            mbs = [d["cells"].get((ri, c)) for ri in range(min(len(d["tab"]), len(mem)))]
            names = [d["tab"][ri][c].lstrip("-") for ri in range(min(len(d["tab"]), len(mem)))]
            pairs = [(n, m_) for n, m_ in zip(names, mbs) if m_ is not None]
            if not pairs:
                continue
            fd = parse.global_fiducials([m_ for _, m_ in pairs])
            if fd is None:
                continue
            for n, m_ in pairs:
                st, _ = parse.st_values(m_, fd[0], fd[1] + 0.020, points=(0.0, 0.02, 0.04, 0.06, 0.08))
                sp = float(np.nanmedian(m_["sp"][(m_["t"] > fd[1]) & (m_["t"] < fd[1] + 0.1)]))
                rec = dict(
                    mb=m_,
                    st={k: v / gain for k, v in st.items()},
                    n=int(m_["n"]),
                    spread=sp / gain,
                    qrs_ms=(fd[1] - fd[0]) * 1000,
                    grp=len(out["groups"]) - 1,
                    hyp=d["name"],
                    on=fd[0],
                    j=fd[1],
                )
                if n not in out["leads"]:
                    out["leads"][n] = rec
    free_assign(out, rows, groups, A, ev, px, py, W, speed, gain, hr)
    return out, p


# ---------- orientation, speed, free assignment ----------
RX_BPM = re.compile(
    r"(?:^|[^\d])(\d{2,3})\s*(?:bpm|BPM|bat/min|b/min|/min|/mn|/мин|уд)|(?:HR|FC|VR|Vent\.?\s*rate|Frequence|Freq|Frequency|V[.]?\s*rate|ЧСС)\D{0,8}(\d{2,3})(?!\d)",
    re.I,
)


def printed_hr(key, flip):
    f = f"{OCR}/{key}.json"
    if not os.path.exists(f):
        return None
    o = json.load(open(f))
    B = o["r180"] if flip else o["r0"]
    v = []
    for b in B:
        for m in RX_BPM.finditer(b[4]):
            x = m.group(1) or m.group(2)
            if x and 30 <= int(x) <= 200:
                v.append(int(x))
    return int(np.median(v)) if v else None


def t_asym(o):
    """log ratio of repolarisation energy after the QRS vs the same span before it, median over leads. Negative = page upside down."""
    r = []
    for l, x in o["leads"].items():
        m = x["mb"]
        t, b = m["t"], m["b"]
        a = b[(t > 0.14) & (t < 0.42)]
        c = b[(t > -0.29) & (t < -0.13)]
        a = a[np.isfinite(a)]
        c = c[np.isfinite(c)]
        if len(a) > 40 and len(c) > 20:
            r.append(
                np.log(
                    (np.abs(a - np.median(b[np.isfinite(b)])).mean() + 0.1)
                    / (np.abs(c - np.median(b[np.isfinite(b)])).mean() + 0.1)
                )
            )
    return float(np.median(r)) if r else 0.0


def quality(o):
    """page score: more identified leads, low physics residuals, repolarisation after the QRS."""
    R = [x for g in o["groups"] for x in g.get("resid", [])]
    s = len(o["leads"]) + 3.0 * t_asym(o)
    if R:
        s += 4.0 * (0.45 - float(np.median(R)))
    return s


def solve_best(key):
    """orientation: OCR when it is clear; otherwise both orientations and keep the better one."""
    meta = json.load(open(f"{parse.M}/{key}.json"))
    f0 = bool(meta.get("flip", False))
    o, p = solve_page(key, f0)
    asym = t_asym(o)
    if abs(o["ocr_margin"]) > 12 and asym > -0.15:
        o["orient"] = "ocr"
        o["t_asym"] = asym
        return o, p
    o2, p2 = solve_page(key, not f0)
    if quality(o2) > quality(o) + 0.5:
        o2["orient"] = "physics"
        o2["t_asym"] = t_asym(o2)
        o, p = o2, p2
    else:
        o["orient"] = "kept"
        o["t_asym"] = asym
    if len(o["leads"]) < 6:  # still poor: the page may be sideways
        for rot in (1, 3):
            o3, p3 = solve_page(key, f0, rot=rot)
            if len(o3["leads"]) >= max(6, len(o["leads"]) + 3) and quality(o3) > quality(o) + 2:
                o3["orient"] = f"rot{rot}"
                o3["t_asym"] = t_asym(o3)
                o, p = o3, p3
    return o, p


J_OFFSET = 0.020  # calibrated on half of the LIFEPAK printed ST tables, confirmed on the other half


def fix_speed(key, o):
    """printed HR vs measured RR at 25 mm/s tells the paper speed (25 or 50) when text does not."""
    hr = printed_hr(key, o["flip"])
    o["hr_print"] = hr
    rr = [g["rr"] for g in o["groups"] if g.get("rr")]
    o["hr_meas"] = float(60 / np.median(rr)) if rr else None
    return hr


def row_label(r, ev, px, py):
    """best label at the start of a row (position only). Returns (name, weight) or None."""
    best = None
    bw = 0.0
    x0 = r["xs"][0]
    acc = {}
    for n, lx, ly, w, src in ev:
        if not (x0 - 15 * px <= lx <= x0 + 30 * px):
            continue
        k = int(np.clip(lx - x0, 0, len(r["c"]) - 1))
        d = ly - r["c"][k]
        if -16 * py <= d <= 8 * py:
            acc[n] = acc.get(n, 0) + w
    if acc:
        n = max(acc, key=acc.get)
        return n, acc[n]
    return None


def free_assign(out, rows, groups, A, ev, px, py, W, speed, gain, hr=None):
    """rows without a table: labels first, then limb identities over median beats, chest leads by reading order."""
    un = []
    for gi, g in enumerate(out["groups"]):
        if g.get("hyp") is None and g.get("nq", 0) >= 2:
            un += [(i, gi) for i in g["rows"]]
    if len(un) < 1:
        return
    M = {}
    for i, gi in un:
        Q, _ = parse.group_qrs(A, out["groups"][gi]["rows"], px, speed, hr)
        r = rows[i]
        ok = np.where(np.isfinite(r["y"]))[0]
        if len(Q) < 2 or len(ok) < 10:
            continue
        m = parse.lead_beats(r, Q, r["xs"][ok[0]], r["xs"][ok[-1]] + 1, px, py, speed)
        if m is not None and np.isfinite(m["b"]).mean() > 0.5:
            M[i] = (m, gi)
    if not M:
        return
    have = set(out["leads"])
    names = {}
    t = next(iter(M.values()))[0]["t"]
    w = ((t > -0.28) & (t < -0.05)) | ((t > 0.06) & (t < 0.45))
    idx = list(M)
    B = {}
    for i in idx:
        b = M[i][0]["b"]
        B[i] = np.nan_to_num(b[w] - np.nanmedian(b[w]))
    rel = lambda e, *v: float(np.sqrt((e**2).mean()) / (np.mean([np.sqrt((x**2).mean()) for x in v]) + 0.2))
    # limb triplet: a + b = c
    best = None
    for c in idx:
        for ia, a in enumerate(idx):
            for b in idx[ia + 1 :]:
                if c in (a, b):
                    continue
                r_ = rel(B[a] + B[b] - B[c], B[a], B[b], B[c])
                if best is None or r_ < best[0]:
                    best = (r_, a, b, c)
    if best is not None and best[0] < 0.40 and len(idx) >= 3 and not ({"I", "II", "III"} & have):
        _, a, b, c = best
        rest = [i for i in idx if i not in (a, b, c)]
        cand = []
        for I, III in ((a, b), (b, a)):
            tv = dict(aVR=-(B[I] + B[c]) / 2, aVL=(B[I] - B[III]) / 2, aVF=(B[c] + B[III]) / 2)
            e = 0.0
            asg = {}
            used = set()
            for n_, v in tv.items():
                bi = None
                be = 1e9
                for i in rest:
                    if i in used:
                        continue
                    x = rel(B[i] - v, B[i], v)
                    if x < be:
                        be = x
                        bi = i
                if bi is not None and be < 0.5:
                    asg[bi] = n_
                    used.add(bi)
                    e += be
                else:
                    e += 0.6
            # lead I sits above lead III on most pages: a small prior
            e += 0.02 * (np.median(rows[I]["c"]) > np.median(rows[III]["c"]))
            cand.append((e, I, III, asg))
        e, I, III, asg = min(cand, key=lambda z: z[0])
        names.update({I: "I", c: "II", III: "III"})
        names.update(asg)
        out["free_resid"] = best[0]
    # labels on what is left
    for i in idx:
        if i in names:
            continue
        lb = row_label(rows[i], ev, px, py)
        if lb and lb[1] >= 0.8 and lb[0] not in names.values() and lb[0] not in have:
            names[i] = lb[0]
    # chest leads by reading order, when the rest fits V1..V6
    left = [i for i in idx if i not in names]
    vmissing = [l for l in LEADS[6:] if l not in have and l not in names.values()]
    if left and names and len(left) <= len(vmissing):
        xmid = np.median([rows[i]["xs"].mean() for i in left])
        left.sort(key=lambda i: (rows[i]["xs"].mean() > xmid + 40 * px, np.median(rows[i]["c"])))
        for i, l in zip(left, vmissing[-len(left) :] if len(left) < 6 else vmissing):
            names[i] = l
    for i, n in names.items():
        m, gi = M[i]
        fd = parse.global_fiducials([m])
        if fd is None:
            continue
        st, _ = parse.st_values(m, fd[0], fd[1] + 0.020, points=(0.0, 0.02, 0.04, 0.06, 0.08))
        sp = float(np.nanmedian(m["sp"][(m["t"] > fd[1]) & (m["t"] < fd[1] + 0.1)]))
        out["leads"][n] = dict(
            mb=m,
            st={k: v / gain for k, v in st.items()},
            n=int(m["n"]),
            spread=sp / gain,
            qrs_ms=(fd[1] - fd[0]) * 1000,
            grp=gi,
            hyp="free",
            on=fd[0],
            j=fd[1],
        )

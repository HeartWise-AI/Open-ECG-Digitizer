"""STREAM-twin pages: a real STREAM page with its own trace erased and a known MHI 12-lead drawn in the same geometry.
Usage: build_twin.py <split: test|train> <n_pages> <out_dir> [procs]
- STREAM pages: dig2 tier A, row mode, standard hypotheses; split by STREAM patient (hash < 30 -> test, else train).
- MHI records: twin/mhi_pool.csv of the same split (patient split by hash); HR matched to the page's measured HR (+-6 bpm)
  so the printed HR text on the page stays consistent.
- Geometry from dig2 (re-solved): rows, lead spans, px, py, gain, speed, pulses. Each lead is drawn at its row baseline;
  columns keep their time order; rows with no lead get the lead printed at their start (OCR) or II.
Output: out_dir/img/<key>.png (original orientation), out_dir/twin.csv (key, image, truth npy, unit, layout, ...).
"""

import hashlib
import json
import os
import sys

import cv2
import numpy as np
import pandas as pd
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
sys.path.insert(0, "/volume/str_ai_alberta/dig2")
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
D2 = "/volume/str_ai_alberta/dig2"


def h(s, salt="stream-twin"):
    return int(hashlib.sha256(f"{salt}-{s}".encode()).hexdigest(), 16) % 100


def pages(split):
    e = pd.read_csv(f"{D2}/results/ecg_level.csv", low_memory=False)
    e = e[
        (e.tier == "A")
        & (e["mode"] == "row")
        & e.hyps.isin(["3x4", "6x2", "12x1", "12x1cab", "six0;six1", "6x2;six1"])
        & e.hr_meas.between(40, 140)
    ]
    e = e.assign(hp=e.patient_key.map(h))
    return e[(e.hp < 30) if split == "test" else (e.hp >= 30)]


def row_label(ocr, frame_fn, y0, y1, x0, W):
    """lead name printed near the start of a row (OCR in parse frame)."""
    import labels

    best = None
    for b in ocr:
        x_a, y_a, x_b, y_b, t, sc = b
        n = labels.norm(t)
        if not n:
            continue
        cx, cy = frame_fn(0.5 * (x_a + x_b), 0.5 * (y_a + y_b))
        if y0 - 10 <= cy <= y1 + 10 and cx < x0 + 0.12 * W:
            best = n if n in LEADS else best
    return best


def make(args):
    key, rec, out_dir, seed = args
    try:
        import layout
        import parse

        rng = np.random.default_rng(seed)
        o, p = layout.solve_best(key)
        layout.fix_speed(key, o)
        meta = json.load(open(f"{D2}/maps/{key}.json"))
        W, H = meta["W"], meta["H"]
        img = np.array(Image.open(layout._prep_path(key)).convert("RGB").resize((W, H), Image.BICUBIC))
        S0 = cv2.imread(f"{D2}/maps/{key}.png")[..., 0]
        flip, rot = bool(o.get("flip")), int(o.get("rot", 0) or 0)

        def fwd(a):
            if flip:
                a = a[::-1, ::-1]
            if rot:
                a = np.rot90(a, rot)
            return np.ascontiguousarray(a)

        def back(a):
            if rot:
                a = np.rot90(a, -rot)
            if flip:
                a = a[::-1, ::-1]
            return np.ascontiguousarray(a)

        I, S = fwd(img), fwd(S0)
        Hf, Wf = S.shape
        # --- trace style from the original ink
        core = S > 100
        if core.sum() < 500:
            return None
        gray = I.mean(2)
        gc = gray[core]
        ink = np.median(I[core][gc <= np.percentile(gc, 40)], 0)
        width = float(np.clip(core.sum() / max(1, sum(len(r["xs"]) for r in p["rows"])), 1.2, 6.0))
        dark = gray < 128
        binary = ((gray > 60) & (gray < 190)).sum() < 0.08 * dark.sum()
        # --- erase the old trace
        m = cv2.dilate((S > 50).astype(np.uint8), np.ones((5, 5), np.uint8))
        clean = cv2.inpaint(I, m, 4, cv2.INPAINT_TELEA)
        # --- new signal
        x = np.squeeze(np.load(rec))
        x = (x.T if x.shape[0] != 12 else x) * 4.88 / 1000
        fs = 250.0
        pxs, py = float(o["px"]), float(o["py"])
        gain, speed = float(o["gain"]), float(o["speed"])
        sps = pxs * speed  # pixels per second
        SS = 4
        canvas = np.zeros((Hf * SS, Wf * SS), np.uint8)
        drawn = {}

        def draw(L, xa, xb, y0, t0):
            v = x[LEADS.index(L)]
            cols = np.arange(int(np.ceil(xa)), int(np.floor(xb)))
            t = t0 + (cols - xa) / sps
            ok = (t >= 0) & (t <= (len(v) - 1) / fs)
            cols, t = cols[ok], t[ok]
            if len(cols) < 20:
                return
            vv = np.interp(t, np.arange(len(v)) / fs, v)
            vv = vv - np.median(vv)
            y = y0 - vv * gain * py
            pts = np.stack([cols * SS, y * SS], 1).round().astype(np.int32)
            cv2.polylines(canvas, [pts], False, 255, max(1, int(round(width * SS))), cv2.LINE_AA)
            drawn.setdefault(L, []).append([float(t[0]), float(t[-1])])

        used_rows = set()
        tcol = {}
        for L, d in o["leads"].items():
            if d.get("row") is None or d["row"] >= len(p["rows"]):
                continue
            r = p["rows"][d["row"]]
            xs = r["xs"]
            sel = (xs >= d["xa"]) & (xs < d["xb"])
            if sel.sum() < 20:
                continue
            y0 = float(np.nanmedian(r["y"][sel]))
            g = o["groups"][d["grp"]] if d.get("grp") is not None and d["grp"] < len(o["groups"]) else {"x0": d["xa"]}
            dur = (d["xb"] - d["xa"]) / sps
            t0 = (d["xa"] - g.get("x0", d["xa"])) / sps
            t0 = min(t0, max(0.0, 10.0 - dur))
            draw(L, d["xa"], d["xb"], y0, t0)
            used_rows.add(d["row"])
        ocr = json.load(open(f"{D2}/ocr/{key}.json"))
        boxes = ocr["r180"] if flip else ocr["r0"]

        def frame_fn(cx, cy):  # OCR coords are fractions of the original upright image
            X, Y = cx * W, cy * H
            if flip:
                X, Y = W - 1 - X, H - 1 - Y
            return X, Y  # rot ignored (row pages in this selection are rot 0)

        for ri, r in enumerate(p["rows"]):
            if ri in used_rows or len(r["xs"]) < 0.5 * Wf * 0.5:
                continue
            xs = r["xs"]
            y0 = float(np.nanmedian(r["y"]))
            L = (
                row_label(
                    boxes,
                    frame_fn,
                    y0 - 0.5 * (r["yb"] - r["yt"]).mean(),
                    y0 + 0.5 * (r["yb"] - r["yt"]).mean(),
                    xs[0],
                    Wf,
                )
                or "II"
            )
            draw(L, float(xs[0]), float(xs[-1] + 1), y0, 0.0)
        # calibration pulses where the page had them
        for r in p["rows"]:
            for pu in r.get("pulses", []) or []:
                try:
                    xa_ = float(pu[0]) if not isinstance(pu, dict) else float(pu.get("x0", pu.get("x", 0)))
                except Exception:
                    continue
                y0 = float(np.nanmedian(r["y"]))
                hgt = gain * py
                w5 = 0.2 * sps
                pts = (
                    np.array(
                        [
                            [xa_ - 5, y0],
                            [xa_, y0],
                            [xa_, y0 - hgt],
                            [xa_ + w5, y0 - hgt],
                            [xa_ + w5, y0],
                            [xa_ + w5 + 5, y0],
                        ]
                    )
                    * SS
                )
                cv2.polylines(
                    canvas, [pts.round().astype(np.int32)], False, 255, max(1, int(round(width * SS))), cv2.LINE_AA
                )
        if len(drawn) < 6:
            return None
        a = cv2.resize(canvas, (Wf, Hf), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        if binary:
            a = (a > 0.45).astype(np.float32)
        a = cv2.GaussianBlur(a, (0, 0), 0.4)[..., None]
        out = (clean.astype(np.float32) * (1 - a) + ink[None, None, :] * a).clip(0, 255).astype(np.uint8)
        out = back(out)
        f = f"{out_dir}/img/{key}.png"
        Image.fromarray(out).save(f)
        return dict(
            key=f"tw_{key}",
            src_key=key,
            image=f,
            truth=rec,
            unit_mv=4.88 / 1000,
            fs=250,
            layout=o["groups"][0].get("hyp") if o["groups"] else "",
            gain=gain,
            speed=speed,
            px=pxs,
            py=py,
            binary=bool(binary),
            width=round(width, 2),
            n_leads=len(drawn),
            drawn=json.dumps(drawn),
        )
    except Exception as ex:
        return dict(key=f"tw_{key}", src_key=key, error=repr(ex)[:200])


if __name__ == "__main__":
    split, n, out_dir = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    procs = int(sys.argv[4]) if len(sys.argv) > 4 else 16
    os.makedirs(f"{out_dir}/img", exist_ok=True)
    E = pages(split)
    rng = np.random.default_rng(20261124 if split == "test" else 7)
    E = E.iloc[rng.permutation(len(E))]
    E = E.groupby("patient_key").head(1)  # one page per STREAM patient
    pool = pd.read_csv("/volume/str_ai_alberta/campaign/twin/mhi_pool.csv")
    pool = pool[pool.Split == split].reset_index(drop=True)
    jobs, usedrec = [], set()
    for i, r in enumerate(E.head(int(n * 1.3)).itertuples()):
        c = pool[(pool.hr - r.hr_meas).abs() <= 6]
        c = c[~c.npy.isin(usedrec)]
        if not len(c):
            continue
        rec = c.npy.iloc[int(rng.integers(len(c)))]
        usedrec.add(rec)
        jobs.append((r.key, rec, out_dir, i))
    from multiprocessing import Pool

    with Pool(procs, maxtasksperchild=20) as P:
        R = [x for x in P.map(make, jobs, chunksize=1) if x]
    R = pd.DataFrame(R)
    ok = R[R.get("error").isna()] if "error" in R else R
    ok = ok.head(n)
    E2 = E.set_index("key")
    ok = ok.assign(
        patient=ok.src_key.map(E2.patient_key),
        family=ok.src_key.map(E2.family),
        medium=ok.src_key.map(E2.family).str[:1] + "_" + ok.layout.astype(str),
    )
    ok.to_csv(f"{out_dir}/twin.csv", index=False)
    print("built", len(ok), "of", len(jobs), "errors", int(R.get("error").notna().sum()) if "error" in R else 0)
    print(ok.layout.value_counts().to_dict(), ok.family.value_counts().to_dict(), "binary", ok.binary.mean().round(2))

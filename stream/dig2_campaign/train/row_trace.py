"""T2: row trace follower. For one lead: a strip centred on its baseline (+-24 mm, 4 px/mm, 128 mm wide) ->
per-column y of THAT lead's trace (softmax over the 192 rows of each column) + per-column presence.
Neighbouring rows stay in the strip, so the model must keep its own trace where traces cross (12x1 pages).

Training data (polylines in page pixels):
  twin pages   TR-twin/img/<tag>.png + poly/<tag>.npz  keys "<j>_<lead>_x/_y/_b"; scale = dig2 px (px/mm) of the source page
  PhysioRender data/pr/img/<id>.jpg + poly/<id>.npz  keys "<lead>_xy" (500 points/s); scale from paper speed in meta
Usage: row_trace.py train --out dir [--steps N] [--gpu 2] ;  functions strips()/decode() are used by the dig2 integration.
"""

import argparse
import glob
import json
import math
import os
import sys
import time

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, "/volume/str_ai_alberta/third_party/oed_upstream")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_seg import degrade

from src.model.unet import UNet

PPM, HH, WW = 4.0, 96, 512  # 4 px/mm, half height 96 px (24 mm), width 512 px (128 mm)
CAMP = "/volume/str_ai_alberta/campaign"


def merge_rows(leads, tol_mm=3.0):
    """join leads printed on the same row (same baseline, side by side) into one row polyline: presence = 'this row has ink here'."""
    leads = sorted(leads, key=lambda t: t[2])
    rows = []
    for x, y, b, p in leads:
        for r in rows:
            if abs(r["b"] - b) < tol_mm * p and all(x[0] > xx[-1] - 2 or x[-1] < xx[0] + 2 for xx in r["xs"]):
                r["xs"].append(x)
                r["ys"].append(y)
                r["bs"].append(b)
                break
        else:
            rows.append(dict(b=b, p=p, xs=[x], ys=[y], bs=[b]))
    out = []
    for r in rows:
        x = np.concatenate(r["xs"])
        y = np.concatenate(r["ys"])
        o = np.argsort(x)
        out.append((x[o], y[o], float(np.mean(r["bs"])), r["p"]))
    return out


def page_items(kind):
    """list of dict(image, leads=[(x, y, base, ppmm)]) for training/validation."""
    items = []
    if kind in ("twin", "twin_dev"):
        root = f"{CAMP}/twin/TR-twin" if kind == "twin" else f"{CAMP}/twin/D-twin2"
        E = pd.read_csv(
            "/volume/str_ai_alberta/dig2/results/ecg_level.csv", usecols=["key", "px", "py"], low_memory=False
        ).set_index("key")
        for f in sorted(glob.glob(f"{root}/poly/*.npz")):
            tag = os.path.basename(f)[:-4]
            src = tag.split("_v")[0]
            if src not in E.index:
                continue
            ppmm = float(np.nanmean([E.loc[src, "px"], E.loc[src, "py"]]))
            z = np.load(f)
            leads = []
            for k in z.files:
                if k.endswith("_x"):
                    p = k[:-2]
                    x, y = z[k], z[p + "_y"]
                    if len(x) > 20:
                        leads.append((x, y, float(z[p + "_b"]), ppmm))
            if leads:
                items.append(dict(image=f"{root}/img/{tag}.png", leads=merge_rows(leads)))
    elif kind == "pr":
        for f in sorted(glob.glob(f"{CAMP}/train/data/pr/poly/*.npz")):
            i = os.path.basename(f)[:-4]
            try:
                m = json.load(open(f"{CAMP}/train/data/pr/meta/{i}.json"))
                sp = float(m["render_style"]["paper_speed_mm_s"])
            except Exception:
                continue
            z = np.load(f)
            leads = []
            for k in z.files:
                xy = z[k]
                if len(xy) < 50:
                    continue
                ppmm = abs(xy[-1, 0] - xy[0, 0]) / (len(xy) / 500.0 * sp)
                if not (2 < ppmm < 30):
                    continue
                leads.append((xy[:, 0], xy[:, 1], float(np.median(xy[:, 1])), ppmm))
            if leads:
                items.append(dict(image=f"{CAMP}/train/data/pr/img/{i}.jpg", leads=merge_rows(leads)))
    return items


def strip(img, x0, base, ppmm, w=WW):
    """sample a strip: columns x0 + u*ppmm/PPM, rows base + (v-HH)*ppmm/PPM."""
    u = np.arange(w, dtype=np.float32)
    v = np.arange(2 * HH, dtype=np.float32)
    mx = np.broadcast_to(x0 + u[None, :] * ppmm / PPM, (2 * HH, w)).astype(np.float32)
    my = np.broadcast_to(base + (v[:, None] - HH) * ppmm / PPM, (2 * HH, w)).astype(np.float32)
    return cv2.remap(img, mx, my, cv2.INTER_AREA if ppmm > PPM else cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


class Strips(torch.utils.data.Dataset):
    def __init__(self, items, train=True, n=10**6, seed=0):
        self.items, self.train, self.n, self.seed = items, train, n, seed
        self.cache = {}

    def __len__(self):
        return self.n if self.train else min(self.n, 2000)

    def __getitem__(self, i):
        rng = np.random.default_rng((self.seed, i, int(time.time() * 1e3) % 10**6) if self.train else (self.seed, i))
        cur = getattr(self, "_cur", None)
        if cur is not None and cur[2] < (16 if self.train else 8):  # reuse a decoded page for several strips
            it, img, c = cur
            self._cur = (it, img, c + 1)
        else:
            it = self.items[int(rng.integers(len(self.items)))]
            img = cv2.imread(it["image"])
            if img is None:
                return self.__getitem__(i + 1)
            img = img[..., ::-1]
            self._cur = (it, img, 1)
        x, y, base, ppmm = it["leads"][int(rng.integers(len(it["leads"])))]
        o = np.argsort(x)
        x, y = x[o], y[o]
        if self.train:  # jitter centring and scale: dig2's row estimate is not exact
            base = base + rng.normal(0, 2.5) * ppmm
            ppmm = ppmm * rng.uniform(0.85, 1.15)
        span = WW * ppmm / PPM
        x0 = rng.uniform(x[0] - 0.3 * span, max(x[0] - 0.3 * span + 1, x[-1] - 0.7 * span))
        s = strip(img, x0, base, ppmm)
        if self.train:
            s = degrade(np.ascontiguousarray(s), rng)
        cols = x0 + np.arange(WW) * ppmm / PPM
        pres = (cols >= x[0]) & (cols <= x[-1])
        gap = np.diff(x)
        big = np.where(gap > 3 * ppmm)[0]  # columns inside a long gap: no ink
        for g in big:
            pres &= ~((cols > x[g]) & (cols < x[g + 1]))
        yt = np.interp(cols, x, y)
        vt = (yt - base) / ppmm * PPM + HH
        pres &= (vt >= 0) & (vt <= 2 * HH - 1)
        return (
            torch.from_numpy(np.ascontiguousarray(s)).permute(2, 0, 1),
            torch.from_numpy(vt.astype(np.float32)),
            torch.from_numpy(pres),
        )


def make_model():
    return UNet(num_in_channels=3, num_out_channels=2, dims=[32, 64, 128, 256, 256], depth=2)


def norm(x):
    x = x.float()
    mn = x.amin((1, 2, 3), keepdim=True)
    mx = x.amax((1, 2, 3), keepdim=True)
    return (x - mn) / (mx - mn + 1e-9)


def decode(logits):
    """logits (B,2,H,W) -> y (B,W) sub-pixel, presence prob (B,W)."""
    lp = logits[:, 0].float().log_softmax(1)
    p = lp.exp()
    k = p.argmax(1, keepdim=True)
    idx = torch.arange(p.shape[1], device=p.device)[None, :, None].float()
    win = ((idx - k).abs() <= 4).float()
    pw = p * win
    y = (pw * idx).sum(1) / pw.sum(1).clamp_min(1e-9)
    pres = torch.sigmoid(logits[:, 1].float().amax(1))
    return y, pres


def loss_fn(logits, vt, pres, sigma=1.0):
    lp = logits[:, 0].float().log_softmax(1)  # B,H,W
    idx = torch.arange(lp.shape[1], device=lp.device)[None, :, None].float()
    tgt = torch.exp(-0.5 * ((idx - vt[:, None, :]) / sigma) ** 2)
    tgt = tgt / tgt.sum(1, keepdim=True).clamp_min(1e-9)
    ce = -(tgt * lp).sum(1)  # B,W
    m = pres.float()
    ce = (ce * m).sum() / m.sum().clamp_min(1)
    pl = logits[:, 1].float().amax(1)
    bce = F.binary_cross_entropy_with_logits(pl, m)
    return ce + 0.5 * bce


@torch.no_grad()
def evaluate(model, dl, dev):
    model.eval()
    errs, acc = [], []
    for s, vt, pres in dl:
        s, vt, pres = s.to(dev), vt.to(dev), pres.to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg = model(norm(s))
        y, pp = decode(lg)
        e = (y - vt).abs()[pres] / PPM  # mm
        errs.append(e.cpu())
        acc.append(((pp > 0.5) == pres).float().mean().item())
    model.train()
    e = torch.cat(errs)
    return dict(
        med_mm=float(e.median()),
        p_within_0p5mm=float((e <= 0.5).float().mean()),
        gross_gt_2mm=float((e > 2).float().mean()),
        pres_acc=float(np.mean(acc)),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--out")
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--gpu", default="2")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = a.gpu
    dev = "cuda"
    os.makedirs(a.out, exist_ok=True)
    tr = page_items("twin") + page_items("pr")
    va = page_items("twin_dev")
    print("train pages", len(tr), "val pages", len(va), flush=True)
    if a.smoke:
        a.steps, a.workers = 40, 4
    model = make_model().to(dev)
    dl = torch.utils.data.DataLoader(
        Strips(tr, True), batch_size=a.bs, num_workers=a.workers, persistent_workers=True, prefetch_factor=4
    )
    dv = torch.utils.data.DataLoader(Strips(va, False, n=400 if a.smoke else 2000), batch_size=64, num_workers=4)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / 500) * 0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps))
    )
    log = open(f"{a.out}/log.jsonl", "a")
    best = 1e9
    t0 = time.time()
    it = iter(dl)
    for step in range(1, a.steps + 1):
        s, vt, pres = [z.to(dev, non_blocking=True) for z in next(it)]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg = model(norm(s))
        loss = loss_fn(lg, vt, pres)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if not torch.isfinite(gn):
            opt.zero_grad(set_to_none=True)
            sched.step()
            continue
        opt.step()
        sched.step()
        if step % 100 == 0:
            log.write(json.dumps(dict(step=step, loss=loss.item(), sec=time.time() - t0)) + "\n")
            log.flush()
        if step % 2000 == 0 or step == a.steps:
            ev = evaluate(model, dv, dev)
            print(f"step {step} loss {loss.item():.4f} val {ev} {time.time() - t0:.0f}s", flush=True)
            torch.save(model.state_dict(), f"{a.out}/last.pt")
            if ev["med_mm"] + 5 * ev["gross_gt_2mm"] < best:
                best = ev["med_mm"] + 5 * ev["gross_gt_2mm"]
                torch.save(model.state_dict(), f"{a.out}/best.pt")
    print("done", best)


if __name__ == "__main__":
    main()

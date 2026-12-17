"""T1: fine-tune the 4-class page segmentation U-Net (grid, text, signal, background) for STREAM-like pages.

Targets: teacher-corrected. The frozen upstream model gives soft grid/text/background on the same augmented crop;
the signal channel is replaced by the exact drawn-trace mask (twin pages, PhysioRender pages), so the student keeps the
teacher's grid/text skill and learns the trace on new backgrounds and degradations.
Data list CSV columns: image, mask (PNG, B channel = trace alpha 0-255), source.
Usage: train_seg.py --train list.csv --val list.csv --out dir [--steps N] [--gpu 2]
"""

import argparse
import json
import math
import os
import random
import sys
import time

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, "/volume/str_ai_alberta/third_party/oed_upstream")
from src.model.unet import UNet

UP = "/volume/str_ai_alberta/third_party/weights/unet_weights_07072025.pt"
DIMS = [32, 64, 128, 256, 320, 320, 320, 320]


def load_unet(path, dev):
    m = UNet(num_in_channels=3, num_out_channels=4, dims=DIMS, depth=2)
    sd = torch.load(path, map_location=dev, weights_only=True)
    m.load_state_dict({k.replace("_orig_mod.", ""): v for k, v in sd.items()})
    return m.to(dev)


# ---------------------------------------------------------------- STREAM-style degradations (numpy, CPU workers)
def degrade(img, rng):
    """img uint8 HxWx3 -> degraded copy. Geometry-free (the mask stays valid)."""
    x = img.astype(np.float32)
    if rng.random() < 0.35:  # greyscale (fax, photocopy, thermal)
        g = x.mean(2, keepdims=True)
        x = np.repeat(g, 3, 2)
    if rng.random() < 0.5:  # contrast / gamma / fading
        lo, hi = np.percentile(x, 1), np.percentile(x, 99.5)
        x = (x - lo) / max(hi - lo, 1) * 255
        x = 255 * (np.clip(x, 0, 255) / 255) ** rng.uniform(0.6, 1.6)
        if rng.random() < 0.3:  # faded thermal: lift the blacks
            x = x * rng.uniform(0.4, 0.8) + 255 * rng.uniform(0.2, 0.5)
    if rng.random() < 0.3:  # fax / low-dpi: down then up
        f = rng.uniform(0.3, 0.7)
        H, W = x.shape[:2]
        x = cv2.resize(
            cv2.resize(x, (int(W * f), int(H * f)), interpolation=cv2.INTER_AREA),
            (W, H),
            interpolation=cv2.INTER_NEAREST if rng.random() < 0.5 else cv2.INTER_LINEAR,
        )
    if rng.random() < 0.15:  # binarize (fax)
        g = x.mean(2)
        t = np.percentile(g, rng.uniform(5, 25)) + rng.uniform(10, 60)
        x = np.repeat(np.where(g < t, rng.uniform(0, 60), rng.uniform(220, 255))[..., None], 3, 2).astype(np.float32)
    if rng.random() < 0.2:  # blur
        x = cv2.GaussianBlur(x, (0, 0), rng.uniform(0.5, 1.5))
    if rng.random() < 0.15:  # toner speckle
        n = rng.random(x.shape[:2])
        x[n < rng.uniform(0.001, 0.01)] = rng.uniform(0, 80)
        x[n > 1 - rng.uniform(0.001, 0.01)] = 255
    if rng.random() < 0.1:  # drum streaks / scanner lines
        for _ in range(rng.integers(1, 4)):
            if rng.random() < 0.5:
                c = rng.integers(0, x.shape[1])
                x[:, c : c + rng.integers(1, 4)] *= rng.uniform(0.3, 0.8)
            else:
                r = rng.integers(0, x.shape[0])
                x[r : r + rng.integers(1, 4)] *= rng.uniform(0.3, 0.8)
    if rng.random() < 0.3:  # sensor noise
        x = x + rng.normal(0, rng.uniform(2, 10), x.shape)
    x = np.clip(x, 0, 255).astype(np.uint8)
    if rng.random() < 0.4:  # JPEG
        ok, b = cv2.imencode(".jpg", x, [cv2.IMWRITE_JPEG_QUALITY, int(rng.uniform(20, 75))])
        x = cv2.imdecode(b, cv2.IMREAD_UNCHANGED)
    return x


class PageCrops(torch.utils.data.Dataset):
    """random crops at inference scale (long side 2000-3000 px, as dig2 maps)."""

    def __init__(self, df, crop=768, n=10**6, train=True, seed=0):
        self.df, self.crop, self.n, self.train, self.seed = df.reset_index(drop=True), crop, n, train, seed

    def __len__(self):
        return self.n if self.train else len(self.df)

    def __getitem__(self, i):
        rng = np.random.default_rng((self.seed, i, int(time.time() * 1e3) % 10**6) if self.train else (self.seed, i))
        cur = getattr(self, "_cur", None)
        if self.train and cur is not None and cur[2] < 4:  # reuse a decoded, rescaled page for 4 crops
            img, m, c = cur
            self._cur = (img, m, c + 1)
        else:
            r = self.df.iloc[int(rng.integers(len(self.df))) if self.train else i]
            img = cv2.imread(r.image)[..., ::-1]
            m = cv2.imread(r["mask"])[..., 0]
            H, W = img.shape[:2]
            L = rng.uniform(2000, 3000) if self.train else 2600
            s = L / max(H, W)
            img = cv2.resize(
                img, (round(W * s), round(H * s)), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC
            )
            m = cv2.resize(m, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR)
            if self.train:
                self._cur = (img, m, 1)
        if self.train and rng.random() < 0.2:
            img, m = img[::-1, ::-1], m[::-1, ::-1]
        H, W = img.shape[:2]
        c = self.crop
        if H < c or W < c:
            img = cv2.copyMakeBorder(
                np.ascontiguousarray(img), 0, max(0, c - H), 0, max(0, c - W), cv2.BORDER_REPLICATE
            )
            m = cv2.copyMakeBorder(
                np.ascontiguousarray(m), 0, max(0, c - H), 0, max(0, c - W), cv2.BORDER_CONSTANT, value=0
            )
            H, W = img.shape[:2]
        # crops centred on trace rows most of the time
        ys, xs = np.nonzero(m > 128)
        if len(ys) and rng.random() < 0.8:
            j = int(rng.integers(len(ys)))
            y0 = int(np.clip(ys[j] - rng.integers(0, c), 0, H - c))
            x0 = int(np.clip(xs[j] - rng.integers(0, c), 0, W - c))
        else:
            y0, x0 = int(rng.integers(0, H - c + 1)), int(rng.integers(0, W - c + 1))
        img = np.ascontiguousarray(img[y0 : y0 + c, x0 : x0 + c])
        m = np.ascontiguousarray(m[y0 : y0 + c, x0 : x0 + c])
        clean = img.copy()
        if self.train:
            img = degrade(img, rng)
            if (img.std() < 3 or clean.std() < 3) and getattr(
                self, "_depth", 0
            ) < 10:  # flat crop -> NaN grads in the norm layers
                self._depth = getattr(self, "_depth", 0) + 1
                try:
                    return self.__getitem__(i + 7919)
                finally:
                    self._depth -= 1
        return torch.from_numpy(img).permute(2, 0, 1), torch.from_numpy(clean).permute(2, 0, 1), torch.from_numpy(m)


def norm(x):
    x = x.float()
    mn = x.amin((1, 2, 3), keepdim=True)
    mx = x.amax((1, 2, 3), keepdim=True)
    return (x - mn) / (mx - mn + 1e-9)


def targets(teacher, clean, m):
    """teacher soft classes on the CLEAN crop; signal channel replaced by the exact mask."""
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        p = torch.softmax(teacher(norm(clean)).float(), 1)
    sig = (m.float() / 255).unsqueeze(1)
    rest = p[:, [0, 1, 3]]
    rest = rest / rest.sum(1, keepdim=True).clamp_min(1e-6) * (1 - sig)
    return torch.cat([rest[:, 0:1], rest[:, 1:2], sig, rest[:, 2:3]], 1)


def loss_fn(logits, tgt, w_sig=4.0):
    lp = F.log_softmax(logits.float(), 1)
    ce = -(tgt * lp).sum(1)
    sig = tgt[:, 2]
    wmap = 1 + w_sig * (sig > 0.2).float()
    ce = (ce * wmap).sum() / wmap.sum()
    p = lp.exp()[:, 2]
    inter = (p * sig).sum((1, 2))
    den = (p * p).sum((1, 2)) + (sig * sig).sum((1, 2))
    dice = 1 - (2 * inter + 1) / (den + 1)
    return ce + dice.mean(), dice.mean()


@torch.no_grad()
def evaluate(model, teacher, dl, dev):
    model.eval()
    ious, tious = [], []
    for img, clean, m in dl:
        img, m = img.to(dev), m.to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ps = torch.softmax(model(norm(img)).float(), 1)[:, 2]
            pt = torch.softmax(teacher(norm(img)).float(), 1)[:, 2]
        g = m > 128
        for p, store in ((ps, ious), (pt, tious)):
            p = p - p.mean((1, 2), keepdim=True)
            p = p.clamp(min=0)
            p = p / (p.amax((1, 2), keepdim=True) + 1e-9)  # dig2 "sparse" map
            store.append(max(((p > t) & g).sum().item() / max(((p > t) | g).sum().item(), 1) for t in (0.2, 0.3, 0.4)))
    model.train()
    return float(np.mean(ious)), float(np.mean(tious))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train")
    ap.add_argument("--val")
    ap.add_argument("--out")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--crop", type=int, default=768)
    ap.add_argument("--gpu", default="2")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--wandb", default="")
    ap.add_argument("--resume", default="")
    ap.add_argument("--start", type=int, default=0)
    a = ap.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = a.gpu
    dev = "cuda"
    torch.backends.cudnn.benchmark = os.environ.get("CUDNN_BENCH", "0") == "1"
    os.makedirs(a.out, exist_ok=True)
    tr, va = pd.read_csv(a.train), pd.read_csv(a.val)
    if a.smoke:
        a.steps, tr, va = 30, tr.head(20), va.head(8)
    model, teacher = load_unet(UP, dev), load_unet(UP, dev).eval()
    for q in teacher.parameters():
        q.requires_grad_(False)
    if a.resume:  # continue after an external kill (weights only)
        model.load_state_dict(torch.load(a.resume, map_location=dev, weights_only=True))
        print("resumed from", a.resume, "at step", a.start, flush=True)
    dl = torch.utils.data.DataLoader(
        PageCrops(tr, a.crop, train=True),
        batch_size=a.bs,
        num_workers=a.workers,
        persistent_workers=True,
        prefetch_factor=4,
    )
    dv = torch.utils.data.DataLoader(PageCrops(va, a.crop, train=False), batch_size=4, num_workers=4)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    st0 = a.start
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / 500) * 0.5 * (1 + math.cos(math.pi * min(s + st0, a.steps) / a.steps))
    )
    run = None
    if a.wandb and not a.smoke:
        try:
            import wandb

            run = wandb.init(entity="mhi_ai", project="stream-digitizer", name=a.wandb, config=vars(a))
        except Exception as e:  # tracker problems must not stop training
            print("wandb disabled:", repr(e)[:200], flush=True)
            run = None
    log = open(f"{a.out}/log.jsonl", "a")
    best = -1
    t0 = time.time()
    it = iter(dl)
    iou0, tiou0 = evaluate(model, teacher, dv, dev)
    print(f"step 0 val trace IoU student {iou0:.4f} teacher {tiou0:.4f}", flush=True)
    for step in range(st0 + 1, a.steps + 1):
        img, clean, m = next(it)
        img, clean, m = img.to(dev, non_blocking=True), clean.to(dev, non_blocking=True), m.to(dev, non_blocking=True)
        tgt = targets(teacher, clean, m)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(norm(img))
        loss, dice = loss_fn(logits, tgt)
        if not torch.isfinite(loss):
            nbad = getattr(main, "nbad", 0) + 1
            main.nbad = nbad
            print(
                "non-finite loss, step skipped",
                step,
                nbad,
                "tgt",
                torch.isfinite(tgt).all().item(),
                "logits",
                torch.isfinite(logits).all().item(),
                "img",
                torch.isfinite(img.float()).all().item(),
                "params",
                all(torch.isfinite(q).all().item() for q in model.parameters()),
                flush=True,
            )
            if nbad > 20:
                raise RuntimeError("too many non-finite steps")
            opt.zero_grad(set_to_none=True)
            continue
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if not torch.isfinite(gn):  # rare inf/NaN gradient: skip the update, keep the weights
            main.nbadg = getattr(main, "nbadg", 0) + 1
            print("non-finite grad, update skipped", step, main.nbadg, flush=True)
            opt.zero_grad(set_to_none=True)
            sched.step()
            continue
        opt.step()
        sched.step()
        if step % 50 == 0:
            rec = dict(step=step, loss=loss.item(), dice=dice.item(), lr=sched.get_last_lr()[0], sec=time.time() - t0)
            log.write(json.dumps(rec) + "\n")
            log.flush()
            if run:
                run.log(rec, step=step)
        if step % 1000 == 0 or step == a.steps:
            iou, tiou = evaluate(model, teacher, dv, dev)
            print(
                f"step {step} loss {loss.item():.4f} val trace IoU student {iou:.4f} teacher {tiou:.4f} {time.time() - t0:.0f}s",
                flush=True,
            )
            if run:
                run.log({"val/trace_iou": iou, "val/teacher_iou": tiou}, step=step)
            torch.save(model.state_dict(), f"{a.out}/last.pt")
            if iou > best:
                best = iou
                torch.save(model.state_dict(), f"{a.out}/best_val_iou.pt")
    print("done best val IoU", best)


if __name__ == "__main__":
    main()

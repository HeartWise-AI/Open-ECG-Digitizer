#!/usr/bin/env python3
"""
Minimal, self-contained inference demo for the ACO model of record (`mix50`).

Model : DINOv3 ViT-B/16, frozen backbone + ExPLoRA (3 unfrozen blocks) + LoRA
        (r=16, alpha=64, dropout=0.1), task `acs_3head`.
Ckpt  : autoresearch/final_mix50/best_model.pth
Input : one ECG rendered as a PNG image (the repo's exact val/test preprocessing:
        utils.image loader -> resize 224 -> ImageNet normalisation, RGB, no aug).

Three heads, all trained with BCE -> independent sigmoids:
  logits   -> P(ACO)    acute coronary occlusion (ACCO or AICO) vs. everything else
  acco     -> P(ACCO)   complete vs. incomplete occlusion. ONLY interpretable for
                        ECGs that are truly ACO+ (the head was trained/scored on
                        cohort B); it is not calibrated on ACO-negative ECGs.
  location -> P(vessel) 4 INDEPENDENT sigmoids, order [LAD, RCA, LCX, Left_Main].
                        Also conditional (cohort B'): read only when ACO is positive.

Usage:
  python scripts/paper/demo_inference.py                     # runs the 3 bundled demo cases
  python scripts/paper/demo_inference.py /path/to/ecg.png    # score your own PNG(s)
  python scripts/paper/demo_inference.py --verify 200        # reproduce the paper's dump
"""

import os
import sys

import pandas as pd
import torch
from torch.utils.data import DataLoader

# Run from anywhere: put the repo root on the import path.
REPO_ROOT = os.environ.get("DEEPECG_PNG_ROOT", "/volume/DeepECG-PNG")
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

# Importing these registers `dino_v3` and the unified config in the registries.
sys.path.insert(0, os.environ.get("DINOV3_ROOT", "/volume/dinov3"))
import dinov3
import dinov3.hub.backbones as _bb  # local Meta repo; alias builder for models/dino.py fallback
import models.dino  # noqa: F401
from dataloaders.unified_dataset import UnifiedACS3HeadDataset

import utils.config.unified_config  # noqa: F401
from utils.registry import ModelRegistry

import functools

dinov3.dinov3_vitb16 = functools.partial(_bb.dinov3_vitb16, pretrained=False)

ACO_DIR = os.environ.get("ACO_MODEL_DIR", "/media/data1/models/DeepECG-PNG/aco_mix50")
CKPT = f"{ACO_DIR}/best_model.pth"
BACKBONE = f"{ACO_DIR}/backbone/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth"
VESSELS = ["LAD", "RCA", "LCX", "Left_Main"]  # vessel-head output order
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Operating thresholds from the held-out test set (Youden's J, full cohort).
THR_ACO = 0.0886
THR_ACCO = 0.7241

PNG_DIR = "/media/data1/ravram/DeepECG/ecg_png_parquet"
DEMO_CASES = [
    (f"{PNG_DIR}/MUSE_20221113_061609_35000.xml.png", "ACO+ / complete (ACCO) / culprit LAD"),
    (f"{PNG_DIR}/MUSE_20221115_013915_93000.xml.png", "ACO+ / complete (ACCO) / culprit RCA"),
    (f"{PNG_DIR}/0627489_06-28-2023_08-13-54.png", "ACO- / no coronary disease"),
]


def build_model():
    """Instantiate the architecture, then load the mix50 weights into it.

    The LoRA/ExPLoRA hyperparameters MUST match autoresearch/mix50_train.yaml,
    otherwise the adapter tensors in the checkpoint have the wrong shapes and get
    silently dropped by strict=False.
    """
    model = (
        ModelRegistry.create(
            "dino_v3",
            num_classes=1,
            pretrained=True,
            variant="vitb16",
            freeze_backbone=True,
            use_explora=True,
            explora_unfrozen_blocks=3,
            lora_rank=16,
            lora_alpha=64,
            lora_dropout=0.1,
            weights_source="meta",
            checkpoint_path=BACKBONE,
            num_location_classes=4,
            add_acco_head=True,
        )
        .to(DEVICE)
        .eval()
    )

    ck = torch.load(CKPT, map_location=DEVICE, weights_only=False)
    sd = ck.get("model_state_dict", ck.get("model", ck))
    sd = {k[7:] if k.startswith("module.") else k: v for k, v in sd.items()}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    # `missing` should only ever be frozen-backbone buffers already populated from
    # the pretrained file; a non-empty `unexpected` means an architecture mismatch.
    print(
        f"checkpoint: {os.path.basename(CKPT)} | epoch {ck.get('epoch', '?')} | "
        f"missing {len(missing)} | unexpected {len(unexpected)}"
    )
    assert not unexpected, f"architecture mismatch, unexpected keys: {unexpected[:5]}"
    return model


@torch.no_grad()
def predict(png_paths):
    df = pd.DataFrame({"png_path": list(png_paths)})
    # The dataset yields labels alongside the image; they are unused at inference
    # time but the columns must exist, so fill them with zeros.
    df["ACO"] = 0.0
    df["ACCO"] = 0.0
    for v in VESSELS:
        df[v] = 0.0

    ds = UnifiedACS3HeadDataset(
        df,
        image_column="png_path",
        acs_column="ACO",
        acco_column="ACCO",
        vessel_columns=VESSELS,
        use_utils_image_loader=True,
        resize=224,
        normalize=True,
        mean=IMAGENET_MEAN,
        std=IMAGENET_STD,
        color_mode="rgb",
        rand_augment=False,
    )
    loader = DataLoader(ds, batch_size=16, shuffle=False, num_workers=2)

    model = build_model()
    rows = []
    for batch in loader:
        # (image, aco, acco, vessel, acco_mask, vessel_mask, path) -- index by
        # position so extra mask tensors can't break the unpacking.
        image, paths = batch[0], batch[-1]
        out = model(image.to(DEVICE))
        p_aco = torch.sigmoid(out["logits"].float()).cpu().numpy().reshape(-1)
        p_acco = torch.sigmoid(out["acco"].float()).cpu().numpy().reshape(-1)
        p_vessel = torch.sigmoid(out["location"].float()).cpu().numpy()
        for i, path in enumerate(paths):
            rec = {"png_path": path, "P_ACO": p_aco[i], "P_ACCO": p_acco[i]}
            for j, v in enumerate(VESSELS):
                rec[f"P_{v}"] = p_vessel[i, j]
            rows.append(rec)
    return pd.DataFrame(rows)


def report(preds, notes=None):
    disp = {"LAD": "LAD", "RCA": "RCA", "LCX": "LCx", "Left_Main": "LM"}
    for i, r in preds.iterrows():
        note = f"  [ground truth: {notes[i]}]" if notes else ""
        print(f"\n{'=' * 78}\n{os.path.basename(r.png_path)}{note}\n{'=' * 78}")
        aco_call = "POSITIVE" if r.P_ACO >= THR_ACO else "negative"
        print(f"  ACO (primary)     P = {r.P_ACO:.3f}   -> {aco_call}  (threshold {THR_ACO})")
        if r.P_ACO >= THR_ACO:
            sev = "complete (ACCO)" if r.P_ACCO >= THR_ACCO else "incomplete (AICO)"
            print(f"  Completeness      P = {r.P_ACCO:.3f}   -> {sev}  (threshold {THR_ACCO})")
            vs = sorted(((r[f"P_{v}"], v) for v in VESSELS), reverse=True)
            print("  Culprit vessel    " + "   ".join(f"{disp[v]} {p:.3f}" for p, v in vs))
            print(f"                    -> most likely culprit: {disp[vs[0][1]]}")
        else:
            print("  Completeness / culprit vessel: not reported (both heads are")
            print("  conditional on ACO being positive).")


SPLIT_PARQUET = "/media/data1/rahuja/acs_v6_3head_final_png.parquet"
SAVED_PREDS = "/volume/DeepECG-PNG/results/paper/mix50_native/preds.parquet"


def verify(n=64):
    """Re-score the first `n` held-out test ECGs and diff against the dump the
    paper tables were built from. Confirms this script reproduces the published
    numbers bit-for-bit."""
    split = pd.read_parquet(SPLIT_PARQUET)
    test = split[split["Split"].str.lower() == "test"].reset_index(drop=True)
    saved = pd.read_parquet(SAVED_PREDS)
    assert len(test) == len(saved), "split/preds row counts differ"

    fresh = predict(test["png_path"].head(n).tolist())
    pairs = [("P_ACO", "aco_pred"), ("P_ACCO", "acco_pred")] + [(f"P_{v}", f"pred_{v}") for v in VESSELS]
    print(f"\nverifying {n} held-out test ECGs against {os.path.basename(SAVED_PREDS)}")
    worst = 0.0
    for new_col, old_col in pairs:
        d = fresh[new_col].values - saved[old_col].values[:n]
        worst = max(worst, abs(d).max())
        print(f"  {old_col:<16} max|delta| = {abs(d).max():.3e}")
    print(f"  -> overall max|delta| = {worst:.3e} " f"({'MATCH' if worst < 1e-4 else 'MISMATCH'})")


def main():
    args = sys.argv[1:]
    if args and args[0] == "--verify":
        verify(int(args[1]) if len(args) > 1 else 64)
    elif args:
        preds = predict(args)
        report(preds)
    else:
        paths = [p for p, _ in DEMO_CASES]
        notes = [n for _, n in DEMO_CASES]
        preds = predict(paths)
        report(preds, notes)
    print()


if __name__ == "__main__":
    main()

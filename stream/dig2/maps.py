"""Stage 1 helpers: Open-ECG-Digitizer U-Nets (upstream weights) as dense feature extractors."""

import os
import sys

import numpy as np
import torch

sys.path.insert(0, "/volume/str_ai_alberta/third_party/oed_upstream")
from src.model.unet import UNet

W = "/volume/str_ai_alberta/third_party/weights"


def _load(m, f, dev):
    sd = torch.load(f, map_location=dev, weights_only=True)
    sd = {k.replace("_orig_mod.", ""): v for k, v in sd.items()}
    m.load_state_dict(sd)
    return m.to(dev).eval()


def load_models(dev="cuda"):
    seg = _load(
        UNet(num_in_channels=3, num_out_channels=4, dims=[32, 64, 128, 256, 320, 320, 320, 320], depth=2),
        os.environ.get("DIG2_SEG_WEIGHTS", f"{W}/unet_weights_07072025.pt"),
        dev,
    )
    lead = _load(
        UNet(num_in_channels=1, num_out_channels=13, dims=[32, 64, 128, 256, 256], depth=2),
        f"{W}/lead_name_unet_weights_07072025.pt",
        dev,
    )
    return seg, lead


def sparse(p):
    p = p - p.mean()
    p = p.clamp(min=0)
    return p / (p.max() + 1e-9)


@torch.inference_mode()
def page_maps(img, seg, lead, dev="cuda"):
    """img: HxWx3 uint8 RGB. Returns signal, grid, text probs (HxW float16) and lead probs (12xHxW float16)."""
    x = torch.from_numpy(img).to(dev).float().permute(2, 0, 1)[None]
    x = (x - x.min()) / (x.max() - x.min() + 1e-9)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        pr = torch.softmax(seg(x).float(), 1)
    grid, text, sig = sparse(pr[:, 0:1]), sparse(pr[:, 1:2]), sparse(pr[:, 2:3])
    with torch.autocast("cuda", dtype=torch.bfloat16):
        lp = torch.softmax(lead(text).float(), 1)[:, :12]
    return (
        sig[0, 0].half().cpu().numpy(),
        grid[0, 0].half().cpu().numpy(),
        text[0, 0].half().cpu().numpy(),
        lp[0].half().cpu().numpy(),
    )

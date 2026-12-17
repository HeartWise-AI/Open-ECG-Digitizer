"""DINOv3 layout/orientation classifier (heartwise/open-ecg-digitizer onnx/layout_classifier_dinov3.onnx).
Preprocessing = scripts/eval_layout_classifier.py (fork branch feat/training-eval-scripts): cv2 BGR, resize-pad 512 (black), /255.
rot head k = page was rotated by np.rot90(k) (CCW); undo with np.rot90(img, -k)."""

import os

import cv2
import numpy as np
import onnxruntime as ort

ONNX = os.environ.get(
    "LAYOUT_ONNX",
    os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "weights", "layout_dinov3", "layout_classifier_dinov3.onnx"
    ),
)
LAYOUTS = [
    "cabrera_12x1",
    "cabrera_6x1_limb",
    "precordial_3x2",
    "precordial_6x1",
    "standard_12x1",
    "standard_3x1",
    "standard_3x4",
    "standard_3x4_with_r1",
    "standard_3x4_with_r2",
    "standard_3x4_with_r3",
    "standard_6x1_limb",
    "standard_6x2",
    "standard_6x2_with_r1",
]
_sess = None


def sess():
    global _sess
    if _sess is None:
        _sess = ort.InferenceSession(ONNX, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    return _sess


def resize_pad(img, t=512):
    h, w = img.shape[:2]
    s = t / max(h, w)
    nw, nh = int(w * s), int(h * s)
    img = cv2.resize(img, (nw, nh))
    ph, pw = t - nh, t - nw
    return cv2.copyMakeBorder(img, ph // 2, ph - ph // 2, pw // 2, pw - pw // 2, cv2.BORDER_CONSTANT, value=(0, 0, 0))


def softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()


def classify(img_bgr):
    x = resize_pad(img_bgr).astype(np.float32).transpose(2, 0, 1)[None] / 255.0
    lo, ro, fo = sess().run(None, {"image": x})
    pl, pr, pf = softmax(lo[0]), softmax(ro[0]), softmax(fo[0])
    return dict(
        layout=LAYOUTS[int(pl.argmax())],
        layout_p=float(pl.max()),
        rot_k=int(pr.argmax()),
        rot_p=float(pr.max()),
        flip=int(pf.argmax()),
        flip_p=float(pf.max()),
        layout_probs=pl,
    )


def upright(img_bgr, rot_k, flip=0):
    if flip:
        img_bgr = np.fliplr(img_bgr)
    return np.ascontiguousarray(np.rot90(img_bgr, -rot_k)) if rot_k else img_bgr


def osd_rotate(img_bgr, max_dim=2400):
    """Tesseract OSD on the page: returns (degrees CW to rotate to upright per tesseract, confidence) or (None, 0)."""
    import os
    import re
    import subprocess
    import tempfile

    h, w = img_bgr.shape[:2]
    s = min(1.0, max_dim / max(h, w))
    small = cv2.resize(img_bgr, (int(w * s), int(h * s))) if s < 1 else img_bgr
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as t:
        cv2.imwrite(t.name, small)
        out = subprocess.run(["tesseract", t.name, "-", "--psm", "0"], capture_output=True, text=True).stdout
        os.unlink(t.name)
    m = re.search(r"Rotate: (\d+)", out)
    c = re.search(r"Orientation confidence: ([\d.]+)", out)
    return (int(m.group(1)), float(c.group(1))) if m else (None, 0.0)


def resolve_orientation(img_bgr):
    """Axis from the DINOv3 rot head (reliable), 180 deg ambiguity resolved by Tesseract OSD on the axis-corrected page."""
    c = classify(img_bgr)
    k = c["rot_k"]
    up = upright(img_bgr, k)
    deg, conf = osd_rotate(up)
    flipped = deg == 180 and conf >= 0.7
    if flipped:
        k = (k + 2) % 4
    c2 = classify(upright(img_bgr, k))  # re-classify layout on the upright page
    return dict(
        rot_k=k,
        dino_rot_k=c["rot_k"],
        dino_rot_p=c["rot_p"],
        osd_deg=deg,
        osd_conf=conf,
        osd_flipped=flipped,
        layout=c2["layout"],
        layout_p=c2["layout_p"],
        layout_probs=c2["layout_probs"],
    )

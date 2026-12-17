"""Read the LIFEPAK printed J-point ST table (12 values in mm) from OCR boxes. Returns dict lead->mm, or None."""

import json
import re

LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
RX = re.compile(r"^[-+−]?\d{1,2}[.,]\d{2}$")


def find(o, rot="r0"):
    B = o[rot]
    hit = [b for b in B if re.search(r"measured at the J|expressed in", b[4])]
    if not hit:
        return None
    y0 = max(b[3] for b in hit)
    nums = [b for b in B if y0 < (b[1] + b[3]) / 2 < y0 + 0.13 and RX.match(b[4].replace(" ", ""))]
    if len(nums) < 10:
        return None
    # the row of values: cluster by y, keep the largest cluster
    nums.sort(key=lambda b: (b[1] + b[3]) / 2)
    ys = [(b[1] + b[3]) / 2 for b in nums]
    best = []
    i = 0
    for i in range(len(nums)):
        g = [b for b, y in zip(nums, ys) if abs(y - ys[i]) < 0.012]
        if len(g) > len(best):
            best = g
    best.sort(key=lambda b: b[0])
    if len(best) != 12:
        return None
    return {l: float(b[4].replace(",", ".").replace("−", "-").replace(" ", "")) for l, b in zip(LEADS, best)}

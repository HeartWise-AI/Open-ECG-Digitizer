"""Lead-label and print-setting extraction from OCR text."""

import json
import re

LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
_c = {
    "AVR": "aVR",
    "AVL": "aVL",
    "AVF": "aVF",
    "AVE": "aVF",
    "AVP": "aVF",
    "AVT": "aVF",
    "AUR": "aVR",
    "AUL": "aVL",
    "AUF": "aVF",
    "AVK": "aVR",
    "AVI": "aVL",
    "III": "III",
    "II": "II",
    "I": "I",
    "LLL": "III",
    "LL": "II",
    "L": "I",
    "IIL": "III",
    "LII": "III",
    "1": "I",
    "11": "II",
    "111": "III",
}


def norm(t):
    """OCR token -> lead name or None."""
    s = t.strip().replace(" ", "").replace(".", "").replace(",", "")
    s = re.sub(r"^[\|\[\(\{!/\\:;'\"_~-]+", "", s)
    s = re.sub(r"[\|\]\)\}!/\\:;'\"_~-]+$", "", s)
    if not s or len(s) > 5:
        return None
    u = s.upper()
    if len(u) >= 3 and u[0] in "LITJ1" and u[1:4] in ("AVR", "AVL", "AVF", "AVE", "AUR", "AUL", "AUF"):
        u = u[1:]
    if u in _c:
        return _c[u]
    m = re.fullmatch(r"[LITJ1]?[VCUYW]([1-6])", u)
    if m:
        return "V" + m.group(1)
    return None


OCR_DIR = "/volume/str_ai_alberta/dig2/ocr"


def page_text(key):
    return json.load(open(f"{OCR_DIR}/{key}.json"))


def orient_score(o):
    """sum of confidence x letters for readable words, per orientation."""
    out = {}
    for r in ("r0", "r180"):
        out[r] = sum(max(len(re.findall(r"[A-Za-zÀ-ÿ]", b[4])) - 2, 0) * max(b[5] - 0.7, 0) for b in o[r])
    return out


RX_SPEED = re.compile(
    r"(25|50|12[.,]5)\s*[.,]?\s*(?:mm|MM|nn)?\s*/\s*(?:s|S|sec|Sec|cek|c)\b|(25|50)\s*(?:mm|MM)\s*/?\s*(?:s|sec)", re.I
)
RX_GAIN = re.compile(r"(5|10|20)\s*[.,]?\s*(?:mm|MM|nn)\s*/\s*(?:mV|MV|mv|m[Vv]|MB|mB|MH)", re.I)
RX_MULT = re.compile(r"(?:^|\s)[xX]\s*([0-9][.,][0-9])(?:\s|$|[.,]0)")
RX_HR = re.compile(r"(?:HR|FC|VR|Vent|V[.]?\s*rate|bpm|BPM|/min|/мин|уд)", re.I)

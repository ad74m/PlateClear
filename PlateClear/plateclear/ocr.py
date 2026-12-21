"""Optional OCR evaluation (RapidOCR).

LPBlur has no text labels, so we use the OCR reading of the SHARP reference image as pseudo ground truth
and measure how close the reading of the blurred / enhanced image gets to it (character accuracy).
Requires:  pip install rapidocr-onnxruntime   (no separate program to install).
Tesseract is no longer used: it could not read even the sharp reference plates.
"""
from __future__ import annotations

import re

import cv2
import numpy as np

_ENGINE = None          # RapidOCR object, False if it could not be created
_LAST_ERROR = ""


def _engine():
    """Create the RapidOCR engine once (loads the models, about one second)."""
    global _ENGINE, _LAST_ERROR
    if _ENGINE is None:
        try:
            from rapidocr_onnxruntime import RapidOCR
            _ENGINE = RapidOCR()
        except Exception as exc:                      # not installed or failed to load
            _LAST_ERROR = str(exc)
            _ENGINE = False
    return _ENGINE or None


def is_available(engine: str = "rapidocr") -> bool:
    if engine == "tesseract":
        try:
            import subprocess
            return subprocess.run(["tesseract", "--version"], capture_output=True).returncode == 0
        except Exception:
            return False
    return _engine() is not None


def read_plate_rec(img: np.ndarray) -> tuple[str, float]:
    """Recognition only, no text detection.

    A cropped plate does not need a detector, and on a blurred plate the detector usually finds nothing,
    which made the whole OCR section score zero. Sending the whole plate straight to the recognition model
    fixes that. Returns (text, confidence).
    """
    eng = _engine()
    if eng is None:
        return "", 0.0
    img = np.clip(img, 0, 255).astype(np.uint8)
    big = cv2.resize(img, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    if big.ndim == 2:
        big = cv2.cvtColor(big, cv2.COLOR_GRAY2BGR)
    res, _ = eng(big, use_det=False, use_cls=False, use_rec=True)
    if not res:
        return "", 0.0
    text = "".join(r[0] for r in res) if isinstance(res[0], (list, tuple)) and len(res[0]) == 2 else str(res[0][0])
    conf = float(np.mean([float(r[1]) for r in res])) if isinstance(res[0], (list, tuple)) and len(res[0]) == 2 else 0.0
    return re.sub(r"[^A-Z0-9]", "", text.upper()), conf


def read_plate_conf(img: np.ndarray) -> tuple[str, float]:
    """Return (text, confidence) read from a grayscale plate image.

    The text keeps only A-Z and 0-9 (the Chinese province character is dropped); ('', 0.0) if nothing is found.
    """
    eng = _engine()
    if eng is None:
        return "", 0.0
    img = np.clip(img, 0, 255).astype(np.uint8)
    big = cv2.resize(img, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)      # small plates need upscaling
    if big.ndim == 2:
        big = cv2.cvtColor(big, cv2.COLOR_GRAY2BGR)
    text, conf = read_plate_rec(img)          # recognition only first: the plate is already cropped
    if text:
        return text, conf
    result, _ = eng(big)
    if not result:
        return "", 0.0
    result = sorted(result, key=lambda r: min(p[0] for p in r[0]))              # left -> right
    text = "".join(r[1] for r in result)
    conf = float(np.mean([float(r[2]) for r in result]))
    return re.sub(r"[^A-Z0-9]", "", text.upper()), conf


def read_plate(img: np.ndarray, engine: str = "rapidocr") -> str:
    """Return the plate text read from a grayscale image ('' if nothing is found)."""
    return read_with_engine(img, engine)[0]


def read_tesseract(img: np.ndarray, psm: int = 7) -> tuple[str, float]:
    """Tesseract 4 single-line reading, same upscaling and whitelist as the RapidOCR path."""
    import os, subprocess, tempfile
    big = cv2.resize(np.clip(img, 0, 255).astype(np.uint8), None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    fd, path = tempfile.mkstemp(suffix=".png")
    os.close(fd)
    cv2.imwrite(path, big)
    try:
        out = subprocess.run(["tesseract", path, "stdout", "--psm", str(psm),
                              "-c", "tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"],
                             capture_output=True, text=True, timeout=30).stdout
    except Exception:
        out = ""
    finally:
        os.unlink(path)
    return re.sub(r"[^A-Z0-9]", "", out.upper()), 0.0


ENGINES = ("rapidocr", "tesseract")


def read_with_engine(img: np.ndarray, engine: str = "rapidocr") -> tuple[str, float]:
    if engine == "tesseract":
        return read_tesseract(img)
    return read_plate_conf(img)


def read_fast(img: np.ndarray, engine: str = "rapidocr") -> tuple[str, float]:
    """Reading used for the benchmark: recognition only on a cropped plate (detection is skipped)."""
    if engine == "tesseract":
        return read_tesseract(img)
    return read_plate_rec(img)


def score(pred: str, truth: str) -> dict:
    """Character accuracy, exact-plate match and whether the engine answered at all."""
    return dict(charAcc=char_accuracy(pred, truth), exact=plate_match(pred, truth), answered=float(pred != ""))


def levenshtein(a: str, b: str) -> int:
    """Edit distance (insert/delete/substitute) - the 'Text Levenshtein Distance' used in the LPBlur paper."""
    if a == b:
        return 0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def char_accuracy(pred: str, truth: str) -> float:
    """1 - normalised edit distance, in [0, 1]."""
    if not truth:
        return float("nan")
    return max(0.0, 1.0 - levenshtein(pred, truth) / max(len(truth), len(pred), 1))


def plate_match(pred: str, truth: str) -> float:
    """1.0 only if the whole plate string is read exactly right."""
    return float(bool(truth) and pred == truth)
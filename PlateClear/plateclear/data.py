"""Dataset utilities: find blurred/sharp pairs, convert to grayscale, pick a subset, split train/test."""
from __future__ import annotations

import re
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .config import SEED, LOW_LIGHT_THRESHOLD

IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
BLUR_WORDS = ("blur", "blurred", "input", "lq", "low", "trainA", "testA", "A")
SHARP_WORDS = ("sharp", "gt", "clear", "target", "hq", "high", "trainB", "testB", "B", "reference", "ref")


# --------------------------------------------------------------------------- #
# 1) Finding image pairs
# --------------------------------------------------------------------------- #
def _images_in(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMG_EXT)


def _role(name: str) -> str | None:
    """Return 'blur' / 'sharp' if a folder name looks like one of them."""
    n = name.lower()
    if re.search(r"(^|[_\-])(blur|blurred|input|lq|a)$|^(train|test|val)a$|blur", n):
        return "blur"
    if re.search(r"(^|[_\-])(sharp|gt|clear|target|hq|b|ref|reference)$|^(train|test|val)b$|sharp", n):
        return "sharp"
    return None


def _split_of(path: Path) -> str:
    low = "/".join(p.lower() for p in path.parts)
    for key in ("train", "val", "test"):
        if key in low:
            return key
    return "unknown"


def discover_pairs(root: str | Path) -> pd.DataFrame:
    """Scan `root` and return a DataFrame with columns [id, blur, sharp, split].

    Strategy A: sibling folders called blur/sharp (or input/gt, trainA/trainB ...) paired by file name.
    Strategy B: one folder where file names contain 'blur' / 'sharp' tokens.
    If nothing matches an empty DataFrame is returned (use the GUI / notebook to select folders manually).
    """
    root = Path(root)
    rows: list[dict] = []
    if not root.exists():
        return pd.DataFrame(columns=["id", "blur", "sharp", "split"])

    # Strategy A - sibling folders
    folders = [d for d in [root, *root.rglob("*")] if d.is_dir()]
    for parent in folders:
        kids = [d for d in parent.iterdir() if d.is_dir()]
        blur_dirs = [d for d in kids if _role(d.name) == "blur"]
        sharp_dirs = [d for d in kids if _role(d.name) == "sharp"]
        for bd in blur_dirs:
            for sd in sharp_dirs:
                sharp_map = {p.stem.lower().replace("sharp", "").replace("gt", ""): p for p in _images_in(sd)}
                for bp in _images_in(bd):
                    key = bp.stem.lower().replace("blur", "")
                    match = sharp_map.get(key) or sharp_map.get(bp.stem.lower())
                    if match is not None:
                        rows.append(dict(id=f"{parent.name}/{bp.stem}", blur=str(bp), sharp=str(match), split=_split_of(bp)))
    # Strategy B - same folder, tokens in file names
    if not rows:
        for folder in folders:
            files = [p for p in folder.iterdir() if p.suffix.lower() in IMG_EXT]
            sharp_files = {re.sub(r"sharp|gt|clear", "", p.stem.lower()): p for p in files if re.search(r"sharp|gt|clear", p.stem.lower())}
            for p in files:
                if re.search(r"blur", p.stem.lower()):
                    key = re.sub(r"blur(red)?", "", p.stem.lower())
                    if key in sharp_files:
                        rows.append(dict(id=f"{folder.name}/{p.stem}", blur=str(p), sharp=str(sharp_files[key]), split=_split_of(p)))
    df = pd.DataFrame(rows, columns=["id", "blur", "sharp", "split"]).drop_duplicates("id").reset_index(drop=True)
    return df


def pairs_from_folders(blur_dir: str | Path, sharp_dir: str | Path) -> pd.DataFrame:
    """Manual option: pair two folders by identical file stems."""
    sharp_map = {p.stem: p for p in _images_in(Path(sharp_dir))}
    rows = [dict(id=p.stem, blur=str(p), sharp=str(sharp_map[p.stem]), split=_split_of(p))
            for p in _images_in(Path(blur_dir)) if p.stem in sharp_map]
    return pd.DataFrame(rows, columns=["id", "blur", "sharp", "split"])


# --------------------------------------------------------------------------- #
# 2) Loading + grayscale (the SAME luminance transform for blurred and reference images)
# --------------------------------------------------------------------------- #
def to_gray(img_bgr: np.ndarray) -> np.ndarray:
    """ITU-R BT.601 luminance: Y = 0.299 R + 0.587 G + 0.114 B (OpenCV default)."""
    return img_bgr if img_bgr.ndim == 2 else cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)


def load_gray(path: str | Path) -> np.ndarray:
    # np.fromfile + imdecode (instead of cv2.imread) also works with Arabic / non-ASCII Windows paths
    try:
        img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    except OSError:
        img = None
    if img is None:
        raise FileNotFoundError(path)
    if img.ndim == 3 and img.shape[2] == 4:
        img = img[:, :, :3]
    return to_gray(img)


def load_pair(row) -> tuple[np.ndarray, np.ndarray]:
    """Return (blurred_gray, sharp_gray) for one row of the pairs table; sizes are made identical."""
    b, s = load_gray(row["blur"]), load_gray(row["sharp"])
    if b.shape != s.shape:
        s = cv2.resize(s, (b.shape[1], b.shape[0]), interpolation=cv2.INTER_AREA)
    return b, s


# --------------------------------------------------------------------------- #
# 3) Subset + split
# --------------------------------------------------------------------------- #
def select_subset(pairs: pd.DataFrame, n: int = 500, seed: int = SEED) -> pd.DataFrame:
    """Random reproducible subset (the project requires at least 500 images)."""
    n = min(n, len(pairs))
    return pairs.sample(n=n, random_state=seed).reset_index(drop=True)


def train_test_split(pairs: pd.DataFrame, train_frac: float = 0.2, seed: int = SEED) -> pd.DataFrame:
    """Adds a 'role' column: 'tune' (used ONLY to pick parameters) or 'test' (never used for tuning)."""
    out = pairs.copy()
    rng = np.random.RandomState(seed)
    idx = rng.permutation(len(out))
    n_tune = int(len(out) * train_frac)
    role = np.array(["test"] * len(out), dtype=object)
    role[idx[:n_tune]] = "tune"
    out["role"] = role
    return out


def add_condition_tags(pairs: pd.DataFrame) -> pd.DataFrame:
    """Add mean brightness and a 'condition' tag (low_light / normal) computed from the BLURRED image only."""
    out = pairs.copy()
    means = [float(load_gray(p).mean()) for p in out["blur"]]
    out["mean_gray"] = means
    out["condition"] = np.where(out["mean_gray"] < LOW_LIGHT_THRESHOLD, "low_light", "normal")
    return out

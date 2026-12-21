"""Synthetic license plates - ONLY for smoke tests, demos and illustrations (never reported as LPBlur results)."""
from __future__ import annotations

import random
import string
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .config import IMG_SIZE, SEED

_FONTS = ["/usr/share/fonts/truetype/google-fonts/Poppins-Bold.ttf", "DejaVuSans-Bold.ttf", "arialbd.ttf", "Arial Bold.ttf"]


def _font(size: int):
    for f in _FONTS:
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            continue
    return ImageFont.load_default()


def random_text(rng: random.Random) -> str:
    return "".join(rng.choices(string.ascii_uppercase, k=2)) + "".join(rng.choices(string.digits, k=5))


def render_plate(text: str, rng: random.Random | None = None) -> np.ndarray:
    """Draw a clean plate image (BGR uint8, 224x112)."""
    rng = rng or random.Random(SEED)
    w, h = IMG_SIZE
    bg = rng.choice([(245, 245, 245), (250, 235, 150), (235, 240, 250)])
    img = Image.new("RGB", (w, h), bg)
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((3, 3, w - 4, h - 4), radius=10, outline=(30, 30, 30), width=3)
    f = _font(46)
    d.text((w // 2, h // 2), text, font=f, fill=(25, 25, 25), anchor="mm")
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def degrade(sharp_bgr: np.ndarray, rng: random.Random, np_rng: np.random.RandomState) -> tuple[np.ndarray, str]:
    """Apply motion blur (+ optional low light / rain / noise). Returns (blurred, condition)."""
    img = sharp_bgr.astype(np.float32)
    length, angle = rng.randint(7, 17), rng.uniform(-8, 8)
    k = np.zeros((length, length), np.float32)
    k[length // 2, :] = 1
    rot = cv2.getRotationMatrix2D((length / 2 - 0.5, length / 2 - 0.5), angle, 1.0)
    k = cv2.warpAffine(k, rot, (length, length)); k /= k.sum()
    img = cv2.filter2D(img, -1, k, borderType=cv2.BORDER_REFLECT)
    cond = "normal"
    if rng.random() < 0.4:                                    # low light
        img = 255 * (img / 255.0) ** rng.uniform(1.8, 2.6) * rng.uniform(0.45, 0.8)
        img += np_rng.normal(0, rng.uniform(2, 6), img.shape)
        cond = "low_light"
    if rng.random() < 0.2:                                    # rain streaks
        for _ in range(rng.randint(15, 40)):
            x, y = rng.randint(0, 223), rng.randint(0, 111)
            cv2.line(img, (x, y), (x + rng.randint(-3, 3), y + rng.randint(6, 18)), (200, 200, 200), 1)
        cond += "+rain"
    img += np_rng.normal(0, 1.5, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8), cond


def make_demo_dataset(root: str | Path, n: int = 60, seed: int = SEED) -> Path:
    """Create root/blur/*.png and root/sharp/*.png (same names) with n synthetic pairs."""
    root = Path(root)
    (root / "blur").mkdir(parents=True, exist_ok=True)
    (root / "sharp").mkdir(parents=True, exist_ok=True)
    rng, np_rng = random.Random(seed), np.random.RandomState(seed)
    for i in range(n):
        text = random_text(rng)
        sharp = render_plate(text, rng)
        blur, _ = degrade(sharp, rng, np_rng)
        cv2.imwrite(str(root / "sharp" / f"{i:04d}_{text}.png"), sharp)
        cv2.imwrite(str(root / "blur" / f"{i:04d}_{text}.png"), blur)
    return root

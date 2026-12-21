"""Classical grayscale enhancement techniques.

Every function takes a uint8 grayscale image and returns a uint8 grayscale image of the same size.
`METHODS` is the registry used by the notebook, the GUI and the tuning code.
"""
from __future__ import annotations

import cv2
import numpy as np
from skimage import restoration

# ----------------------------------------------------------------------------- #
# Contrast / illumination
# ----------------------------------------------------------------------------- #
def hist_eq(img: np.ndarray) -> np.ndarray:
    """Global Histogram Equalization: spreads the whole histogram using the cumulative distribution."""
    return cv2.equalizeHist(img)


def clahe(img: np.ndarray, clip_limit: float = 2.0, tile: int = 8) -> np.ndarray:
    """CLAHE: histogram equalization on small tiles with a clip limit (stops noise amplification)."""
    op = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(int(tile), int(tile)))
    return op.apply(img)


def gamma_correction(img: np.ndarray, gamma: float | str = 0.6) -> np.ndarray:
    """Power-law transform  out = 255 * (in/255)^gamma.  gamma<1 brightens, gamma>1 darkens.
    gamma='auto' picks gamma so that the mean brightness moves to mid-gray (good for low light)."""
    if gamma == "auto":
        m = float(np.clip(img.mean() / 255.0, 0.02, 0.98))
        gamma = float(np.clip(np.log(0.5) / np.log(m), 0.3, 1.5))
    lut = np.round(np.linspace(0, 1, 256) ** float(gamma) * 255).astype(np.uint8)   # round (not truncate): gamma=1 must be the identity
    return cv2.LUT(img, lut)


# ----------------------------------------------------------------------------- #
# Sharpening / restoration
# ----------------------------------------------------------------------------- #
def unsharp_mask(img: np.ndarray, sigma: float = 1.5, amount: float = 1.5) -> np.ndarray:
    """Unsharp masking: out = img + amount * (img - GaussianBlur(img)). Boosts edges / characters."""
    blurred = cv2.GaussianBlur(img, (0, 0), float(sigma))
    return cv2.addWeighted(img, 1.0 + amount, blurred, -amount, 0)


def motion_psf(length: int = 9, angle: float = 0.0) -> np.ndarray:
    """Normalised line kernel that models linear motion blur (length in pixels, angle in degrees)."""
    length = max(int(length), 1)
    k = np.zeros((length, length), np.float32)
    k[length // 2, :] = 1.0
    rot = cv2.getRotationMatrix2D((length / 2 - 0.5, length / 2 - 0.5), float(angle), 1.0)
    k = cv2.warpAffine(k, rot, (length, length))
    return k / max(k.sum(), 1e-8)


def wiener(img: np.ndarray, length: int = 9, angle: float = 0.0, balance: float = 0.1) -> np.ndarray:
    """Wiener deconvolution with a linear-motion PSF. `balance` trades noise suppression vs. sharpness."""
    pad = int(length)
    f = np.pad(img.astype(np.float32) / 255.0, pad, mode="reflect")      # reflect-pad to reduce ringing
    out = restoration.wiener(f, motion_psf(length, angle), float(balance), clip=False)
    out = out[pad:-pad, pad:-pad]
    return np.clip(out * 255.0, 0, 255).astype(np.uint8)


# ----------------------------------------------------------------------------- #
# Smoothing filters (noise reduction)
# ----------------------------------------------------------------------------- #
def gaussian_filter(img: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    """Gaussian low-pass filter: removes high-frequency noise but also softens edges."""
    return cv2.GaussianBlur(img, (0, 0), float(sigma))


def median_filter(img: np.ndarray, ksize: int = 3) -> np.ndarray:
    """Median filter: removes salt-and-pepper / rain-speckle noise while keeping edges better than Gaussian."""
    k = int(ksize) | 1                                                     # must be odd
    return cv2.medianBlur(img, k)


# ----------------------------------------------------------------------------- #
# Bonus: a hybrid pipeline
# ----------------------------------------------------------------------------- #
def hybrid(img: np.ndarray, clip_limit: float = 2.0, tile: int = 8, sigma: float = 1.2, amount: float = 1.0) -> np.ndarray:
    """CLAHE (fix illumination) followed by Unsharp Masking (restore edges)."""
    return unsharp_mask(clahe(img, clip_limit, tile), sigma, amount)


# ----------------------------------------------------------------------------- #
# Registry: name -> function, default parameters, tuning grid
# ----------------------------------------------------------------------------- #


METHODS: dict[str, dict] = {
    "HE":       dict(fn=hist_eq,          params={},                                           grid={}),
    "CLAHE":    dict(fn=clahe,            params=dict(clip_limit=2.0, tile=8),                 grid=dict(clip_limit=[1.0, 2.0, 3.0, 4.0], tile=[4, 8])),
    "Gamma":    dict(fn=gamma_correction, params=dict(gamma=0.6),                              grid=dict(gamma=[0.4, 0.5, 0.6, 0.7, 0.8, 1.0, "auto"])),
    "Unsharp":  dict(fn=unsharp_mask,     params=dict(sigma=1.5, amount=1.5),                  grid=dict(sigma=[1.0, 1.5, 2.0], amount=[0.5, 1.0, 1.5, 2.0])),
    "Wiener":   dict(fn=wiener,           params=dict(length=9, angle=0.0, balance=0.1),       grid=dict(length=[5, 9, 13], angle=[0.0], balance=[0.01, 0.05, 0.1, 0.3])),
    "Gaussian": dict(fn=gaussian_filter,  params=dict(sigma=1.0),                              grid=dict(sigma=[0.5, 1.0, 1.5])),
    "Median":   dict(fn=median_filter,    params=dict(ksize=3),                                grid=dict(ksize=[3, 5])),
    "Hybrid":   dict(fn=hybrid,           params=dict(clip_limit=2.0, tile=8, sigma=1.2, amount=1.0),
                     grid=dict(clip_limit=[2.0, 3.0], sigma=[1.0, 1.5], amount=[0.5, 1.0, 1.5])),
}

# Short human-readable descriptions (used by the GUI tooltips and the report)
DESCRIPTIONS = {
    "HE": "Global histogram equalization - stretches contrast over the whole image.",
    "CLAHE": "Local (tiled) equalization with a clip limit - boosts contrast without exploding noise.",
    "Gamma": "Power-law brightness curve - brightens dark plates (gamma < 1).",
    "Unsharp": "Adds back high-frequency detail - sharpens character edges.",
    "Wiener": "Frequency-domain deconvolution of linear motion blur.",
    "Gaussian": "Low-pass smoothing - reduces noise, softens edges.",
    "Median": "Non-linear smoothing - removes speckle/rain noise, keeps edges.",
    "Hybrid": "CLAHE followed by Unsharp Masking.",
}


def apply_method(name: str, img: np.ndarray, **overrides) -> np.ndarray:
    """Apply a registered method with its default parameters (optionally overridden)."""
    spec = METHODS[name]
    return spec["fn"](img, **{**spec["params"], **overrides})


def apply_all(img: np.ndarray, params: dict[str, dict] | None = None, methods: list[str] | None = None) -> dict[str, np.ndarray]:
    """Run several methods on one image. `params` = {method: {param: value}} (e.g. tuned values)."""
    params = params or {}
    return {m: apply_method(m, img, **params.get(m, {})) for m in (methods or METHODS)}
"""Full-reference quality metrics (PSNR, SSIM, MSE, MAE) and no-reference helpers."""
from __future__ import annotations

import cv2
import numpy as np
from skimage.metrics import structural_similarity

PSNR_CAP = 100.0   # PSNR of identical images is infinite -> cap it so averages stay finite


def mse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))


def mae(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(np.abs(a.astype(np.float64) - b.astype(np.float64))))


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    m = mse(a, b)
    return PSNR_CAP if m == 0 else float(min(10 * np.log10(255.0 ** 2 / m), PSNR_CAP))


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    return float(structural_similarity(a, b, data_range=255))


def sharpness(img: np.ndarray) -> float:
    """Variance of the Laplacian: higher = sharper edges (no reference needed)."""
    return float(cv2.Laplacian(img, cv2.CV_64F).var())


def noise_sigma(img: np.ndarray) -> float:
    """Immerkaer's fast noise-level estimate (std-dev of noise) - lower is cleaner."""
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float64)
    h, w = img.shape
    conv = cv2.filter2D(img.astype(np.float64), -1, k)[1:-1, 1:-1]
    return float(np.sqrt(np.pi / 2) * np.abs(conv).sum() / (6.0 * (w - 2) * (h - 2)))


def edge_ssim(a: np.ndarray, b: np.ndarray) -> float:
    """SSIM computed on Sobel gradient magnitudes - measures how well character EDGES are preserved."""
    def grad(x):
        gx, gy = cv2.Sobel(x, cv2.CV_32F, 1, 0), cv2.Sobel(x, cv2.CV_32F, 0, 1)
        g = cv2.magnitude(gx, gy)
        return np.clip(g / max(g.max(), 1e-6) * 255, 0, 255).astype(np.uint8)
    return float(structural_similarity(grad(a), grad(b), data_range=255))


def evaluate(enhanced: np.ndarray, reference: np.ndarray) -> dict[str, float]:
    """All metrics for one (enhanced, reference) pair."""
    return dict(
        PSNR=psnr(enhanced, reference),
        SSIM=ssim(enhanced, reference),
        MSE=mse(enhanced, reference),
        MAE=mae(enhanced, reference),
        EdgeSSIM=edge_ssim(enhanced, reference),
        Sharpness=sharpness(enhanced),
        Noise=noise_sigma(enhanced),
    )

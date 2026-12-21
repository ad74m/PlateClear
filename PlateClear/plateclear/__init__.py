"""PlateClear - grayscale license-plate enhancement toolkit (Image Processing course project)."""
from .config import PATHS, SEED
from . import data, enhance, metrics, ocr, viz, tuning, synthetic, report

__all__ = ["PATHS", "SEED", "data", "enhance", "metrics", "ocr", "viz", "tuning", "synthetic", "report"]
__version__ = "1.0.0"

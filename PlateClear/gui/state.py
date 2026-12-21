"""Shared application state (the image that is currently loaded) used by all tabs."""
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class State:
    blur: np.ndarray | None = None          # grayscale blurred / input image
    sharp: np.ndarray | None = None         # grayscale reference (optional)
    blur_name: str = ""
    sharp_name: str = ""
    params: dict = field(default_factory=dict)   # tuned parameters per method (optional)
    listeners: list = field(default_factory=list)

    def notify(self):
        for fn in self.listeners:
            fn()

    @property
    def has_image(self) -> bool:
        return self.blur is not None

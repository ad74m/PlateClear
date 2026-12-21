"""Project-wide paths and constants (single place to change them)."""
from dataclasses import dataclass
from pathlib import Path

SEED = 42                      # fixed seed -> reproducible subset selection and splits
LOW_LIGHT_THRESHOLD = 90       # mean gray level (0-255) below which an image counts as "low-light"
IMG_SIZE = (224, 112)          # LPBlur resolution (width, height)


@dataclass(frozen=True)
class _Paths:
    root: Path = Path(__file__).resolve().parents[1]

    @property
    def dataset(self) -> Path:        # put the extracted LPBlur folder here
        return self.root / "dataset"

    @property
    def results(self) -> Path:
        return self.root / "results"

    @property
    def figures(self) -> Path:
        return self.results / "figures"

    @property
    def tables(self) -> Path:
        return self.results / "tables"

    def make_dirs(self) -> None:
        for p in (self.dataset, self.figures, self.tables):
            p.mkdir(parents=True, exist_ok=True)


PATHS = _Paths()

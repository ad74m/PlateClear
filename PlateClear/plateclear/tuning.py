"""Parameter selection. ONLY the 'tune' split is used here - the 'test' split is never touched."""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import data, enhance, metrics


def grid_search(tune_pairs: pd.DataFrame, methods: list[str] | None = None, objective: str = "SSIM",
                max_images: int = 100, verbose: bool = True) -> tuple[dict[str, dict], pd.DataFrame]:
    """Try every parameter combination of every method on the tune split.
    Returns (best_params, full_log). Higher objective (SSIM or PSNR) is better."""
    methods = methods or list(enhance.METHODS)
    sample = tune_pairs.head(max_images)
    images = [data.load_pair(r) for _, r in sample.iterrows()]
    best, log = {}, []
    for name in methods:
        spec = enhance.METHODS[name]
        keys = list(spec["grid"])
        combos = [dict(zip(keys, v)) for v in itertools.product(*spec["grid"].values())] if keys else [{}]
        scores = []
        for combo in combos:
            vals = [getattr(metrics, objective.lower())(enhance.apply_method(name, blur, **combo), sharp) for blur, sharp in images]
            score = float(np.mean(vals))
            scores.append(score)
            log.append(dict(method=name, objective=objective, score=score,
                             params=json.dumps({k: v for k, v in combo.items()}, default=str)))
        i = int(np.argmax(scores))
        best[name] = {**spec["params"], **combos[i]}
        if verbose:
            print(f"{name:9s} best {objective}={scores[i]:.4f}  params={combos[i] or 'none'}")
    return best, pd.DataFrame(log)


def save_params(params: dict, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(params, indent=2))


def load_params(path: str | Path) -> dict:
    p = Path(path)
    return json.loads(p.read_text()) if p.exists() else {}

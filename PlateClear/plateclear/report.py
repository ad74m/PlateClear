"""Run every method over a dataset subset and build the result tables used by the notebook, GUI and slides."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import data, enhance, metrics, ocr
from .config import PATHS

BASELINE = "Blurred (no enhancement)"
METRIC_COLS = ["PSNR", "SSIM", "MSE", "MAE", "EdgeSSIM", "Sharpness", "Noise"]


def evaluate_dataset(pairs: pd.DataFrame, params: dict | None = None, methods: list[str] | None = None,
                     use_ocr: bool = False, progress=None) -> pd.DataFrame:
    """Long table: one row per (image, method) incl. the un-enhanced baseline.
    `progress(i, n)` is an optional callback (used by the GUI progress bar)."""
    methods = methods or list(enhance.METHODS)
    use_ocr = use_ocr and ocr.is_available()
    rows = []
    for i, (_, r) in enumerate(pairs.iterrows()):
        blur, sharp = data.load_pair(r)
        truth = ocr.read_plate(sharp) if use_ocr else ""
        outputs = {BASELINE: blur, **enhance.apply_all(blur, params, methods)}
        for name, img in outputs.items():
            row = dict(id=r["id"], method=name, condition=r.get("condition", "unknown"), role=r.get("role", "test"),
                       **metrics.evaluate(img, sharp))
            if use_ocr:
                pred = ocr.read_plate(img)
                row.update(OCR_pred=pred, OCR_truth=truth, OCR_charAcc=ocr.char_accuracy(pred, truth), OCR_exact=ocr.plate_match(pred, truth))
            rows.append(row)
        if progress:
            progress(i + 1, len(pairs))
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame, by: list[str] | None = None) -> pd.DataFrame:
    """Mean of every metric per method (optionally also per condition)."""
    cols = [c for c in METRIC_COLS + ["OCR_charAcc", "OCR_exact"] if c in df.columns]
    keys = (by or []) + ["method"]
    out = df.groupby(keys)[cols].mean().reset_index()
    order = {m: i for i, m in enumerate([BASELINE] + list(enhance.METHODS))}
    out["_o"] = out["method"].map(order)
    return out.sort_values((by or []) + ["_o"]).drop(columns="_o").reset_index(drop=True)


def gains(summary: pd.DataFrame) -> pd.DataFrame:
    """Difference of every metric from the blurred baseline row."""
    base = summary[summary.method == BASELINE].iloc[0]
    g = summary.copy()
    for c in ["PSNR", "SSIM", "EdgeSSIM"]:
        g["d" + c] = g[c] - base[c]
    for c in ["MSE", "MAE", "Noise"]:
        g["d" + c] = g[c] - base[c]
    return g


def answer_questions(df: pd.DataFrame) -> dict:
    """Answers to the four comparative-analysis questions of Task 3 (numbers + a short honest sentence each)."""
    s = summarize(df).set_index("method")
    base = s.loc[BASELINE]
    meths = [m for m in s.index if m != BASELINE]
    ans = {}

    # 1) character visibility (edge SSIM, or OCR accuracy when OCR was run)
    use_ocr = "OCR_charAcc" in s.columns and s["OCR_charAcc"].notna().any()
    col = "OCR_charAcc" if use_ocr else "EdgeSSIM"
    m = s.loc[meths, col].idxmax(); v, b = float(s.loc[m, col]), float(base[col])
    name = "OCR character accuracy" if use_ocr else "edge SSIM"
    ok = (v - b) >= 0.01
    ans["visibility"] = dict(method=m, value=v, basis=name, meaningful=bool(ok),
        text=(f"{m}: {name} {b:.3f} -> {v:.3f}." if ok else f"No meaningful gain: best is {m}, {name} {v:.3f} vs {b:.3f} for the blurred input."))

    # 2) low illumination (PSNR change on low-light images)
    ll = df[df["condition"].astype(str).str.startswith("low")]
    if len(ll):
        sl = summarize(ll).set_index("method")
        gain = (sl.loc[[x for x in sl.index if x != BASELINE], "PSNR"] - sl.loc[BASELINE, "PSNR"])
        m = gain.idxmax(); g = float(gain[m]); lose = gain[gain < -1.0]
        if g >= 0.5:
            txt = f"{m}: +{g:.1f} dB PSNR on low-light plates."
        else:
            txt = f"No gain: {m} {g:+.2f} dB."
            if len(lose):
                txt += f" {', '.join(lose.index)} lose {abs(lose.max()):.0f} to {abs(lose.min()):.0f} dB."
        ans["low_light"] = dict(method=m, value=g, basis="PSNR change on low-light images (dB)", meaningful=bool(g >= 0.5), text=txt)
    else:
        ans["low_light"] = dict(method="n/a", value=float("nan"), basis="no low-light images", meaningful=False, text="No low-light images in this subset.")

    # 3) reduce blur without excessive noise
    cand = [x for x in meths if s.loc[x, "Sharpness"] > base["Sharpness"] * 1.05 and s.loc[x, "Noise"] <= 1.5 * base["Noise"]]
    if cand:
        m = s.loc[cand, "SSIM"].idxmax()
        ans["deblur_clean"] = dict(method=m, value=float(s.loc[m, "SSIM"]), basis="SSIM among methods that sharpen with noise <= 1.5x baseline", meaningful=True,
            text=f"{m}: sharpness {base['Sharpness']:.1f} -> {s.loc[m, 'Sharpness']:.1f} with noise {s.loc[m, 'Noise']:.2f} (baseline {base['Noise']:.2f}).")
    else:
        m = s.loc[meths, "Sharpness"].idxmax()
        ans["deblur_clean"] = dict(method="none", value=float("nan"), basis="no method sharpened without extra noise", meaningful=False,
            text=f"None: {m} raises sharpness {base['Sharpness']:.1f} -> {s.loc[m, 'Sharpness']:.1f} but noise {base['Noise']:.2f} -> {s.loc[m, 'Noise']:.2f}.")

    # 4) preserve character edges
    m = s.loc[meths, "EdgeSSIM"].idxmax(); v, b = float(s.loc[m, "EdgeSSIM"]), float(base["EdgeSSIM"])
    bad = [x for x in meths if s.loc[x, "EdgeSSIM"] < b - 0.02]
    near = [x for x in meths if abs(s.loc[x, "EdgeSSIM"] - b) <= 0.02]
    txt = f"{', '.join(near)} stay near the baseline ({b:.3f})." if near else f"Best is {m} ({v:.3f}, baseline {b:.3f})."
    if bad:
        txt += " " + ", ".join(f"{x} {s.loc[x, 'EdgeSSIM']:.3f}" for x in bad) + " damage edges."
    ans["edges"] = dict(method=m, value=v, basis="edge SSIM", meaningful=bool(v - b >= 0.01), text=txt)
    return ans


def save_all(df: pd.DataFrame, out_dir: str | Path | None = None, tag: str = "") -> dict[str, Path]:
    """Write per_image.csv, summary.csv, summary_by_condition.csv and answers.json."""
    out = Path(out_dir or PATHS.tables)
    out.mkdir(parents=True, exist_ok=True)
    paths = {}
    paths["per_image"] = out / f"per_image{tag}.csv"; df.to_csv(paths["per_image"], index=False)
    paths["summary"] = out / f"summary{tag}.csv"; summarize(df).round(4).to_csv(paths["summary"], index=False)
    paths["by_condition"] = out / f"summary_by_condition{tag}.csv"; summarize(df, by=["condition"]).round(4).to_csv(paths["by_condition"], index=False)
    paths["answers"] = out / f"answers{tag}.json"; paths["answers"].write_text(json.dumps(answer_questions(df), indent=2))
    return paths

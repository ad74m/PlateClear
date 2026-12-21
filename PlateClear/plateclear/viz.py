"""Plotting helpers (matplotlib). Every function returns the Figure and optionally saves it as PNG."""
from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from . import data, metrics

PALETTE = ["#9AA0A6", "#E74B5A", "#E86A88", "#EEB422", "#A5BC32", "#769529", "#2EC4B6", "#6C8EBF", "#B07CC6"]


def _save(fig, save_as):
    if save_as:
        Path(save_as).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_as, dpi=160, bbox_inches="tight", facecolor="white")
    return fig


def show_pairs(pairs, n: int = 5, save_as=None):
    """Task 1: blurred image (top) vs its sharp reference (bottom), both converted to grayscale."""
    n = min(n, len(pairs))
    fig, axes = plt.subplots(2, n, figsize=(2.6 * n, 3.0), squeeze=False)
    for j in range(n):
        b, s = data.load_pair(pairs.iloc[j])
        axes[0, j].imshow(b, cmap="gray", vmin=0, vmax=255); axes[1, j].imshow(s, cmap="gray", vmin=0, vmax=255)
        axes[0, j].set_title(f"Blurred #{j + 1}", fontsize=9); axes[1, j].set_title("Sharp reference", fontsize=9)
    for a in axes.ravel():
        a.axis("off")
    fig.tight_layout()
    return _save(fig, save_as)


def intensity_distributions(pairs, max_images: int = 200, save_as=None):
    """Mean grayscale histogram of blurred vs sharp images, split by normal / low-light condition."""
    import pandas as pd
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.4))
    h_b, h_s = np.zeros(256), np.zeros(256)
    cond_h = {"normal": np.zeros(256), "low_light": np.zeros(256)}
    cnt = {"normal": 0, "low_light": 0}
    for _, r in pairs.head(max_images).iterrows():
        b, s = data.load_pair(r)
        hb = np.bincount(b.ravel(), minlength=256) / b.size; hs = np.bincount(s.ravel(), minlength=256) / s.size
        h_b += hb; h_s += hs
        c = r.get("condition", "normal")
        if c in cond_h:
            cond_h[c] += hb; cnt[c] += 1
    n = min(max_images, len(pairs))
    axes[0].plot(h_b / n, color=PALETTE[1], label="blurred"); axes[0].plot(h_s / n, color=PALETTE[6], label="sharp")
    axes[0].set_title("Mean histogram: blurred vs sharp"); axes[0].legend()
    for k, c in zip(cond_h, [PALETTE[4], PALETTE[3]]):
        if cnt[k]:
            axes[1].plot(cond_h[k] / cnt[k], color=c, label=f"{k} (n={cnt[k]})")
    axes[1].set_title("Blurred images by condition"); axes[1].legend()
    means = [data.load_gray(p).mean() for p in pairs["blur"].head(max_images)]
    axes[2].hist(means, bins=25, color=PALETTE[7]); axes[2].set_title("Mean brightness per image"); axes[2].set_xlabel("mean gray level")
    for a in axes[:2]:
        a.set_xlabel("gray level"); a.set_ylabel("fraction of pixels")
    fig.tight_layout()
    return _save(fig, save_as)


def comparison_grid(blur, sharp, outputs: dict, show_metrics: bool = True, save_as=None, title: str | None = None):
    """Blurred | every enhanced image | sharp reference, with PSNR / SSIM printed under each panel."""
    panels = [("Blurred input", blur)] + list(outputs.items()) + [("Sharp reference", sharp)]
    n = len(panels)
    cols = min(n, 5)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.0 * cols, 1.9 * rows + 0.5), squeeze=False)
    for ax, (name, img) in zip(axes.ravel(), panels):
        ax.imshow(img, cmap="gray", vmin=0, vmax=255); ax.axis("off")
        sub = ""
        if show_metrics and name != "Sharp reference":
            sub = f"\nPSNR {metrics.psnr(img, sharp):.1f} dB | SSIM {metrics.ssim(img, sharp):.3f}"
        ax.set_title(name + sub, fontsize=8)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    if title:
        fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    return _save(fig, save_as)


def histogram_panel(blur, sharp, outputs: dict, save_as=None):
    """Gray-level histograms of the input, the reference and every method (shows what each method does to intensity)."""
    items = [("Blurred", blur)] + list(outputs.items()) + [("Sharp ref.", sharp)]
    cols = min(len(items), 5); rows = int(np.ceil(len(items) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(2.8 * cols, 1.9 * rows + 0.3), squeeze=False)
    for ax, (name, img) in zip(axes.ravel(), items):
        ax.hist(img.ravel(), bins=64, range=(0, 255), color=PALETTE[6] if name == "Sharp ref." else PALETTE[1])
        ax.set_title(name, fontsize=8); ax.set_yticks([]); ax.tick_params(labelsize=7)
    for ax in axes.ravel()[len(items):]:
        ax.axis("off")
    fig.tight_layout()
    return _save(fig, save_as)


def metric_bars(summary, save_as=None):
    """Grouped bars: mean PSNR, SSIM and MSE for every method (baseline in gray)."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    names = list(summary["method"])
    colors = [PALETTE[0]] + [PALETTE[(i % 8) + 1] for i in range(len(names) - 1)]
    for ax, (col, better) in zip(axes, [("PSNR", "higher is better"), ("SSIM", "higher is better"), ("MSE", "lower is better")]):
        ax.bar(range(len(names)), summary[col], color=colors)
        ax.set_xticks(range(len(names))); ax.set_xticklabels([n.replace(" (no enhancement)", "") for n in names], rotation=40, ha="right", fontsize=8)
        ax.set_title(f"{col}  ({better})", fontsize=10)
    fig.tight_layout()
    return _save(fig, save_as)


def metric_boxplot(df, metric: str = "SSIM", save_as=None):
    """Distribution of one metric over all images, per method."""
    order = list(dict.fromkeys(df["method"]))
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.boxplot([df[df["method"] == m][metric] for m in order], showfliers=False)      # works on old and new matplotlib
    ax.set_xticks(range(1, len(order) + 1)); ax.set_xticklabels([o.replace(" (no enhancement)", "") for o in order])
    ax.set_title(f"{metric} distribution per method"); plt.setp(ax.get_xticklabels(), rotation=40, ha="right", fontsize=8)
    fig.tight_layout()
    return _save(fig, save_as)


def condition_bars(by_cond, metric: str = "PSNR", save_as=None):
    """Mean metric per method, split by lighting condition (answers 'which method handles low light better?')."""
    piv = by_cond.pivot(index="method", columns="condition", values=metric)
    piv = piv.loc[[m for m in by_cond["method"].drop_duplicates()]]
    ax = piv.plot(kind="bar", figsize=(8, 3.6), color=[PALETTE[4], PALETTE[3], PALETTE[7]][: piv.shape[1]])
    ax.set_title(f"{metric} by lighting condition"); ax.set_xlabel(""); ax.legend(loc="upper right", frameon=False)
    plt.setp(ax.get_xticklabels(), rotation=40, ha="right", fontsize=8)
    fig = ax.get_figure(); fig.tight_layout()
    return _save(fig, save_as)


def examples_sheet(pairs, params: dict, methods: list[str], n: int = 10, save_as=None):
    """Deliverable: visual comparison of n plates. One row per plate: Blurred | methods... | Sharp reference."""
    from . import enhance
    n = min(n, len(pairs))
    cols = len(methods) + 2
    fig, axes = plt.subplots(n, cols, figsize=(1.9 * cols, 1.05 * n + 0.6), squeeze=False)
    for i in range(n):
        blur, sharp = data.load_pair(pairs.iloc[i])
        outs = enhance.apply_all(blur, params, methods)
        for j, (name, img) in enumerate([("Blurred", blur)] + list(outs.items()) + [("Reference", sharp)]):
            ax = axes[i, j]
            ax.imshow(img, cmap="gray", vmin=0, vmax=255); ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if i == 0:
                ax.set_title(name, fontsize=8)
    fig.tight_layout(pad=0.3)
    return _save(fig, save_as)


def technique_card(blur, sharp, enhanced, name: str, save_as=None):
    """One technique: input | enhanced | reference (top) and their histograms (bottom)."""
    fig, axes = plt.subplots(2, 3, figsize=(8.2, 4.4), gridspec_kw=dict(height_ratios=[1.3, 1]))
    imgs = [("Blurred input", blur), (f"{name} output", enhanced), ("Sharp reference", sharp)]
    for j, (t, im) in enumerate(imgs):
        axes[0, j].imshow(im, cmap="gray", vmin=0, vmax=255); axes[0, j].axis("off")
        sub = "" if t.startswith("Sharp") else f"\nPSNR {metrics.psnr(im, sharp):.1f} dB | SSIM {metrics.ssim(im, sharp):.3f}"
        axes[0, j].set_title(t + sub, fontsize=9)
        axes[1, j].hist(im.ravel(), bins=64, range=(0, 255), color=[PALETTE[0], PALETTE[1], PALETTE[6]][j])
        axes[1, j].set_yticks([]); axes[1, j].tick_params(labelsize=7); axes[1, j].set_xlabel("gray level", fontsize=7)
    fig.tight_layout()
    return _save(fig, save_as)


def ocr_bars(ocr_summary, save_as=None):
    """Bar chart of OCR character accuracy per method (one row per method)."""
    order = list(ocr_summary.index)
    fig, ax = plt.subplots(figsize=(9.0, 3.4))
    colors = [PALETTE[6] if i == 0 else PALETTE[1] for i in range(len(order))]
    ax.bar(range(len(order)), ocr_summary["charAcc"].values, color=colors)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(order, rotation=60, ha="right", fontsize=7)
    ax.set_ylabel("character accuracy")
    ax.set_title("OCR character accuracy (readable plates only)", fontsize=9)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    return _save(fig, save_as)

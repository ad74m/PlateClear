"""Tab 2 - run every method on the loaded image and compare them side by side."""
import csv
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from plateclear import enhance, metrics
from . import theme

COLS = ["Method", "PSNR", "SSIM", "MSE", "EdgeSSIM", "Sharpness", "Noise"]


class CompareTab(ttk.Frame):
    def __init__(self, parent, state):
        super().__init__(parent)
        self.state, self.rows = state, []
        bar = ttk.Frame(self, style="Panel.TFrame"); bar.pack(fill="x", padx=10, pady=10)
        ttk.Label(bar, text="Runs all 8 methods on the image loaded in the first tab.", style="Muted.TLabel").pack(side="left", padx=12, pady=10)
        ttk.Button(bar, text="Export table (CSV)…", command=self.export).pack(side="right", padx=8)
        ttk.Button(bar, text="Run all methods", style="Accent.TButton", command=self.run).pack(side="right", padx=4)
        body = ttk.Frame(self); body.pack(fill="both", expand=True, padx=10, pady=(0, 10))
        self.tree = ttk.Treeview(body, columns=COLS, show="headings", height=10)   # packed first so it is never cut off
        self.tree.pack(side="bottom", fill="x", pady=(8, 0))
        self.fig = Figure(figsize=(8, 3.4), dpi=100, facecolor=theme.BG)
        self.canvas = FigureCanvasTkAgg(self.fig, master=body)
        self.canvas.get_tk_widget().pack(side="top", fill="both", expand=True)
        for c in COLS:
            self.tree.heading(c, text=c); self.tree.column(c, width=110 if c != "Method" else 190, anchor="center" if c != "Method" else "w")
        self.tree.tag_configure("best", foreground=theme.LIME)

    def run(self):
        s = self.state
        if not s.has_image:
            return messagebox.showinfo("PlateClear", "Load an image in the first tab.")
        outs = {"Blurred input": s.blur, **enhance.apply_all(s.blur, s.params)}
        self.rows = []
        for name, im in outs.items():
            m = metrics.evaluate(im, s.sharp) if s.sharp is not None else dict(PSNR=float("nan"), SSIM=float("nan"), MSE=float("nan"), EdgeSSIM=float("nan"),
                                                                                Sharpness=metrics.sharpness(im), Noise=metrics.noise_sigma(im))
            self.rows.append((name, m))
        self._draw(outs)
        self._fill()

    def _draw(self, outs):
        self.fig.clear()
        items = list(outs.items()) + ([("Sharp reference", self.state.sharp)] if self.state.sharp is not None else [])
        cols = 5; rows = -(-len(items) // cols)
        for i, (name, im) in enumerate(items):
            ax = self.fig.add_subplot(rows, cols, i + 1); ax.imshow(im, cmap="gray", vmin=0, vmax=255); ax.axis("off")
            ax.set_title(name, color=theme.TEAL if "reference" in name else theme.FG, fontsize=9)
        self.fig.tight_layout(); self.canvas.draw_idle()

    def _fill(self):
        self.tree.delete(*self.tree.get_children())
        best = None
        if self.state.sharp is not None:
            cand = [(m["SSIM"], n) for n, m in self.rows if n != "Blurred input"]
            best = max(cand)[1] if cand else None
        for name, m in self.rows:
            vals = [name] + [("-" if m[k] != m[k] else f"{m[k]:.3f}") for k in COLS[1:]]
            self.tree.insert("", "end", values=vals, tags=("best",) if name == best else ())

    def export(self):
        if not self.rows:
            return
        f = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV", "*.csv")], initialfile="comparison.csv")
        if f:
            with open(f, "w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh); w.writerow(COLS)
                for n, m in self.rows:
                    w.writerow([n] + [m[k] for k in COLS[1:]])

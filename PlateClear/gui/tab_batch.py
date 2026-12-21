"""Tab 3 - batch evaluation on a dataset folder (runs in a background thread so the window stays responsive)."""
import queue
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from plateclear import PATHS, data, ocr, report, tuning
from . import theme


class BatchTab(ttk.Frame):
    def __init__(self, parent, state):
        super().__init__(parent)
        self.state, self.df, self.q = state, None, queue.Queue()
        p = ttk.Frame(self, style="Panel.TFrame"); p.pack(fill="x", padx=10, pady=10)
        ttk.Label(p, text="Dataset folder", style="Panel.TLabel").grid(row=0, column=0, padx=12, pady=(12, 4), sticky="w")
        self.root_var = tk.StringVar(value=str(PATHS.dataset / "LPBlur"))
        ttk.Entry(p, textvariable=self.root_var, width=70).grid(row=0, column=1, padx=4, pady=(12, 4), sticky="we")
        ttk.Button(p, text="Browse…", command=self.browse).grid(row=0, column=2, padx=8, pady=(12, 4))
        ttk.Label(p, text="Number of images", style="Panel.TLabel").grid(row=1, column=0, padx=12, pady=4, sticky="w")
        self.n_var = tk.IntVar(value=500)
        ttk.Spinbox(p, from_=10, to=10288, increment=50, textvariable=self.n_var, width=8).grid(row=1, column=1, sticky="w", padx=4)
        self.ocr_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(p, text="Include OCR (slower)", variable=self.ocr_var).grid(row=1, column=1, padx=(120, 0), sticky="w")
        self.run_btn = ttk.Button(p, text="Run evaluation", style="Accent.TButton", command=self.start)
        self.run_btn.grid(row=1, column=2, padx=8, pady=8)
        p.columnconfigure(1, weight=1)
        self.bar = ttk.Progressbar(self, mode="determinate"); self.bar.pack(fill="x", padx=10)
        self.status = ttk.Label(self, text="Idle. Choose the dataset folder and press Run.", foreground=theme.MUTED); self.status.pack(anchor="w", padx=12, pady=4)

        ttk.Button(self, text="Save tables to results/ folder", command=self.save).pack(side="bottom", anchor="e", padx=12, pady=(0, 10))
        body = ttk.Frame(self); body.pack(fill="both", expand=True, padx=10, pady=(0, 10))
        cols = ["Method", "PSNR", "SSIM", "MSE", "MAE", "EdgeSSIM"]
        self.tree = ttk.Treeview(body, columns=cols, show="headings", height=10)
        for c in cols:
            self.tree.heading(c, text=c); self.tree.column(c, width=100 if c != "Method" else 200, anchor="w" if c == "Method" else "center")
        self.tree.pack(side="left", fill="y")
        self.tree.tag_configure("base", foreground=theme.MUTED); self.tree.tag_configure("best", foreground=theme.LIME)
        self.fig = Figure(figsize=(5, 3.2), dpi=100, facecolor=theme.BG)
        self.canvas = FigureCanvasTkAgg(self.fig, master=body); self.canvas.get_tk_widget().pack(side="left", fill="both", expand=True, padx=(10, 0))

    def browse(self):
        d = filedialog.askdirectory(title="LPBlur dataset folder")
        if d:
            self.root_var.set(d)

    def start(self):
        pairs = data.discover_pairs(self.root_var.get())
        if pairs.empty:
            return messagebox.showerror("PlateClear", "No blurred/sharp pairs found in that folder.\nSee README.md -> Dataset.")
        pairs = data.train_test_split(data.add_condition_tags(data.select_subset(pairs, self.n_var.get())))
        self.run_btn.config(state="disabled"); self.bar.config(value=0, maximum=len(pairs))
        self.status.config(text="Tuning parameters on the 'tune' split…")
        threading.Thread(target=self._work, args=(pairs, self.ocr_var.get()), daemon=True).start()
        self.after(100, self._poll)

    # The worker thread only puts messages in a queue; the Tk main thread reads them (Tk is not thread-safe).
    def _work(self, pairs, use_ocr):
        try:
            best, _ = tuning.grid_search(pairs[pairs.role == "tune"], max_images=60, verbose=False)
            self.state.params = best
            test = pairs[pairs.role == "test"]
            self.q.put(("total", len(test)))
            df = report.evaluate_dataset(test, best, use_ocr=use_ocr and ocr.is_available(), progress=lambda i, n: self.q.put(("progress", i, n)))
            self.q.put(("done", df))
        except Exception as e:
            self.q.put(("error", str(e)))

    def _poll(self):
        finished = False
        try:
            while True:
                msg = self.q.get_nowait()
                if msg[0] == "total":
                    self.bar.config(maximum=msg[1], value=0)
                elif msg[0] == "progress":
                    self.bar.config(value=msg[1]); self.status.config(text=f"Evaluating test images… {msg[1]}/{msg[2]}")
                elif msg[0] == "done":
                    self._done(msg[1]); finished = True
                elif msg[0] == "error":
                    messagebox.showerror("PlateClear", msg[1]); self.run_btn.config(state="normal"); finished = True
        except queue.Empty:
            pass
        if not finished:
            self.after(100, self._poll)

    def _done(self, df):
        self.df = df; self.run_btn.config(state="normal")
        s = report.summarize(df)
        self.status.config(text=f"Done: {df['id'].nunique()} test plates evaluated.")
        self.tree.delete(*self.tree.get_children())
        best = s[s.method != report.BASELINE].sort_values("SSIM").iloc[-1]["method"]
        for _, r in s.iterrows():
            tag = ("base",) if r["method"] == report.BASELINE else (("best",) if r["method"] == best else ())
            self.tree.insert("", "end", values=[r["method"].replace(" (no enhancement)", "")] + [f"{r[c]:.3f}" for c in ["PSNR", "SSIM", "MSE", "MAE", "EdgeSSIM"]], tags=tag)
        self.fig.clear(); ax = self.fig.add_subplot(111); ax.set_facecolor(theme.PANEL)
        names = [m.replace(" (no enhancement)", "") for m in s["method"]]
        ax.bar(range(len(s)), s["SSIM"], color=[theme.MUTED] + [theme.RED] * (len(s) - 1))
        ax.set_xticks(range(len(s))); ax.set_xticklabels(names, rotation=40, ha="right", color=theme.FG, fontsize=8)
        ax.set_title("Mean SSIM per method", color=theme.FG); ax.tick_params(colors=theme.MUTED)
        for sp in ax.spines.values(): sp.set_visible(False)
        self.fig.tight_layout(); self.canvas.draw_idle()

    def save(self):
        if self.df is None:
            return messagebox.showinfo("PlateClear", "Run the evaluation first.")
        paths = report.save_all(self.df, tag="_GUI")
        messagebox.showinfo("PlateClear", "Saved:\n" + "\n".join(str(p) for p in paths.values()))

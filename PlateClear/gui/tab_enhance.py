"""Tab 1 - enhance a single image with live parameter sliders, histograms, metrics and OCR."""
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from plateclear import data, enhance, metrics, ocr
from . import theme

# slider specs: name -> (min, max, step, is_int)
SLIDERS = {
    "clip_limit": (1.0, 8.0, 0.5, False), "tile": (2, 16, 2, True), "gamma": (0.3, 2.0, 0.05, False),
    "sigma": (0.3, 5.0, 0.1, False), "amount": (0.0, 4.0, 0.1, False), "length": (3, 25, 2, True),
    "angle": (-45, 45, 1, False), "balance": (0.01, 1.0, 0.01, False), "ksize": (3, 11, 2, True),
}


class EnhanceTab(ttk.Frame):
    def __init__(self, parent, state):
        super().__init__(parent)
        self.state, self.vars, self._job = state, {}, None
        self.enhanced = None
        self._build_controls()
        self._build_canvas()
        state.listeners.append(self.refresh)
        self._on_method()

    # ------------------------------------------------------------------ layout
    def _build_controls(self):
        p = ttk.Frame(self, style="Panel.TFrame", width=320)
        p.pack(side="left", fill="y", padx=(10, 0), pady=10)
        p.pack_propagate(False)
        pad = dict(padx=14, pady=(4, 4), fill="x")
        ttk.Label(p, text="1  INPUT", style="Title.TLabel").pack(anchor="w", padx=14, pady=(14, 4))
        ttk.Button(p, text="Open blurred image…", command=self.open_blur).pack(**pad)
        ttk.Button(p, text="Open sharp reference (optional)…", command=self.open_sharp).pack(**pad)
        self.lbl_files = ttk.Label(p, text="No image loaded", style="Muted.TLabel", wraplength=280)
        self.lbl_files.pack(anchor="w", padx=14)

        ttk.Label(p, text="2  METHOD", style="Title.TLabel").pack(anchor="w", padx=14, pady=(16, 4))
        self.method = tk.StringVar(value="CLAHE")
        cb = ttk.Combobox(p, textvariable=self.method, values=list(enhance.METHODS), state="readonly")
        cb.pack(**pad)
        cb.bind("<<ComboboxSelected>>", lambda e: self._on_method())
        self.lbl_desc = ttk.Label(p, text="", style="Muted.TLabel", wraplength=280)
        self.lbl_desc.pack(anchor="w", padx=14)
        self.slider_box = ttk.Frame(p, style="Panel.TFrame")
        self.slider_box.pack(fill="x", padx=14, pady=6)
        row = ttk.Frame(p, style="Panel.TFrame"); row.pack(fill="x", padx=14, pady=2)
        ttk.Button(row, text="Reset", command=self._on_method).pack(side="left")
        ttk.Button(row, text="Use tuned values", command=self._use_tuned).pack(side="left", padx=6)

        ttk.Label(p, text="3  RESULT", style="Title.TLabel").pack(anchor="w", padx=14, pady=(14, 4))
        self.txt = tk.Text(p, height=9, bg=theme.CARD, fg=theme.FG, font=theme.MONO, relief="flat", padx=8, pady=6)
        self.txt.pack(padx=14, fill="x")
        row = ttk.Frame(p, style="Panel.TFrame"); row.pack(fill="x", padx=14, pady=8)
        ttk.Button(row, text="Read plate (OCR)", command=self.run_ocr).pack(side="left")
        ttk.Button(row, text="Save result…", style="Accent.TButton", command=self.save).pack(side="right")

    def _build_canvas(self):
        self.fig = Figure(figsize=(8, 5.4), dpi=100, facecolor=theme.BG)
        self.canvas = FigureCanvasTkAgg(self.fig, master=self)
        self.canvas.get_tk_widget().pack(side="left", fill="both", expand=True, padx=10, pady=10)

    # ------------------------------------------------------------------ file actions
    def open_blur(self):
        f = filedialog.askopenfilename(title="Blurred image", filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff")])
        if f:
            self.state.blur, self.state.blur_name = data.load_gray(f), f.split("/")[-1].split("\\")[-1]
            self.state.notify()

    def open_sharp(self):
        f = filedialog.askopenfilename(title="Sharp reference", filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff")])
        if f:
            s = data.load_gray(f)
            if self.state.blur is not None and s.shape != self.state.blur.shape:
                s = cv2.resize(s, (self.state.blur.shape[1], self.state.blur.shape[0]), interpolation=cv2.INTER_AREA)
            self.state.sharp, self.state.sharp_name = s, f.split("/")[-1].split("\\")[-1]
            self.state.notify()

    def save(self):
        if self.enhanced is None:
            return messagebox.showinfo("PlateClear", "Load an image first.")
        f = filedialog.asksaveasfilename(defaultextension=".png", filetypes=[("PNG", "*.png")], initialfile=f"{self.method.get()}_result.png")
        if f:
            ok, buf = cv2.imencode(".png", self.enhanced)
            if ok:
                buf.tofile(f)

    # ------------------------------------------------------------------ parameters
    def _on_method(self):
        name = self.method.get()
        self.lbl_desc.config(text=enhance.DESCRIPTIONS[name])
        for w in self.slider_box.winfo_children():
            w.destroy()
        self.vars = {}
        for key, default in enhance.METHODS[name]["params"].items():
            lo, hi, step, is_int = SLIDERS[key]
            var = tk.DoubleVar(value=default)
            self.vars[key] = (var, is_int, step)
            r = ttk.Frame(self.slider_box, style="Panel.TFrame"); r.pack(fill="x", pady=2)
            ttk.Label(r, text=key, style="Panel.TLabel", width=11).pack(side="left")
            val = ttk.Label(r, text="", style="Panel.TLabel", width=6); val.pack(side="right")
            sc = ttk.Scale(r, from_=lo, to=hi, variable=var, command=lambda _v, v=var, l=val, i=is_int, s=step: self._slide(v, l, i, s))
            sc.pack(side="left", fill="x", expand=True, padx=6)
            self._slide(var, val, is_int, step, apply=False)
        self.refresh()

    def _slide(self, var, label, is_int, step, apply=True):
        v = round(var.get() / step) * step
        v = int(v) if is_int else round(v, 3)
        var.set(v)
        label.config(text=str(v))
        if apply:
            if self._job:
                self.after_cancel(self._job)
            self._job = self.after(120, self.refresh)        # debounce: recompute 120 ms after the last move

    def _use_tuned(self):
        tuned = self.state.params.get(self.method.get())
        if not tuned:
            return messagebox.showinfo("PlateClear", "No tuned parameters found. Run the notebook first (results/best_params.json).")
        for k, (var, _, _) in self.vars.items():
            if k in tuned and isinstance(tuned[k], (int, float)):
                var.set(tuned[k])
        self.refresh()

    def current_params(self):
        return {k: (int(v.get()) if is_int else float(v.get())) for k, (v, is_int, _) in self.vars.items()}

    # ------------------------------------------------------------------ drawing
    def refresh(self):
        s = self.state
        names = " | ".join(x for x in (s.blur_name, s.sharp_name) if x)
        self.lbl_files.config(text=names or "No image loaded")
        self.fig.clear()
        if not s.has_image:
            self.fig.text(0.5, 0.5, "Open a blurred license-plate image to start", color=theme.MUTED, ha="center", fontsize=13)
            self.canvas.draw_idle(); self.enhanced = None
            return
        try:
            self.enhanced = enhance.apply_method(self.method.get(), s.blur, **self.current_params())
        except Exception as e:                                     # e.g. invalid parameter combination
            self.fig.text(0.5, 0.5, f"Error: {e}", color=theme.RED, ha="center"); self.canvas.draw_idle(); return
        panels = [("Blurred input", s.blur, theme.MUTED), (f"{self.method.get()} result", self.enhanced, theme.RED)]
        if s.sharp is not None:
            panels.append(("Sharp reference", s.sharp, theme.TEAL))
        gs = self.fig.add_gridspec(2, len(panels), height_ratios=[1.0, 0.8], hspace=0.12, wspace=0.08, left=0.03, right=0.97, top=0.94, bottom=0.07)
        for j, (t, im, c) in enumerate(panels):
            ax = self.fig.add_subplot(gs[0, j]); ax.imshow(im, cmap="gray", vmin=0, vmax=255); ax.axis("off")
            ax.set_title(t, color=c, fontsize=10)
            hx = self.fig.add_subplot(gs[1, j]); hx.hist(im.ravel(), bins=64, range=(0, 255), color=c)
            hx.set_facecolor(theme.PANEL); hx.set_yticks([]); hx.tick_params(colors=theme.MUTED, labelsize=8)
            for sp in hx.spines.values(): sp.set_visible(False)
        self.canvas.draw_idle()
        self._write_metrics()

    def _write_metrics(self):
        s, e = self.state, self.enhanced
        lines = [f"{'':14}{'blurred':>9}{'enhanced':>10}"]
        if s.sharp is not None:
            lines += [f"{'PSNR (dB)':14}{metrics.psnr(s.blur, s.sharp):9.2f}{metrics.psnr(e, s.sharp):10.2f}",
                      f"{'SSIM':14}{metrics.ssim(s.blur, s.sharp):9.3f}{metrics.ssim(e, s.sharp):10.3f}",
                      f"{'MSE':14}{metrics.mse(s.blur, s.sharp):9.1f}{metrics.mse(e, s.sharp):10.1f}"]
        else:
            lines.append("(load a sharp reference for PSNR/SSIM/MSE)")
        lines += [f"{'Sharpness':14}{metrics.sharpness(s.blur):9.0f}{metrics.sharpness(e):10.0f}",
                  f"{'Noise sigma':14}{metrics.noise_sigma(s.blur):9.2f}{metrics.noise_sigma(e):10.2f}"]
        self.txt.config(state="normal"); self.txt.delete("1.0", "end"); self.txt.insert("1.0", "\n".join(lines)); self.txt.config(state="disabled")

    def run_ocr(self):
        if not self.state.has_image:
            return
        if not ocr.is_available():
            return messagebox.showinfo("PlateClear", "OCR needs RapidOCR: pip install rapidocr-onnxruntime (see README.md).")
        a, b = ocr.read_plate(self.state.blur), ocr.read_plate(self.enhanced)
        extra = f"\nsharp ref.  : {ocr.read_plate(self.state.sharp) or '-'}" if self.state.sharp is not None else ""
        self.txt.config(state="normal"); self.txt.insert("end", f"\n\nOCR blurred  : {a or '-'}\nOCR enhanced : {b or '-'}{extra}"); self.txt.config(state="disabled")

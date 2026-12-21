"""PlateClear desktop GUI.   Run:  python gui/app.py"""
import sys
import tkinter as tk
from pathlib import Path
from tkinter import ttk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # make `plateclear` importable

import matplotlib
matplotlib.use("TkAgg")
from PIL import Image, ImageTk

from plateclear import PATHS, tuning
from gui import theme
from gui.state import State
from gui.tab_about import AboutTab
from gui.tab_batch import BatchTab
from gui.tab_compare import CompareTab
from gui.tab_enhance import EnhanceTab


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("PlateClear - License Plate Enhancement")
        self.geometry("1320x820"); self.minsize(1100, 700)
        theme.apply(self)
        self.state_ = State(params=tuning.load_params(PATHS.results / "best_params.json"))
        header = ttk.Frame(self); header.pack(fill="x", padx=14, pady=(10, 0))
        icon = Image.open(PATHS.root / "assets" / "logo_icon.png").convert("RGBA").resize((46, 36))
        self._icon = ImageTk.PhotoImage(icon)
        ttk.Label(header, image=self._icon).pack(side="left")
        ttk.Label(header, text="Plate", style="H.TLabel").pack(side="left", padx=(8, 0))
        ttk.Label(header, text="Clear", style="H.TLabel", foreground=theme.RED).pack(side="left")
        ttk.Label(header, text="   Grayscale license-plate enhancement", foreground=theme.MUTED).pack(side="left", pady=(5, 0))
        nb = ttk.Notebook(self); nb.pack(fill="both", expand=True, padx=6, pady=6)
        self.tabs = dict(enhance=EnhanceTab(nb, self.state_), compare=CompareTab(nb, self.state_),
                         batch=BatchTab(nb, self.state_), about=AboutTab(nb, self.state_))
        for key, title in [("enhance", "  Enhance  "), ("compare", "  Compare all  "), ("batch", "  Batch evaluation  "), ("about", "  Help  ")]:
            nb.add(self.tabs[key], text=title)
        self.nb = nb


if __name__ == "__main__":
    App().mainloop()

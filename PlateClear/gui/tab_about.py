"""Tab 4 - short help + project info."""
from tkinter import ttk

from PIL import Image, ImageTk

from plateclear import PATHS
from . import theme

HELP = """HOW TO USE
 1.  Enhance tab  → open a blurred plate (and, optionally, its sharp reference), pick a method and move the sliders.
                    The histograms and the PSNR / SSIM / MSE numbers update live.
 2.  Compare tab  → runs all 8 methods on the same image; the best SSIM is highlighted.
 3.  Batch tab    → evaluates the methods on hundreds of LPBlur images (parameters are tuned on a separate split).

PROJECT RULES
 •  Grayscale processing only   •  The sharp image is the ground truth   •  Test images are never used for tuning
"""


class AboutTab(ttk.Frame):
    def __init__(self, parent, state):
        super().__init__(parent)
        img = Image.open(PATHS.root / "assets" / "logo.png").convert("RGBA")
        bg = Image.new("RGBA", img.size, theme.BG); bg.alpha_composite(img)
        self.photo = ImageTk.PhotoImage(bg.resize((860, 260)))
        ttk.Label(self, image=self.photo).pack(pady=(20, 6))
        ttk.Label(self, text="Grayscale License-Plate Enhancement  ·  Image Processing Course Project  ·  Dataset: LPBlur", foreground=theme.MUTED).pack()
        box = ttk.Frame(self, style="Panel.TFrame"); box.pack(padx=40, pady=22, fill="x")
        ttk.Label(box, text=HELP, style="Panel.TLabel", justify="left", font=("Consolas", 10)).pack(padx=24, pady=20, anchor="w")

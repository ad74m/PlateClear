"""Dark theme shared by every GUI tab (colours match the presentation)."""
from tkinter import ttk

BG, PANEL, CARD = "#1f1f1f", "#262626", "#2e2e2e"
FG, MUTED = "#EDEDED", "#9AA0A6"
RED, GOLD, LIME, TEAL = "#E74B5A", "#EEB422", "#A5BC32", "#2EC4B6"
FONT, FONT_B, FONT_H = ("Segoe UI", 10), ("Segoe UI", 10, "bold"), ("Segoe UI", 15, "bold")
MONO = ("Consolas", 10)


def apply(root):
    root.configure(bg=BG)
    st = ttk.Style(root)
    st.theme_use("clam")
    st.configure(".", background=BG, foreground=FG, fieldbackground=CARD, font=FONT, borderwidth=0, focuscolor=BG)
    st.configure("TFrame", background=BG)
    st.configure("Panel.TFrame", background=PANEL)
    st.configure("Card.TFrame", background=CARD)
    st.configure("TLabel", background=BG, foreground=FG)
    st.configure("Panel.TLabel", background=PANEL)
    st.configure("Card.TLabel", background=CARD)
    st.configure("Muted.TLabel", background=PANEL, foreground=MUTED)
    st.configure("H.TLabel", background=BG, foreground=FG, font=FONT_H)
    st.configure("Title.TLabel", background=PANEL, foreground=GOLD, font=FONT_B)
    st.configure("TButton", background=CARD, foreground=FG, padding=(10, 6), relief="flat")
    st.map("TButton", background=[("active", "#3a3a3a")])
    st.configure("Accent.TButton", background=RED, foreground="white", font=FONT_B)
    st.map("Accent.TButton", background=[("active", "#f0606e"), ("disabled", "#5a3a3e")])
    st.configure("TNotebook", background=BG, tabmargins=(8, 6, 0, 0), bordercolor=BG, lightcolor=BG, darkcolor=BG)
    st.configure("TNotebook.Tab", background=PANEL, foreground=MUTED, padding=(18, 8), font=FONT_B, bordercolor=BG, lightcolor=PANEL, darkcolor=PANEL)
    st.map("TNotebook.Tab", background=[("selected", CARD)], foreground=[("selected", FG)], lightcolor=[("selected", CARD)], darkcolor=[("selected", CARD)])
    st.configure("Horizontal.TScale", background=PANEL, troughcolor="#444", bordercolor=PANEL, lightcolor=RED, darkcolor=RED)
    st.configure("TCombobox", fieldbackground=CARD, background=CARD, foreground=FG, arrowcolor=FG, bordercolor=CARD, lightcolor=CARD, darkcolor=CARD)
    st.map("TCombobox", fieldbackground=[("readonly", CARD)], foreground=[("readonly", FG)], selectbackground=[("readonly", CARD)], selectforeground=[("readonly", FG)])
    root.option_add("*TCombobox*Listbox.background", CARD); root.option_add("*TCombobox*Listbox.foreground", FG)
    root.option_add("*TCombobox*Listbox.selectBackground", RED)
    st.configure("TCheckbutton", background=PANEL, foreground=FG)
    st.configure("TSpinbox", fieldbackground=CARD, foreground=FG, arrowcolor=FG)
    st.configure("TEntry", fieldbackground=CARD, foreground=FG)
    st.configure("Horizontal.TScale", background=PANEL, troughcolor="#444")
    st.configure("Horizontal.TProgressbar", background=RED, troughcolor=CARD)
    st.configure("Treeview", background=CARD, fieldbackground=CARD, foreground=FG, rowheight=26, borderwidth=0)
    st.configure("Treeview.Heading", background=PANEL, foreground=GOLD, font=FONT_B, relief="flat")
    st.map("Treeview", background=[("selected", "#4a2a2f")])
    return st

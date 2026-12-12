"""Shared colours and ttk styles for every screen."""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk

BG = "#0b1020"
PANEL = "#111a2f"
DARK = "#080d19"
TEXT = "#f4f7ff"
BODY = "#aeb9d3"
PANEL_TEXT = "#dfe6f7"
MUTED = "#7f8ca8"
GOOD = "#6ee7a8"
BAD = "#ff758b"
WARN = "#f2c46d"
INFO = "#8cb4ff"


def apply_theme(root: tk.Misc) -> None:
    style = ttk.Style(root)
    try:
        style.theme_use("clam")
    except tk.TclError:
        pass

    style.configure("App.TFrame", background=BG)
    style.configure("Panel.TFrame", background=PANEL)
    style.configure(
        "Title.TLabel", background=BG, foreground=TEXT, font=("Segoe UI", 24, "bold")
    )
    style.configure("Body.TLabel", background=BG, foreground=BODY, font=("Segoe UI", 10))
    style.configure(
        "Panel.TLabel", background=PANEL, foreground=PANEL_TEXT, font=("Segoe UI", 11)
    )
    style.configure(
        "PanelTitle.TLabel",
        background=PANEL,
        foreground=TEXT,
        font=("Segoe UI", 18, "bold"),
    )
    style.configure(
        "PanelMuted.TLabel", background=PANEL, foreground=MUTED, font=("Segoe UI", 9)
    )
    style.configure("Primary.TButton", font=("Segoe UI", 10, "bold"), padding=(18, 10))
    style.configure("Secondary.TButton", padding=(14, 10))
    style.configure("Small.TButton", font=("Segoe UI", 9), padding=(8, 5))
    style.configure(
        "Panel.TCheckbutton",
        background=PANEL,
        foreground=PANEL_TEXT,
        font=("Segoe UI", 9),
    )
    style.map("Panel.TCheckbutton", background=[("active", PANEL)])
    style.configure(
        "Field.TEntry", fieldbackground="#0b1226", foreground=TEXT, padding=6
    )

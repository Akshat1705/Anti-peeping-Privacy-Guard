"""Topmost privacy-shield window used by the desktop application."""

from __future__ import annotations

import ctypes
import sys
import tkinter as tk
from collections.abc import Callable


class PrivacyOverlay:
    """A full virtual-desktop cover that hides sensitive screen content."""

    def __init__(
        self,
        root: tk.Tk,
        on_emergency_pause: Callable[[], None],
        pause_seconds: float,
    ) -> None:
        self.root = root
        self.on_emergency_pause = on_emergency_pause
        self.pause_seconds = pause_seconds
        self.visible = False

        self.window = tk.Toplevel(root)
        self.window.withdraw()
        self.window.overrideredirect(True)
        self.window.configure(bg="#060913")
        self.window.attributes("-topmost", True)
        self.window.bind("<Escape>", self._emergency_pause)

        container = tk.Frame(self.window, bg="#060913")
        container.place(relx=0.5, rely=0.5, anchor="center")

        icon = tk.Label(
            container,
            text="◉",
            font=("Segoe UI", 54, "bold"),
            fg="#ff5d73",
            bg="#060913",
        )
        icon.pack(pady=(0, 16))

        title = tk.Label(
            container,
            text="PRIVACY SHIELD ACTIVE",
            font=("Segoe UI", 30, "bold"),
            fg="#f5f7ff",
            bg="#060913",
        )
        title.pack()

        self.reason_label = tk.Label(
            container,
            text="Sensitive content is temporarily hidden.",
            font=("Segoe UI", 15),
            fg="#b8c1d9",
            bg="#060913",
            wraplength=800,
            justify="center",
        )
        self.reason_label.pack(pady=(18, 8))

        safety = tk.Label(
            container,
            text=(
                "The camera is checked locally. The screen returns after a "
                "stable safe view."
            ),
            font=("Segoe UI", 11),
            fg="#7f8aa3",
            bg="#060913",
        )
        safety.pack()

        emergency = tk.Label(
            container,
            text=f"Press Esc to pause protection for {pause_seconds:g} seconds",
            font=("Segoe UI", 11, "bold"),
            fg="#8cb4ff",
            bg="#060913",
        )
        emergency.pack(pady=(28, 0))

    def show(self, reason: str) -> None:
        self.reason_label.configure(text=reason)
        self._cover_virtual_desktop()
        self.window.deiconify()
        self.window.lift()
        self.window.attributes("-topmost", True)
        try:
            self.window.focus_force()
        except tk.TclError:
            pass
        self.visible = True

    def hide(self) -> None:
        if self.visible:
            self.window.withdraw()
            self.visible = False

    def destroy(self) -> None:
        self.window.destroy()

    def _emergency_pause(self, _event: tk.Event) -> None:
        self.hide()
        self.on_emergency_pause()

    def _cover_virtual_desktop(self) -> None:
        if sys.platform.startswith("win"):
            try:
                user32 = ctypes.windll.user32
                x = user32.GetSystemMetrics(76)  # SM_XVIRTUALSCREEN
                y = user32.GetSystemMetrics(77)  # SM_YVIRTUALSCREEN
                width = user32.GetSystemMetrics(78)  # SM_CXVIRTUALSCREEN
                height = user32.GetSystemMetrics(79)  # SM_CYVIRTUALSCREEN
                self.window.geometry(f"{width}x{height}{x:+d}{y:+d}")
                return
            except (AttributeError, OSError):
                pass

        width = self.root.winfo_screenwidth()
        height = self.root.winfo_screenheight()
        self.window.geometry(f"{width}x{height}+0+0")

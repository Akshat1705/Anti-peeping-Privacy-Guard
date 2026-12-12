"""PrivacyGuard AI desktop application.

Run from the project directory with:

    python main.py
"""

from __future__ import annotations

import ctypes
import sys
import time
import tkinter as tk
from collections.abc import Callable
from pathlib import Path
from tkinter import messagebox, ttk

import cv2
from PIL import Image, ImageTk

from privacyguard import theme
from privacyguard.auth import User, UserStore
from privacyguard.camera import open_camera
from privacyguard.config import AppConfig
from privacyguard.detector import AttentionDetector, FrameAnalysis
from privacyguard.identity import FaceIdentity, OwnerResolver
from privacyguard.overlay import PrivacyOverlay
from privacyguard.risk_engine import PrivacyDecision, PrivacyStateMachine
from privacyguard.ui_auth import EnrollFrame, LoginFrame, RegisterFrame

BASE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = BASE_DIR / "config.json"


def enable_windows_dpi_awareness() -> None:
    """Keep the interface and multi-monitor overlay correctly scaled."""

    if not sys.platform.startswith("win"):
        return
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except (AttributeError, OSError):
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except (AttributeError, OSError):
            pass


class PrivacyGuardApp:
    """Protection screen: webcam loop, detector, and privacy state controller."""

    def __init__(
        self,
        root: tk.Tk,
        config: AppConfig,
        user: User,
        store: UserStore,
        identity: FaceIdentity | None,
        on_logout: Callable[[], None],
        on_reenroll: Callable[[], None],
    ) -> None:
        self.root = root
        self.config = config
        self.user = user
        self.store = store
        self.identity = identity
        self.on_logout = on_logout
        self.on_reenroll = on_reenroll

        self.state = PrivacyStateMachine(
            peeping_trigger_seconds=self.config.peeping_trigger_seconds,
            no_face_trigger_seconds=self.config.no_face_trigger_seconds,
            safe_release_seconds=self.config.safe_release_seconds,
            protect_when_no_face=self.config.protect_when_no_face,
        )
        self.overlay = PrivacyOverlay(
            root,
            on_emergency_pause=self.emergency_pause,
            pause_seconds=self.config.emergency_pause_seconds,
        )

        self.detector: AttentionDetector | None = None
        self.camera: cv2.VideoCapture | None = None
        self.running = False
        self.after_id: str | None = None
        self.photo_image: ImageTk.PhotoImage | None = None
        self.last_protected = False
        self.last_reason = ""
        self.manual_overlay_until = 0.0
        self.failed_reads = 0

        self.status_var = tk.StringVar(value="Stopped")
        self.faces_var = tk.StringVar(value="Faces: 0")
        self.risk_var = tk.StringVar(value="Extra-viewer risk: 0")
        self.engine_var = tk.StringVar(value="Mode: not running")
        self.primary_var = tk.StringVar()

        self._build_ui()
        self._refresh_primary_label()

    def _build_ui(self) -> None:
        outer = ttk.Frame(self.root, style="App.TFrame", padding=22)
        outer.pack(fill="both", expand=True)
        self.outer = outer

        header = ttk.Frame(outer, style="App.TFrame")
        header.pack(fill="x", pady=(0, 16))

        title_block = ttk.Frame(header, style="App.TFrame")
        title_block.pack(side="left", fill="x", expand=True)
        ttk.Label(title_block, text="PrivacyGuard AI", style="Title.TLabel").pack(
            anchor="w"
        )
        ttk.Label(
            title_block,
            text=(
                "On-device anti-peeping prototype — frames are processed in memory "
                "and never saved."
            ),
            style="Body.TLabel",
        ).pack(anchor="w", pady=(4, 0))

        self.status_label = tk.Label(
            header,
            textvariable=self.status_var,
            font=("Segoe UI", 12, "bold"),
            fg="#aeb9d3",
            bg="#0b1020",
            padx=16,
            pady=8,
        )
        self.status_label.pack(side="right")

        content = ttk.Frame(outer, style="App.TFrame")
        content.pack(fill="both", expand=True)
        content.columnconfigure(0, weight=4)
        content.columnconfigure(1, weight=2)
        content.rowconfigure(0, weight=1)

        preview_panel = ttk.Frame(content, style="Panel.TFrame", padding=12)
        preview_panel.grid(row=0, column=0, sticky="nsew", padx=(0, 14))
        preview_panel.rowconfigure(0, weight=1)
        preview_panel.columnconfigure(0, weight=1)

        self.video_label = tk.Label(
            preview_panel,
            text="Camera preview\n\nClick Start protection",
            font=("Segoe UI", 17, "bold"),
            fg="#7f8ca8",
            bg="#080d19",
            justify="center",
        )
        self.video_label.grid(row=0, column=0, sticky="nsew")

        sidebar = ttk.Frame(content, style="Panel.TFrame", padding=18)
        sidebar.grid(row=0, column=1, sticky="nsew")

        ttk.Label(
            sidebar, text=f"Signed in as {self.user.username}", style="Panel.TLabel"
        ).pack(anchor="w")
        self.primary_label = tk.Label(
            sidebar,
            textvariable=self.primary_var,
            font=("Segoe UI", 10, "bold"),
            bg=theme.PANEL,
            justify="left",
            anchor="w",
            wraplength=240,
        )
        self.primary_label.pack(anchor="w", pady=(4, 0))
        account_row = ttk.Frame(sidebar, style="Panel.TFrame")
        account_row.pack(fill="x", pady=(10, 0))
        self.enroll_button = ttk.Button(
            account_row, text="Register face", style="Small.TButton", command=self._reenroll
        )
        self.enroll_button.pack(side="left", padx=(0, 6))
        self.delete_face_button = ttk.Button(
            account_row,
            text="Delete face data",
            style="Small.TButton",
            command=self._delete_face,
        )
        self.delete_face_button.pack(side="left", padx=(0, 6))
        ttk.Button(
            account_row, text="Log out", style="Small.TButton", command=self._logout
        ).pack(side="left")

        ttk.Separator(sidebar, orient="horizontal").pack(fill="x", pady=16)

        ttk.Label(sidebar, text="Live analysis", style="Panel.TLabel").pack(anchor="w")
        ttk.Label(sidebar, textvariable=self.faces_var, style="Panel.TLabel").pack(
            anchor="w", pady=(12, 5)
        )
        ttk.Label(sidebar, textvariable=self.risk_var, style="Panel.TLabel").pack(
            anchor="w", pady=5
        )
        ttk.Label(sidebar, textvariable=self.engine_var, style="Panel.TLabel").pack(
            anchor="w", pady=5
        )

        separator = ttk.Separator(sidebar, orient="horizontal")
        separator.pack(fill="x", pady=14)

        self.start_button = ttk.Button(
            sidebar,
            text="Start protection",
            command=self.start,
            style="Primary.TButton",
        )
        self.start_button.pack(fill="x", pady=(0, 9))

        self.stop_button = ttk.Button(
            sidebar,
            text="Stop",
            command=self.stop,
            style="Secondary.TButton",
            state="disabled",
        )
        self.stop_button.pack(fill="x", pady=9)

        self.test_button = ttk.Button(
            sidebar,
            text="Test privacy shield",
            command=self.test_overlay,
            style="Secondary.TButton",
        )
        self.test_button.pack(fill="x", pady=9)

        separator_two = ttk.Separator(sidebar, orient="horizontal")
        separator_two.pack(fill="x", pady=14)

        ttk.Label(sidebar, text="Event log", style="Panel.TLabel").pack(anchor="w")
        self.log = tk.Text(
            sidebar,
            height=8,
            width=32,
            bg="#080d19",
            fg="#aeb9d3",
            insertbackground="#f4f7ff",
            relief="flat",
            wrap="word",
            font=("Consolas", 9),
            padx=10,
            pady=10,
            state="disabled",
        )
        self.log.pack(fill="both", expand=True, pady=(10, 0))
        self._log_event("Application ready")

    def start(self) -> None:
        if self.running:
            return

        model_path = BASE_DIR / self.config.model_path
        if not model_path.exists():
            messagebox.showerror(
                "Model missing",
                "The Face Landmarker model is missing.\n\n"
                "Open a terminal in this folder and run:\n"
                "python download_model.py",
            )
            self._log_event("Start failed: model file missing")
            return

        try:
            owner = self._build_owner_resolver()
            self.detector = AttentionDetector(
                model_path, self.config, owner=owner, owner_name=self.user.username
            )
            self.camera = open_camera(self.config)
        # Show a readable message for native camera/model initialization errors.
        except Exception as error:  # noqa: BLE001
            if self.detector is not None:
                self.detector.close()
                self.detector = None
            messagebox.showerror("Could not start protection", str(error))
            self._log_event(f"Start failed: {error}")
            return

        self.running = True
        self.failed_reads = 0
        self.last_protected = False
        self.last_reason = ""
        self.state.reset()
        self.start_button.configure(state="disabled")
        self.stop_button.configure(state="normal")
        if owner is not None:
            self.engine_var.set("Mode: primary-user recognition")
            self._log_event(f"Protection started, recognising {self.user.username}")
        else:
            self.engine_var.set("Mode: most-centred face (no face registered)")
            self._log_event("Protection started without a registered face")
        self._set_status("Monitoring", "#6ee7a8")
        self._schedule_next(1)

    def stop(self) -> None:
        self.running = False
        if self.after_id is not None:
            try:
                self.root.after_cancel(self.after_id)
            except tk.TclError:
                pass
            self.after_id = None

        if self.camera is not None:
            self.camera.release()
            self.camera = None
        if self.detector is not None:
            self.detector.close()
            self.detector = None

        self.overlay.hide()
        self.state.reset()
        self.video_label.configure(
            image="", text="Camera preview\n\nClick Start protection"
        )
        self.photo_image = None
        self.faces_var.set("Faces: 0")
        self.risk_var.set("Extra-viewer risk: 0")
        self.engine_var.set("Mode: not running")
        self.start_button.configure(state="normal")
        self.stop_button.configure(state="disabled")
        self._set_status("Stopped", "#aeb9d3")
        self._log_event("Protection stopped")

    def process_frame(self) -> None:
        self.after_id = None
        if not self.running or self.camera is None or self.detector is None:
            return

        ok, frame = self.camera.read()
        if not ok:
            self.failed_reads += 1
            if self.failed_reads >= 20:
                messagebox.showerror(
                    "Camera error",
                    "The webcam stopped returning frames. Close other camera apps "
                    "and start protection again.",
                )
                self.stop()
                return
            self._schedule_next(100)
            return

        self.failed_reads = 0
        frame = cv2.flip(frame, 1)

        try:
            analysis = self.detector.analyze(frame)
        # Native MediaPipe/OpenCV bindings may raise several exception types.
        except Exception as error:  # noqa: BLE001
            messagebox.showerror("Detection error", str(error))
            self._log_event(f"Detection stopped: {error}")
            self.stop()
            return

        now = time.monotonic()
        decision = self.state.update(
            now=now,
            primary_user_present=analysis.primary_present,
            peeping_risk=analysis.peeping_risk,
        )

        self._apply_decision(decision, now)
        self._update_metrics(analysis)
        annotated = self.detector.draw_debug(frame, analysis)
        self._show_preview(annotated)
        self._schedule_next(self.config.detection_interval_ms)

    def _apply_decision(self, decision: PrivacyDecision, now: float) -> None:
        manual_test_active = now < self.manual_overlay_until

        if decision.protected:
            self.overlay.show(decision.reason)
            self._set_status("Protected", "#ff758b")
        elif manual_test_active:
            self._set_status("Testing shield", "#8cb4ff")
        else:
            self.overlay.hide()
            if decision.paused:
                self._set_status("Paused", "#f2c46d")
            else:
                self._set_status("Monitoring", "#6ee7a8")

        if (
            decision.protected != self.last_protected
            or decision.reason != self.last_reason
        ):
            if decision.protected or decision.paused or self.last_protected:
                self._log_event(decision.reason)
            self.last_protected = decision.protected
            self.last_reason = decision.reason

    def _update_metrics(self, analysis: FrameAnalysis) -> None:
        self.faces_var.set(f"Faces: {analysis.face_count}")
        self.risk_var.set(f"Extra-viewer risk: {analysis.highest_extra_risk:.0f} / 100")

    def _show_preview(self, frame: cv2.typing.MatLike) -> None:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb)

        available_width = max(320, self.video_label.winfo_width() - 10)
        available_height = max(240, self.video_label.winfo_height() - 10)
        image.thumbnail((available_width, available_height), Image.Resampling.LANCZOS)

        self.photo_image = ImageTk.PhotoImage(image=image)
        self.video_label.configure(image=self.photo_image, text="")

    def test_overlay(self) -> None:
        self.manual_overlay_until = time.monotonic() + 3.0
        self.overlay.show("Manual test — this is how sensitive content is covered.")
        self._set_status("Testing shield", "#8cb4ff")
        self._log_event("Manual shield test started")
        self.root.after(3000, self._finish_overlay_test)

    def _finish_overlay_test(self) -> None:
        if self.manual_overlay_until == 0.0:
            return
        self.manual_overlay_until = 0.0
        if not self.state.protected:
            self.overlay.hide()
            if self.running:
                self._set_status("Monitoring", "#6ee7a8")
            else:
                self._set_status("Stopped", "#aeb9d3")
        self._log_event("Manual shield test finished")

    def emergency_pause(self) -> None:
        now = time.monotonic()
        self.manual_overlay_until = 0.0
        self.state.pause(now, self.config.emergency_pause_seconds)
        self.overlay.hide()
        self._set_status("Paused", "#f2c46d")
        self._log_event(
            f"Emergency pause for {self.config.emergency_pause_seconds:g} seconds"
        )

    # ------------------------------------------------- primary user / account

    def _build_owner_resolver(self) -> OwnerResolver | None:
        """Create the recogniser if this user has registered a face."""

        templates = self.store.load_face_templates(self.user.id)
        if templates.shape[0] == 0:
            return None
        if self.identity is None:
            raise RuntimeError(
                "Face recognition models are missing. Open a terminal in this "
                "folder and run: python download_model.py"
            )
        return OwnerResolver(
            self.identity,
            templates,
            threshold=self.config.identity_match_threshold,
            check_interval_seconds=self.config.identity_check_interval_ms / 1000.0,
        )

    def _refresh_primary_label(self) -> None:
        enrolled = self.store.has_face_templates(self.user.id)
        if enrolled:
            self.primary_var.set("Primary user: face registered")
            self.primary_label.configure(fg=theme.GOOD)
        else:
            self.primary_var.set("Primary user: not registered")
            self.primary_label.configure(fg=theme.WARN)
        self.delete_face_button.configure(state="normal" if enrolled else "disabled")
        self.enroll_button.configure(
            text="Re-register face" if enrolled else "Register face"
        )

    def _reenroll(self) -> None:
        self.stop()
        self.on_reenroll()

    def _delete_face(self) -> None:
        if not messagebox.askyesno(
            "Delete face data",
            "Delete your saved face template? Protection will go back to using "
            "the most centred face until you register again.",
        ):
            return
        self.stop()
        self.store.delete_face_templates(self.user.id)
        self._refresh_primary_label()
        self._log_event("Face data deleted")

    def _logout(self) -> None:
        self.on_logout()

    def shutdown(self) -> None:
        """Stop everything and remove this screen (used on logout)."""

        self.stop()
        self.overlay.destroy()
        self.outer.destroy()

    def _schedule_next(self, delay_ms: int) -> None:
        if self.running:
            self.after_id = self.root.after(delay_ms, self.process_frame)

    def _set_status(self, text: str, color: str) -> None:
        self.status_var.set(text)
        self.status_label.configure(fg=color)

    def _log_event(self, message: str) -> None:
        timestamp = time.strftime("%H:%M:%S")
        self.log.configure(state="normal")
        self.log.insert("end", f"[{timestamp}] {message}\n")
        self.log.see("end")
        self.log.configure(state="disabled")


class AppController:
    """Switches between login, registration, face enrolment and protection."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        root.title("PrivacyGuard AI")
        root.geometry("1120x780")
        root.minsize(900, 650)
        root.configure(bg=theme.BG)
        root.protocol("WM_DELETE_WINDOW", self.quit)
        theme.apply_theme(root)

        try:
            self.config = AppConfig.load(CONFIG_PATH)
        except (OSError, ValueError) as error:
            messagebox.showerror("Configuration error", str(error))
            raise

        self.store = UserStore(BASE_DIR / self.config.database_path)
        self.identity = self._load_identity()
        self.screen: ttk.Frame | None = None
        self.app: PrivacyGuardApp | None = None
        self.show_login()

    def _load_identity(self) -> FaceIdentity | None:
        try:
            return FaceIdentity.from_files(
                BASE_DIR / self.config.face_detector_model_path,
                BASE_DIR / self.config.face_recognizer_model_path,
            )
        except (FileNotFoundError, RuntimeError, cv2.error) as error:
            messagebox.showwarning(
                "Face recognition unavailable",
                f"{error}\n\nYou can still log in, but you will not be able to "
                "register your face until the models are downloaded.",
            )
            return None

    # ---------------------------------------------------------------- screens

    def _swap(self, screen: ttk.Frame | None) -> None:
        """Remove the current screen and show ``screen`` (None = app builds its own)."""

        if self.app is not None:
            self.app.shutdown()
            self.app = None
        if self.screen is not None:
            self.screen.destroy()
        self.screen = screen
        if screen is not None:
            screen.pack(fill="both", expand=True)

    def show_login(self) -> None:
        self._swap(LoginFrame(self.root, self.store, self.after_login, self.show_register))

    def show_register(self) -> None:
        self._swap(
            RegisterFrame(
                self.root, self.store, self.after_register, self.show_login
            )
        )

    def after_register(self, user: User) -> None:
        self.show_enroll(user, reenrolling=False)

    def after_login(self, user: User) -> None:
        if self.identity is not None and not self.store.has_face_templates(user.id):
            self.show_enroll(user, reenrolling=False)
        else:
            self.show_app(user)

    def show_enroll(self, user: User, reenrolling: bool) -> None:
        if self.identity is None:
            messagebox.showerror(
                "Face models missing",
                "Run python download_model.py, then restart the app.",
            )
            self.show_app(user)
            return
        self._swap(
            EnrollFrame(
                self.root,
                self.config,
                self.identity,
                self.store,
                user,
                on_done=lambda: self.show_app(user),
                on_cancel=lambda: self.show_app(user),
                reenrolling=reenrolling,
            )
        )

    def show_app(self, user: User) -> None:
        self._swap(None)
        self.app = PrivacyGuardApp(
            self.root,
            self.config,
            user,
            self.store,
            self.identity,
            on_logout=self.show_login,
            on_reenroll=lambda: self.show_enroll(user, reenrolling=True),
        )

    def quit(self) -> None:
        if self.app is not None:
            self.app.shutdown()
            self.app = None
        if self.screen is not None:
            self.screen.destroy()
            self.screen = None
        self.store.close()
        self.root.destroy()


def main() -> None:
    enable_windows_dpi_awareness()
    root = tk.Tk()
    AppController(root)
    root.mainloop()


if __name__ == "__main__":
    main()

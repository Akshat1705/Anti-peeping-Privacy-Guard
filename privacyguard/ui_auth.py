"""Login, registration and face-enrolment screens."""

from __future__ import annotations

import tkinter as tk
from collections.abc import Callable
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

from . import theme
from .auth import AuthError, User, UserStore
from .camera import open_camera
from .config import AppConfig
from .identity import FaceIdentity, best_match

IMAGE_TYPES = (
    ("Images", "*.jpg *.jpeg *.png *.bmp *.webp"),
    ("All files", "*.*"),
)
MAX_SAMPLES = 8
POSE_PROMPTS = (
    "Look straight at the camera",
    "Turn your head slightly to the left",
    "Turn your head slightly to the right",
    "Sit the way you normally do at your desk",
    "Lift your chin slightly",
    "Smile a little and move a bit closer or further",
)


class _Card(ttk.Frame):
    """A screen with one centred card."""

    def __init__(self, parent: tk.Misc, width: int = 400) -> None:
        super().__init__(parent, style="App.TFrame")
        self.card = ttk.Frame(self, style="Panel.TFrame", padding=30)
        self.card.place(relx=0.5, rely=0.5, anchor="center", width=width)

    def _field(
        self, label: str, secret: bool = False
    ) -> tuple[tk.StringVar, ttk.Entry]:
        ttk.Label(self.card, text=label, style="Panel.TLabel").pack(
            anchor="w", pady=(12, 4)
        )
        var = tk.StringVar()
        entry = ttk.Entry(
            self.card, textvariable=var, show="•" if secret else "", style="Field.TEntry"
        )
        entry.pack(fill="x")
        return var, entry

    def _error_label(self) -> tk.Label:
        label = tk.Label(
            self.card,
            text="",
            fg=theme.BAD,
            bg=theme.PANEL,
            wraplength=340,
            justify="left",
            anchor="w",
            font=("Segoe UI", 9),
        )
        label.pack(anchor="w", fill="x", pady=(10, 0))
        return label


class LoginFrame(_Card):
    def __init__(
        self,
        parent: tk.Misc,
        store: UserStore,
        on_login: Callable[[User], None],
        on_register: Callable[[], None],
    ) -> None:
        super().__init__(parent)
        self.store = store
        self.on_login = on_login

        ttk.Label(self.card, text="Log in", style="PanelTitle.TLabel").pack(anchor="w")
        ttk.Label(
            self.card,
            text="Sign in to start protecting your screen.",
            style="PanelMuted.TLabel",
        ).pack(anchor="w", pady=(2, 8))

        self.username, user_entry = self._field("Username")
        self.password, pass_entry = self._field("Password", secret=True)
        self.error = self._error_label()

        ttk.Button(
            self.card, text="Log in", style="Primary.TButton", command=self._submit
        ).pack(fill="x", pady=(16, 8))
        ttk.Button(
            self.card,
            text="Create an account",
            style="Secondary.TButton",
            command=on_register,
        ).pack(fill="x")

        pass_entry.bind("<Return>", lambda _e: self._submit())
        user_entry.bind("<Return>", lambda _e: pass_entry.focus_set())
        user_entry.focus_set()

    def _submit(self) -> None:
        try:
            user = self.store.authenticate(self.username.get(), self.password.get())
        except AuthError as error:
            self.error.configure(text=str(error))
            self.password.set("")
            return
        self.on_login(user)


class RegisterFrame(_Card):
    def __init__(
        self,
        parent: tk.Misc,
        store: UserStore,
        on_registered: Callable[[User], None],
        on_back: Callable[[], None],
    ) -> None:
        super().__init__(parent, width=440)
        self.store = store
        self.on_registered = on_registered

        ttk.Label(self.card, text="Create account", style="PanelTitle.TLabel").pack(
            anchor="w"
        )
        ttk.Label(
            self.card,
            text="Next, you will register your face as the primary user.",
            style="PanelMuted.TLabel",
        ).pack(anchor="w", pady=(2, 8))

        self.username, user_entry = self._field("Username")
        self.password, _ = self._field("Password (8+ characters)", secret=True)
        self.confirm, confirm_entry = self._field("Confirm password", secret=True)

        self.consent = tk.BooleanVar(value=False)
        tk.Checkbutton(
            self.card,
            variable=self.consent,
            text=(
                "I agree that this app saves a numeric face template (not my "
                "photo) on this computer to recognise me as the primary user. "
                "I can delete it at any time."
            ),
            wraplength=330,
            justify="left",
            anchor="w",
            bd=0,
            highlightthickness=0,
            fg=theme.PANEL_TEXT,
            bg=theme.PANEL,
            selectcolor=theme.DARK,
            activebackground=theme.PANEL,
            activeforeground=theme.PANEL_TEXT,
            font=("Segoe UI", 9),
        ).pack(anchor="w", pady=(14, 0), fill="x")

        self.error = self._error_label()
        ttk.Button(
            self.card,
            text="Create account and set up face",
            style="Primary.TButton",
            command=self._submit,
        ).pack(fill="x", pady=(16, 8))
        ttk.Button(
            self.card, text="Back to log in", style="Secondary.TButton", command=on_back
        ).pack(fill="x")

        confirm_entry.bind("<Return>", lambda _e: self._submit())
        user_entry.focus_set()

    def _submit(self) -> None:
        if self.password.get() != self.confirm.get():
            self.error.configure(text="Passwords do not match")
            return
        if not self.consent.get():
            self.error.configure(
                text="Please tick the box to agree to saving a face template"
            )
            return
        try:
            user = self.store.register(self.username.get(), self.password.get())
        except AuthError as error:
            self.error.configure(text=str(error))
            return
        self.on_registered(user)


class EnrollFrame(ttk.Frame):
    """Register the primary user's face from the camera or from photos."""

    def __init__(
        self,
        parent: tk.Misc,
        config: AppConfig,
        identity: FaceIdentity,
        store: UserStore,
        user: User,
        on_done: Callable[[], None],
        on_cancel: Callable[[], None],
        reenrolling: bool = False,
    ) -> None:
        super().__init__(parent, style="App.TFrame", padding=22)
        self.settings = config
        self.identity = identity
        self.store = store
        self.user = user
        self.on_done = on_done
        self.on_cancel = on_cancel

        self.camera: cv2.VideoCapture | None = None
        self.after_id: str | None = None
        self.frame_count = 0
        self.latest_frame: np.ndarray | None = None
        self.guide_boxes: list[tuple[float, float, float, float]] = []
        self.embeddings: list[np.ndarray] = []
        self.thumbnails: list[ImageTk.PhotoImage] = []
        self.photo_image: ImageTk.PhotoImage | None = None
        self.min_samples = config.min_enroll_samples

        self.message_var = tk.StringVar()
        self.count_var = tk.StringVar()
        self.prompt_var = tk.StringVar()
        self.camera_button_var = tk.StringVar(value="Start camera")

        ttk.Label(self, text="Register primary user", style="Title.TLabel").pack(
            anchor="w"
        )
        ttk.Label(
            self,
            text=(
                f"Signed in as {user.username}. Add {self.min_samples}+ clear photos of "
                "your face. Photos stay in memory; only a numeric template is saved."
            ),
            style="Body.TLabel",
        ).pack(anchor="w", pady=(4, 14))

        content = ttk.Frame(self, style="App.TFrame")
        content.pack(fill="both", expand=True)
        content.columnconfigure(0, weight=3)
        content.columnconfigure(1, weight=2)
        content.rowconfigure(0, weight=1)

        preview_panel = ttk.Frame(content, style="Panel.TFrame", padding=12)
        preview_panel.grid(row=0, column=0, sticky="nsew", padx=(0, 14))
        preview_panel.rowconfigure(0, weight=1)
        preview_panel.columnconfigure(0, weight=1)
        self.preview = tk.Label(
            preview_panel,
            text="Start the camera or upload a photo",
            font=("Segoe UI", 15, "bold"),
            fg=theme.MUTED,
            bg=theme.DARK,
        )
        self.preview.grid(row=0, column=0, sticky="nsew")

        side = ttk.Frame(content, style="Panel.TFrame", padding=18)
        side.grid(row=0, column=1, sticky="nsew")

        ttk.Label(side, textvariable=self.count_var, style="PanelTitle.TLabel").pack(
            anchor="w"
        )
        ttk.Label(side, textvariable=self.prompt_var, style="Panel.TLabel").pack(
            anchor="w", pady=(6, 10)
        )
        self.message = tk.Label(
            side,
            textvariable=self.message_var,
            fg=theme.INFO,
            bg=theme.PANEL,
            wraplength=300,
            justify="left",
            anchor="w",
            font=("Segoe UI", 10),
        )
        self.message.pack(anchor="w", fill="x", pady=(0, 10))

        self.thumb_row = ttk.Frame(side, style="Panel.TFrame")
        self.thumb_row.pack(anchor="w", fill="x", pady=(0, 12))

        ttk.Button(
            side,
            textvariable=self.camera_button_var,
            style="Secondary.TButton",
            command=self.toggle_camera,
        ).pack(fill="x", pady=4)
        self.capture_button = ttk.Button(
            side,
            text="Capture photo",
            style="Primary.TButton",
            command=self.capture,
            state="disabled",
        )
        self.capture_button.pack(fill="x", pady=4)
        ttk.Button(
            side,
            text="Upload photo(s)...",
            style="Secondary.TButton",
            command=self.upload,
        ).pack(fill="x", pady=4)
        ttk.Label(
            side,
            text=(
                "Tip: camera capture is more reliable. An uploaded photo cannot "
                "prove it is really you."
            ),
            style="PanelMuted.TLabel",
            wraplength=300,
            justify="left",
        ).pack(anchor="w", pady=(2, 10))

        ttk.Separator(side, orient="horizontal").pack(fill="x", pady=8)

        self.save_button = ttk.Button(
            side,
            text="Save primary user",
            style="Primary.TButton",
            command=self.save,
            state="disabled",
        )
        self.save_button.pack(fill="x", pady=4)
        ttk.Button(
            side, text="Clear samples", style="Secondary.TButton", command=self.clear
        ).pack(fill="x", pady=4)
        ttk.Button(
            side,
            text="Cancel" if reenrolling else "Skip for now",
            style="Secondary.TButton",
            command=self.cancel,
        ).pack(fill="x", pady=4)

        self._refresh()

    # ----------------------------------------------------------------- camera

    def toggle_camera(self) -> None:
        if self.camera is not None:
            self._stop_camera()
            return
        try:
            self.camera = open_camera(self.settings)
        except RuntimeError as error:
            messagebox.showerror("Camera error", str(error))
            return
        self.camera_button_var.set("Stop camera")
        self.capture_button.configure(state="normal")
        self._set_message("Camera on. Position your face inside the frame.", theme.INFO)
        self._tick()

    def _stop_camera(self) -> None:
        if self.after_id is not None:
            try:
                self.after_cancel(self.after_id)
            except tk.TclError:
                pass
            self.after_id = None
        if self.camera is not None:
            self.camera.release()
            self.camera = None
        self.latest_frame = None
        self.guide_boxes = []
        self.camera_button_var.set("Start camera")
        self.capture_button.configure(state="disabled")

    def _tick(self) -> None:
        self.after_id = None
        if self.camera is None:
            return
        ok, frame = self.camera.read()
        if ok:
            frame = cv2.flip(frame, 1)
            self.latest_frame = frame
            self.frame_count += 1
            if self.frame_count % 6 == 0:
                self._update_guidance(frame)
            self._show(self._draw_boxes(frame))
        self.after_id = self.after(30, self._tick)

    def _update_guidance(self, frame: np.ndarray) -> None:
        """Find faces and say what is wrong, if anything."""

        self.guide_boxes = self.identity.detect_boxes(frame)
        if len(self.guide_boxes) == 0:
            self._set_message("No face found. Face the camera in good light.", theme.WARN)
        elif len(self.guide_boxes) > 1:
            self._set_message("More than one face. Only you should be visible.", theme.WARN)
        else:
            self._set_message("Face found. Press Capture photo.", theme.GOOD)

    def _draw_boxes(self, frame: np.ndarray) -> np.ndarray:
        if not self.guide_boxes:
            return frame
        out = frame.copy()
        height, width = out.shape[:2]
        color = (121, 196, 66) if len(self.guide_boxes) == 1 else (70, 70, 240)
        for x1, y1, x2, y2 in self.guide_boxes:
            cv2.rectangle(
                out,
                (int(x1 * width), int(y1 * height)),
                (int(x2 * width), int(y2 * height)),
                color,
                2,
            )
        return out

    # ---------------------------------------------------------------- samples

    def capture(self) -> None:
        if self.latest_frame is None:
            self._set_message("No camera frame yet. Wait a moment.", theme.WARN)
            return
        self._add_sample(self.latest_frame.copy())

    def upload(self) -> None:
        paths = filedialog.askopenfilenames(
            parent=self, title="Choose photo(s) of your face", filetypes=IMAGE_TYPES
        )
        for path in paths:
            image = self._read_image(Path(path))
            if image is None:
                self._set_message(f"Could not read {Path(path).name}", theme.BAD)
                continue
            if not self._add_sample(image):
                break

    @staticmethod
    def _read_image(path: Path) -> np.ndarray | None:
        try:
            data = np.fromfile(str(path), dtype=np.uint8)
        except OSError:
            return None
        if data.size == 0:
            return None
        return cv2.imdecode(data, cv2.IMREAD_COLOR)

    def _add_sample(self, image: np.ndarray) -> bool:
        if len(self.embeddings) >= MAX_SAMPLES:
            self._set_message(f"That is enough ({MAX_SAMPLES} samples).", theme.INFO)
            return False

        result = self.identity.check_sample(image)
        if not result.ok or result.face is None:
            self._set_message(result.message, theme.BAD)
            return False

        if self.embeddings:
            similarity = best_match(result.face.embedding, np.vstack(self.embeddings))
            if similarity < self.settings.identity_match_threshold:
                self._set_message(
                    "This looks like a different person than your earlier samples. "
                    "Use photos of the same person.",
                    theme.BAD,
                )
                return False

        self.embeddings.append(result.face.embedding)
        self._add_thumbnail(image, result.face.box)
        self._set_message("Sample accepted.", theme.GOOD)
        self._refresh()
        return True

    def _add_thumbnail(
        self, image: np.ndarray, box: tuple[float, float, float, float]
    ) -> None:
        height, width = image.shape[:2]
        pad_x, pad_y = (box[2] - box[0]) * 0.2, (box[3] - box[1]) * 0.2
        x1, y1 = max(0, int((box[0] - pad_x) * width)), max(0, int((box[1] - pad_y) * height))
        x2, y2 = min(width, int((box[2] + pad_x) * width)), min(height, int((box[3] + pad_y) * height))
        crop = image[y1:y2, x1:x2]
        if crop.size == 0:
            return
        pil = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        pil.thumbnail((56, 56))
        photo = ImageTk.PhotoImage(pil)
        self.thumbnails.append(photo)
        tk.Label(self.thumb_row, image=photo, bg=theme.PANEL).pack(side="left", padx=3)

    def clear(self) -> None:
        self.embeddings.clear()
        self.thumbnails.clear()
        for child in self.thumb_row.winfo_children():
            child.destroy()
        self._set_message("Samples cleared.", theme.INFO)
        self._refresh()

    def save(self) -> None:
        if len(self.embeddings) < self.min_samples:
            return
        self.store.save_face_templates(self.user.id, np.vstack(self.embeddings))
        self._stop_camera()
        messagebox.showinfo(
            "Primary user saved",
            "Your face template is saved on this computer. "
            "The app will now recognise you as the primary user.",
            parent=self,
        )
        self.on_done()

    def cancel(self) -> None:
        self._stop_camera()
        self.on_cancel()

    def destroy(self) -> None:
        self._stop_camera()
        super().destroy()

    # ---------------------------------------------------------------- display

    def _refresh(self) -> None:
        count = len(self.embeddings)
        self.count_var.set(f"Samples: {count} / {self.min_samples}")
        if count >= self.min_samples:
            self.prompt_var.set("Enough samples. You can save now (more is better).")
            self.save_button.configure(state="normal")
        else:
            self.prompt_var.set(POSE_PROMPTS[min(count, len(POSE_PROMPTS) - 1)])
            self.save_button.configure(state="disabled")

    def _set_message(self, text: str, color: str) -> None:
        self.message_var.set(text)
        self.message.configure(fg=color)

    def _show(self, frame: np.ndarray) -> None:
        image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        width = max(320, self.preview.winfo_width() - 10)
        height = max(240, self.preview.winfo_height() - 10)
        image.thumbnail((width, height), Image.Resampling.LANCZOS)
        self.photo_image = ImageTk.PhotoImage(image)
        self.preview.configure(image=self.photo_image, text="")

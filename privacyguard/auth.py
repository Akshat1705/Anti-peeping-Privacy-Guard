"""Local accounts and primary-user face templates (SQLite, no network).

Passwords are stored only as salted scrypt hashes. A face template is a short
vector of numbers (a 128-value embedding), never a photo, and it is stored on
this computer only.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import re
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

EMBEDDING_SIZE = 128
USERNAME_PATTERN = re.compile(r"^[A-Za-z0-9_.-]{3,32}$")
MIN_PASSWORD_LENGTH = 8

_SCRYPT_N = 2**14
_SCRYPT_R = 8
_SCRYPT_P = 1
_SALT_BYTES = 16


class AuthError(Exception):
    """Raised for a rejected registration or login, with a user-safe message."""


@dataclass(frozen=True)
class User:
    id: int
    username: str


def _hash_password(password: str, salt: bytes) -> bytes:
    return hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=_SCRYPT_N,
        r=_SCRYPT_R,
        p=_SCRYPT_P,
        dklen=32,
    )


class UserStore:
    """Accounts and face templates stored in a local SQLite file."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        if str(self.db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(self.db_path))
        self._db.execute("PRAGMA foreign_keys = ON")
        self._create_tables()
        # Used to spend the same time on unknown usernames as on real ones.
        self._dummy_salt = os.urandom(_SALT_BYTES)

    def close(self) -> None:
        self._db.close()

    def _create_tables(self) -> None:
        with self._db:
            self._db.execute(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT NOT NULL UNIQUE COLLATE NOCASE,
                    salt BLOB NOT NULL,
                    password_hash BLOB NOT NULL,
                    created_at REAL NOT NULL
                )
                """
            )
            self._db.execute(
                """
                CREATE TABLE IF NOT EXISTS face_templates (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL
                        REFERENCES users(id) ON DELETE CASCADE,
                    embedding BLOB NOT NULL,
                    created_at REAL NOT NULL
                )
                """
            )

    # ------------------------------------------------------------------ accounts

    def register(self, username: str, password: str) -> User:
        username = username.strip()
        if not USERNAME_PATTERN.match(username):
            raise AuthError(
                "Username must be 3-32 characters: letters, numbers, . _ or -"
            )
        if len(password) < MIN_PASSWORD_LENGTH:
            raise AuthError(
                f"Password must be at least {MIN_PASSWORD_LENGTH} characters"
            )

        salt = os.urandom(_SALT_BYTES)
        try:
            with self._db:
                cursor = self._db.execute(
                    "INSERT INTO users (username, salt, password_hash, created_at) "
                    "VALUES (?, ?, ?, ?)",
                    (username, salt, _hash_password(password, salt), time.time()),
                )
        except sqlite3.IntegrityError as error:
            raise AuthError("That username is already taken") from error
        return User(id=int(cursor.lastrowid), username=username)

    def authenticate(self, username: str, password: str) -> User:
        row = self._db.execute(
            "SELECT id, username, salt, password_hash FROM users WHERE username = ?",
            (username.strip(),),
        ).fetchone()

        if row is None:
            _hash_password(password, self._dummy_salt)
            raise AuthError("Wrong username or password")

        user_id, stored_name, salt, stored_hash = row
        candidate = _hash_password(password, salt)
        if not hmac.compare_digest(candidate, stored_hash):
            raise AuthError("Wrong username or password")
        return User(id=int(user_id), username=str(stored_name))

    def delete_user(self, user_id: int) -> None:
        with self._db:
            self._db.execute("DELETE FROM users WHERE id = ?", (user_id,))

    # ------------------------------------------------------------ face templates

    def save_face_templates(self, user_id: int, embeddings: np.ndarray) -> None:
        """Replace this user's face templates with ``embeddings`` (n x 128)."""

        vectors = np.asarray(embeddings, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[1] != EMBEDDING_SIZE:
            raise ValueError(f"Expected an n x {EMBEDDING_SIZE} array of embeddings")
        if vectors.shape[0] == 0:
            raise ValueError("At least one embedding is required")

        now = time.time()
        with self._db:
            self._db.execute("DELETE FROM face_templates WHERE user_id = ?", (user_id,))
            self._db.executemany(
                "INSERT INTO face_templates (user_id, embedding, created_at) "
                "VALUES (?, ?, ?)",
                [(user_id, vector.tobytes(), now) for vector in vectors],
            )

    def load_face_templates(self, user_id: int) -> np.ndarray:
        rows = self._db.execute(
            "SELECT embedding FROM face_templates WHERE user_id = ? ORDER BY id",
            (user_id,),
        ).fetchall()
        if not rows:
            return np.zeros((0, EMBEDDING_SIZE), dtype=np.float32)
        return np.vstack([np.frombuffer(row[0], dtype=np.float32) for row in rows])

    def has_face_templates(self, user_id: int) -> bool:
        row = self._db.execute(
            "SELECT 1 FROM face_templates WHERE user_id = ? LIMIT 1", (user_id,)
        ).fetchone()
        return row is not None

    def delete_face_templates(self, user_id: int) -> None:
        with self._db:
            self._db.execute("DELETE FROM face_templates WHERE user_id = ?", (user_id,))

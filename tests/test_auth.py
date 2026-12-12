from __future__ import annotations

import unittest

import numpy as np

from privacyguard.auth import EMBEDDING_SIZE, AuthError, UserStore


class UserStoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.store = UserStore(":memory:")

    def tearDown(self) -> None:
        self.store.close()

    def test_register_then_login(self) -> None:
        created = self.store.register("asha", "correct horse")
        logged_in = self.store.authenticate("asha", "correct horse")
        self.assertEqual(created, logged_in)

    def test_username_is_case_insensitive(self) -> None:
        self.store.register("Asha", "correct horse")
        user = self.store.authenticate("asha", "correct horse")
        self.assertEqual(user.username, "Asha")
        with self.assertRaises(AuthError):
            self.store.register("ASHA", "another password")

    def test_wrong_password_and_unknown_user_share_one_message(self) -> None:
        self.store.register("asha", "correct horse")
        with self.assertRaises(AuthError) as wrong:
            self.store.authenticate("asha", "wrong password")
        with self.assertRaises(AuthError) as unknown:
            self.store.authenticate("nobody", "wrong password")
        self.assertEqual(str(wrong.exception), str(unknown.exception))

    def test_rejects_weak_input(self) -> None:
        with self.assertRaises(AuthError):
            self.store.register("ab", "correct horse")
        with self.assertRaises(AuthError):
            self.store.register("bad name!", "correct horse")
        with self.assertRaises(AuthError):
            self.store.register("asha", "short")

    def test_password_is_not_stored_in_plain_text(self) -> None:
        self.store.register("asha", "correct horse")
        row = self.store._db.execute("SELECT salt, password_hash FROM users").fetchone()
        self.assertNotIn(b"correct horse", row[0] + row[1])

    def test_face_templates_round_trip(self) -> None:
        user = self.store.register("asha", "correct horse")
        self.assertFalse(self.store.has_face_templates(user.id))
        self.assertEqual(self.store.load_face_templates(user.id).shape, (0, EMBEDDING_SIZE))

        templates = np.random.default_rng(1).normal(size=(3, EMBEDDING_SIZE))
        self.store.save_face_templates(user.id, templates)

        loaded = self.store.load_face_templates(user.id)
        self.assertTrue(self.store.has_face_templates(user.id))
        np.testing.assert_allclose(loaded, templates.astype(np.float32))

    def test_saving_again_replaces_old_templates(self) -> None:
        user = self.store.register("asha", "correct horse")
        rng = np.random.default_rng(2)
        self.store.save_face_templates(user.id, rng.normal(size=(4, EMBEDDING_SIZE)))
        self.store.save_face_templates(user.id, rng.normal(size=(2, EMBEDDING_SIZE)))
        self.assertEqual(self.store.load_face_templates(user.id).shape[0], 2)

    def test_templates_are_per_user_and_deletable(self) -> None:
        first = self.store.register("asha", "correct horse")
        second = self.store.register("ravi", "correct horse")
        self.store.save_face_templates(first.id, np.ones((1, EMBEDDING_SIZE)))
        self.assertFalse(self.store.has_face_templates(second.id))

        self.store.delete_face_templates(first.id)
        self.assertFalse(self.store.has_face_templates(first.id))

    def test_deleting_a_user_removes_their_templates(self) -> None:
        user = self.store.register("asha", "correct horse")
        self.store.save_face_templates(user.id, np.ones((1, EMBEDDING_SIZE)))
        self.store.delete_user(user.id)
        self.assertFalse(self.store.has_face_templates(user.id))

    def test_rejects_wrong_template_shape(self) -> None:
        user = self.store.register("asha", "correct horse")
        with self.assertRaises(ValueError):
            self.store.save_face_templates(user.id, np.ones((2, 5)))
        with self.assertRaises(ValueError):
            self.store.save_face_templates(user.id, np.zeros((0, EMBEDDING_SIZE)))


if __name__ == "__main__":
    unittest.main()

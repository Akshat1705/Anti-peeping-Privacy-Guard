from __future__ import annotations

import unittest

from privacyguard.config import AppConfig


class IdentityConfigTests(unittest.TestCase):
    def test_defaults_are_valid(self) -> None:
        AppConfig().validate()

    def test_threshold_must_be_sensible(self) -> None:
        with self.assertRaises(ValueError):
            AppConfig(identity_match_threshold=0.0).validate()
        with self.assertRaises(ValueError):
            AppConfig(identity_match_threshold=0.99).validate()

    def test_check_interval_range(self) -> None:
        with self.assertRaises(ValueError):
            AppConfig(identity_check_interval_ms=10).validate()

    def test_enrol_sample_range(self) -> None:
        with self.assertRaises(ValueError):
            AppConfig(min_enroll_samples=0).validate()


if __name__ == "__main__":
    unittest.main()

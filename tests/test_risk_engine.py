from __future__ import annotations

import unittest

from privacyguard.risk_engine import PrivacyStateMachine


class PrivacyStateMachineTests(unittest.TestCase):
    def make_engine(self) -> PrivacyStateMachine:
        return PrivacyStateMachine(
            peeping_trigger_seconds=0.8,
            no_face_trigger_seconds=1.5,
            safe_release_seconds=1.0,
            protect_when_no_face=True,
        )

    def test_one_face_remains_safe(self) -> None:
        engine = self.make_engine()
        decision = engine.update(0.0, primary_user_present=True, peeping_risk=False)
        self.assertFalse(decision.protected)
        self.assertEqual(decision.reason, "Screen clear")

    def test_extra_viewer_must_persist_before_shield(self) -> None:
        engine = self.make_engine()
        early = engine.update(0.0, primary_user_present=True, peeping_risk=True)
        almost = engine.update(0.7, primary_user_present=True, peeping_risk=True)
        triggered = engine.update(0.8, primary_user_present=True, peeping_risk=True)

        self.assertFalse(early.protected)
        self.assertFalse(almost.protected)
        self.assertTrue(triggered.protected)

    def test_short_false_alarm_is_cleared(self) -> None:
        engine = self.make_engine()
        engine.update(0.0, primary_user_present=True, peeping_risk=True)
        cleared = engine.update(0.4, primary_user_present=True, peeping_risk=False)
        later = engine.update(1.0, primary_user_present=True, peeping_risk=False)

        self.assertFalse(cleared.protected)
        self.assertFalse(later.protected)

    def test_no_face_triggers_after_its_own_delay(self) -> None:
        engine = self.make_engine()
        engine.update(0.0, primary_user_present=False, peeping_risk=False)
        early = engine.update(1.4, primary_user_present=False, peeping_risk=False)
        triggered = engine.update(1.5, primary_user_present=False, peeping_risk=False)

        self.assertFalse(early.protected)
        self.assertTrue(triggered.protected)

    def test_protected_screen_needs_stable_safe_period(self) -> None:
        engine = self.make_engine()
        engine.update(0.0, primary_user_present=True, peeping_risk=True)
        engine.update(0.8, primary_user_present=True, peeping_risk=True)

        still_protected = engine.update(
            1.0, primary_user_present=True, peeping_risk=False
        )
        released = engine.update(2.0, primary_user_present=True, peeping_risk=False)

        self.assertTrue(still_protected.protected)
        self.assertFalse(released.protected)

    def test_emergency_pause_temporarily_disables_shield(self) -> None:
        engine = self.make_engine()
        engine.pause(now=10.0, seconds=5.0)

        paused = engine.update(12.0, primary_user_present=False, peeping_risk=True)
        resumed = engine.update(15.0, primary_user_present=False, peeping_risk=True)

        self.assertFalse(paused.protected)
        self.assertTrue(paused.paused)
        self.assertFalse(resumed.paused)


if __name__ == "__main__":
    unittest.main()

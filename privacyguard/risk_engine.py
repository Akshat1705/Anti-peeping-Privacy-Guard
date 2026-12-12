"""Time-smoothed privacy state machine.

Computer-vision predictions can flicker from frame to frame. This state
machine requires a risk to persist before showing the shield and requires a
safe condition to persist before hiding it again.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PrivacyDecision:
    """Decision returned after processing one camera observation."""

    protected: bool
    reason: str
    progress: float
    paused: bool = False


class PrivacyStateMachine:
    """Convert noisy per-frame signals into a stable shield state."""

    EXTRA_VIEWER_REASON = "Another viewer may be looking at the screen"
    NO_USER_REASON = "No primary user is visible"

    def __init__(
        self,
        peeping_trigger_seconds: float,
        no_face_trigger_seconds: float,
        safe_release_seconds: float,
        protect_when_no_face: bool = True,
    ) -> None:
        self.peeping_trigger_seconds = peeping_trigger_seconds
        self.no_face_trigger_seconds = no_face_trigger_seconds
        self.safe_release_seconds = safe_release_seconds
        self.protect_when_no_face = protect_when_no_face
        self.reset()

    def reset(self) -> None:
        self.protected = False
        self.reason = "Protection ready"
        self._risk_since: float | None = None
        self._risk_reason: str | None = None
        self._safe_since: float | None = None
        self._paused_until = 0.0

    def pause(self, now: float, seconds: float) -> None:
        """Temporarily disable automatic protection for emergency access."""

        self.protected = False
        self.reason = f"Protection paused for {seconds:g} seconds"
        self._paused_until = now + seconds
        self._risk_since = None
        self._risk_reason = None
        self._safe_since = None

    def update(
        self,
        now: float,
        primary_user_present: bool,
        peeping_risk: bool,
    ) -> PrivacyDecision:
        """Update state using the newest observation.

        ``primary_user_present`` means at least one usable face is visible. It
        is not biometric identity verification.
        """

        if now < self._paused_until:
            remaining = max(0.0, self._paused_until - now)
            return PrivacyDecision(
                protected=False,
                reason=f"Protection paused ({remaining:.1f}s remaining)",
                progress=0.0,
                paused=True,
            )

        active_reason: str | None = None
        trigger_seconds = self.peeping_trigger_seconds

        if peeping_risk:
            active_reason = self.EXTRA_VIEWER_REASON
            trigger_seconds = self.peeping_trigger_seconds
        elif self.protect_when_no_face and not primary_user_present:
            active_reason = self.NO_USER_REASON
            trigger_seconds = self.no_face_trigger_seconds

        if active_reason is not None:
            self._safe_since = None

            if self._risk_reason != active_reason or self._risk_since is None:
                self._risk_reason = active_reason
                self._risk_since = now

            elapsed = max(0.0, now - self._risk_since)
            progress = min(1.0, elapsed / trigger_seconds)

            if self.protected or elapsed >= trigger_seconds:
                self.protected = True
                self.reason = active_reason
                return PrivacyDecision(True, active_reason, 1.0)

            return PrivacyDecision(
                False,
                f"Checking: {active_reason.lower()}",
                progress,
            )

        self._risk_since = None
        self._risk_reason = None

        if self.protected:
            if self._safe_since is None:
                self._safe_since = now

            safe_elapsed = max(0.0, now - self._safe_since)
            release_progress = min(1.0, safe_elapsed / self.safe_release_seconds)
            if safe_elapsed >= self.safe_release_seconds:
                self.protected = False
                self.reason = "Screen clear"
                self._safe_since = None
                return PrivacyDecision(False, "Screen clear", 0.0)

            return PrivacyDecision(
                True,
                "Waiting for a stable safe view",
                1.0 - release_progress,
            )

        self._safe_since = None
        self.reason = "Screen clear"
        return PrivacyDecision(False, "Screen clear", 0.0)

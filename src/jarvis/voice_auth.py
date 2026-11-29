"""
voice_auth.py
=============
Voice biometric gate for J.A.R.V.I.S.

Wraps a SpeakerVerifier-like object with a small state machine:

- access is granted when authentication is disabled, no profile is enrolled,
  or the turn was triggered by keyboard (physical access is required);
- a failed verification blocks further attempts for a short cooldown so an
  unauthorised speaker (or accidental noise) cannot brute-force the gate.
"""

import time
from typing import Any

AUTH_REJECT_COOLDOWN = 3.0


class VoiceAuthGate:
    """Stateful biometric gate around a SpeakerVerifier-like object."""

    def __init__(
        self,
        enabled: bool,
        speaker: Any | None,
        cooldown: float = AUTH_REJECT_COOLDOWN,
    ):
        self.enabled = enabled
        self.speaker = speaker
        self.cooldown = cooldown
        self._last_reject = 0.0

    @property
    def active(self) -> bool:
        """True when the gate should actually verify audio."""
        return bool(
            self.enabled
            and self.speaker is not None
            and getattr(self.speaker, 'profile_exists', False)
        )

    def check(self, wake_audio: bytes | None, now: float | None = None) -> tuple[bool, float]:
        """Returns (is_owner, similarity).

        Grants access when the gate is inactive or the turn is keyboard-driven.
        """
        now = time.time() if now is None else now

        speaker = self.speaker
        if not self.enabled or speaker is None or not getattr(speaker, 'profile_exists', False):
            return True, 1.0

        if not wake_audio:
            # Keyboard-triggered turn: physical access is required, so bypass.
            return True, 1.0

        if (now - self._last_reject) < self.cooldown:
            return False, 0.0

        ok, similarity = speaker.verify(wake_audio)
        if not ok:
            self._last_reject = now
        return bool(ok), float(similarity)

"""
emotion.py
==========
Lightweight, fully offline sentiment/emotion analysis and TTS prosody mapping.

No model download is required: a small lexicon plus punctuation cues classify
text into one of four states (positive / negative / urgent / neutral), and each
state maps to a (rate, pitch) profile that the speech engine applies.
"""

import re
from dataclasses import dataclass
from typing import Any

POSITIVE = {
    'good',
    'great',
    'excellent',
    'perfect',
    'done',
    'success',
    'ready',
    'online',
    'nominal',
    'complete',
    'completed',
    'fast',
    'happy',
    'yes',
}
NEGATIVE = {
    'bad',
    'error',
    'failed',
    'failure',
    'wrong',
    'problem',
    'issue',
    'offline',
    'missing',
    'cannot',
    "can't",
    'unable',
    'sorry',
    'no',
    'critical',
    'warning',
    'danger',
    'crash',
    'crashed',
}
URGENT = {
    'now',
    'immediately',
    'urgent',
    'emergency',
    'critical',
    'alert',
    'hurry',
    'quickly',
    'asap',
}

DEFAULT_PROSODY = {'rate': 175, 'pitch': 50}
PROSODY = {
    'neutral': {'rate': 175, 'pitch': 50},
    'positive': {'rate': 185, 'pitch': 55},
    'negative': {'rate': 165, 'pitch': 45},
    'urgent': {'rate': 195, 'pitch': 60},
}


@dataclass
class Emotion:
    label: str
    score: float


def analyze(text: str) -> Emotion:
    """Classify text into positive / negative / urgent / neutral."""
    if not text:
        return Emotion('neutral', 0.0)

    words = re.findall(r"[a-z']+", text.lower())
    pos = sum(1 for w in words if w in POSITIVE)
    neg = sum(1 for w in words if w in NEGATIVE)
    urg = sum(1 for w in words if w in URGENT)
    exclaim = text.count('!')

    if urg >= 2 or (urg >= 1 and exclaim >= 1):
        return Emotion('urgent', float(urg + exclaim))
    if pos > neg:
        return Emotion('positive', float(pos - neg))
    if neg > pos:
        return Emotion('negative', float(neg - pos))
    return Emotion('neutral', 0.0)


def prosody(label: str) -> dict[str, Any]:
    """Return the (rate, pitch) profile for an emotion label."""
    return PROSODY.get(label, DEFAULT_PROSODY)

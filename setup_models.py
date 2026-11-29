"""Entry point: download offline models (Vosk + Kokoro)."""

import os
import sys

_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'src')
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from jarvis.scripts.setup_models import setup_kokoro_tts, setup_vosk_model

if __name__ == '__main__':
    setup_vosk_model()
    setup_kokoro_tts()

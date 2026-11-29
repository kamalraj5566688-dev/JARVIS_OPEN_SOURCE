"""
paths.py
========
Single source of truth for project paths.

Modules moved into ``src/jarvis`` must not use ``os.path.dirname(__file__)``
for project artifacts (models, .env, memory, traces, adapters); they should use
``root()`` so the layout can change without breaking runtime behaviour.
"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / 'models'
VENV_PY = PROJECT_ROOT / '.venv' / 'Scripts' / 'python.exe'


def root(*parts: str) -> str:
    """Return an absolute path under the project root."""
    return str(PROJECT_ROOT.joinpath(*parts))

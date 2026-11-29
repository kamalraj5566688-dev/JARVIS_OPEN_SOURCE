"""
settings.py
===========
Validated environment configuration helpers for J.A.R.V.I.S.

Centralising flag parsing prevents the class of bug where two modules read
two different variable names for the same setting (for example
JARVIS_VOICE_AUTH vs JARVIS_REQUIRE_VOICE_AUTH).
"""

import os

TRUTHY = {'1', 'true', 'yes', 'on'}


def env_flag(*names: str, default: str = '0') -> bool:
    """Return the truthiness of the first present variable, else the default.

    Accepts several aliases so legacy and current names can coexist during a
    migration without silently disabling a feature.
    """
    for name in names:
        value = os.environ.get(name)
        if value is not None:
            return value.strip().lower() in TRUTHY
    return default.strip().lower() in TRUTHY


def env_float(name: str, default: float) -> float:
    """Return a float environment value, falling back to the default on error."""
    try:
        return float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def env_int(name: str, default: int) -> int:
    """Return an int environment value, falling back to the default on error."""
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def env_str(name: str, default: str = '') -> str:
    """Return a string environment value, or the default when unset."""
    value = os.environ.get(name)
    return default if value is None else value

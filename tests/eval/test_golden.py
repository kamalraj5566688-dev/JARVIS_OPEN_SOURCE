"""
Golden-set regression tests for intent/tool selection.

Each case in ``golden.jsonl`` is a spoken command with expected output markers.
The suite runs the deterministic heuristic path with networking forced offline,
so it is fast, deterministic, and safe to run in CI. Hardware-driving cases are
marked ``hardware`` and skipped by default.
"""

import json
import os
import tempfile
import unittest
from unittest.mock import patch

import pytest

from jarvis.jarvis_brain import JarvisBrain
from jarvis.jarvis_memory import JarvisMemory

GOLDEN = os.path.join(os.path.dirname(__file__), 'golden.jsonl')


def _load_cases() -> list[dict]:
    with open(GOLDEN, encoding='utf-8') as handle:
        return [json.loads(line) for line in handle if line.strip()]


CASES = [case for case in _load_cases() if not case.get('hardware')]
HARDWARE_CASES = [case for case in _load_cases() if case.get('hardware')]


def _run_case(brain: JarvisBrain, case: dict) -> list[str]:
    output = brain.fast_heuristic_fallback(case['input'])
    # Reject a missing/empty response outright; forbidden-marker checks are only
    # meaningful for a non-empty response.
    if not output or not output.strip():
        return ['empty response']
    lowered = output.lower()
    problems: list[str] = []
    for needle in case.get('expect_contains', []):
        if needle.lower() not in lowered:
            problems.append(f"expected '{needle}', got '{output[:90]}'")
    for needle in case.get('expect_not_contains', []):
        if needle.lower() in lowered:
            problems.append(f"unexpected '{needle}', got '{output[:90]}'")
    return problems


class TestGoldenHeuristic(unittest.TestCase):
    """Deterministic intent regression over the offline heuristic path."""

    @classmethod
    def setUpClass(cls):
        cls.brain = JarvisBrain()
        # Redirect memory writes to a temp file so tests never touch real data.
        cls.brain.memory = JarvisMemory(
            memory_path=os.path.join(tempfile.gettempdir(), 'jarvis_eval_memory.json')
        )

    def test_golden_cases(self):
        failures: list[str] = []
        with (
            patch('jarvis.actions.is_network_available', return_value=False),
            patch('jarvis.online.is_network_available', return_value=False),
            patch('jarvis.call_handler.detect_incoming_call', return_value=None),
            patch(
                'jarvis.jarvis_brain.DesktopController.launch_app',
                side_effect=lambda app: (
                    f"I could not locate '{app}' on this system, sir."
                    if 'nonexistent' in app
                    else f'Launching {app.capitalize()} immediately, sir.'
                ),
            ),
        ):
            for case in CASES:
                for problem in _run_case(self.brain, case):
                    failures.append(f"{case['input']}: {problem}")
        self.assertEqual(failures, [], '\n'.join(failures))


@pytest.mark.hardware
class TestGoldenHardware(unittest.TestCase):
    """Hardware-driving golden cases (skipped unless explicitly enabled)."""

    @classmethod
    def setUpClass(cls):
        cls.brain = JarvisBrain()
        cls.brain.memory = JarvisMemory(
            memory_path=os.path.join(tempfile.gettempdir(), 'jarvis_eval_memory_hw.json')
        )

    def test_hardware_cases(self):
        failures: list[str] = []
        for case in HARDWARE_CASES:
            for problem in _run_case(self.brain, case):
                failures.append(f"{case['input']}: {problem}")
        self.assertEqual(failures, [], '\n'.join(failures))

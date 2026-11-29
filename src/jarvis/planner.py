"""
planner.py
==========
Minimal multi-step plan/execute loop for complex online tasks.

A plan is a list of steps; each step names a tool and its arguments. Execution
is sequential, records per-step success, and integrates the circuit breaker so
a failing tool does not cascade.
"""

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from jarvis.resilience import CircuitBreaker


@dataclass
class Step:
    tool: str
    args: dict[str, Any]
    description: str


@dataclass
class Plan:
    goal: str
    steps: list[Step] = field(default_factory=list)


@dataclass
class StepResult:
    step: Step
    ok: bool
    output: str


@dataclass
class PlanResult:
    goal: str
    results: list[StepResult] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return all(r.ok for r in self.results) if self.results else False

    def summary(self) -> str:
        if not self.results:
            return f'No steps were executed for "{self.goal}", sir.'
        parts = []
        for i, r in enumerate(self.results, 1):
            status = 'ok' if r.ok else 'failed'
            parts.append(f'Step {i} ({r.step.description}) {status}: {r.output}')
        return ' | '.join(parts)


def make_plan(goal: str) -> Plan:
    """Heuristically split a goal into steps on 'then' / 'and then'."""
    text = (goal or '').strip()
    if not text:
        return Plan(goal='', steps=[])

    parts = re.split(r'\s+(?:and then|then)\s+', text, flags=re.IGNORECASE)
    steps: list[Step] = []
    for part in parts:
        topic = re.sub(
            r'^(?:please\s+)?(?:research|find out about|search for|look up)\s+',
            '',
            part,
            flags=re.IGNORECASE,
        ).strip()
        steps.append(
            Step(
                tool='web_search',
                args={'query': topic or part},
                description=part,
            )
        )
    return Plan(goal=text, steps=steps)


def execute_plan(
    plan: Plan,
    executor: Callable[[str, dict[str, Any]], str],
    breaker: CircuitBreaker | None = None,
) -> PlanResult:
    """Execute each step sequentially, recording success/failure."""
    result = PlanResult(goal=plan.goal)
    for step in plan.steps:
        if breaker is not None and not breaker.allow():
            result.results.append(StepResult(step, False, 'circuit breaker open'))
            continue
        try:
            output = str(executor(step.tool, step.args))
            ok = not output.lower().startswith(('error', 'could not', 'failed'))
            result.results.append(StepResult(step, ok, output))
            if breaker is not None:
                breaker.record(ok)
        except Exception as exc:
            result.results.append(StepResult(step, False, str(exc)))
            if breaker is not None:
                breaker.record(False)
    return result

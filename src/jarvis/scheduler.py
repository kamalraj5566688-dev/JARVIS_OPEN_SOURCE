"""
scheduler.py
============
Lightweight local job scheduler with a JSON store and a background worker.

Jobs are plain (action, args, run_at) tuples executed by an injected executor,
so the scheduler stays independent of the brain and the TTS engine.
"""

import json
import os
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any

from jarvis.paths import root

STORE_PATH = root('jobs.json')

Executor = Callable[[str, dict[str, Any]], str]


@dataclass
class Job:
    id: str
    action: str
    args: dict[str, Any] = field(default_factory=dict)
    run_at: float = 0.0
    status: str = 'pending'  # pending | running | done | failed | cancelled
    created_at: float = 0.0
    result: str = ''


class Scheduler:
    def __init__(self, store_path: str = STORE_PATH):
        self.store_path = store_path
        self.jobs: list[Job] = self._load()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._executor: Executor | None = None
        self._stop = threading.Event()

    # ---------------- persistence ----------------
    def _load(self) -> list[Job]:
        if not os.path.exists(self.store_path):
            return []
        try:
            with open(self.store_path, encoding='utf-8') as handle:
                return [Job(**item) for item in json.load(handle)]
        except Exception:
            return []

    def _save(self) -> None:
        tmp = f'{self.store_path}.tmp'
        try:
            with open(tmp, 'w', encoding='utf-8') as handle:
                json.dump([asdict(job) for job in self.jobs], handle, indent=2)
            os.replace(tmp, self.store_path)
        except Exception:
            if os.path.exists(tmp):
                try:
                    os.remove(tmp)
                except OSError:
                    pass

    # ---------------- worker ----------------
    def start(self, executor: Executor, interval: float = 1.0) -> None:
        self._executor = executor
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, args=(interval,), daemon=True)
        self._thread.start()

    def _loop(self, interval: float) -> None:
        while not self._stop.is_set():
            try:
                self.run_pending()
            except Exception:
                pass
            self._stop.wait(interval)

    def run_pending(self, executor: Executor | None = None) -> int:
        now = time.time()
        due: list[Job] = []
        with self._lock:
            for job in self.jobs:
                if job.status == 'pending' and job.run_at <= now:
                    job.status = 'running'
                    due.append(job)
            self._save()

        run = executor or self._executor
        for job in due:
            try:
                job.result = str(run(job.action, job.args))[:200] if run else 'no executor'
                job.status = 'done'
            except Exception as exc:
                job.status = 'failed'
                job.result = str(exc)[:200]
            with self._lock:
                self._save()
        return len(due)

    # ---------------- public API ----------------
    def add_job(
        self,
        action: str,
        args: dict[str, Any] | None = None,
        run_at: float | None = None,
        delay: float = 0.0,
    ) -> Job:
        now = time.time()
        job = Job(
            id=uuid.uuid4().hex[:8],
            action=action,
            args=args or {},
            run_at=run_at if run_at is not None else now + delay,
            created_at=now,
        )
        with self._lock:
            self.jobs.append(job)
            self._save()
        return job

    def list_jobs(self) -> list[Job]:
        with self._lock:
            return [job for job in self.jobs if job.status == 'pending']

    def cancel_job(self, job_id: str) -> bool:
        with self._lock:
            for job in self.jobs:
                if job.id == job_id and job.status == 'pending':
                    job.status = 'cancelled'
                    self._save()
                    return True
        return False

    def cancel_all(self) -> int:
        count = 0
        with self._lock:
            for job in self.jobs:
                if job.status == 'pending':
                    job.status = 'cancelled'
                    count += 1
            self._save()
        return count


# Module-level singleton used by the tools and the main loop.
scheduler = Scheduler()

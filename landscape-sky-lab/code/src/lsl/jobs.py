"""Job queue with SQLite persistence, progress reporting, cooperative cancellation, resume, and temp cleanup."""

from __future__ import annotations

import contextlib
import json
import shutil
import sqlite3
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator


class JobCancelledError(RuntimeError):
    """Raised cleanly when a running job receives a cancellation signal."""


class CancelToken:
    """Thread-safe cooperative cancellation token."""

    def __init__(self) -> None:
        self._event = threading.Event()

    def cancel(self) -> None:
        self._event.set()

    @property
    def is_cancelled(self) -> bool:
        return self._event.is_set()

    def raise_if_cancelled(self) -> None:
        if self._event.is_set():
            raise JobCancelledError("Job cancelled by user.")


@contextlib.contextmanager
def managed_temp_dir(prefix: str = "lsl_job_") -> Iterator[Path]:
    """Create a scratch directory and always clean it up on exit, error, or cancellation."""
    d = Path(tempfile.mkdtemp(prefix=prefix))
    try:
        yield d
    finally:
        shutil.rmtree(d, ignore_errors=True)


def check_disk_space(target_dir: Path, required_bytes: int, safety_margin: float = 1.05) -> None:
    """Verify destination filesystem has sufficient free space before writing."""
    probe = target_dir
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    usage = shutil.disk_usage(probe)
    needed = int(required_bytes * safety_margin)
    if usage.free < needed:
        free_gb = usage.free / (1024**3)
        need_gb = needed / (1024**3)
        raise OSError(
            f"Insufficient disk space at {probe}: {free_gb:.2f} GB free, "
            f"need at least {need_gb:.2f} GB (including 5% safety margin)."
        )


@dataclass
class JobRecord:
    job_id: str
    kind: str
    status: str  # pending, running, paused, cancelled, completed, failed
    progress: float
    message: str
    params: dict[str, Any]
    checkpoint: dict[str, Any]
    result: dict[str, Any] | None
    logs: list[str]
    created_at: float
    updated_at: float


class JobStore:
    """SQLite-backed job queue supporting progress updates, logs, cancel, and resume."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._tokens: dict[str, CancelToken] = {}
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY,
                    kind TEXT NOT NULL,
                    status TEXT NOT NULL,
                    progress REAL NOT NULL DEFAULT 0.0,
                    message TEXT NOT NULL DEFAULT '',
                    params_json TEXT NOT NULL DEFAULT '{}',
                    checkpoint_json TEXT NOT NULL DEFAULT '{}',
                    result_json TEXT,
                    logs_json TEXT NOT NULL DEFAULT '[]',
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                )
                """
            )

    def create_job(self, kind: str, params: dict[str, Any], job_id: str | None = None) -> JobRecord:
        jid = job_id or uuid.uuid4().hex[:12]
        now = time.time()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO jobs(job_id, kind, status, progress, message, params_json, checkpoint_json, result_json, logs_json, created_at, updated_at)
                VALUES (?, ?, 'pending', 0.0, 'Queued', ?, '{}', NULL, '[]', ?, ?)
                """,
                (jid, kind, json.dumps(params), now, now),
            )
            self._tokens[jid] = CancelToken()
        return self.get_job(jid)  # type: ignore[return-value]

    def get_token(self, job_id: str) -> CancelToken:
        with self._lock:
            tok = self._tokens.get(job_id)
            if tok is None:
                tok = CancelToken()
                self._tokens[job_id] = tok
            return tok

    def cancel_job(self, job_id: str) -> None:
        tok = self.get_token(job_id)
        tok.cancel()
        self.update_job(job_id, status="cancelled", message="Cancellation requested")

    def update_job(
        self,
        job_id: str,
        *,
        status: str | None = None,
        progress: float | None = None,
        message: str | None = None,
        checkpoint: dict[str, Any] | None = None,
        result: dict[str, Any] | None = None,
        log_line: str | None = None,
    ) -> None:
        now = time.time()
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            if row is None:
                return
            logs = json.loads(row["logs_json"])
            if log_line:
                ts = time.strftime("%H:%M:%S")
                logs.append(f"[{ts}] {log_line}")
                logs = logs[-250:]
            conn.execute(
                """
                UPDATE jobs
                SET status = ?, progress = ?, message = ?, checkpoint_json = ?, result_json = ?, logs_json = ?, updated_at = ?
                WHERE job_id = ?
                """,
                (
                    status if status is not None else row["status"],
                    float(progress) if progress is not None else row["progress"],
                    message if message is not None else row["message"],
                    json.dumps(checkpoint) if checkpoint is not None else row["checkpoint_json"],
                    json.dumps(result) if result is not None else row["result_json"],
                    json.dumps(logs),
                    now,
                    job_id,
                ),
            )

    def get_job(self, job_id: str) -> JobRecord | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            if row is None:
                return None
            return self._row_to_record(row)

    def list_jobs(self, limit: int = 50) -> list[JobRecord]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM jobs ORDER BY updated_at DESC LIMIT ?", (limit,)).fetchall()
            return [self._row_to_record(r) for r in rows]

    def run_job(
        self,
        job_id: str,
        fn: Callable[[Callable[[float, str], None], CancelToken, dict[str, Any]], dict[str, Any]],
    ) -> JobRecord:
        """Execute a callable against a persisted job record with resume checkpoint & cancellation."""
        rec = self.get_job(job_id)
        if rec is None:
            raise KeyError(f"Unknown job_id: {job_id}")
        tok = self.get_token(job_id)
        self.update_job(job_id, status="running", message="Starting...", log_line=f"Started job {rec.kind}")

        def progress_cb(pct: float, msg: str, checkpoint: dict[str, Any] | None = None) -> None:
            tok.raise_if_cancelled()
            self.update_job(
                job_id,
                progress=max(0.0, min(100.0, float(pct))),
                message=msg,
                checkpoint=checkpoint,
                log_line=msg,
            )

        try:
            res = fn(progress_cb, tok, rec.checkpoint)
            self.update_job(job_id, status="completed", progress=100.0, message="Completed", result=res, log_line="Completed")
        except JobCancelledError as exc:
            self.update_job(job_id, status="cancelled", message=str(exc), log_line=str(exc))
        except Exception as exc:
            self.update_job(job_id, status="failed", message=f"{type(exc).__name__}: {exc}", log_line=f"FAILED: {exc}")
        return self.get_job(job_id)  # type: ignore[return-value]

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> JobRecord:
        return JobRecord(
            job_id=row["job_id"],
            kind=row["kind"],
            status=row["status"],
            progress=float(row["progress"]),
            message=row["message"],
            params=json.loads(row["params_json"]),
            checkpoint=json.loads(row["checkpoint_json"]),
            result=json.loads(row["result_json"]) if row["result_json"] else None,
            logs=json.loads(row["logs_json"]),
            created_at=float(row["created_at"]),
            updated_at=float(row["updated_at"]),
        )

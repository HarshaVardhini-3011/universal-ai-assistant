"""SQLite-backed background job runner with idempotency and restart recovery.

Decouples slow local Ollama calls from Chrome MV3 service-worker lifetimes,
deduplicates repeated/concurrent POST /agent/step/async requests via
Idempotency-Key, and marks in-flight jobs interrupted on backend restart so
uncertain external actions are never automatically replayed.
"""

from __future__ import annotations

import os
import re
import sqlite3
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from backend.app.ollama_client import OllamaError
from backend.app.schemas import AgentJobStatus, AgentStepResponse, JobState

DEFAULT_JOBS_DB_PATH = Path(__file__).resolve().parent.parent / "data" / "jobs.sqlite"
DEFAULT_JOB_TTL_SECONDS = 3600.0
DEFAULT_IDEMPOTENCY_TTL_SECONDS = 600.0
DEFAULT_MAX_JOBS = 500

_IDEMPOTENCY_KEY_RE = re.compile(r"^[A-Za-z0-9._:/-]{1,128}$")
_INTERRUPTED_ERROR = (
    "Backend restarted before job completed; execution outcome is unknown. "
    "Reconcile page state before retrying (not auto-replayed)."
)


def validate_idempotency_key(raw_key: str | None) -> str | None:
    """Validate optional Idempotency-Key header value."""
    if raw_key is None:
        return None
    cleaned = raw_key.strip()
    if not cleaned:
        return None
    if not _IDEMPOTENCY_KEY_RE.match(cleaned):
        raise ValueError(
            "Invalid Idempotency-Key: must be 1-128 chars matching [A-Za-z0-9._:/-]"
        )
    return cleaned


@dataclass(frozen=True)
class SubmitResult:
    """Outcome of scheduling or deduplicating an async agent job."""

    job_id: str
    status: JobState
    reused: bool


class AgentJobManager:
    """Thread-safe persistent job manager backed by stdlib SQLite (WAL mode)."""

    def __init__(
        self,
        db_path: Path | str | None = ":memory:",
        *,
        max_jobs: int = DEFAULT_MAX_JOBS,
        ttl_seconds: float = DEFAULT_JOB_TTL_SECONDS,
        idempotency_ttl_seconds: float = DEFAULT_IDEMPOTENCY_TTL_SECONDS,
        time_fn: Callable[[], float] = time.time,
    ) -> None:
        self._max_jobs = max_jobs
        self._ttl_seconds = ttl_seconds
        self._idempotency_ttl_seconds = idempotency_ttl_seconds
        self._time_fn = time_fn
        self._lock = threading.Lock()
        self._closed = False

        if db_path is None:
            resolved_path = ":memory:"
        elif str(db_path) == ":memory:":
            resolved_path = ":memory:"
        else:
            p = Path(db_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            resolved_path = str(p)
        self._db_path = resolved_path

        self._conn = sqlite3.connect(
            self._db_path,
            timeout=10.0,
            check_same_thread=False,
            isolation_level=None,
        )
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._init_schema_locked()
            self._recover_interrupted_locked()

    @classmethod
    def from_env(cls) -> "AgentJobManager":
        """Create a persistent manager configured from environment variables."""
        raw_path = os.environ.get("AGENT_JOBS_DB_PATH")
        db_path: Path | str = Path(raw_path) if raw_path else DEFAULT_JOBS_DB_PATH
        ttl = float(os.environ.get("AGENT_JOB_TTL_SECONDS", str(DEFAULT_JOB_TTL_SECONDS)))
        idem_ttl = float(
            os.environ.get(
                "AGENT_IDEMPOTENCY_TTL_SECONDS",
                str(DEFAULT_IDEMPOTENCY_TTL_SECONDS),
            )
        )
        max_jobs = int(os.environ.get("AGENT_MAX_JOBS", str(DEFAULT_MAX_JOBS)))
        return cls(
            db_path=db_path,
            max_jobs=max_jobs,
            ttl_seconds=ttl,
            idempotency_ttl_seconds=idem_ttl,
        )

    @property
    def db_path(self) -> str:
        return self._db_path

    def _init_schema_locked(self) -> None:
        if self._db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS agent_jobs (
                job_id TEXT PRIMARY KEY,
                idempotency_key TEXT,
                status TEXT NOT NULL,
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL,
                result_json TEXT,
                error TEXT,
                needs_reconciliation INTEGER NOT NULL DEFAULT 0,
                reused_count INTEGER NOT NULL DEFAULT 0
            )
            """
        )
        self._conn.execute(
            """
            CREATE UNIQUE INDEX IF NOT EXISTS idx_agent_jobs_idempotency_key
            ON agent_jobs(idempotency_key)
            WHERE idempotency_key IS NOT NULL
            """
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_agent_jobs_created_at ON agent_jobs(created_at)"
        )

    def _recover_interrupted_locked(self) -> int:
        """Mark leftover pending/running rows as interrupted (never auto-replay)."""
        now = self._time_fn()
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            cur = self._conn.execute(
                """
                UPDATE agent_jobs
                SET status = 'interrupted',
                    error = ?,
                    needs_reconciliation = 1,
                    updated_at = ?
                WHERE status IN ('pending', 'running')
                """,
                (_INTERRUPTED_ERROR, now),
            )
            changed = cur.rowcount
            self._conn.execute("COMMIT")
            return max(0, changed)
        except Exception:
            self._conn.execute("ROLLBACK")
            raise

    def _prune_locked(self, now: float) -> None:
        idem_cutoff = now - self._idempotency_ttl_seconds
        # Release expired idempotency keys on terminal jobs so callers may deliberately retry later.
        self._conn.execute(
            """
            UPDATE agent_jobs
            SET idempotency_key = NULL
            WHERE idempotency_key IS NOT NULL
              AND status IN ('completed', 'failed', 'interrupted')
              AND created_at <= ?
            """,
            (idem_cutoff,),
        )

        job_cutoff = now - self._ttl_seconds
        self._conn.execute(
            """
            DELETE FROM agent_jobs
            WHERE status IN ('completed', 'failed', 'interrupted')
              AND created_at <= ?
            """,
            (job_cutoff,),
        )

        count_row = self._conn.execute("SELECT COUNT(*) AS cnt FROM agent_jobs").fetchone()
        total = int(count_row["cnt"]) if count_row is not None else 0
        if total >= self._max_jobs:
            excess = total - self._max_jobs + 1
            self._conn.execute(
                """
                DELETE FROM agent_jobs
                WHERE job_id IN (
                    SELECT job_id FROM agent_jobs
                    WHERE status IN ('completed', 'failed', 'interrupted')
                    ORDER BY created_at ASC
                    LIMIT ?
                )
                """,
                (excess,),
            )

    def submit(
        self,
        task: Callable[[], AgentStepResponse],
        *,
        idempotency_key: str | None = None,
    ) -> str:
        """Schedule task (backward-compatible helper returning only job_id)."""
        return self.submit_with_meta(task, idempotency_key=idempotency_key).job_id

    def submit_with_meta(
        self,
        task: Callable[[], AgentStepResponse],
        *,
        idempotency_key: str | None = None,
    ) -> SubmitResult:
        """Schedule task or atomically reuse an active job with the same idempotency_key."""
        clean_key = validate_idempotency_key(idempotency_key)
        now = self._time_fn()

        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._prune_locked(now)
                if clean_key is not None:
                    existing = self._conn.execute(
                        "SELECT job_id, status FROM agent_jobs WHERE idempotency_key = ?",
                        (clean_key,),
                    ).fetchone()
                    if existing is not None:
                        self._conn.execute(
                            "UPDATE agent_jobs SET reused_count = reused_count + 1, updated_at = ? WHERE job_id = ?",
                            (now, existing["job_id"]),
                        )
                        self._conn.execute("COMMIT")
                        return SubmitResult(
                            job_id=str(existing["job_id"]),
                            status=existing["status"],
                            reused=True,
                        )

                job_id = uuid.uuid4().hex
                self._conn.execute(
                    """
                    INSERT INTO agent_jobs (
                        job_id, idempotency_key, status, created_at, updated_at,
                        result_json, error, needs_reconciliation, reused_count
                    ) VALUES (?, ?, 'pending', ?, ?, NULL, NULL, 0, 0)
                    """,
                    (job_id, clean_key, now, now),
                )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

        def _worker() -> None:
            with self._lock:
                if self._closed:
                    return
                self._conn.execute(
                    "UPDATE agent_jobs SET status = 'running', updated_at = ? WHERE job_id = ?",
                    (self._time_fn(), job_id),
                )
            try:
                result = task()
                # Store only validated AgentStepResponse JSON (sensitive values are never present).
                result_json = result.model_dump_json(exclude_none=True)
                with self._lock:
                    if self._closed:
                        return
                    self._conn.execute(
                        """
                        UPDATE agent_jobs
                        SET status = 'completed', result_json = ?, error = NULL, updated_at = ?
                        WHERE job_id = ?
                        """,
                        (result_json, self._time_fn(), job_id),
                    )
            except OllamaError as exc:
                msg = str(exc)[:500]
                with self._lock:
                    if self._closed:
                        return
                    self._conn.execute(
                        """
                        UPDATE agent_jobs
                        SET status = 'failed', error = ?, updated_at = ?
                        WHERE job_id = ?
                        """,
                        (msg, self._time_fn(), job_id),
                    )
            except Exception as exc:
                msg = f"{type(exc).__name__}: {exc}"[:500]
                with self._lock:
                    if self._closed:
                        return
                    self._conn.execute(
                        """
                        UPDATE agent_jobs
                        SET status = 'failed', error = ?, updated_at = ?
                        WHERE job_id = ?
                        """,
                        (msg, self._time_fn(), job_id),
                    )

        thread = threading.Thread(target=_worker, daemon=True, name=f"agent-job-{job_id[:8]}")
        thread.start()
        return SubmitResult(job_id=job_id, status="pending", reused=False)

    def get(self, job_id: str) -> AgentJobStatus | None:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT job_id, status, result_json, error, needs_reconciliation
                FROM agent_jobs
                WHERE job_id = ?
                """,
                (job_id,),
            ).fetchone()
            if row is None:
                return None
            result = (
                AgentStepResponse.model_validate_json(row["result_json"])
                if row["result_json"]
                else None
            )
            return AgentJobStatus(
                job_id=str(row["job_id"]),
                status=row["status"],
                result=result,
                error=str(row["error"]) if row["error"] is not None else None,
                needs_reconciliation=bool(row["needs_reconciliation"]),
            )

    def get_reused_count(self, job_id: str) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT reused_count FROM agent_jobs WHERE job_id = ?",
                (job_id,),
            ).fetchone()
            return int(row["reused_count"]) if row is not None else 0

    def list_interrupted(self) -> list[AgentJobStatus]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT job_id, status, result_json, error, needs_reconciliation
                FROM agent_jobs
                WHERE status = 'interrupted'
                ORDER BY created_at DESC
                """
            ).fetchall()
            return [
                AgentJobStatus(
                    job_id=str(row["job_id"]),
                    status=row["status"],
                    result=None,
                    error=str(row["error"]) if row["error"] is not None else None,
                    needs_reconciliation=bool(row["needs_reconciliation"]),
                )
                for row in rows
            ]

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._conn.close()


default_job_manager = AgentJobManager.from_env()

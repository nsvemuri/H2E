"""SQLite checkpointing, resumable stage tracking, review flags, and LLM cost ledger."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class BudgetExceededError(RuntimeError):
    """Raised when a cloud LLM call would exceed the configured USD budget cap."""


class ProjectState:
    """Persistent SQLite state for a book workspace."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._conn() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS stage_status (
                    stage TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    started_at TEXT,
                    finished_at TEXT,
                    details_json TEXT
                );

                CREATE TABLE IF NOT EXISTS item_checkpoints (
                    stage TEXT NOT NULL,
                    item_key TEXT NOT NULL,
                    status TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    meta_json TEXT,
                    PRIMARY KEY (stage, item_key)
                );

                CREATE TABLE IF NOT EXISTS cost_ledger (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    stage TEXT NOT NULL,
                    item_key TEXT NOT NULL,
                    tier TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    model TEXT NOT NULL,
                    prompt_tokens INTEGER NOT NULL DEFAULT 0,
                    completion_tokens INTEGER NOT NULL DEFAULT 0,
                    cached_tokens INTEGER NOT NULL DEFAULT 0,
                    cost_usd REAL NOT NULL DEFAULT 0.0,
                    notes TEXT
                );

                CREATE TABLE IF NOT EXISTS review_flags (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    stage TEXT NOT NULL,
                    item_key TEXT NOT NULL,
                    page_number INTEGER,
                    severity TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    snippet TEXT
                );
                """
            )

    # ------------------------------------------------------------------
    # Stage status
    # ------------------------------------------------------------------

    def mark_stage_started(self, stage: str, details: dict[str, Any] | None = None) -> None:
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO stage_status (stage, status, started_at, finished_at, details_json)
                VALUES (?, 'running', ?, NULL, ?)
                ON CONFLICT(stage) DO UPDATE SET
                    status='running',
                    started_at=excluded.started_at,
                    finished_at=NULL,
                    details_json=excluded.details_json
                """,
                (stage, _utc_now(), json.dumps(details or {})),
            )

    def mark_stage_completed(self, stage: str, details: dict[str, Any] | None = None) -> None:
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO stage_status (stage, status, started_at, finished_at, details_json)
                VALUES (?, 'completed', ?, ?, ?)
                ON CONFLICT(stage) DO UPDATE SET
                    status='completed',
                    finished_at=excluded.finished_at,
                    details_json=excluded.details_json
                """,
                (stage, _utc_now(), _utc_now(), json.dumps(details or {})),
            )

    def mark_stage_failed(self, stage: str, error: str) -> None:
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO stage_status (stage, status, started_at, finished_at, details_json)
                VALUES (?, 'failed', ?, ?, ?)
                ON CONFLICT(stage) DO UPDATE SET
                    status='failed',
                    finished_at=excluded.finished_at,
                    details_json=excluded.details_json
                """,
                (stage, _utc_now(), _utc_now(), json.dumps({"error": error})),
            )

    def get_all_stages(self) -> dict[str, dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute("SELECT * FROM stage_status").fetchall()
        result: dict[str, dict[str, Any]] = {}
        for r in rows:
            result[r["stage"]] = {
                "status": r["status"],
                "started_at": r["started_at"],
                "finished_at": r["finished_at"],
                "details": json.loads(r["details_json"] or "{}"),
            }
        return result

    # ------------------------------------------------------------------
    # Item checkpoints (per page / per chunk / per figure)
    # ------------------------------------------------------------------

    def set_checkpoint(
        self, stage: str, item_key: str, status: str = "completed", meta: dict[str, Any] | None = None
    ) -> None:
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO item_checkpoints (stage, item_key, status, updated_at, meta_json)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(stage, item_key) DO UPDATE SET
                    status=excluded.status,
                    updated_at=excluded.updated_at,
                    meta_json=excluded.meta_json
                """,
                (stage, item_key, status, _utc_now(), json.dumps(meta or {})),
            )

    def get_checkpoint(self, stage: str, item_key: str) -> dict[str, Any] | None:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT status, meta_json FROM item_checkpoints WHERE stage=? AND item_key=?",
                (stage, item_key),
            ).fetchone()
        if row is None:
            return None
        return {"status": row["status"], "meta": json.loads(row["meta_json"] or "{}")}

    def is_item_completed(self, stage: str, item_key: str) -> bool:
        checkpoint = self.get_checkpoint(stage, item_key)
        return bool(checkpoint and checkpoint["status"] == "completed")

    def count_checkpoints(self, stage: str) -> dict[str, int]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT status, COUNT(*) as cnt FROM item_checkpoints WHERE stage=? GROUP BY status",
                (stage,),
            ).fetchall()
        return {r["status"]: int(r["cnt"]) for r in rows}

    def clear_stage_checkpoints(self, stage: str) -> None:
        with self._conn() as conn:
            conn.execute("DELETE FROM item_checkpoints WHERE stage=?", (stage,))

    # ------------------------------------------------------------------
    # Cost ledger & budget guard
    # ------------------------------------------------------------------

    def total_cloud_spend(self) -> float:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT COALESCE(SUM(cost_usd), 0.0) AS total FROM cost_ledger WHERE tier='cloud'"
            ).fetchone()
        return float(row["total"]) if row else 0.0

    def remaining_budget(self, max_budget_usd: float) -> float:
        return max(0.0, max_budget_usd - self.total_cloud_spend())

    def can_spend(self, estimated_cost_usd: float, max_budget_usd: float) -> bool:
        return (self.total_cloud_spend() + max(0.0, estimated_cost_usd)) <= max_budget_usd + 1e-9

    def record_usage(
        self,
        *,
        stage: str,
        item_key: str,
        tier: str,
        provider: str,
        model: str,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        cached_tokens: int = 0,
        cost_usd: float = 0.0,
        notes: str = "",
    ) -> None:
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO cost_ledger (
                    created_at, stage, item_key, tier, provider, model,
                    prompt_tokens, completion_tokens, cached_tokens, cost_usd, notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    _utc_now(),
                    stage,
                    item_key,
                    tier,
                    provider,
                    model,
                    prompt_tokens,
                    completion_tokens,
                    cached_tokens,
                    cost_usd,
                    notes,
                ),
            )

    def cost_summary(self) -> list[dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute(
                """
                SELECT stage, tier, model,
                       COUNT(*) as calls,
                       SUM(prompt_tokens) as prompt_tokens,
                       SUM(completion_tokens) as completion_tokens,
                       SUM(cached_tokens) as cached_tokens,
                       SUM(cost_usd) as cost_usd
                FROM cost_ledger
                GROUP BY stage, tier, model
                ORDER BY stage, tier, model
                """
            ).fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Review flags
    # ------------------------------------------------------------------

    def clear_review_flags(self, stage: str) -> None:
        with self._conn() as conn:
            conn.execute("DELETE FROM review_flags WHERE stage=?", (stage,))

    def add_review_flag(
        self,
        *,
        stage: str,
        item_key: str,
        reason: str,
        severity: str = "medium",
        page_number: int | None = None,
        snippet: str = "",
    ) -> None:
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO review_flags (created_at, stage, item_key, page_number, severity, reason, snippet)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (_utc_now(), stage, item_key, page_number, severity, reason, snippet[:300]),
            )

    def list_review_flags(self) -> list[dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute(
                """
                SELECT stage, item_key, page_number, severity, reason, snippet
                FROM review_flags
                ORDER BY COALESCE(page_number, 999999), stage, id
                """
            ).fetchall()
        return [dict(r) for r in rows]

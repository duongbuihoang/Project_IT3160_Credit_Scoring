"""SQLite persistence layer for credit scoring audit history and REVIEW queue."""

from contextlib import closing
from datetime import datetime
import json
from pathlib import Path
import sqlite3
from typing import Optional


def init_db(db_path: Path) -> None:
    """Initialize SQLite schema and apply lightweight column migrations if needed."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS scoring_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                model_name TEXT NOT NULL,
                age INTEGER NOT NULL,
                monthly_income REAL,
                debt_ratio REAL NOT NULL,
                revolving_utilization REAL NOT NULL,
                total_past_due INTEGER NOT NULL,
                probability_of_default REAL NOT NULL,
                decision TEXT NOT NULL,
                top_reasons TEXT NOT NULL,
                review_status TEXT NOT NULL DEFAULT 'AUTO_DECIDED',
                reviewed_by TEXT,
                review_note TEXT,
                reviewed_at TEXT
            )
            """
        )
        existing_cols = {
            row[1] for row in conn.execute("PRAGMA table_info(scoring_history)").fetchall()
        }
        migrations = [
            ("review_status", "TEXT NOT NULL DEFAULT 'AUTO_DECIDED'"),
            ("reviewed_by", "TEXT"),
            ("review_note", "TEXT"),
            ("reviewed_at", "TEXT"),
        ]
        for col_name, col_def in migrations:
            if col_name not in existing_cols:
                conn.execute(f"ALTER TABLE scoring_history ADD COLUMN {col_name} {col_def}")
        conn.commit()


def _row_to_dict(r: sqlite3.Row) -> dict:
    return {
        "id": r["id"],
        "createdAt": r["created_at"],
        "modelName": r["model_name"],
        "age": r["age"],
        "monthlyIncome": r["monthly_income"],
        "debtRatio": r["debt_ratio"],
        "revolvingUtilization": r["revolving_utilization"],
        "totalPastDue": r["total_past_due"],
        "probabilityOfDefault": r["probability_of_default"],
        "decision": r["decision"],
        "topReasons": json.loads(r["top_reasons"]),
        "reviewStatus": r["review_status"],
        "reviewedBy": r["reviewed_by"],
        "reviewNote": r["review_note"],
        "reviewedAt": r["reviewed_at"],
    }


def insert_scoring_record(
    db_path: Path,
    *,
    model_name: str,
    age: int,
    monthly_income: Optional[float],
    debt_ratio: float,
    revolving_utilization: float,
    total_past_due: int,
    probability_of_default: float,
    decision: str,
    top_reasons: list[str],
    review_status: str,
) -> int:
    """Persist a newly scored credit application and return its row ID."""
    with closing(sqlite3.connect(db_path)) as conn:
        cur = conn.execute(
            """
            INSERT INTO scoring_history (
                created_at, model_name, age, monthly_income, debt_ratio,
                revolving_utilization, total_past_due, probability_of_default,
                decision, top_reasons, review_status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                model_name,
                age,
                monthly_income,
                debt_ratio,
                revolving_utilization,
                total_past_due,
                probability_of_default,
                decision,
                json.dumps(top_reasons, ensure_ascii=False),
                review_status,
            ),
        )
        record_id = int(cur.lastrowid)
        conn.commit()
    return record_id


def fetch_history(db_path: Path, limit: int = 20) -> list[dict]:
    """Return the most recent scoring records."""
    with closing(sqlite3.connect(db_path)) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT * FROM scoring_history ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [_row_to_dict(r) for r in rows]


def fetch_pending_reviews(db_path: Path) -> list[dict]:
    """Return all applications currently waiting in the PENDING_REVIEW queue."""
    with closing(sqlite3.connect(db_path)) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT * FROM scoring_history WHERE review_status = 'PENDING_REVIEW' ORDER BY id DESC"
        ).fetchall()
    return [_row_to_dict(r) for r in rows]


def update_review_decision(
    db_path: Path,
    *,
    record_id: int,
    action: str,
    reviewed_by: str,
    note: str,
) -> Optional[dict]:
    """Record a manual approval/rejection decision for an application; return None if not found."""
    reviewed_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with closing(sqlite3.connect(db_path)) as conn:
        conn.row_factory = sqlite3.Row
        existing = conn.execute(
            "SELECT id FROM scoring_history WHERE id = ?",
            (record_id,),
        ).fetchone()
        if existing is None:
            return None
        conn.execute(
            """
            UPDATE scoring_history
            SET review_status = ?, reviewed_by = ?, review_note = ?, reviewed_at = ?
            WHERE id = ?
            """,
            (action, reviewed_by.strip(), note.strip(), reviewed_at, record_id),
        )
        conn.commit()
        updated = conn.execute(
            "SELECT * FROM scoring_history WHERE id = ?",
            (record_id,),
        ).fetchone()
    return _row_to_dict(updated)


def delete_all_history(db_path: Path) -> None:
    """Clear all scoring history records."""
    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute("DELETE FROM scoring_history")
        conn.commit()

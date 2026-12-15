"""SQLite store for outbound call requests and Laravel callback payloads."""

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

IST = timezone(timedelta(hours=5, minutes=30))
DB_PATH = Path(__file__).parent / "logs" / "calls.db"


def _now() -> str:
    return datetime.now(IST).isoformat()


def _connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH), timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    return conn


def init_db() -> None:
    with _connect() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS call_records (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                call_uuid TEXT UNIQUE,
                ai_call_id INTEGER,
                run_id INTEGER,
                agent_id INTEGER,
                phone_number TEXT,
                state TEXT DEFAULT 'initiated',
                plivo_hangup_status TEXT,
                request_payload TEXT,
                form_url TEXT,
                form_payload TEXT,
                form_delivered INTEGER DEFAULT 0,
                form_http_status INTEGER,
                status_payload TEXT,
                status_delivered INTEGER DEFAULT 0,
                status_http_status INTEGER,
                artifacts_payload TEXT,
                artifacts_delivered INTEGER DEFAULT 0,
                artifacts_http_status INTEGER,
                last_error TEXT,
                created_at TEXT,
                updated_at TEXT
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_ai_call_id ON call_records(ai_call_id)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_run_id ON call_records(run_id)")


def _dumps(data) -> str | None:
    return json.dumps(data, ensure_ascii=False) if data is not None else None


def _loads(raw: str | None):
    if not raw:
        return None
    try:
        return json.loads(raw)
    except Exception:
        return raw


def _where_clause(call_uuid=None, ai_call_id=None, run_id=None):
    if call_uuid:
        return "call_uuid = ?", (str(call_uuid),)
    if ai_call_id:
        return "ai_call_id = ?", (int(ai_call_id),)
    if run_id:
        return "run_id = ?", (int(run_id),)
    return None, ()


def record_call_start(
    call_uuid: str,
    request_payload: dict,
    ai_call_id=None,
    run_id=None,
    agent_id=None,
    phone_number: str | None = None,
) -> None:
    now = _now()
    with _connect() as conn:
        conn.execute(
            """
            INSERT INTO call_records (
                call_uuid, ai_call_id, run_id, agent_id, phone_number,
                state, request_payload, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, 'initiated', ?, ?, ?)
            ON CONFLICT(call_uuid) DO UPDATE SET
                ai_call_id = COALESCE(excluded.ai_call_id, call_records.ai_call_id),
                run_id = COALESCE(excluded.run_id, call_records.run_id),
                agent_id = COALESCE(excluded.agent_id, call_records.agent_id),
                phone_number = COALESCE(excluded.phone_number, call_records.phone_number),
                request_payload = COALESCE(excluded.request_payload, call_records.request_payload),
                updated_at = excluded.updated_at
            """,
            (
                str(call_uuid),
                ai_call_id,
                run_id,
                agent_id,
                phone_number,
                _dumps(request_payload),
                now,
                now,
            ),
        )


def save_callback_result(
    kind: str,
    payload: dict,
    delivered: bool,
    http_status: int | None = None,
    error: str | None = None,
    call_uuid=None,
    ai_call_id=None,
    run_id=None,
    extra_url: str | None = None,
    state: str | None = None,
) -> None:
    """Save outgoing Laravel payload and delivery result for kind in ('form', 'status', 'artifacts')."""
    if kind not in ("form", "status", "artifacts"):
        raise ValueError(f"Unsupported callback kind: {kind}")

    where, params = _where_clause(call_uuid=call_uuid, ai_call_id=ai_call_id, run_id=run_id)
    if not where:
        return

    sets = [
        f"{kind}_payload = ?",
        f"{kind}_delivered = ?",
        f"{kind}_http_status = ?",
        "updated_at = ?",
    ]
    vals = [_dumps(payload), 1 if delivered else 0, http_status, _now()]

    if kind == "form" and extra_url:
        sets.append("form_url = ?")
        vals.append(extra_url)
    if state:
        sets.append("state = ?")
        vals.append(state)
    if error:
        sets.append("last_error = ?")
        vals.append(str(error)[:500])

    with _connect() as conn:
        cur = conn.execute(f"UPDATE call_records SET {', '.join(sets)} WHERE {where}", (*vals, *params))
        if cur.rowcount == 0 and call_uuid:
            record_call_start(
                str(call_uuid),
                {},
                ai_call_id=ai_call_id,
                run_id=run_id,
            )
            conn.execute(
                f"UPDATE call_records SET {', '.join(sets)} WHERE call_uuid = ?",
                (*vals, str(call_uuid)),
            )


def save_plivo_hangup(status: str, run_id=None, call_uuid=None) -> None:
    where, params = _where_clause(call_uuid=call_uuid, run_id=run_id)
    if not where:
        return
    with _connect() as conn:
        conn.execute(
            f"UPDATE call_records SET plivo_hangup_status = ?, updated_at = ? WHERE {where}",
            (status, _now(), *params),
        )


def mark_delivered(kind: str, call_uuid=None, ai_call_id=None, run_id=None) -> bool:
    if kind not in ("form", "status", "artifacts"):
        return False
    where, params = _where_clause(call_uuid=call_uuid, ai_call_id=ai_call_id, run_id=run_id)
    if not where:
        return False
    with _connect() as conn:
        cur = conn.execute(
            f"UPDATE call_records SET {kind}_delivered = 1, updated_at = ? WHERE {where}",
            (_now(), *params),
        )
        return cur.rowcount > 0


def _format_row(row: sqlite3.Row) -> dict:
    d = dict(row)
    for col in ("request_payload", "form_payload", "status_payload", "artifacts_payload"):
        d[col] = _loads(d.get(col))
    return d


def get_call_record(call_uuid=None, ai_call_id=None, run_id=None) -> dict | None:
    where, params = _where_clause(call_uuid=call_uuid, ai_call_id=ai_call_id, run_id=run_id)
    if not where:
        return None
    with _connect() as conn:
        row = conn.execute(
            f"SELECT * FROM call_records WHERE {where} ORDER BY id DESC LIMIT 1",
            params,
        ).fetchone()
    return _format_row(row) if row else None


def get_undelivered_calls(limit: int = 50) -> list[dict]:
    """Return calls where any generated Laravel payload has not been delivered yet."""
    with _connect() as conn:
        rows = conn.execute(
            """
            SELECT * FROM call_records
            WHERE (form_payload IS NOT NULL AND form_delivered = 0)
               OR (status_payload IS NOT NULL AND status_delivered = 0)
               OR (artifacts_payload IS NOT NULL AND artifacts_delivered = 0)
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return [_format_row(r) for r in rows]


init_db()
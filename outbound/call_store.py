"""call_store.py - har call ka SQLite record (request, events, Laravel deliveries, result).

Kyun: agar Laravel ka webhook/callback kisi wajah se na chale (network, 5xx, Laravel down), toh
Laravel baad me Python se pooch sakta hai ki call me kya hua (server.py ke /api/calls endpoints).

Tables:
  calls       - ek attempt = ek row: /start ka request, Plivo ids, status, outcome, transcript, form data
  deliveries  - Laravel ko bheji har cheez (call-status, form submit, artifacts, config fetch):
                payload (request) + Laravel ka response + ok/fail. ok=0 wale = jo pahunchi hi nahi.
  events      - call ka har event (STT, LLM, tool, TTS, errors, Plivo events...) - logs/events jaisa hi

Store kabhi call ko girata nahi: har method errors ko log karke chup-chaap aage badh jaata hai.

.env: CALL_DB_PATH (default logs/calls.db), CALL_DB_RETENTION_DAYS (default 90, 0 = kabhi delete nahi)
Docker/production me CALL_DB_PATH kisi persistent volume par rakho, warna container ke saath DB jayegi.
"""

from __future__ import annotations

import functools
import json
import os
import sqlite3
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlparse

from loguru import logger

IST = timezone(timedelta(hours=5, minutes=30))

# In statuses me call khatam maani jaati hai (bot ya Plivo ne final bol diya)
TERMINAL_STATUSES = {"completed", "failed", "busy", "no-answer", "timeout", "cancel", "rejected", "start_failed"}
# Laravel ke wo endpoints jahan har kind ka payload jaata hai (Laravel khud ke host par replay karta hai)
REPLAY_ORDER = ("form_submit", "artifacts", "call_status")
CALL_STATUS_PATH = "/api/autocrm/webhooks/call-status"

SCHEMA = """
CREATE TABLE IF NOT EXISTS calls (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    attempt_id TEXT NOT NULL UNIQUE,      -- hamari apni id (har /start par nayi); logs/transcripts ka naam bhi yahi
    run_id TEXT,                          -- Laravel ki run id (isse Laravel poochta hai)
    agent_id TEXT,
    ai_call_id TEXT,
    plivo_request_uuid TEXT,
    plivo_call_uuid TEXT,
    phone TEXT,
    phone_masked TEXT,
    user_name TEXT,
    status TEXT NOT NULL DEFAULT 'initiated',  -- initiated|start_failed|answered|in_progress|completed|busy|no-answer|failed|...
    result_status TEXT,                   -- jo Laravel ko jaana tha: answer|not_answer|callback_later|failed
    submitted INTEGER NOT NULL DEFAULT 0, -- form Laravel tak pahunch gaya?
    form_data_json TEXT,                  -- form me jo bheja gaya
    callback_at TEXT,
    end_reason TEXT,
    hangup_status TEXT,
    hangup_cause TEXT,
    duration_seconds INTEGER,
    request_json TEXT,                    -- /start ka poora request body
    transcript_json TEXT,
    transcript_text TEXT,
    summary_json TEXT,                    -- latency, errors, event counts
    recording_path TEXT,
    created_at TEXT NOT NULL,
    answered_at TEXT,
    started_at TEXT,
    ended_at TEXT,
    updated_at TEXT NOT NULL,
    laravel_synced INTEGER NOT NULL DEFAULT 0,  -- Laravel ne /ack kar diya?
    laravel_synced_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_calls_run ON calls(run_id);
CREATE INDEX IF NOT EXISTS idx_calls_status ON calls(status);
CREATE INDEX IF NOT EXISTS idx_calls_synced ON calls(laravel_synced);

CREATE TABLE IF NOT EXISTS deliveries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    attempt_id TEXT,
    run_id TEXT,
    kind TEXT NOT NULL,                   -- call_status|form_submit|artifacts|config_fetch
    url TEXT,
    request_json TEXT,                    -- jo bheja (ya bhejna tha)
    response_status INTEGER,
    response_body TEXT,
    ok INTEGER NOT NULL DEFAULT 0,
    error TEXT,
    duration_ms INTEGER,
    created_at TEXT NOT NULL,
    replayed_ok INTEGER NOT NULL DEFAULT 0,   -- Laravel ke cron ne ye cheez baad me khud replay kar di
    replayed_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_deliv_run ON deliveries(run_id);
CREATE INDEX IF NOT EXISTS idx_deliv_attempt ON deliveries(attempt_id);
CREATE INDEX IF NOT EXISTS idx_deliv_ok ON deliveries(ok);

CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    attempt_id TEXT,
    run_id TEXT,
    source TEXT NOT NULL,                 -- bot|server|plivo|laravel
    event TEXT NOT NULL,
    t REAL,                               -- call shuru hone se seconds
    ts TEXT NOT NULL,
    data_json TEXT
);
CREATE INDEX IF NOT EXISTS idx_events_attempt ON events(attempt_id);
CREATE INDEX IF NOT EXISTS idx_events_run ON events(run_id);
"""

CALL_COLUMNS = {
    "agent_id", "ai_call_id", "plivo_request_uuid", "plivo_call_uuid", "phone",
    "phone_masked", "user_name", "status", "result_status", "submitted", "form_data_json",
    "callback_at", "end_reason", "hangup_status", "hangup_cause", "duration_seconds",
    "request_json", "transcript_json", "transcript_text", "summary_json", "recording_path",
    "answered_at", "started_at", "ended_at", "laravel_synced", "laravel_synced_at",
}
JSON_FIELDS = {"request_json", "form_data_json", "transcript_json", "summary_json"}


def now_iso() -> str:
    return datetime.now(IST).isoformat(timespec="milliseconds")


def _dumps(value) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, default=str)


def _loads(value):
    if value is None:
        return None
    try:
        return json.loads(value)
    except Exception:
        return value


def _safe(default=None):
    """Store ki koi bhi galti call ko nahi girayegi."""

    def decorator(fn):
        @functools.wraps(fn)
        def wrapper(self, *args, **kwargs):
            try:
                return fn(self, *args, **kwargs)
            except Exception as e:
                logger.error(f"call_store.{fn.__name__} failed: {e}")
                return default

        return wrapper

    return decorator


class CallStore:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.path, timeout=10, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.execute("PRAGMA busy_timeout=10000")
            self._conn.executescript(SCHEMA)
            # purani DB (jisme replayed_ok nahi tha) ko upgrade karo
            cols = {r["name"] for r in self._conn.execute("PRAGMA table_info(deliveries)")}
            for col, ddl in (("replayed_ok", "INTEGER NOT NULL DEFAULT 0"), ("replayed_at", "TEXT")):
                if col not in cols:
                    self._conn.execute(f"ALTER TABLE deliveries ADD COLUMN {col} {ddl}")
            self._conn.commit()
        logger.info(f"call store ready: {self.path}")

    # ------------------------------------------------------------------ helpers
    def _run(self, sql: str, params: tuple = ()) -> sqlite3.Cursor:
        with self._lock:
            cur = self._conn.execute(sql, params)
            self._conn.commit()
            return cur

    def _query(self, sql: str, params: tuple = ()) -> list[sqlite3.Row]:
        with self._lock:
            return self._conn.execute(sql, params).fetchall()

    def _resolve_attempt(self, attempt_id: str | None, run_id) -> str | None:
        if attempt_id:
            return str(attempt_id)
        if run_id is None:
            return None
        rows = self._query(
            "SELECT attempt_id FROM calls WHERE run_id=? ORDER BY id DESC LIMIT 1", (str(run_id),)
        )
        return rows[0]["attempt_id"] if rows else None

    # ------------------------------------------------------------------ calls
    @_safe()
    def create_call(self, attempt_id: str, request: dict | None = None, **fields) -> None:
        """Nayi row (agar pehle se hai toh kuch nahi karta). request = /start ka body."""
        now = now_iso()
        self._run(
            "INSERT OR IGNORE INTO calls (attempt_id, run_id, status, created_at, updated_at, request_json) "
            "VALUES (?, ?, 'initiated', ?, ?, ?)",
            (
                str(attempt_id),
                str(fields.get("run_id")) if fields.get("run_id") is not None else None,
                now,
                now,
                _dumps(request),
            ),
        )
        if fields:
            self.update_call(attempt_id=attempt_id, **fields)

    @_safe()
    def update_call(self, attempt_id: str | None = None, run_id=None, **fields) -> bool:
        attempt = self._resolve_attempt(attempt_id, run_id)
        if not attempt:
            logger.warning(f"update_call: attempt nahi mila (attempt_id={attempt_id}, run_id={run_id})")
            return False
        sets, params = [], []
        for key, value in fields.items():
            if key not in CALL_COLUMNS:
                continue
            if key in JSON_FIELDS:
                value = _dumps(value)
            elif isinstance(value, bool):
                value = int(value)
            elif isinstance(value, (dict, list)):
                value = _dumps(value)
            sets.append(f"{key}=?")
            params.append(value)
        if not sets:
            return False
        sets.append("updated_at=?")
        params += [now_iso(), attempt]
        cur = self._run(f"UPDATE calls SET {', '.join(sets)} WHERE attempt_id=?", tuple(params))
        return cur.rowcount > 0

    # ------------------------------------------------------------------ deliveries
    @_safe()
    def record_delivery(
        self,
        kind: str,
        *,
        run_id=None,
        attempt_id: str | None = None,
        url: str | None = None,
        request=None,
        response_status: int | None = None,
        response_body: str | None = None,
        ok: bool = False,
        error: str | None = None,
        duration_ms: int | None = None,
    ) -> int | None:
        attempt = self._resolve_attempt(attempt_id, run_id)
        if run_id is None and attempt:
            rows = self._query("SELECT run_id FROM calls WHERE attempt_id=?", (attempt,))
            run_id = rows[0]["run_id"] if rows else None
        cur = self._run(
            "INSERT INTO deliveries (attempt_id, run_id, kind, url, request_json, response_status, "
            "response_body, ok, error, duration_ms, created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (
                attempt,
                str(run_id) if run_id is not None else None,
                kind,
                url,
                _dumps(request),
                response_status,
                (response_body or "")[:4000] or None,
                int(bool(ok)),
                (error or "")[:1000] or None,
                duration_ms,
                now_iso(),
            ),
        )
        return cur.lastrowid

    # ------------------------------------------------------------------ events
    @_safe()
    def add_event(
        self, source: str, event: str, *, attempt_id=None, run_id=None, t=None, ts=None, data=None
    ) -> None:
        self._run(
            "INSERT INTO events (attempt_id, run_id, source, event, t, ts, data_json) VALUES (?,?,?,?,?,?,?)",
            (
                str(attempt_id) if attempt_id else None,
                str(run_id) if run_id is not None else None,
                source,
                event,
                t,
                ts or now_iso(),
                _dumps(data),
            ),
        )

    # ------------------------------------------------------------------ reads (Laravel API)
    def _call_row(self, row: sqlite3.Row, detail: bool) -> dict:
        d = dict(row)
        for key in JSON_FIELDS:
            d[key[:-5]] = _loads(d.pop(key))  # request_json -> request ...
        d["submitted"] = bool(d["submitted"])
        d["laravel_synced"] = bool(d["laravel_synced"])
        if not detail:
            d.pop("transcript", None)
            d.pop("transcript_text", None)
            d.pop("request", None)
        return d

    def _delivery_rows(self, where: str, params: tuple) -> list[dict]:
        out = []
        for r in self._query(f"SELECT * FROM deliveries WHERE {where} ORDER BY id", params):
            d = dict(r)
            d["request"] = _loads(d.pop("request_json"))
            d["ok"] = bool(d["ok"])
            d["replayed"] = bool(d.pop("replayed_ok", 0))
            out.append(d)
        return out

    def _pending_replays(self, call: dict, deliveries: list[dict]) -> list[dict]:
        """Jo cheezein Laravel tak nahi pahunchi, Laravel ke cron ko replay karne ke liye taiyaar.

        Har kind ke liye: agar koi attempt ok/replayed nahi hui aur fail hui hai, toh aakhri fail
        hui payload. Agar call khatam hai par call_status ka koi record hi nahi (bot beech me gir
        gaya), toh result_status se payload khud banate hain (synthesized=True)."""
        out = []
        for kind in REPLAY_ORDER:
            rows = [d for d in deliveries if d["kind"] == kind]
            if any(d["ok"] or d["replayed"] for d in rows):
                continue
            failed = [d for d in rows if not d["ok"]]
            if failed:
                last = failed[-1]
                path = urlparse(last["url"]).path if last.get("url") else None
                if not path and kind == "call_status":
                    path = CALL_STATUS_PATH
                out.append({"kind": kind, "delivery_id": last["id"], "path": path,
                            "payload": last["request"], "synthesized": False})

        has_status = any(d["kind"] == "call_status" and (d["ok"] or d["replayed"]) for d in deliveries)
        has_pending_status = any(p["kind"] == "call_status" for p in out)
        has_pending_form = any(p["kind"] == "form_submit" for p in out)   # form replay hi outcome le jaayega
        if (
            call["status"] in TERMINAL_STATUSES
            and call["status"] != "start_failed"   # /start ka error Laravel ko seedha mil chuka hota hai
            and call.get("result_status")
            and not call["submitted"]
            and not has_status
            and not has_pending_status
            and not has_pending_form
            and call.get("run_id")
        ):
            run = call["run_id"]
            payload = {"run_id": int(run) if str(run).isdigit() else run, "status": call["result_status"]}
            if call.get("callback_at"):
                payload["callback_at"] = call["callback_at"]
            out.append({"kind": "call_status", "delivery_id": None, "path": CALL_STATUS_PATH,
                        "payload": payload, "synthesized": True})
        return out

    @_safe()
    def get_call(self, *, run_id=None, attempt_id=None, include_events: bool = False) -> dict | None:
        """run_id do toh us run ki latest attempt + baaki attempts ki list; attempt_id do toh wahi."""
        if attempt_id:
            rows = self._query("SELECT * FROM calls WHERE attempt_id=?", (str(attempt_id),))
        else:
            rows = self._query("SELECT * FROM calls WHERE run_id=? ORDER BY id DESC", (str(run_id),))
        if not rows:
            return None
        latest = self._call_row(rows[0], detail=True)
        latest["deliveries"] = self._delivery_rows("attempt_id=?", (latest["attempt_id"],))
        latest["terminal"] = latest["status"] in TERMINAL_STATUSES
        latest["pending_replays"] = self._pending_replays(latest, latest["deliveries"])
        pending_kinds = {p["kind"] for p in latest["pending_replays"]}
        latest["undelivered"] = [
            d for d in latest["deliveries"] if not d["ok"] and not d["replayed"] and d["kind"] in pending_kinds
        ]
        latest["other_attempts"] = [
            {"attempt_id": r["attempt_id"], "status": r["status"], "created_at": r["created_at"]}
            for r in rows[1:]
        ]
        if include_events:
            latest["events"] = self.get_events(attempt_id=latest["attempt_id"])
        return latest

    @_safe(default=[])
    def get_events(self, *, attempt_id=None, run_id=None, limit: int = 5000) -> list[dict]:
        if attempt_id:
            rows = self._query("SELECT * FROM events WHERE attempt_id=? ORDER BY id LIMIT ?", (str(attempt_id), limit))
        else:
            rows = self._query("SELECT * FROM events WHERE run_id=? ORDER BY id LIMIT ?", (str(run_id), limit))
        out = []
        for r in rows:
            d = dict(r)
            d["data"] = _loads(d.pop("data_json"))
            out.append(d)
        return out

    @_safe(default=[])
    def list_calls(
        self,
        *,
        status: str | None = None,
        synced: bool | None = None,
        since: str | None = None,
        has_undelivered: bool | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[dict]:
        where, params = [], []
        if status:
            where.append("status=?")
            params.append(status)
        if synced is not None:
            where.append("laravel_synced=?")
            params.append(int(synced))
        if since:
            where.append("created_at>=?")
            params.append(since)
        if has_undelivered:
            # koi kind jo fail hui ho aur baad me kisi attempt/replay se ok na hui ho
            where.append(
                "EXISTS (SELECT 1 FROM deliveries d WHERE d.attempt_id=calls.attempt_id AND d.ok=0 "
                "AND d.kind!='config_fetch' AND NOT EXISTS (SELECT 1 FROM deliveries g "
                "WHERE g.attempt_id=d.attempt_id AND g.kind=d.kind AND (g.ok=1 OR g.replayed_ok=1)))"
            )
        sql = "SELECT * FROM calls" + (" WHERE " + " AND ".join(where) if where else "")
        sql += " ORDER BY id DESC LIMIT ? OFFSET ?"
        params += [min(max(limit, 1), 500), max(offset, 0)]
        return [self._call_row(r, detail=False) for r in self._query(sql, tuple(params))]

    @_safe(default=0)
    def mark_synced(self, run_id) -> int:
        cur = self._run(
            "UPDATE calls SET laravel_synced=1, laravel_synced_at=?, updated_at=? WHERE run_id=?",
            (now_iso(), now_iso(), str(run_id)),
        )
        return cur.rowcount

    @_safe()
    def mark_replayed(self, run_id, kind: str) -> dict | None:
        """Laravel ke cron ne `kind` ko khud replay kar diya: fail wali rows ko replayed mark karo.
        Sab kuch pahunch gaya ho toh call ko synced bhi kar do."""
        attempt = self._resolve_attempt(None, run_id)
        if not attempt:
            return None
        now = now_iso()
        self._run(
            "UPDATE deliveries SET replayed_ok=1, replayed_at=? WHERE attempt_id=? AND kind=? AND ok=0",
            (now, attempt, kind),
        )
        if kind == "form_submit":
            # form ab Laravel me hai: call ka outcome set ho gaya, status ke liye alag payload ki zarurat nahi
            rows = self._query(
                "SELECT request_json FROM deliveries WHERE attempt_id=? AND kind='form_submit' AND ok=0 ORDER BY id DESC LIMIT 1",
                (attempt,),
            )
            payload = _loads(rows[0]["request_json"]) if rows else None
            self.update_call(
                attempt_id=attempt, submitted=True, form_data_json=(payload or {}).get("data") if isinstance(payload, dict) else None
            )
        self.record_delivery(
            kind, run_id=run_id, attempt_id=attempt, ok=True, error="replayed by Laravel sync (autocrm:sync-calls)"
        )
        call = self.get_call(attempt_id=attempt)
        done = not call["pending_replays"]
        if done and call["terminal"]:
            self.mark_synced(run_id)
        return {"attempt_id": attempt, "kind": kind, "remaining": [p["kind"] for p in call["pending_replays"]], "synced": done and call["terminal"]}

    @_safe(default=0)
    def purge_older_than(self, days: int) -> int:
        if days <= 0:
            return 0
        cutoff = (datetime.now(IST) - timedelta(days=days)).isoformat(timespec="milliseconds")
        old = [r["attempt_id"] for r in self._query("SELECT attempt_id FROM calls WHERE created_at<?", (cutoff,))]
        for attempt in old:
            self._run("DELETE FROM events WHERE attempt_id=?", (attempt,))
            self._run("DELETE FROM deliveries WHERE attempt_id=?", (attempt,))
            self._run("DELETE FROM calls WHERE attempt_id=?", (attempt,))
        return len(old)


_store: CallStore | None = None
_store_lock = threading.Lock()


def get_store() -> CallStore:
    """Process-wide ek hi store (server.py aur bot.py dono yahi use karte hain)."""
    global _store
    with _store_lock:
        if _store is None:
            default = Path(__file__).parent / "logs" / "calls.db"
            _store = CallStore(os.getenv("CALL_DB_PATH") or default)
            try:
                days = int(os.getenv("CALL_DB_RETENTION_DAYS", "90"))
                removed = _store.purge_older_than(days)
                if removed:
                    logger.info(f"call store: {removed} purane calls purge kiye (>{days} din)")
            except Exception as e:
                logger.warning(f"call store purge failed: {e}")
        return _store
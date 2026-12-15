"""agent_config.py

Laravel (AutoCRM) integration helpers:
  - Fetch rendered agent config
  - Build dynamic LLM tools (call_action, schedule_callback, submit_form)
  - Submit form data and call artifacts with Bearer token auth
  - Post call status webhooks with retries and SQLite persistence
"""

import asyncio
import json
import os
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
from loguru import logger
from pipecat.frames.frames import EndWorkerFrame, FunctionCallResultProperties, TTSSpeakFrame

try:
    from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
except ImportError:
    from pipecat.adapters.schemas.function_schema import FunctionSchema

from outbound.call_store import save_callback_result

MAX_SUBMIT_ATTEMPTS = 3
IST = timezone(timedelta(hours=5, minutes=30))
PENDING_DIR = Path(__file__).parent / "logs" / "pending_artifacts"


def _env(name: str, default: str = "") -> str:
    return os.getenv(name, default)


@dataclass
class CallState:
    run_id: int | None = None
    agent_id: int | None = None
    form: dict | None = None
    submitted: bool = False
    submit_attempts: int = 0
    callback_at: str | None = None
    ai_call_id: int | None = None
    status_reported: bool = False
    end_reason: str | None = None
    current_turn_spoke: bool = False


# ---------------------------------------------------------------------------
# Laravel API
# ---------------------------------------------------------------------------
async def fetch_agent_config(agent_id, variables: dict) -> dict:
    """Fetch rendered agent config (prompt, opening line, tools, form) from Laravel."""
    base = _env("LARAVEL_BASE_URL").rstrip("/")
    if not base:
        raise RuntimeError("LARAVEL_BASE_URL is not set in .env")

    url = f"{base}/api/autocrm/voice-agents/{agent_id}/config"
    headers = {
        "Authorization": f"Bearer {_env('AUTOCRM_AGENT_TOKEN')}",
        "Accept": "application/json",
    }
    async with httpx.AsyncClient(timeout=10) as client:
        resp = await client.post(url, json={"variables": variables}, headers=headers)

    if resp.status_code != 200:
        raise RuntimeError(f"Agent config fetch failed: HTTP {resp.status_code} {resp.text[:300]}")
    return resp.json()


async def post_call_status(
    run_id,
    status: str,
    callback_at: str | None = None,
    call_uuid: str | None = None,
    ai_call_id=None,
) -> bool:
    """Send call status to Laravel webhook with retries and SQLite fallback logging."""
    base = _env("LARAVEL_BASE_URL").rstrip("/")
    if not (base and run_id):
        logger.warning(f"call-status skipped: base={bool(base)} run_id={run_id} status={status}")
        return False

    payload = {"run_id": int(run_id), "status": status}
    if callback_at:
        payload["callback_at"] = callback_at

    headers = {
        "Authorization": f"Bearer {_env('AUTOCRM_AGENT_TOKEN')}",
        "Accept": "application/json",
    }
    url = f"{base}/api/autocrm/webhooks/call-status"

    delivered = False
    http_status = None
    last_error = None

    for attempt, delay in enumerate((1, 3, 0), start=1):
        try:
            async with httpx.AsyncClient(timeout=10) as client:
                resp = await client.post(url, json=payload, headers=headers)
            http_status = resp.status_code
            logger.info(
                f"call-status webhook attempt={attempt} run={run_id} status={status} "
                f"-> HTTP {resp.status_code} body={resp.text[:300]}"
            )
            if resp.status_code < 300:
                delivered = True
                last_error = None
                break
            last_error = f"HTTP {resp.status_code}: {resp.text[:250]}"
            if resp.status_code < 500 and resp.status_code not in (408, 429):
                break
        except Exception as e:
            last_error = str(e)
            logger.error(f"call-status webhook attempt={attempt} run={run_id} failed: {e}")
        if delay:
            await asyncio.sleep(delay)

    save_callback_result(
        kind="status",
        payload=payload,
        delivered=delivered,
        http_status=http_status,
        error=last_error,
        call_uuid=call_uuid,
        ai_call_id=ai_call_id,
        run_id=run_id,
        state="unanswered" if status in ("busy", "not_answer", "no-answer", "failed") else "completed",
    )
    return delivered


# ---------------------------------------------------------------------------
# Dynamic tools
# ---------------------------------------------------------------------------
_FORMAT_HINT = {
    "date": " Format: YYYY-MM-DD.",
    "time": " Format: HH:MM (24-hour).",
    "datetime": " Format: ISO 8601 with +05:30, like 2026-11-26T16:00:00+05:30.",
}


def field_to_property(field: dict) -> dict:
    """Convert one form field definition into an LLM tool parameter schema."""
    ftype = field.get("type", "text")
    desc = (field.get("description") or field.get("label") or field["name"]).strip()

    if ftype == "number":
        return {"type": "number", "description": desc}
    if ftype == "boolean":
        return {"type": "boolean", "description": desc}
    if ftype == "select":
        options = [o.strip() for o in str(field.get("options") or "").split(",") if o.strip()]
        return {"type": "string", "enum": options, "description": desc}
    return {"type": "string", "description": desc + _FORMAT_HINT.get(ftype, "")}


def build_form_schema(form: dict) -> FunctionSchema:
    fields = form.get("fields") or []
    return FunctionSchema(
        name="submit_form",
        description=(
            "Save the call details. Call it exactly once, silently. "
            "Never mention it to the caller. If it returns errors, fix them and call it again."
        ),
        properties={f["name"]: field_to_property(f) for f in fields},
        required=[f["name"] for f in fields if f.get("required") in (True, 1, "1", "true")],
    )


def build_tools(config: dict) -> list[FunctionSchema]:
    names = set(config.get("tools") or [])
    tools = [
        FunctionSchema(
            name="call_action",
            description="Hang up the call. Call it once, in the same turn as a short spoken goodbye.",
            properties={"end_call": {"type": "boolean", "description": "Set to true to hang up the call."}},
            required=["end_call"],
        )
    ]
    if "schedule_callback" in names:
        tools.append(
            FunctionSchema(
                name="schedule_callback",
                description="Save the time the caller asked to be called back. Today or tomorrow only.",
                properties={
                    "callback_time": {
                        "type": "string",
                        "description": "ISO 8601 with +05:30, like 2026-11-26T16:00:00+05:30.",
                    }
                },
                required=["callback_time"],
            )
        )
    if config.get("form"):
        tools.append(build_form_schema(config["form"]))
    return tools


def clean_form_data(arguments: dict, form: dict) -> dict:
    """Drop None and blank strings (keep False and 0). Only allow declared form fields."""
    allowed = {f["name"] for f in (form.get("fields") or [])}
    out = {}
    for key, value in (arguments or {}).items():
        if key not in allowed or value is None:
            continue
        if isinstance(value, str) and not value.strip():
            continue
        out[key] = value
    return out


# ---------------------------------------------------------------------------
# Tool handlers
# ---------------------------------------------------------------------------
def make_submit_handler(state: CallState, call_id: str):
    async def submit_form(params):
        form = state.form or {}
        state.submit_attempts += 1
        payload = {
            "run_id": state.run_id,
            "agent_id": state.agent_id,
            "call_uuid": call_id,
            "ai_call_id": state.ai_call_id,
            "data": clean_form_data(params.arguments, form),
        }

        result = {"ok": False, "error": "unknown"}
        http_status = None
        last_error = None
        headers = {
            "Authorization": f"Bearer {_env('AUTOCRM_AGENT_TOKEN')}",
            "Accept": "application/json",
        }

        try:
            async with httpx.AsyncClient(timeout=15) as client:
                resp = await client.post(form["submit_url"], json=payload, headers=headers)
            http_status = resp.status_code
            logger.info(
                f"submit_form attempt={state.submit_attempts} run={state.run_id} "
                f"data={payload['data']} -> HTTP {resp.status_code} body={resp.text[:300]}"
            )
            if resp.status_code < 300:
                state.submitted = True
                result = {"ok": True}
            elif resp.status_code == 422:
                try:
                    result = {"ok": False, "errors": resp.json().get("errors")}
                except Exception:
                    result = {"ok": False, "error": "validation failed"}
                last_error = str(result)
            else:
                result = {"ok": False, "error": f"HTTP {resp.status_code}"}
                last_error = f"HTTP {resp.status_code}: {resp.text[:250]}"
        except Exception as e:
            last_error = str(e)
            logger.error(f"submit_form network error: {e}")
            result = {"ok": False, "error": "network error"}

        save_callback_result(
            kind="form",
            payload=payload,
            delivered=state.submitted,
            http_status=http_status,
            error=last_error,
            call_uuid=call_id,
            ai_call_id=state.ai_call_id,
            run_id=state.run_id,
            extra_url=form.get("submit_url"),
        )

        # Avoid extra LLM turn on success; allow retry on failure up to MAX_SUBMIT_ATTEMPTS
        run_llm = (not state.submitted) and state.submit_attempts < MAX_SUBMIT_ATTEMPTS
        await params.result_callback(result, properties=FunctionCallResultProperties(run_llm=run_llm))

    return submit_form


def make_callback_handler(state: CallState):
    async def schedule_callback(params):
        state.callback_at = (params.arguments or {}).get("callback_time")
        logger.info(f"schedule_callback run={state.run_id} callback_at={state.callback_at}")
        await params.result_callback({"status": "saved"})

    return schedule_callback


def make_end_handler(state: CallState, write_log=lambda line: None):
    async def call_action(params):
        args = params.arguments or {}
        logger.info(f"TOOL call_action invoked | run={state.run_id} args={args}")

        if not args.get("end_call"):
            await params.result_callback(
                {"status": "ignored"},
                properties=FunctionCallResultProperties(run_llm=False),
            )
            return

        # Block hangup if an attached form has not been submitted yet
        blocked = state.form and not state.submitted and state.submit_attempts < MAX_SUBMIT_ATTEMPTS
        if blocked:
            logger.warning("call_action blocked: submit_form pending")
            await params.result_callback(
                {"status": "blocked", "error": "Call submit_form first, then end the call."}
            )
            return

        state.end_reason = "bot_call_action"
        logger.info("call_action: end_call requested, hanging up after goodbye")
        write_log("[BOT] call_action end_call")
        await params.result_callback(
            {"status": "ending_call"},
            properties=FunctionCallResultProperties(run_llm=False),
        )

        # Speak a brief fallback goodbye only if the LLM did not speak in this turn
        if not state.current_turn_spoke:
            goodbye = TTSSpeakFrame("Thank you for your time, take care. Goodbye.")
            goodbye.interruptible = False
            await params.llm.push_frame(goodbye)

        await params.llm.push_frame(EndWorkerFrame(reason="call_action end_call"))

    return call_action


# ---------------------------------------------------------------------------
# End-of-call fallback status reporting
# ---------------------------------------------------------------------------
def fallback_status(state: CallState, user_spoke: bool) -> str:
    if state.callback_at:
        return "callback_later"
    return "answer" if user_spoke else "not_answer"


async def report_if_unsubmitted(state: CallState, user_spoke: bool, call_id: str | None = None) -> None:
    if state.status_reported or state.submitted or not state.run_id:
        return
    state.status_reported = True
    status = fallback_status(state, user_spoke)
    logger.info(f"report_if_unsubmitted: run={state.run_id} status={status} user_spoke={user_spoke}")
    await post_call_status(
        state.run_id,
        status,
        callback_at=state.callback_at,
        call_uuid=call_id,
        ai_call_id=state.ai_call_id,
    )


# ---------------------------------------------------------------------------
# Post-call S3 upload + Laravel artifacts delivery
# ---------------------------------------------------------------------------
def recording_key(run_id, call_id: str) -> str:
    """Build S3 object key: ai-calls/<run_id>/<call_id>.wav."""
    folder = (_env("S3_RECORDINGS_FOLDER") or "ai-calls").strip("/")
    return f"{folder}/{run_id or 'no-run'}/{call_id}.wav"


def upload_to_s3(local_path: str, key: str) -> None:
    """Blocking S3 upload (invoke via asyncio.to_thread)."""
    import boto3

    bucket = _env("S3_BUCKET") or _env("AWS_BUCKET")
    if not bucket:
        raise RuntimeError("S3_BUCKET (or AWS_BUCKET) is not set in .env")

    region = _env("AWS_DEFAULT_REGION") or _env("AWS_REGION") or None
    client = boto3.client("s3", region_name=region)
    client.upload_file(local_path, bucket, key, ExtraArgs={"ContentType": "audio/wav"})
    logger.info(f"Recording uploaded to s3://{bucket}/{key}")


def transcript_text(messages: list[dict]) -> str:
    """Format plain-text transcript: [HH:MM:SS] Agent/User: ..."""
    lines = []
    for m in messages:
        who = "Agent" if m.get("role") == "assistant" else "User"
        stamp = ""
        try:
            stamp = datetime.fromisoformat(m["timestamp"]).astimezone(IST).strftime("[%H:%M:%S] ")
        except Exception:
            pass
        lines.append(f"{stamp}{who}: {m.get('text', '')}")
    return "\n".join(lines)


async def post_call_artifacts(
    ai_call_id,
    payload: dict,
    call_uuid: str | None = None,
    run_id=None,
) -> bool:
    """Send transcript and S3 recording key to Laravel with retries and SQLite logging."""
    base = _env("LARAVEL_BASE_URL").rstrip("/")
    url = f"{base}/api/autocrm/ai-calls/{ai_call_id}/artifacts"
    headers = {
        "Authorization": f"Bearer {_env('AUTOCRM_AGENT_TOKEN')}",
        "Accept": "application/json",
    }

    delivered = False
    http_status = None
    last_error = None

    for attempt, delay in enumerate((1, 3, 0), start=1):
        try:
            async with httpx.AsyncClient(timeout=20) as client:
                resp = await client.post(url, json=payload, headers=headers)
            http_status = resp.status_code
            if resp.status_code < 300:
                logger.info(f"call artifacts delivered ai_call={ai_call_id} -> HTTP {resp.status_code}")
                delivered = True
                last_error = None
                break
            last_error = f"HTTP {resp.status_code}: {resp.text[:300]}"
            if resp.status_code < 500 and resp.status_code not in (408, 429):
                logger.error(f"call artifacts rejected ai_call={ai_call_id}: {last_error}")
                break
            logger.warning(f"call artifacts attempt {attempt} ai_call={ai_call_id}: {last_error}")
        except Exception as e:
            last_error = str(e)
            logger.warning(f"call artifacts attempt {attempt} ai_call={ai_call_id} failed: {e}")
        if delay:
            await asyncio.sleep(delay)

    save_callback_result(
        kind="artifacts",
        payload=payload,
        delivered=delivered,
        http_status=http_status,
        error=last_error,
        call_uuid=call_uuid or payload.get("call_uuid"),
        ai_call_id=ai_call_id,
        run_id=run_id or payload.get("run_id"),
        state="completed",
    )
    return delivered


def spool_payload(call_id: str, ai_call_id, payload: dict, local_recording) -> Path:
    PENDING_DIR.mkdir(parents=True, exist_ok=True)
    path = PENDING_DIR / f"{call_id}.json"
    path.write_text(
        json.dumps(
            {
                "ai_call_id": ai_call_id,
                "payload": payload,
                "local_recording": str(local_recording) if local_recording else None,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    logger.error(f"Artifacts delivery failed; spooled for retry at: {path}")
    return path


async def finalize_call(state: CallState, call_id: str, messages: list[dict], started_at: str, recording_path=None):
    """Upload recording to S3 and deliver transcript + metadata to Laravel."""
    if not state.ai_call_id:
        logger.info("finalize_call: ai_call_id missing, skipping artifacts upload")
        return None

    try:
        ended = datetime.now(IST)
        try:
            duration = max(0, int((ended - datetime.fromisoformat(started_at)).total_seconds()))
        except Exception:
            duration = None

        key = None
        size = None
        local = Path(recording_path) if recording_path else None
        if local and local.exists():
            try:
                await asyncio.to_thread(upload_to_s3, str(local), recording_key(state.run_id, call_id))
                key = recording_key(state.run_id, call_id)
                size = local.stat().st_size
                if _env("DELETE_LOCAL_RECORDING").lower() in ("1", "true", "yes"):
                    local.unlink(missing_ok=True)
            except Exception as e:
                logger.error(f"Recording S3 upload failed: {e}")
        else:
            logger.warning("finalize_call: recording file not found; sending transcript only")

        payload = {
            "run_id": state.run_id,
            "call_uuid": call_id,
            "status": "completed",
            "started_at": started_at,
            "ended_at": ended.isoformat(),
            "duration_seconds": duration,
            "transcript": messages,
            "transcript_text": transcript_text(messages),
            "recording_path": key,
            "recording_size": size,
        }

        ok = await post_call_artifacts(
            state.ai_call_id,
            payload,
            call_uuid=call_id,
            run_id=state.run_id,
        )
        if not ok:
            spool_payload(call_id, state.ai_call_id, payload, local)
        return payload
    except Exception as e:
        logger.exception(f"finalize_call failed: {e}")
        return None
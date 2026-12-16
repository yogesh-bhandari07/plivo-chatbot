"""agent_config.py

Laravel (AutoCRM) se jude saare helpers:
  - agent ka config fetch karna
  - config se dynamic tools banana (end call, schedule callback, submit_form)
  - form submit karna (X-Form-Secret ke saath)
  - call ka status Laravel ke webhook ko bhejna (busy / not_answer / callback_later ...)

.env me chahiye:
  LARAVEL_BASE_URL=http://127.0.0.1:8000
  AUTOCRM_AGENT_TOKEN=...            (Laravel ke AUTOCRM_AGENT_TOKEN jaisa)
  AUTOCRM_WEBHOOK_SECRET=...         (khali ho toh header nahi bhejta)
"""

import asyncio
import json
import os
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
from loguru import logger
from pipecat.frames.frames import EndWorkerFrame, FunctionCallResultProperties

try:
    from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
except ImportError:  # purane pipecat versions
    from pipecat.adapters.schemas.function_schema import FunctionSchema

from call_store import get_store

MAX_SUBMIT_ATTEMPTS = 3
IST = timezone(timedelta(hours=5, minutes=30))
PENDING_DIR = Path(__file__).parent / "logs" / "pending_artifacts"   # Laravel ko na pahunchne wale transcripts yahan rukte hain


def _env(name: str, default: str = "") -> str:
    return os.getenv(name, default)


# ---------------------------------------------------------------------------
# State of one call
# ---------------------------------------------------------------------------
@dataclass
class CallState:
    run_id: int | None = None
    agent_id: int | None = None
    form: dict | None = None
    submitted: bool = False
    submit_attempts: int = 0
    callback_at: str | None = None
    ai_call_id: int | None = None      # Laravel ki ai_calls row (transcript + recording yahin judta hai)
    forced_status: str | None = None   # guards set karte hain (voicemail / koi jawab nahi) -> "not_answer"
    attempt_id: str | None = None      # call_store ki attempt id (deliveries isi se jude hote hain)
    form_data: dict | None = None      # form me jo Laravel ko gaya
    submit_in_flight: bool = False     # submit_form chal raha hai (call_action ko uska intezaar karna hai)


# ---------------------------------------------------------------------------
# Laravel API
# ---------------------------------------------------------------------------
def record_delivery(kind, *, run_id=None, attempt_id=None, url=None, request=None, resp=None, error=None, t0=None):
    """Laravel ko gayi har request + uska response SQLite me (taaki Laravel baad me pooch sake)."""
    try:
        get_store().record_delivery(
            kind,
            run_id=run_id,
            attempt_id=attempt_id,
            url=url,
            request=request,
            response_status=resp.status_code if resp is not None else None,
            response_body=resp.text if resp is not None else None,
            ok=bool(resp is not None and resp.status_code < 300),
            error=error,
            duration_ms=int((time.monotonic() - t0) * 1000) if t0 else None,
        )
    except Exception as e:
        logger.warning(f"record_delivery failed: {e}")


async def fetch_agent_config(agent_id, variables: dict, run_id=None, attempt_id=None) -> dict:
    """Agent ka rendered config (prompt, opening line, tools, form...) Laravel se lao."""
    base = _env("LARAVEL_BASE_URL").rstrip("/")
    if not base:
        raise RuntimeError("LARAVEL_BASE_URL .env me set nahi hai")

    url = f"{base}/api/autocrm/voice-agents/{agent_id}/config"
    headers = {
        "Authorization": f"Bearer {_env('AUTOCRM_AGENT_TOKEN')}",
        "Accept": "application/json",
    }
    t0 = time.monotonic()
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            resp = await client.post(url, json={"variables": variables}, headers=headers)
    except Exception as e:
        record_delivery("config_fetch", run_id=run_id, attempt_id=attempt_id, url=url,
                        request={"agent_id": agent_id, "variables": variables}, error=str(e), t0=t0)
        raise
    # config ka body (poora prompt) DB me nahi rakhte, sirf status aur size
    record_delivery("config_fetch", run_id=run_id, attempt_id=attempt_id, url=url,
                    request={"agent_id": agent_id, "variables": variables},
                    resp=type("R", (), {"status_code": resp.status_code, "text": f"<{len(resp.text)} chars>"})(), t0=t0)

    if resp.status_code != 200:
        raise RuntimeError(f"Agent config fetch failed: HTTP {resp.status_code} {resp.text[:300]}")
    return resp.json()


async def post_call_status(run_id, status: str, callback_at: str | None = None, attempt_id: str | None = None) -> bool:
    """Call ka result Laravel ke call-status webhook ko batao (flow aage badhega)."""
    base = _env("LARAVEL_BASE_URL").rstrip("/")
    if not (base and run_id):
        record_delivery("call_status", run_id=run_id, attempt_id=attempt_id, request={"run_id": run_id, "status": status,
                        "callback_at": callback_at}, error="LARAVEL_BASE_URL ya run_id nahi hai")
        return False

    payload = {"run_id": int(run_id), "status": status}
    if callback_at:
        payload["callback_at"] = callback_at

    headers = {
            "Authorization": f"Bearer {_env('AUTOCRM_AGENT_TOKEN')}",
            "Accept": "application/json",
        }
    logger.info(f"call-status webhook -> run={run_id} payload={payload}")   # headers (token) kabhi log nahi karte
    url = f"{base}/api/autocrm/webhooks/call-status"
    t0 = time.monotonic()
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            resp = await client.post(url, json=payload, headers=headers)
        logger.info(f"call-status webhook run={run_id} status={status} -> HTTP {resp.status_code} {resp.text[:200]}")
        record_delivery("call_status", run_id=run_id, attempt_id=attempt_id, url=url, request=payload, resp=resp, t0=t0)
        return resp.status_code < 300
    except Exception as e:  # network error
        logger.error(f"call-status webhook failed: {e}")
        record_delivery("call_status", run_id=run_id, attempt_id=attempt_id, url=url, request=payload, error=str(e), t0=t0)
        return False


# ---------------------------------------------------------------------------
# Dynamic tools
# ---------------------------------------------------------------------------
_FORMAT_HINT = {
    "date": " Format: YYYY-MM-DD.",
    "time": " Format: HH:MM (24-hour).",
    "datetime": " Format: ISO 8601 with +05:30, like 2026-11-26T16:00:00+05:30.",
}


def field_to_property(field: dict) -> dict:
    """Form ke ek field ko LLM tool ki property me badlo."""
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
    """None aur khali strings hatao (False aur 0 rakho). Sirf form ke fields jaane do."""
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
        state.submit_in_flight = True
        payload = {
            "run_id": state.run_id,
            "agent_id": state.agent_id,
            "call_uuid": call_id,
            "ai_call_id": state.ai_call_id,
            "data": clean_form_data(params.arguments, form),
        }
        headers = {"Authorization": f"Bearer {_env('AUTOCRM_AGENT_TOKEN')}", "Accept": "application/json"}

        result = {"ok": False, "error": "unknown"}
        t0 = time.monotonic()
        try:
            async with httpx.AsyncClient(timeout=15) as client:
                resp = await client.post(form["submit_url"], json=payload, headers=headers)
            record_delivery("form_submit", run_id=state.run_id, attempt_id=state.attempt_id,
                            url=form["submit_url"], request=payload, resp=resp, t0=t0)
            if resp.status_code < 300:
                state.submitted = True
                state.form_data = payload["data"]
                result = {"ok": True}
            elif resp.status_code == 422:
                try:
                    result = {"ok": False, "errors": resp.json().get("errors")}
                except Exception:
                    result = {"ok": False, "error": "validation failed"}
            else:
                result = {"ok": False, "error": f"HTTP {resp.status_code}"}
        except Exception as e:
            logger.error(f"submit_form network error: {e}")
            record_delivery("form_submit", run_id=state.run_id, attempt_id=state.attempt_id,
                            url=form.get("submit_url"), request=payload, error=str(e), t0=t0)
            result = {"ok": False, "error": "network error"}

        state.submit_in_flight = False
        logger.info(f"submit_form attempt={state.submit_attempts} ok={result['ok']} result={result}")

        # Success: LLM dobara na bole (wo usi turn me "Shall I end the call?" pooch chuka hai).
        # Fail: LLM ko dobara chance do, par MAX attempts ke baad ruk jao.
        run_llm = (not state.submitted) and state.submit_attempts < MAX_SUBMIT_ATTEMPTS
        await params.result_callback(result, properties=FunctionCallResultProperties(run_llm=run_llm))

    return submit_form


def make_callback_handler(state: CallState):
    async def schedule_callback(params):
        state.callback_at = (params.arguments or {}).get("callback_time")
        await params.result_callback({"status": "saved"})

    return schedule_callback


def make_end_handler(state: CallState, write_log=lambda line: None):
    async def call_action(params):
        if not (params.arguments or {}).get("end_call"):
            await params.result_callback({"status": "ignored"}, properties=FunctionCallResultProperties(run_llm=False))
            return

        # Form attached hai toh submit ke bina call nahi katega.
        # LLM kabhi submit_form aur call_action ek hi turn me bulata hai (jaise caller "bye" bole):
        # submit abhi chal raha ho toh (max 10s) uska intezaar karo, "blocked" mat karo.
        waited = 0.0
        while state.submit_in_flight and waited < 10:
            await asyncio.sleep(0.1)
            waited += 0.1
        blocked = state.form and not state.submitted and state.submit_attempts < MAX_SUBMIT_ATTEMPTS
        if blocked:
            logger.warning("call_action blocked: submit_form pending")
            await params.result_callback(
                {"status": "blocked", "error": "Call submit_form first, then end the call."}
            )
            return

        logger.info("call_action: end_call requested, hanging up after the goodbye")
        write_log("[BOT] call_action end_call")
        await params.result_callback({"status": "ending_call"}, properties=FunctionCallResultProperties(run_llm=False))
        # Goodbye audio flush hone ke baad pipeline band hoti hai aur Plivo call kat jaati hai
        await params.llm.push_frame(EndWorkerFrame(reason="call_action end_call"))

    return call_action


# ---------------------------------------------------------------------------
# Call khatam hone par: agar form submit nahi hua toh status bhejo
# ---------------------------------------------------------------------------
def fallback_status(state: CallState, user_spoke: bool) -> str:
    if state.forced_status:   # voicemail / IVR / lagataar chup: insaan se baat nahi hui
        return state.forced_status
    if state.callback_at:
        return "callback_later"
    return "answer" if user_spoke else "not_answer"   # chup-chaap connected = voicemail / auto-attendant


async def report_if_unsubmitted(state: CallState, user_spoke: bool) -> None:
    if state.submitted or not state.run_id:
        return
    await post_call_status(state.run_id, fallback_status(state, user_spoke), state.callback_at, state.attempt_id)


# ---------------------------------------------------------------------------
# Call ke baad: recording -> S3, transcript + recording link -> Laravel
# ---------------------------------------------------------------------------
def recording_key(run_id, call_id: str) -> str:
    """S3 key: ai-calls/<run_id>/<call_id>.wav  (Laravel me folder = ai-calls/<run_id>, stored name = <call_id>.wav)"""
    folder = (_env("S3_RECORDINGS_FOLDER") or "ai-calls").strip("/")
    return f"{folder}/{run_id or 'no-run'}/{call_id}.wav"


def upload_to_s3(local_path: str, key: str) -> None:
    """Blocking upload (asyncio.to_thread se bulao). Creds: .env ya IAM role (boto3 default chain)."""
    import boto3  # lazy: boto3 na ho toh bot baaki sab chalata hai

    bucket = _env("S3_BUCKET") or _env("AWS_BUCKET")
    if not bucket:
        raise RuntimeError("S3_BUCKET (ya AWS_BUCKET) .env me set nahi hai")

    region = _env("AWS_DEFAULT_REGION") or _env("AWS_REGION") or None
    client = boto3.client("s3", region_name=region)
    client.upload_file(local_path, bucket, key, ExtraArgs={"ContentType": "audio/wav"})   # private object, koi ACL nahi
    logger.info(f"Recording uploaded to s3://{bucket}/{key}")


def transcript_text(messages: list[dict]) -> str:
    """Plain text transcript: [hh:mm:ss] Agent: ... / User: ..."""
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


async def post_call_artifacts(ai_call_id, payload: dict, attempt_id: str | None = None) -> bool:
    """Transcript + recording path Laravel ko bhejo. Network/5xx par 3 baar try, 401/422 par turant ruko."""
    base = _env("LARAVEL_BASE_URL").rstrip("/")
    url = f"{base}/api/autocrm/ai-calls/{ai_call_id}/artifacts"
    headers = {"Authorization": f"Bearer {_env('AUTOCRM_AGENT_TOKEN')}", "Accept": "application/json"}

    for attempt, delay in enumerate((1, 3, 0), start=1):
        t0 = time.monotonic()
        try:
            async with httpx.AsyncClient(timeout=20) as client:
                headers = {
                    "Authorization": f"Bearer {_env('AUTOCRM_AGENT_TOKEN')}",
                    "Accept": "application/json",
                }
                resp = await client.post(url, json=payload, headers=headers)
            record_delivery("artifacts", run_id=payload.get("run_id"), attempt_id=attempt_id, url=url,
                            request=payload, resp=resp, t0=t0)
            if resp.status_code < 300:
                logger.info(f"call artifacts delivered ai_call={ai_call_id}")
                return True
            if resp.status_code < 500 and resp.status_code not in (408, 429):
                logger.error(f"call artifacts rejected: HTTP {resp.status_code} {resp.text[:300]}")
                return False
            logger.warning(f"call artifacts attempt {attempt}: HTTP {resp.status_code}")
        except Exception as e:
            logger.warning(f"call artifacts attempt {attempt} failed: {e}")
            record_delivery("artifacts", run_id=payload.get("run_id"), attempt_id=attempt_id, url=url,
                            request=payload, error=str(e), t0=t0)
        if delay:
            await asyncio.sleep(delay)
    return False


def spool_payload(call_id: str, ai_call_id, payload: dict, local_recording) -> Path:
    PENDING_DIR.mkdir(parents=True, exist_ok=True)
    path = PENDING_DIR / f"{call_id}.json"
    path.write_text(
        json.dumps(
            {"ai_call_id": ai_call_id, "payload": payload, "local_recording": str(local_recording) if local_recording else None},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    logger.error(f"Laravel tak nahi pahuncha, retry ke liye saved: {path}")
    return path


async def finalize_call(state: CallState, call_id: str, messages: list[dict], started_at: str, recording_path=None, extra: dict | None = None):
    """Call khatam hone ke baad ek baar chalao (runner.run() ke baad).

    1. recording S3 pe upload
    2. transcript + recording ka S3 path Laravel (ai_calls row) ko
    Kuch fail ho toh call ya bot nahi girta: payload logs/pending_artifacts me rukta hai (retry_pending.py).
    """
    if not state.ai_call_id:
        logger.info("finalize_call: ai_call_id nahi hai (Laravel flow se start nahi hui), upload skip")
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
                logger.error(f"Recording S3 upload fail: {e}")
        else:
            logger.warning("finalize_call: recording file nahi mili, sirf transcript jaayega")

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
        if extra:   # SEND_CALL_SUMMARY=1: latency, errors, event counts (Laravel ko extra key accept karni chahiye)
            payload["call_summary"] = extra

        ok = await post_call_artifacts(state.ai_call_id, payload, state.attempt_id)
        if not ok:
            spool_payload(call_id, state.ai_call_id, payload, local)
        return payload
    except Exception as e:  # finalize kabhi bot ko girane nahi chahiye
        logger.exception(f"finalize_call failed: {e}")
        return None
#
# Copyright (c) 2025, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""server.py

Webhook server to handle outbound call requests, initiate calls via Plivo API,
and handle subsequent WebSocket connections for Media Streams.

Naya: agent_id / run_id / variables pass-through, aur /hangup (busy / no-answer ka
status Laravel tak).

Is version me: Indian number normalization (+91), URL-safe base64 body (purana '+' wala bug fix),
ring timeout, <Hangup/>, /start par optional API key, aur Plivo ke har event ka log
(logs/plivo_events.jsonl).
"""

import base64
import hmac
import json
import os
import re
import urllib.parse
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

import aiohttp
import uvicorn
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from loguru import logger

load_dotenv(override=True)

# Import the bot once at startup so the heavy libraries (pipecat, google, deepgram...)
# are already loaded when the first call connects. This removes the long first-call silence.
from agent_config import post_call_status  # noqa: E402
from bot import bot  # noqa: E402
from call_guards import normalize_indian_number  # noqa: E402
from call_store import get_store  # noqa: E402

# Plivo hangup ke ye statuses matlab call kabhi connect hi nahi hui
UNANSWERED_STATUSES = {"busy", "no-answer", "timeout", "failed", "cancel", "rejected"}

# /start ke body me jo keys aage bot tak jaani chahiye
PASS_THROUGH_KEYS = ("user_name", "provider", "context", "agent_id", "run_id", "ai_call_id", "variables")


PLIVO_EVENT_LOG = Path(__file__).parent / "logs" / "plivo_events.jsonl"
PLIVO_EVENT_LOG.parent.mkdir(parents=True, exist_ok=True)
IST = timezone(timedelta(hours=5, minutes=30))
RING_TIMEOUT_SECS = int(os.getenv("PLIVO_RING_TIMEOUT", "45"))  # na uthaye toh 45s baad no-answer


# ----------------- HELPERS ----------------- #


def mask_phone(number: str | None) -> str:
    digits = re.sub(r"\D", "", number or "")
    return f"******{digits[-4:]}" if len(digits) >= 4 else "unknown"


def log_plivo_event(kind: str, **data) -> None:
    """Plivo se jude har event (start, answer, ws, hangup) ek JSONL line me."""
    record = {"ts": datetime.now(IST).isoformat(timespec="milliseconds"), "kind": kind, **data}
    try:
        with open(PLIVO_EVENT_LOG, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
    except Exception as e:
        logger.warning(f"plivo event log write failed: {e}")
    logger.info(f"[plivo:{kind}] {data}")
    get_store().add_event("plivo", kind, attempt_id=data.get("attempt_id"), run_id=data.get("run_id"), data=data)


def encode_body(body: dict) -> str:
    """Body ko URL-safe base64 me (standard base64 ke '+' aur '/' query string me bigad jaate the)."""
    return base64.urlsafe_b64encode(json.dumps(body).encode("utf-8")).decode("ascii")


def decode_body(value: str) -> dict:
    """URL-safe aur purane standard base64, dono padhta hai; padding khud theek karta hai."""
    value = (value or "").strip().replace(" ", "+")  # purana '+' -> ' ' wala case bhi bach jaaye
    value += "=" * (-len(value) % 4)
    try:
        raw = base64.urlsafe_b64decode(value.encode("ascii"))
    except Exception:
        raw = base64.b64decode(value.encode("ascii"))
    return json.loads(raw.decode("utf-8"))


async def make_plivo_call(
    session: aiohttp.ClientSession,
    to_number: str,
    from_number: str,
    answer_url: str,
    hangup_url: str | None = None,
):
    """Make an outbound call using Plivo's REST API."""
    auth_id = os.getenv("PLIVO_AUTH_ID")
    auth_token = os.getenv("PLIVO_AUTH_TOKEN")

    if not auth_id:
        raise ValueError("Missing Plivo Auth ID (PLIVO_AUTH_ID)")

    if not auth_token:
        raise ValueError("Missing Plivo Auth Token (PLIVO_AUTH_TOKEN)")

    headers = {
        "Content-Type": "application/json",
    }

    data = {
        "to": to_number,
        "from": from_number,
        "answer_url": answer_url,
        "answer_method": "GET",
        "ring_timeout": RING_TIMEOUT_SECS,
    }
    if hangup_url:
        # hangup_url na do toh Plivo answer_url pe hi hangup bhejta hai
        data["hangup_url"] = hangup_url
        data["hangup_method"] = "POST"

    url = f"https://api.plivo.com/v1/Account/{auth_id}/Call/"

    # Use HTTP Basic Auth
    auth = aiohttp.BasicAuth(auth_id, auth_token)

    async with session.post(url, headers=headers, json=data, auth=auth) as response:
        if response.status != 201:
            error_text = await response.text()
            raise Exception(f"Plivo API error ({response.status}): {error_text}")

        result = await response.json()
        return result


def get_websocket_url(host: str):
    """Construct WebSocket URL based on environment variables."""
    env = os.getenv("ENV", "local").lower()

    if env == "production":
        print("If deployed in a region other than us-west (default), update websocket url!")
        ws_url = "wss://api.pipecat.daily.co/ws/plivo"
        # uncomment appropriate region url:
        # ws_url = wss://us-east.api.pipecat.daily.co/ws/plivo
        # ws_url = wss://eu-central.api.pipecat.daily.co/ws/plivo
        # ws_url = wss://ap-south.api.pipecat.daily.co/ws/plivo
        return ws_url
    else:
        return f"wss://{host}/ws"


# ----------------- API ----------------- #


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Create aiohttp session for Plivo API calls
    app.state.session = aiohttp.ClientSession()
    yield
    # Close session when shutting down
    await app.state.session.close()


app = FastAPI(lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allow all origins for testing
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.post("/start")
async def initiate_outbound_call(
    request: Request, x_api_key: str | None = Header(default=None)
) -> JSONResponse:
    """Handle outbound call request and initiate call via Plivo."""
    logger.info("Received outbound call request")

    # Optional: START_API_KEY set ho toh sirf wahi caller /start chala sakta hai (paid calls hain!)
    required_key = os.getenv("START_API_KEY")
    if required_key:
        bearer = (request.headers.get("authorization") or "").removeprefix("Bearer ").strip()
        if (x_api_key or bearer) != required_key:
            raise HTTPException(status_code=401, detail="Invalid or missing API key")

    try:
        data = await request.json()

        # Validate request data
        if not data.get("phone_number"):
            raise HTTPException(
                status_code=400, detail="Missing 'phone_number' in the request body"
            )

        # Extract the phone number to dial
        try:
            phone_number = normalize_indian_number(str(data["phone_number"]))
        except ValueError as e:
            raise HTTPException(status_code=400, detail=f"Invalid 'phone_number': {e}")

        # Extract body data if provided
        body_data = dict(data.get("body", {}) or {})

        # Top-level keys bhi accept karo (Laravel yahin bhejta hai)
        for key in PASS_THROUGH_KEYS:
            if data.get(key):
                body_data[key] = data[key]
        body_data["phone_number"] = phone_number

        if not body_data.get("agent_id"):
            raise HTTPException(status_code=400, detail="Missing 'agent_id' in the request body")

        # Har /start ki apni attempt_id: logs, transcript, SQLite row sab isi se jude hote hain
        attempt_id = uuid.uuid4().hex
        body_data["attempt_id"] = attempt_id
        body_data["call_uuid"] = attempt_id
        store = get_store()
        store.create_call(
            attempt_id,
            data,  # /start ka original request, jaisa aaya
            run_id=body_data.get("run_id"),
            agent_id=body_data.get("agent_id"),
            ai_call_id=body_data.get("ai_call_id"),
            phone=phone_number,
            phone_masked=mask_phone(phone_number),
            user_name=body_data.get("user_name"),
        )

        logger.info(
            f"Processing outbound call to {mask_phone(phone_number)} "
            f"(agent={body_data['agent_id']}, run={body_data.get('run_id')})"
        )

        # Get server URL for answer URL
        host = request.headers.get("host")
        if not host:
            raise HTTPException(status_code=400, detail="Unable to determine server host")

        # Use https for production, http for localhost
        protocol = (
            "https"
            if not host.startswith("localhost") and not host.startswith("127.0.0.1")
            else "http"
        )

        # Add body data as query parameters to answer URL
        answer_url = f"{protocol}://{host}/answer"
        if body_data:
            body_json = json.dumps(body_data)
            body_encoded = urllib.parse.quote(body_json)
            answer_url = f"{answer_url}?body_data={body_encoded}"

        # Hangup URL: busy / no-answer ka pata yahin se chalta hai (run_id ke saath)
        hangup_query = {"attempt_id": attempt_id}
        if body_data.get("run_id"):
            hangup_query["run_id"] = str(body_data["run_id"])
        hangup_url = f"{protocol}://{host}/hangup?{urllib.parse.urlencode(hangup_query)}"

        # Initiate outbound call via Plivo
        try:
            call_result = await make_plivo_call(
                session=request.app.state.session,
                to_number=phone_number,
                from_number=os.getenv("PLIVO_PHONE_NUMBER"),
                answer_url=answer_url,
                hangup_url=hangup_url,
            )

            # Extract call UUID from Plivo response
            call_uuid = (
                call_result.get("request_uuid") or call_result.get("message_uuid") or "unknown"
            )
            store.update_call(attempt_id=attempt_id, plivo_request_uuid=call_uuid)
            log_plivo_event(
                "call_started",
                attempt_id=attempt_id,
                call_uuid=call_uuid,
                to=mask_phone(phone_number),
                run_id=body_data.get("run_id"),
                agent_id=body_data.get("agent_id"),
                ring_timeout=RING_TIMEOUT_SECS,
            )

        except Exception as e:
            logger.error(f"Error initiating Plivo call: {e}")
            store.update_call(attempt_id=attempt_id, status="start_failed", result_status="failed", end_reason=str(e)[:300])
            log_plivo_event("call_start_failed", attempt_id=attempt_id, run_id=body_data.get("run_id"),
                            to=mask_phone(phone_number), error=str(e)[:300])
            raise HTTPException(status_code=500, detail=f"Failed to initiate call: {str(e)}")

    except HTTPException:
        raise
    except Exception as e:
        logger.exception(f"Unexpected error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Server error: {str(e)}")

    return JSONResponse(
        {
            "call_uuid": call_uuid,
            "attempt_id": attempt_id,
            "status": "call_initiated",
            "phone_number": phone_number,
        }
    )


@app.post("/hangup")
async def plivo_hangup(
    request: Request, run_id: str = Query(None), attempt_id: str = Query(None)
) -> JSONResponse:
    """Plivo ka hangup callback.

    Sirf wo statuses Laravel ko jaate hain jab call connect hi nahi hui (busy, no-answer...).
    'completed' ko ignore karte hain: connected call ka result bot khud bhejta hai.
    """
    raw = (await request.body()).decode("utf-8", errors="ignore")
    form = {k: v[0] for k, v in urllib.parse.parse_qs(raw).items()}
    status = (form.get("CallStatus") or "").lower()
    log_plivo_event(
        "hangup",
        attempt_id=attempt_id,
        run_id=run_id,
        call_uuid=form.get("CallUUID"),
        status=status,
        cause=form.get("HangupCauseName"),
        cause_code=form.get("HangupCauseCode"),
        hangup_source=form.get("HangupSource"),
        duration=form.get("Duration"),
        bill_duration=form.get("BillDuration"),
        to=mask_phone(form.get("To")),
        answer_time=form.get("AnswerTime"),
        end_time=form.get("EndTime"),
    )

    hangup_fields = dict(
        plivo_call_uuid=form.get("CallUUID"),
        hangup_status=status,
        hangup_cause=form.get("HangupCauseName"),
    )
    if form.get("Duration", "").isdigit():
        hangup_fields["duration_seconds"] = int(form["Duration"])
    if status in UNANSWERED_STATUSES:
        # call kabhi connect hi nahi hui: yahi final status hai (bot chala hi nahi)
        hangup_fields.update(status=status, result_status=status, ended_at=datetime.now(IST).isoformat())
    get_store().update_call(attempt_id=attempt_id, run_id=run_id, **hangup_fields)

    if run_id and status in UNANSWERED_STATUSES:
        await post_call_status(run_id, status, attempt_id=attempt_id)

    return JSONResponse({"ok": True})


@app.get("/answer")
async def get_answer_xml(
    request: Request,
    CallUUID: str = Query(None, description="Plivo call UUID"),
    body_data: str = Query(None, description="JSON encoded body data"),
) -> HTMLResponse:
    """Return XML instructions for connecting call to WebSocket."""
    # Parse body data from query parameter
    parsed_body_data = {}
    if body_data:
        try:
            parsed_body_data = json.loads(body_data)
        except json.JSONDecodeError:
            logger.error(f"Failed to parse body data ({len(body_data)} chars)")

    get_store().update_call(
        attempt_id=parsed_body_data.get("attempt_id"),
        run_id=parsed_body_data.get("run_id"),
        status="answered",
        plivo_call_uuid=CallUUID,
        answered_at=datetime.now(IST).isoformat(),
    )
    log_plivo_event(
        "answered",
        attempt_id=parsed_body_data.get("attempt_id"),
        call_uuid=CallUUID,
        run_id=parsed_body_data.get("run_id"),
        agent_id=parsed_body_data.get("agent_id"),
        to=mask_phone(parsed_body_data.get("phone_number")),
        body_parsed=bool(parsed_body_data),
    )

    try:
        # Get the server host to construct WebSocket URL
        host = request.headers.get("host")
        if not host:
            raise HTTPException(status_code=400, detail="Unable to determine server host")

        # Get base WebSocket URL
        base_ws_url = get_websocket_url(host)

        # Add query parameters to WebSocket URL
        query_params = []

        # Add serviceHost for production
        env = os.getenv("ENV", "local").lower()
        if env == "production":
            agent_name = os.getenv("AGENT_NAME")
            org_name = os.getenv("ORGANIZATION_NAME")
            service_host = f"{agent_name}.{org_name}"
            query_params.append(f"serviceHost={service_host}")

        # Add body data if available
        if parsed_body_data:
            body_encoded = encode_body(parsed_body_data)  # URL-safe
            query_params.append(f"body={body_encoded}")

        # Construct final WebSocket URL
        if query_params:
            ws_url = f"{base_ws_url}?{'&amp;'.join(query_params)}"
        else:
            ws_url = base_ws_url

        # Generate XML response for Plivo
        xml_content = f"""<?xml version="1.0" encoding="UTF-8"?>
<Response>
    <Stream bidirectional="true" keepCallAlive="true" contentType="audio/x-mulaw;rate=8000">
        {ws_url}
    </Stream>
    <Hangup/>
</Response>"""

        return HTMLResponse(content=xml_content, media_type="application/xml")

    except Exception as e:
        logger.error(f"Error generating answer XML: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to generate XML: {str(e)}")


@app.websocket("/ws")
async def websocket_endpoint(
    websocket: WebSocket,
    body: str = Query(None),
    serviceHost: str = Query(None),
):
    """Handle WebSocket connection from Plivo Media Streams."""
    await websocket.accept()

    # Decode body parameter if provided
    body_data = {}
    if body:
        try:
            body_data = decode_body(body)
        except Exception as e:
            logger.error(f"Error decoding body parameter ({len(body)} chars): {e}")
    log_plivo_event(
        "ws_connected",
        attempt_id=body_data.get("attempt_id"),
        run_id=body_data.get("run_id"),
        agent_id=body_data.get("agent_id"),
        body_decoded=bool(body_data),
        service_host=serviceHost,
    )
    if not body_data:
        logger.error("WebSocket ko body nahi mili: bot agent_id ke bina nahi chalega")

    try:
        from pipecat.runner.types import WebSocketRunnerArguments

        # Create runner arguments with body data
        runner_args = WebSocketRunnerArguments(websocket=websocket, body=body_data)

        await bot(runner_args)

    except Exception as e:
        logger.exception(f"Error in WebSocket endpoint: {e}")
        log_plivo_event("ws_error", attempt_id=body_data.get("attempt_id"), run_id=body_data.get("run_id"), error=str(e)[:300])
        get_store().update_call(attempt_id=body_data.get("attempt_id"), run_id=body_data.get("run_id"),
                                status="failed", result_status="failed", end_reason=f"ws_error: {e}"[:300])
        await websocket.close()


# ----------------- Laravel ke liye: call ka record poochna ----------------- #
# Auth: header "Authorization: Bearer <token>" ya "X-API-Key: <token>".
# Token = CALLS_API_TOKEN (nahi hai toh AUTOCRM_AGENT_TOKEN, wahi jo Laravel ke paas hai).


def require_api_token(authorization: str | None = Header(default=None), x_api_key: str | None = Header(default=None)):
    expected = os.getenv("CALLS_API_TOKEN") or os.getenv("AUTOCRM_AGENT_TOKEN")
    if not expected:
        raise HTTPException(status_code=503, detail="CALLS_API_TOKEN / AUTOCRM_AGENT_TOKEN set nahi hai")
    supplied = (x_api_key or (authorization or "").removeprefix("Bearer ")).strip()
    if not hmac.compare_digest(supplied.encode(), expected.encode()):
        raise HTTPException(status_code=401, detail="Invalid API token")


@app.get("/api/calls", dependencies=[Depends(require_api_token)])
async def api_list_calls(
    status: str | None = None,
    synced: bool | None = None,
    undelivered: bool | None = None,
    since: str | None = Query(None, description="ISO time, is se baad ki calls"),
    limit: int = 100,
    offset: int = 0,
) -> JSONResponse:
    """Calls ki list. ?synced=false = jin ko Laravel ne abhi ack nahi kiya,
    ?undelivered=true = jinka koi webhook/form/artifact Laravel tak pahuncha hi nahi."""
    calls = get_store().list_calls(
        status=status, synced=synced, since=since, has_undelivered=undelivered, limit=limit, offset=offset
    )
    return JSONResponse({"count": len(calls), "calls": calls})


@app.get("/api/calls/{run_id}", dependencies=[Depends(require_api_token)])
async def api_get_call(run_id: str, include_events: bool = False) -> JSONResponse:
    """Ek run ka poora record: request, status, outcome, form data, transcript, Laravel deliveries."""
    call = get_store().get_call(run_id=run_id, include_events=include_events)
    if not call:
        raise HTTPException(status_code=404, detail=f"run_id {run_id} ki koi call nahi mili")
    return JSONResponse(call)


@app.get("/api/calls/{run_id}/events", dependencies=[Depends(require_api_token)])
async def api_get_events(run_id: str, limit: int = 5000) -> JSONResponse:
    events = get_store().get_events(run_id=run_id, limit=limit)
    return JSONResponse({"count": len(events), "events": events})


@app.post("/api/calls/{run_id}/ack", dependencies=[Depends(require_api_token)])
async def api_ack_call(run_id: str) -> JSONResponse:
    """Laravel batata hai ki isne result le liya (laravel_synced=1)."""
    updated = get_store().mark_synced(run_id)
    if not updated:
        raise HTTPException(status_code=404, detail=f"run_id {run_id} ki koi call nahi mili")
    return JSONResponse({"ok": True, "updated": updated})


@app.post("/api/calls/{run_id}/mark-delivered", dependencies=[Depends(require_api_token)])
async def api_mark_delivered(run_id: str, request: Request) -> JSONResponse:
    """Laravel ke autocrm:sync-calls ne `kind` (form_submit | artifacts | call_status) replay kar diya."""
    payload = await request.json()
    kind = (payload or {}).get("kind")
    if kind not in ("form_submit", "artifacts", "call_status"):
        raise HTTPException(status_code=422, detail="kind: form_submit | artifacts | call_status")
    result = get_store().mark_replayed(run_id, kind)
    if not result:
        raise HTTPException(status_code=404, detail=f"run_id {run_id} ki koi call nahi mili")
    return JSONResponse({"ok": True, **result})


@app.post("/api/calls/{run_id}/resend", dependencies=[Depends(require_api_token)])
async def api_resend_status(run_id: str) -> JSONResponse:
    """Call-status webhook dobara Laravel ko bhejo (jo pehle fail hua tha)."""
    call = get_store().get_call(run_id=run_id)
    if not call:
        raise HTTPException(status_code=404, detail=f"run_id {run_id} ki koi call nahi mili")
    if not call.get("result_status"):
        raise HTTPException(status_code=409, detail=f"call abhi chal rahi hai (status={call['status']})")
    ok = await post_call_status(run_id, call["result_status"], call.get("callback_at"), call["attempt_id"])
    return JSONResponse({"ok": ok, "sent_status": call["result_status"], "callback_at": call.get("callback_at")})


# ----------------- Main ----------------- #


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=7860)
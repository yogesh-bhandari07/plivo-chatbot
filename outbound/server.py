#
# Copyright (c) 2025, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""server.py

Webhook server to initiate outbound calls via Plivo, stream media over WebSockets,
persist call requests/callbacks in SQLite, and expose pull endpoints for Laravel.
"""

import base64
import json
import os
import urllib.parse
from contextlib import asynccontextmanager

import aiohttp
import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query, Request, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from loguru import logger

load_dotenv(override=True)

from agent_config import post_call_status  # noqa: E402
from bot import bot  # noqa: E402
from outbound.call_store import (  # noqa: E402
    get_call_record,
    get_undelivered_calls,
    mark_delivered,
    record_call_start,
    save_plivo_hangup,
)

# Plivo hangup statuses that indicate the call never connected
UNANSWERED_STATUSES = {"busy", "no-answer", "timeout", "failed", "cancel", "rejected"}

# Keys forwarded from /start to the voice bot
PASS_THROUGH_KEYS = ("user_name", "provider", "context", "agent_id", "run_id", "ai_call_id", "variables")


# ----------------- HELPERS ----------------- #


def _verify_agent_token(request: Request) -> None:
    expected = os.getenv("AUTOCRM_AGENT_TOKEN", "")
    auth = request.headers.get("authorization", "")
    token = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
    if not expected or token != expected:
        raise HTTPException(status_code=401, detail="Unauthorized")


async def make_plivo_call(
    session: aiohttp.ClientSession,
    to_number: str,
    from_number: str,
    answer_url: str,
    hangup_url: str | None = None,
):
    """Initiate an outbound call using Plivo's REST API."""
    auth_id = os.getenv("PLIVO_AUTH_ID")
    auth_token = os.getenv("PLIVO_AUTH_TOKEN")

    if not auth_id:
        raise ValueError("Missing Plivo Auth ID (PLIVO_AUTH_ID)")
    if not auth_token:
        raise ValueError("Missing Plivo Auth Token (PLIVO_AUTH_TOKEN)")

    headers = {"Content-Type": "application/json"}
    data = {
        "to": to_number,
        "from": from_number,
        "answer_url": answer_url,
        "answer_method": "GET",
    }
    if hangup_url:
        data["hangup_url"] = hangup_url
        data["hangup_method"] = "POST"

    url = f"https://api.plivo.com/v1/Account/{auth_id}/Call/"
    auth = aiohttp.BasicAuth(auth_id, auth_token)

    async with session.post(url, headers=headers, json=data, auth=auth) as response:
        if response.status != 201:
            error_text = await response.text()
            raise Exception(f"Plivo API error ({response.status}): {error_text}")
        return await response.json()


def get_websocket_url(host: str):
    """Construct WebSocket URL based on environment variables."""
    env = os.getenv("ENV", "local").lower()
    if env == "production":
        logger.info("Using Pipecat Cloud WebSocket URL (ENV=production)")
        return "wss://api.pipecat.daily.co/ws/plivo"
    return f"wss://{host}/ws"


# ----------------- API ----------------- #


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.session = aiohttp.ClientSession()
    yield
    await app.state.session.close()


app = FastAPI(lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.post("/start")
async def initiate_outbound_call(request: Request) -> JSONResponse:
    """Handle outbound call request from Laravel and initiate call via Plivo."""
    try:
        data = await request.json()

        if not data.get("phone_number"):
            raise HTTPException(status_code=400, detail="Missing 'phone_number' in the request body")

        phone_number = str(data["phone_number"])
        body_data = dict(data.get("body", {}) or {})

        for key in PASS_THROUGH_KEYS:
            if data.get(key) is not None:
                body_data[key] = data[key]
        body_data["phone_number"] = phone_number

        if not body_data.get("agent_id"):
            raise HTTPException(status_code=400, detail="Missing 'agent_id' in the request body")

        logger.info(
            f"/start | phone={phone_number} agent={body_data['agent_id']} "
            f"run={body_data.get('run_id')} ai_call={body_data.get('ai_call_id')}"
        )

        host = request.headers.get("host")
        if not host:
            raise HTTPException(status_code=400, detail="Unable to determine server host")

        protocol = (
            "https"
            if not host.startswith("localhost") and not host.startswith("127.0.0.1")
            else "http"
        )

        answer_url = f"{protocol}://{host}/answer"
        if body_data:
            body_json = json.dumps(body_data)
            body_encoded = urllib.parse.quote(body_json)
            answer_url = f"{answer_url}?body_data={body_encoded}"

        hangup_url = f"{protocol}://{host}/hangup"
        hangup_params = {}
        if body_data.get("run_id"):
            hangup_params["run_id"] = str(body_data["run_id"])
        if body_data.get("ai_call_id"):
            hangup_params["ai_call_id"] = str(body_data["ai_call_id"])
        if hangup_params:
            hangup_url += "?" + urllib.parse.urlencode(hangup_params)

        try:
            call_result = await make_plivo_call(
                session=request.app.state.session,
                to_number=phone_number,
                from_number=os.getenv("PLIVO_PHONE_NUMBER"),
                answer_url=answer_url,
                hangup_url=hangup_url,
            )
            call_uuid = (
                call_result.get("request_uuid") or call_result.get("message_uuid") or "unknown"
            )
        except Exception as e:
            logger.error(f"Error initiating Plivo call: {e}")
            raise HTTPException(status_code=500, detail=f"Failed to initiate call: {str(e)}")

        record_call_start(
            call_uuid=call_uuid,
            request_payload=data,
            ai_call_id=body_data.get("ai_call_id"),
            run_id=body_data.get("run_id"),
            agent_id=body_data.get("agent_id"),
            phone_number=phone_number,
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.exception(f"Unexpected error in /start: {e}")
        raise HTTPException(status_code=500, detail=f"Server error: {str(e)}")

    return JSONResponse(
        {
            "call_uuid": call_uuid,
            "status": "call_initiated",
            "phone_number": phone_number,
        }
    )


@app.post("/hangup")
async def plivo_hangup(
    request: Request,
    run_id: str = Query(None),
    ai_call_id: int | None = Query(None),
) -> JSONResponse:
    """Handle Plivo hangup callback; forward unanswered call statuses to Laravel."""
    raw = (await request.body()).decode("utf-8", errors="ignore")
    form = {k: v[0] for k, v in urllib.parse.parse_qs(raw).items()}
    status = (form.get("CallStatus") or "").lower()
    call_uuid = form.get("CallUUID")

    logger.info(
        f"/hangup | run={run_id} ai_call={ai_call_id} call_uuid={call_uuid} "
        f"status={status} cause={form.get('HangupCauseName')}"
    )

    save_plivo_hangup(status=status, run_id=run_id, call_uuid=call_uuid)

    if run_id and status in UNANSWERED_STATUSES:
        await post_call_status(run_id, status, call_uuid=call_uuid, ai_call_id=ai_call_id)

    return JSONResponse({"ok": True})


@app.get("/answer")
async def get_answer_xml(
    request: Request,
    CallUUID: str = Query(None, description="Plivo call UUID"),
    body_data: str = Query(None, description="JSON encoded body data"),
) -> HTMLResponse:
    """Return Plivo XML to connect the answered call to our WebSocket."""
    parsed_body_data = {}
    if body_data:
        try:
            parsed_body_data = json.loads(body_data)
        except json.JSONDecodeError:
            logger.error(f"Failed to parse body_data in /answer: {body_data[:200]}")

    if CallUUID:
        parsed_body_data["call_uuid"] = CallUUID

    logger.info(
        f"/answer | call_uuid={CallUUID} run={parsed_body_data.get('run_id')} "
        f"agent={parsed_body_data.get('agent_id')} ai_call={parsed_body_data.get('ai_call_id')}"
    )

    try:
        host = request.headers.get("host")
        if not host:
            raise HTTPException(status_code=400, detail="Unable to determine server host")

        base_ws_url = get_websocket_url(host)
        query_params = []

        env = os.getenv("ENV", "local").lower()
        if env == "production":
            agent_name = os.getenv("AGENT_NAME")
            org_name = os.getenv("ORGANIZATION_NAME")
            query_params.append(f"serviceHost={agent_name}.{org_name}")

        if parsed_body_data:
            body_json = json.dumps(parsed_body_data)
            body_encoded = base64.urlsafe_b64encode(body_json.encode("utf-8")).decode("utf-8")
            query_params.append(f"body={body_encoded}")

        ws_url = f"{base_ws_url}?{'&amp;'.join(query_params)}" if query_params else base_ws_url

        xml_content = f"""<?xml version="1.0" encoding="UTF-8"?>
<Response>
    <Stream bidirectional="true" keepCallAlive="true" contentType="audio/x-mulaw;rate=8000">
        {ws_url}
    </Stream>
</Response>"""

        return HTMLResponse(content=xml_content, media_type="application/xml")

    except Exception as e:
        logger.exception(f"Error generating answer XML: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to generate XML: {str(e)}")


@app.websocket("/ws")
async def websocket_endpoint(
    websocket: WebSocket,
    body: str = Query(None),
    serviceHost: str = Query(None),
):
    """Handle WebSocket media stream from Plivo."""
    await websocket.accept()

    body_data = {}
    if body:
        try:
            padded = body + "=" * (-len(body) % 4)
            decoded_json = base64.urlsafe_b64decode(padded).decode("utf-8")
            body_data = json.loads(decoded_json)
            logger.info(
                f"/ws connected | call_uuid={body_data.get('call_uuid')} "
                f"run={body_data.get('run_id')} agent={body_data.get('agent_id')} "
                f"ai_call={body_data.get('ai_call_id')}"
            )
        except Exception as e:
            logger.error(f"Error decoding /ws body parameter: {e}")
    else:
        logger.warning("/ws connected with no body parameter")

    try:
        from pipecat.runner.types import WebSocketRunnerArguments

        runner_args = WebSocketRunnerArguments(websocket=websocket, body=body_data)
        await bot(runner_args)
    except Exception as e:
        logger.exception(f"Error in WebSocket endpoint: {e}")
        if body_data.get("run_id"):
            await post_call_status(
                body_data["run_id"],
                "failed",
                call_uuid=body_data.get("call_uuid"),
                ai_call_id=body_data.get("ai_call_id"),
            )
        try:
            await websocket.close()
        except Exception:
            pass


# ----------------- LARAVEL PULL ENDPOINTS ----------------- #


@app.get("/calls/lookup")
async def lookup_call(
    request: Request,
    ai_call_id: int | None = Query(None),
    call_uuid: str | None = Query(None),
    run_id: int | None = Query(None),
) -> JSONResponse:
    """Return stored request and outgoing Laravel payloads for a specific call."""
    _verify_agent_token(request)
    record = get_call_record(call_uuid=call_uuid, ai_call_id=ai_call_id, run_id=run_id)
    if not record:
        raise HTTPException(status_code=404, detail="Call record not found")
    return JSONResponse({"ok": True, "call": record})


@app.get("/calls/undelivered")
async def list_undelivered_calls(request: Request, limit: int = Query(50, le=200)) -> JSONResponse:
    """List calls that have at least one undelivered Laravel payload."""
    _verify_agent_token(request)
    return JSONResponse({"ok": True, "calls": get_undelivered_calls(limit)})


@app.post("/calls/mark-delivered")
async def mark_call_delivered(request: Request) -> JSONResponse:
    """Mark a callback kind ('form', 'status', 'artifacts') as delivered after Laravel sync."""
    _verify_agent_token(request)
    data = await request.json()
    ok = mark_delivered(
        kind=data.get("kind", ""),
        call_uuid=data.get("call_uuid"),
        ai_call_id=data.get("ai_call_id"),
        run_id=data.get("run_id"),
    )
    return JSONResponse({"ok": ok})


# ----------------- MAIN ----------------- #


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=7860)
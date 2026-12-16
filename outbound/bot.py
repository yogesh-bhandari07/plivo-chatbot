#
# Copyright (c) 2025, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""bot.py - config-driven voice agent (Indian calls ke liye hardened).

Prompt, opening line, tools, form aur voice settings sab Laravel (AutoCRM) se aate hain.
/start body me chahiye: agent_id, run_id, variables (aur phone_number, user_name...).

Is version me naya kya hai:
  - Har cheez log hoti hai (call_logging.py): STT interim/final, VAD, interruption, LLM, tools,
    TTS, latency, errors, guards. Dekho: logs/events/<call_id>.jsonl
  - Indian languages: Sarvam STT (auto language) ya Deepgram multi, aur LLM ki language ke hisaab
    se Cartesia TTS language auto-switch (Hindi/Tamil/Telugu/Malayalam/Kannada/English).
  - "haan", "hmm", "achha" jaisi chhoti awaazein bot ko beech me nahi rokti (min words).
  - Greeting ke dauran "hello? hello?" ignore (mute until first bot speech).
  - Silence handling: 10s chup -> "can you hear me?", phir bhi chup -> polite goodbye.
  - Voicemail / IVR / "number switched off" detect karke bina pitch ke call band.
  - Max call duration guard.
"""

import asyncio
import hashlib
import json
import os
import re
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

from dotenv import load_dotenv
from loguru import logger
from pipecat.audio.utils import pcm_to_wav
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.frames.frames import EndFrame, LLMRunFrame, TTSSpeakFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.processors.audio.audio_buffer_processor import AudioBufferProcessor
from pipecat.runner.types import RunnerArguments
from pipecat.runner.utils import create_transport
from pipecat.services.cartesia.tts import CartesiaTTSService, GenerationConfig
from pipecat.services.deepgram.stt import DeepgramSTTService
from pipecat.services.google.llm import GoogleLLMService
from pipecat.transcriptions.language import Language
from pipecat.transports.base_transport import BaseTransport
from pipecat.transports.websocket.fastapi import FastAPIWebsocketParams
from pipecat.turns.user_mute import (
    FunctionCallUserMuteStrategy,
    MuteUntilFirstBotCompleteUserMuteStrategy,
)
from pipecat.turns.user_start import MinWordsUserTurnStartStrategy
from pipecat.turns.user_turn_strategies import UserTurnStrategies
from pipecat.workers.runner import WorkerRunner

try:
    from pipecat.adapters.llm.schemas.tools_schema import ToolsSchema
except ImportError:  # purane pipecat versions
    from pipecat.adapters.schemas.tools_schema import ToolsSchema

from agent_config import (
    CallState,
    build_tools,
    fallback_status,
    fetch_agent_config,
    finalize_call,
    make_callback_handler,
    make_end_handler,
    make_submit_handler,
    post_call_status,
    report_if_unsubmitted,
    transcript_text,
)
from call_guards import (
    IDLE_PROMPTS,
    NO_RESPONSE_GOODBYES,
    TIME_LIMIT_GOODBYES,
    AutomatedCallDetector,
    TTSLanguageSwitcher,
    detect_language,
)
from call_logging import CallEventLog, CallEventObserver
from call_store import get_store

load_dotenv(override=True)

# Required .env values:
# GOOGLE_API_KEY, CARTESIA_API_KEY, LARAVEL_BASE_URL, AUTOCRM_AGENT_TOKEN
# STT: DEEPGRAM_API_KEY  (ya SARVAM_API_KEY, neeche STT_PROVIDER dekho)
# CARTESIA_VOICE_ID   (agar agent ke voice settings me voice_id nahi hai)
#
# Optional tuning (sab ke default theek hain):
#   STT_PROVIDER=auto|sarvam|deepgram   auto = SARVAM_API_KEY ho toh sarvam, warna deepgram
#   SARVAM_STT_MODE=transcribe|codemix  (codemix: English words Latin me, baaki native script)
#   STT_KEYTERMS="Mamily,Garbhsanskar,Care Guide,Activ Health"   (Deepgram nova-3 ko hints)
#   INTERRUPT_MIN_WORDS=3     bot bolte waqt itne words par hi interrupt (0 = purana VAD behaviour)
#   USER_IDLE_SECS=10         itni der chup rehne par "can you hear me?"
#   MAX_CALL_SECONDS=420      call ki hard limit
#   LLM_TEMPERATURE=0.3  LLM_MAX_TOKENS=400
#   LOG_LEVEL=DEBUG  LOG_PROMPT=1 (poora system prompt event log me)
#   VAD_CONFIDENCE / VAD_MIN_VOLUME / CARTESIA_MODEL / CARTESIA_SPEED / CARTESIA_VOLUME / CARTESIA_EMOTION
#   SEND_CALL_SUMMARY=1       call summary (latency, errors, event counts) Laravel ko bhi bhejo

# ---------------------------------------------------------------------------
# Logs, transcripts, and recordings
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).parent
LOG_DIR = BASE_DIR / "logs"
TRANSCRIPT_DIR = LOG_DIR / "transcripts"
RECORDING_DIR = BASE_DIR / "recordings"

for directory in (LOG_DIR, TRANSCRIPT_DIR, RECORDING_DIR):
    directory.mkdir(parents=True, exist_ok=True)

USER_INPUT_LOG_FILE = LOG_DIR / "user_inputs.log"
IST = timezone(timedelta(hours=5, minutes=30))

# Poori service ka rotating text log (module ek hi baar import hota hai, isliye ek hi sink judta hai)
logger.add(
    LOG_DIR / "bot.log",
    rotation="20 MB",
    retention="14 days",
    enqueue=True,
    level=os.getenv("LOG_LEVEL", "DEBUG"),
)


def write_user_log(line: str):
    """Append one line to the legacy plain-text call log."""
    with open(USER_INPUT_LOG_FILE, "a", encoding="utf-8") as log_file:
        log_file.write(line + "\n")


def safe_filename(value: str) -> str:
    """Return a filesystem-safe identifier for call-specific files."""
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", value or "")
    return cleaned[:120] or str(uuid.uuid4())


def mask_phone(number: str) -> str:
    digits = re.sub(r"\D", "", number or "")
    return f"******{digits[-4:]}" if len(digits) >= 4 else "unknown"


class CallArtifacts:
    """Stores a call's full text transcript and local WAV recording."""

    def __init__(self, body: dict):
        supplied_call_id = body.get("call_uuid") or body.get("CallUUID") or body.get("call_id")
        self.call_id = safe_filename(str(supplied_call_id or uuid.uuid4()))
        self.user_name = body.get("user_name") or "Unknown"
        self.phone_number = body.get("phone_number") or "Unknown"
        self.run_id = body.get("run_id")
        self.agent_id = body.get("agent_id")
        self.ai_call_id = body.get("ai_call_id")
        self.messages = []
        self.transcript_path = TRANSCRIPT_DIR / f"{self.call_id}.json"
        self.recording_path = RECORDING_DIR / f"{self.call_id}.wav"
        self.started_at = datetime.now(IST).isoformat()
        self.recording_saved = False
        self._save_transcript()

    def user_spoke(self) -> bool:
        return any(m["role"] == "user" for m in self.messages)

    def add_message(self, role: str, text: str, **extra):
        """Append one complete user or assistant utterance (same role+text back-to-back = skip)."""
        clean_text = (text or "").strip()
        if not clean_text:
            return
        if self.messages and self.messages[-1]["role"] == role and self.messages[-1]["text"] == clean_text:
            return
        self.messages.append(
            {"role": role, "text": clean_text, "timestamp": datetime.now(IST).isoformat(), **extra}
        )
        self._save_transcript()

    def _save_transcript(self, ended_at: str | None = None):
        payload = {
            "call_uuid": self.call_id,
            "run_id": self.run_id,
            "agent_id": self.agent_id,
            "ai_call_id": self.ai_call_id,
            "user_name": self.user_name,
            "phone_number": self.phone_number,
            "started_at": self.started_at,
            "ended_at": ended_at,
            "recording_file": str(self.recording_path),
            "messages": self.messages,
        }
        temporary_path = self.transcript_path.with_suffix(".json.tmp")
        temporary_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary_path.replace(self.transcript_path)

    def save_recording(self, audio: bytes, sample_rate: int, num_channels: int):
        """Save the complete Pipecat audio buffer as a WAV file."""
        if not audio:
            logger.warning("No audio data received; recording file was not created")
            return
        self.recording_path.write_bytes(pcm_to_wav(audio, sample_rate, num_channels))
        self.recording_saved = True
        logger.info(f"Call recording saved: {self.recording_path}")

    def finish(self):
        self._save_transcript(ended_at=datetime.now(IST).isoformat())


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def make_noise_filter(config: dict):
    """Agent me noise_filter on ho toh caller ki incoming audio saaf karo (RNNoise).

    Install: pip install "pipecat-ai[rnnoise]"   (pyproject.toml me add kar diya hai)
    Na mile toh call bina filter ke chalti hai.
    """
    if not config.get("noise_filter"):
        return None
    try:
        from pipecat.audio.filters.rnnoise_filter import RNNoiseFilter

        logger.info("Noise filter: RNNoise on")
        return RNNoiseFilter()
    except Exception as e:
        logger.warning(f"Noise filter requested but unavailable ({e}); continuing without it")
        return None


def make_vad() -> SileroVADAnalyzer:
    params = VADParams()
    if os.getenv("VAD_CONFIDENCE"):
        params.confidence = float(os.getenv("VAD_CONFIDENCE"))
    if os.getenv("VAD_MIN_VOLUME"):
        params.min_volume = float(os.getenv("VAD_MIN_VOLUME"))
    return SileroVADAnalyzer(params=params)


def now_ist_text() -> str:
    """'Tuesday, 15 December 2026, 4:30 PM IST' - callback / scheduling ke liye reference."""
    now = datetime.now(IST)
    return f"{now.strftime('%A, %d %B %Y, ')}{now.strftime('%I:%M %p').lstrip('0')} IST"


def build_variables(body: dict) -> dict:
    """Laravel ke bheje variables + purane top-level keys (user_name, provider)."""
    variables = {k: body[k] for k in ("user_name", "provider") if body.get(k)}
    variables.update(body.get("variables") or {})
    # Prompt me {{current_time}} hai: Laravel na bhej paye toh bhi sahi IST time mile
    variables.setdefault("current_time", now_ist_text())
    return variables


def stt_provider_name() -> str:
    provider = os.getenv("STT_PROVIDER", "auto").lower()
    if provider == "auto":
        provider = "sarvam" if os.getenv("SARVAM_API_KEY") else "deepgram"
    return provider


def make_stt(body: dict):
    """Sarvam (Tamil/Telugu/Malayalam/Kannada + Hindi + English auto-detect) ya Deepgram."""
    provider = stt_provider_name()

    if provider == "sarvam":
        from pipecat.services.sarvam.stt import SarvamSTTService

        logger.info("STT: Sarvam saaras:v4 (auto language)")
        return (
            SarvamSTTService(
                api_key=os.getenv("SARVAM_API_KEY"),
                mode=os.getenv("SARVAM_STT_MODE", "transcribe"),
                settings=SarvamSTTService.Settings(model="saaras:v4", language=None),
            ),
            "sarvam",
        )

    # Deepgram nova-3 "multi": English + Hindi (Hinglish) same call me. Tamil/Telugu/Malayalam/
    # Kannada isme nahi aate: unke liye STT_PROVIDER=sarvam use karo.
    default_terms = "Mamily,Garbhsanskar,Care Guide,Activ Health,Aditya Birla"
    terms = [t.strip() for t in os.getenv("STT_KEYTERMS", default_terms).split(",") if t.strip()]
    for extra in (body.get("user_name"), body.get("provider")):
        if extra and extra not in terms:
            terms.append(str(extra))

    logger.info(f"STT: Deepgram nova-3 multi, keyterms={terms}")
    return (
        DeepgramSTTService(
            api_key=os.getenv("DEEPGRAM_API_KEY"),
            settings=DeepgramSTTService.Settings(
                model="nova-3",
                language="multi",
                smart_format=True,
                punctuate=True,
                keyterm=terms,
            ),
        ),
        "deepgram",
    )


# ---------------------------------------------------------------------------
# Bot
# ---------------------------------------------------------------------------
async def run_bot(transport: BaseTransport, handle_sigint: bool, body: dict, config: dict):
    user_name = body.get("user_name") or "Unknown"
    phone_number = body.get("phone_number") or "Unknown"

    vs = config.get("voice_settings") or {}
    opening_line = (config.get("opening_line") or "").strip()

    # Call-specific transcript and recording artifacts + state.
    artifacts = CallArtifacts(body)
    state = CallState(
        run_id=body.get("run_id"),
        agent_id=config.get("agent_id"),
        form=config.get("form"),
        ai_call_id=body.get("ai_call_id"),
    )
    state.attempt_id = body.get("attempt_id") or artifacts.call_id

    # ---- SQLite store: request, events, Laravel deliveries, result (Laravel baad me /api/calls se pooch sakta hai)
    store = get_store()
    store.create_call(
        state.attempt_id,
        body,
        run_id=body.get("run_id"),
        agent_id=config.get("agent_id") or body.get("agent_id"),
        ai_call_id=body.get("ai_call_id"),
        phone=phone_number,
        phone_masked=mask_phone(phone_number),
        user_name=user_name,
    )
    store.update_call(attempt_id=state.attempt_id, status="in_progress", started_at=artifacts.started_at)

    def event_sink(event: str, record: dict):
        skip = {"ts", "t", "call", "event"}
        store.add_event(
            "bot", event, attempt_id=state.attempt_id, run_id=state.run_id,
            t=record.get("t"), ts=record.get("ts"), data={k: v for k, v in record.items() if k not in skip},
        )

    prompt = config.get("system_prompt") or ""
    log = CallEventLog(
        artifacts.call_id,
        LOG_DIR,
        context={
            "agent_id": config.get("agent_id"),
            "run_id": body.get("run_id"),
            "ai_call_id": body.get("ai_call_id"),
            "user_name": user_name,
            "phone": mask_phone(phone_number),
            "llm_model": config.get("llm_model"),
            "voice_settings": vs,
            "noise_filter": bool(config.get("noise_filter")),
            "has_form": bool(config.get("form")),
            "prompt_chars": len(prompt),
            "prompt_sha1": hashlib.sha1(prompt.encode()).hexdigest()[:12],
            "opening_line": opening_line,
        },
        sink=event_sink,
    )
    if os.getenv("LOG_PROMPT", "").lower() in ("1", "true", "yes"):
        log.add("system_prompt", text=prompt)

    # ---- LLM ----
    llm = GoogleLLMService(
        api_key=os.getenv("GOOGLE_API_KEY"),
        settings=GoogleLLMService.Settings(
            model=config.get("llm_model") or "gemini-2.5-flash",
            system_instruction=config["system_prompt"],
            temperature=float(os.getenv("LLM_TEMPERATURE", "0.3")),
            max_tokens=int(os.getenv("LLM_MAX_TOKENS", "400")),
        ),
    )

    handlers = {
        "call_action": make_end_handler(state, write_user_log),
        "schedule_callback": make_callback_handler(state),
    }
    if state.form:
        handlers["submit_form"] = make_submit_handler(state, artifacts.call_id)

    tools = build_tools(config)
    for tool in tools:
        llm.register_function(tool.name, handlers[tool.name])
    log.add("tools_registered", tools=[t.name for t in tools])
    if not state.form:
        log.add(
            "config_warning",
            message="Agent ke saath koi form attach nahi hai: submit_form tool nahi banega. "
            "Prompt me submit_form likha ho toh model ek non-existent tool bulane ki koshish karega.",
        )

    # ---- STT ----
    stt, stt_provider = make_stt(body)
    log.add("stt_provider", provider=stt_provider)

    # ---- TTS ----
    # Initial language English (opening line English hai). Aage TTSLanguageSwitcher LLM ke text ki
    # script dekh kar har turn par Hindi/Tamil/Telugu/Malayalam/Kannada/English set karta hai.
    tts = CartesiaTTSService(
        api_key=os.getenv("CARTESIA_API_KEY"),
        settings=CartesiaTTSService.Settings(
            model=os.getenv("CARTESIA_MODEL", "sonic-3.6"),
            voice=vs.get("voice_id") or os.getenv("CARTESIA_VOICE_ID"),
            language=Language.EN,
            generation_config=GenerationConfig(
                speed=float(vs.get("speed") or os.getenv("CARTESIA_SPEED", "0.90")),
                volume=float(os.getenv("CARTESIA_VOLUME", "1.0")),
                emotion=vs.get("emotion") or os.getenv("CARTESIA_EMOTION", "content"),
            ),
        ),
    )
    language_switcher = TTSLanguageSwitcher(
        CartesiaTTSService.Settings, initial="en", on_event=lambda event, **kw: log.add(event, **kw)
    )

    # ---- Call end helper (guards ke liye) ----
    ending = False
    watchdog_task: asyncio.Task | None = None

    async def end_call(reason: str, goodbye: str | None = None):
        """Graceful end: (optional) goodbye bolo, phir pipeline band -> Plivo call kat jaati hai."""
        nonlocal ending
        if ending:
            return
        ending = True
        log.add("call_ending", reason=reason, goodbye=goodbye)
        store.update_call(attempt_id=state.attempt_id, end_reason=reason)
        frames = []
        if goodbye:
            artifacts.add_message("assistant", goodbye)
            frames.append(TTSSpeakFrame(goodbye))
        frames.append(EndFrame())
        await worker.queue_frames(frames)

    async def on_automated_call(matched: str, text: str):
        log.add("automated_call_detected", matched=matched, text=text)
        artifacts.add_message("user", text, automated=True)
        state.forced_status = "not_answer"  # voicemail / IVR: call connect hui par insaan nahi mila
        await end_call("automated_call")

    automated_detector = AutomatedCallDetector(on_automated_call)

    # ---- Transcript + audio ----
    # Stereo WAV: caller ek channel, bot dusra.
    audio_buffer = AudioBufferProcessor(
        sample_rate=8000, num_channels=2, buffer_size=0, auto_start_recording=True
    )

    @audio_buffer.event_handler("on_audio_data")
    async def on_audio_data(buffer, audio: bytes, sample_rate: int, num_channels: int):
        artifacts.save_recording(audio, sample_rate, num_channels)
        log.add("recording_saved", bytes=len(audio), sample_rate=sample_rate)

    @audio_buffer.event_handler("on_recording_started")
    async def on_recording_started(buffer):
        log.add("recording_started")

    @audio_buffer.event_handler("on_recording_stopped")
    async def on_recording_stopped(buffer):
        log.add("recording_stopped")

    # First user turn = chhota silent context (Gemini ko user turn se shuru chahiye).
    if opening_line:
        kickoff = (
            "The call has connected and the opening line was already spoken aloud: "
            f'"{opening_line}" Do not say it again. Wait for the caller\'s reply and '
            "continue from the next step of the flow."
        )
    else:
        kickoff = "The call has connected. Begin the call now."

    context = LLMContext(
        messages=[{"role": "user", "content": kickoff}],
        tools=ToolsSchema(standard_tools=tools),
    )

    # ---- Turn taking (Indian calls: backchannel "haan/hmm/achha", shor, beech me ruk kar bolna) ----
    min_words = int(os.getenv("INTERRUPT_MIN_WORDS", "3"))
    turn_strategies = (
        UserTurnStrategies(start=[MinWordsUserTurnStartStrategy(min_words=min_words)])
        if min_words > 0
        else None
    )
    idle_secs = float(os.getenv("USER_IDLE_SECS", "10"))

    user_aggregator, assistant_aggregator = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(
            vad_analyzer=make_vad(),
            user_turn_strategies=turn_strategies,
            user_mute_strategies=[
                MuteUntilFirstBotCompleteUserMuteStrategy(),  # greeting ke dauran "hello?" ignore
                FunctionCallUserMuteStrategy(),  # submit_form chalte waqt beech me na toote
            ],
            user_idle_timeout=idle_secs,
        ),
    )

    idle_count = 0

    @user_aggregator.event_handler("on_user_turn_started")
    async def on_user_turn_started(aggregator, strategy):
        nonlocal idle_count
        idle_count = 0
        log.add("user_turn_started", strategy=type(strategy).__name__)

    @user_aggregator.event_handler("on_user_turn_stopped")
    async def on_user_turn_stopped(aggregator, strategy, message):
        text = (message.content or "").strip()
        if not text:
            log.add("user_turn_empty", strategy=type(strategy).__name__)
            return
        guess = detect_language(text)
        artifacts.add_message("user", text)
        write_user_log(f"[{datetime.now(IST).strftime('%Y-%m-%d %H:%M:%S')}] USER: {text}")
        log.add("user_turn", text=text, script_language=guess, strategy=type(strategy).__name__)
        if guess and guess != language_switcher.current and guess != "en":
            log.add("language_mismatch_hint", caller_script=guess, bot_language=language_switcher.current)

    @user_aggregator.event_handler("on_user_turn_idle")
    async def on_user_turn_idle(aggregator):
        nonlocal idle_count
        idle_count += 1
        lang = language_switcher.current
        log.add("user_idle", count=idle_count, language=lang, user_spoke=artifacts.user_spoke())
        if idle_count == 1:
            text = IDLE_PROMPTS.get(lang, IDLE_PROMPTS["en"])
            artifacts.add_message("assistant", text)
            await worker.queue_frames([TTSSpeakFrame(text)])
        else:
            if not artifacts.user_spoke():
                state.forced_status = "not_answer"
            await end_call("no_response", NO_RESPONSE_GOODBYES.get(lang, NO_RESPONSE_GOODBYES["en"]))

    @assistant_aggregator.event_handler("on_assistant_turn_stopped")
    async def on_assistant_turn_stopped(aggregator, message):
        text = (message.content or "").strip()
        if not text:
            return
        extra = {"interrupted": True} if message.interrupted else {}
        artifacts.add_message("assistant", text, **extra)
        write_user_log(f"[BOT] {text}{'  (interrupted)' if message.interrupted else ''}")
        log.add("assistant_turn", text=text, interrupted=message.interrupted)

    pipeline = Pipeline(
        [
            transport.input(),
            stt,
            automated_detector,
            user_aggregator,
            llm,
            language_switcher,
            tts,
            transport.output(),
            audio_buffer,
            assistant_aggregator,
        ]
    )

    worker = PipelineWorker(
        pipeline,
        params=PipelineParams(
            audio_in_sample_rate=8000,
            audio_out_sample_rate=8000,
            enable_metrics=True,
            enable_usage_metrics=True,
        ),
        observers=[CallEventObserver(log)],
    )

    runner = WorkerRunner(handle_sigint=handle_sigint)
    await runner.add_workers(worker)

    max_call_seconds = int(os.getenv("MAX_CALL_SECONDS", "420"))

    async def max_duration_watchdog():
        await asyncio.sleep(max_call_seconds)
        log.add("max_duration_reached", seconds=max_call_seconds)
        lang = language_switcher.current
        await end_call("max_duration", TIME_LIMIT_GOODBYES.get(lang, TIME_LIMIT_GOODBYES["en"]))

    @transport.event_handler("on_client_connected")
    async def on_client_connected(transport, client):
        nonlocal watchdog_task
        log.add("client_connected")
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        write_user_log(
            f"\n===== CALL STARTED [{now}] | call_uuid: {artifacts.call_id} | run: {state.run_id} "
            f"| name: {user_name} | phone: {mask_phone(phone_number)} ====="
        )
        watchdog_task = asyncio.create_task(max_duration_watchdog())
        if opening_line:
            artifacts.add_message("assistant", opening_line)
            # Opening line seedha TTS se (LLM ka wait nahi), aur uninterruptible
            greeting = TTSSpeakFrame(opening_line)
            greeting.interruptible = False
            await worker.queue_frames([greeting])
        else:
            await worker.queue_frames([LLMRunFrame()])

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport, client):
        log.add("client_disconnected", ending_by_bot=ending)
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        write_user_log(f"===== CALL ENDED [{now}] | call_uuid: {artifacts.call_id} =====")
        artifacts.finish()
        # Form submit nahi hua (user ne kaat diya / form nahi hai) toh Laravel ko status bhejo
        await report_if_unsubmitted(state, artifacts.user_spoke())
        await runner.cancel()

    try:
        await runner.run()
    except Exception:
        log.add("fatal_error", message="runner.run() crashed")
        logger.exception(f"[{artifacts.call_id}] run_bot crashed")
        raise
    finally:
        if watchdog_task:
            watchdog_task.cancel()
        # Pipeline band ho chuki hai, recording file save ho chuki hai.
        # (user ne kaata ho ya bot ne, dono raaste yahin aate hain)
        artifacts.finish()
        summary = {
            "submitted": state.submitted,
            "submit_attempts": state.submit_attempts,
            "callback_at": state.callback_at,
            "forced_status": state.forced_status,
            "user_spoke": artifacts.user_spoke(),
            "turns": len(artifacts.messages),
            **log.summary(),
        }
        log.add("call_summary", **summary)
        ended_iso = datetime.now(IST).isoformat()
        store.update_call(
            attempt_id=state.attempt_id,
            status="completed",
            result_status=fallback_status(state, artifacts.user_spoke()),
            submitted=state.submitted,
            form_data_json=state.form_data,
            callback_at=state.callback_at,
            duration_seconds=int(log.elapsed()),
            transcript_json=artifacts.messages,
            transcript_text=transcript_text(artifacts.messages),
            summary_json=summary,
            recording_path=str(artifacts.recording_path) if artifacts.recording_saved else None,
            ended_at=ended_iso,
        )
        try:
            (LOG_DIR / "events" / f"{artifacts.call_id}.summary.json").write_text(
                json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        except Exception as e:
            logger.warning(f"summary file write failed: {e}")

        extra = summary if os.getenv("SEND_CALL_SUMMARY", "").lower() in ("1", "true", "yes") else None
        await finalize_call(
            state,
            artifacts.call_id,
            artifacts.messages,
            artifacts.started_at,
            artifacts.recording_path if artifacts.recording_saved else None,
            extra=extra,
        )


async def bot(runner_args: RunnerArguments):
    """Main bot entry point."""
    body = getattr(runner_args, "body", None) or {}

    stt_key = "SARVAM_API_KEY" if stt_provider_name() == "sarvam" else "DEEPGRAM_API_KEY"
    required_env = (
        "GOOGLE_API_KEY",
        stt_key,
        "CARTESIA_API_KEY",
        "LARAVEL_BASE_URL",
        "AUTOCRM_AGENT_TOKEN",
    )
    missing_env = [key for key in required_env if not os.getenv(key)]
    if missing_env:
        raise RuntimeError("Missing required environment variables: " + ", ".join(missing_env))

    store = get_store()
    attempt_id = body.get("attempt_id") or body.get("call_uuid")
    agent_id = body.get("agent_id")
    if not agent_id:
        store.add_event("bot", "bad_request", attempt_id=attempt_id, run_id=body.get("run_id"),
                        data={"error": "agent_id nahi aaya", "body_keys": list(body)})
        raise RuntimeError("agent_id /start body me nahi aaya (ya body decode nahi hui)")

    # Config pehle laao, kyunki noise_filter transport banane se pehle chahiye
    try:
        config = await fetch_agent_config(
            agent_id, build_variables(body), run_id=body.get("run_id"), attempt_id=attempt_id
        )
    except Exception as e:
        logger.error(f"Agent config nahi mila: {e}")
        # Call connect ho chuki hai par bot chal nahi sakta: flow ko retry path pe bhejo
        store.update_call(attempt_id=attempt_id, run_id=body.get("run_id"), status="failed", result_status="failed", end_reason=f"config_fetch: {e}"[:300])
        await post_call_status(body.get("run_id"), "failed", attempt_id=attempt_id)
        raise

    if not (config.get("voice_settings") or {}).get("voice_id") and not os.getenv("CARTESIA_VOICE_ID"):
        raise RuntimeError("Voice ID nahi hai: agent ke voice settings ya CARTESIA_VOICE_ID set karo")

    noise_filter = make_noise_filter(config)
    transport_params = {
        "plivo": lambda: FastAPIWebsocketParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            audio_in_filter=noise_filter,
        ),
    }

    # create_transport telephony provider detect karke Plivo serializer banata hai
    # (PLIVO_AUTH_ID / PLIVO_AUTH_TOKEN use karta hai).
    transport = await create_transport(runner_args, transport_params)

    await run_bot(transport, runner_args.handle_sigint, body, config)


if __name__ == "__main__":
    from pipecat.runner.run import main

    main()
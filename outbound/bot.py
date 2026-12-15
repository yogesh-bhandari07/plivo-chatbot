#
# Copyright (c) 2025, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""bot.py - config-driven voice agent for Indian outbound calls."""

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
from pipecat.frames.frames import (
    Frame,
    InterruptionFrame,
    LLMRunFrame,
    TextFrame,
    TranscriptionFrame,
    TTSSpeakFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response import LLMFullResponseAggregator
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.processors.audio.audio_buffer_processor import AudioBufferProcessor
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.runner.types import RunnerArguments
from pipecat.runner.utils import create_transport
from pipecat.services.cartesia.tts import CartesiaTTSService, GenerationConfig
from pipecat.services.deepgram.stt import DeepgramSTTService
from pipecat.services.google.llm import GoogleLLMService
from pipecat.transports.base_transport import BaseTransport
from pipecat.transports.websocket.fastapi import FastAPIWebsocketParams
from pipecat.workers.runner import WorkerRunner

try:
    from pipecat.adapters.llm.schemas.tools_schema import ToolsSchema
except ImportError:
    from pipecat.adapters.schemas.tools_schema import ToolsSchema

try:
    from google.genai.types import ThinkingConfig
except ImportError:
    ThinkingConfig = None

from agent_config import (
    CallState,
    build_tools,
    fetch_agent_config,
    finalize_call,
    make_callback_handler,
    make_end_handler,
    make_submit_handler,
    post_call_status,
    report_if_unsubmitted,
)

load_dotenv(override=True)

# ---------------------------------------------------------------------------
# Logs, transcripts, and recordings
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).parent
LOG_DIR = BASE_DIR / "logs"
CALL_LOG_DIR = LOG_DIR / "calls"
TRANSCRIPT_DIR = LOG_DIR / "transcripts"
RECORDING_DIR = BASE_DIR / "recordings"

for directory in (LOG_DIR, CALL_LOG_DIR, TRANSCRIPT_DIR, RECORDING_DIR):
    directory.mkdir(parents=True, exist_ok=True)

USER_INPUT_LOG_FILE = LOG_DIR / "user_inputs.log"
IST = timezone(timedelta(hours=5, minutes=30))


def write_user_log(line: str):
    """Append one line to the legacy plain-text call log."""
    with open(USER_INPUT_LOG_FILE, "a", encoding="utf-8") as log_file:
        log_file.write(line + "\n")


def safe_filename(value: str) -> str:
    """Return a filesystem-safe identifier for call-specific files."""
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", value or "")
    return cleaned[:120] or str(uuid.uuid4())


def add_call_log_sink(call_id: str) -> int:
    """Create an isolated per-call log file under logs/calls/<call_id>.log."""
    log_path = CALL_LOG_DIR / f"{call_id}.log"
    return logger.add(
        str(log_path),
        level="INFO",
        format="{time:YYYY-MM-DD HH:mm:ss.SSS} | {level:<7} | {message}",
        filter=lambda record: record["extra"].get("call_id") == call_id,
        enqueue=True,
    )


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

    def add_message(self, role: str, text: str):
        """Append a complete user or assistant utterance to the JSON transcript."""
        clean_text = (text or "").strip()
        if not clean_text:
            return
        self.messages.append(
            {"role": role, "text": clean_text, "timestamp": datetime.now(IST).isoformat()}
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


class CallEventLogger(FrameProcessor):
    """Log final STT transcriptions and user interruptions."""

    def __init__(self, artifacts: CallArtifacts, state: CallState):
        super().__init__()
        self.artifacts = artifacts
        self.state = state

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if isinstance(frame, InterruptionFrame):
            logger.info("EVENT: user interrupted bot")

        elif isinstance(frame, TranscriptionFrame):
            text = (frame.text or "").strip()
            if text:
                self.state.current_turn_spoke = False
                now = datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S")
                write_user_log(f"[{now}] USER: {text}")
                self.artifacts.add_message("user", text)
                logger.info(f"USER: {text}")

        await self.push_frame(frame, direction)


class AssistantTurnTracker(FrameProcessor):
    """Track whether the LLM emitted spoken text in the current turn."""

    def __init__(self, state: CallState):
        super().__init__()
        self.state = state

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if isinstance(frame, TextFrame) and (frame.text or "").strip():
            self.state.current_turn_spoke = True

        await self.push_frame(frame, direction)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def make_noise_filter(config: dict):
    """Enable RNNoise incoming audio filter when configured on the agent."""
    if not config.get("noise_filter"):
        return None
    try:
        from pipecat.audio.filters.rnnoise_filter import RNNoiseFilter

        logger.info("Noise filter: RNNoise enabled")
        return RNNoiseFilter()
    except Exception as e:
        logger.warning(f"Noise filter requested but unavailable ({e}); continuing without it")
        return None


def make_vad() -> SileroVADAnalyzer:
    """Tune Silero VAD for 8kHz Indian telephony with background noise."""
    params = VADParams(
        confidence=float(os.getenv("VAD_CONFIDENCE", "0.75")),
        min_volume=float(os.getenv("VAD_MIN_VOLUME", "0.6")),
        start_secs=float(os.getenv("VAD_START_SECS", "0.2")),
        stop_secs=float(os.getenv("VAD_STOP_SECS", "0.7")),
    )
    return SileroVADAnalyzer(params=params)


def build_variables(body: dict) -> dict:
    """Merge Laravel variables with legacy top-level keys (user_name, provider)."""
    variables = {k: body[k] for k in ("user_name", "provider") if body.get(k)}
    variables.update(body.get("variables") or {})
    return variables


# ---------------------------------------------------------------------------
# Bot
# ---------------------------------------------------------------------------
async def run_bot(transport: BaseTransport, handle_sigint: bool, body: dict, config: dict):
    user_name = body.get("user_name") or "Unknown"
    phone_number = body.get("phone_number") or "Unknown"

    vs = config.get("voice_settings") or {}
    opening_line = (config.get("opening_line") or "").strip()

    artifacts = CallArtifacts(body)
    state = CallState(
        run_id=body.get("run_id"),
        agent_id=config.get("agent_id"),
        form=config.get("form"),
        ai_call_id=body.get("ai_call_id"),
    )

    sink_id = add_call_log_sink(artifacts.call_id)

    with logger.contextualize(call_id=artifacts.call_id):
        # ---- LLM ----
        llm_settings_kwargs = {
            "model": config.get("llm_model") or "gemini-2.5-flash",
            "system_instruction": config["system_prompt"],
        }
        thinking_budget = int(os.getenv("GEMINI_THINKING_BUDGET", "128"))
        if ThinkingConfig and thinking_budget > 0:
            llm_settings_kwargs["thinking"] = ThinkingConfig(thinking_budget=thinking_budget)

        llm = GoogleLLMService(
            api_key=os.getenv("GOOGLE_API_KEY"),
            settings=GoogleLLMService.Settings(**llm_settings_kwargs),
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

        logger.info(
            f"CALL INIT | call_uuid={artifacts.call_id} run={state.run_id} "
            f"agent={state.agent_id} ai_call={state.ai_call_id} user={user_name} "
            f"phone={phone_number} tools={[t.name for t in tools]} has_form={bool(state.form)}"
        )

        # ---- STT ----
        stt = DeepgramSTTService(
            api_key=os.getenv("DEEPGRAM_API_KEY"),
            settings=DeepgramSTTService.Settings(
                model="nova-3",
                language="multi",
                smart_format=True,
                endpointing=int(os.getenv("DEEPGRAM_ENDPOINTING_MS", "300")),
            ),
        )

        # ---- TTS ----
        tts = CartesiaTTSService(
            api_key=os.getenv("CARTESIA_API_KEY"),
            settings=CartesiaTTSService.Settings(
                model=os.getenv("CARTESIA_MODEL", "sonic-3.6"),
                voice=vs.get("voice_id") or os.getenv("CARTESIA_VOICE_ID"),
                language=None,
                generation_config=GenerationConfig(
                    speed=float(vs.get("speed") or os.getenv("CARTESIA_SPEED", "0.90")),
                    volume=float(os.getenv("CARTESIA_VOLUME", "1.0")),
                    emotion=vs.get("emotion") or os.getenv("CARTESIA_EMOTION", "content"),
                ),
            ),
        )

        call_event_logger = CallEventLogger(artifacts, state)
        assistant_turn_tracker = AssistantTurnTracker(state)
        assistant_text_logger = LLMFullResponseAggregator()

        @assistant_text_logger.event_handler("on_completion")
        async def on_assistant_completion(aggregator, completion: str, completed: bool):
            clean = (completion or "").strip()
            if clean:
                artifacts.add_message("assistant", clean)
                write_user_log(f"[BOT] {clean}")
                logger.info(f"BOT: {clean}")

        audio_buffer = AudioBufferProcessor(
            sample_rate=8000, num_channels=2, buffer_size=0, auto_start_recording=True
        )

        @audio_buffer.event_handler("on_audio_data")
        async def on_audio_data(buffer, audio: bytes, sample_rate: int, num_channels: int):
            artifacts.save_recording(audio, sample_rate, num_channels)

        @audio_buffer.event_handler("on_recording_started")
        async def on_recording_started(buffer):
            logger.info(f"Audio recording started for call {artifacts.call_id}")

        @audio_buffer.event_handler("on_recording_stopped")
        async def on_recording_stopped(buffer):
            logger.info(f"Audio recording stopped for call {artifacts.call_id}")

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
        user_aggregator, assistant_aggregator = LLMContextAggregatorPair(
            context,
            user_params=LLMUserAggregatorParams(vad_analyzer=make_vad()),
        )

        pipeline = Pipeline(
            [
                transport.input(),
                stt,
                call_event_logger,
                user_aggregator,
                llm,
                assistant_turn_tracker,
                assistant_text_logger,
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
        )

        runner = WorkerRunner(handle_sigint=handle_sigint)
        await runner.add_workers(worker)

        @transport.event_handler("on_client_connected")
        async def on_client_connected(transport, client):
            logger.info("EVENT: client connected, starting conversation")
            now = datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S")
            write_user_log(
                f"\n===== CALL STARTED [{now}] | call_uuid: {artifacts.call_id} | run: {state.run_id} "
                f"| name: {user_name} | phone: {phone_number} ====="
            )
            if opening_line:
                artifacts.add_message("assistant", opening_line)
                logger.info(f"BOT (opening): {opening_line}")
                greeting = TTSSpeakFrame(opening_line)
                greeting.interruptible = False
                await worker.queue_frames([greeting])
            else:
                await worker.queue_frames([LLMRunFrame()])

        @transport.event_handler("on_client_disconnected")
        async def on_client_disconnected(transport, client):
            if not state.end_reason:
                state.end_reason = "caller_disconnected"
            logger.info(f"EVENT: client disconnected | end_reason={state.end_reason}")
            now = datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S")
            write_user_log(f"===== CALL ENDED [{now}] | call_uuid: {artifacts.call_id} =====")
            artifacts.finish()
            await report_if_unsubmitted(state, artifacts.user_spoke(), artifacts.call_id)
            await runner.cancel()

        try:
            await runner.run()
        finally:
            artifacts.finish()
            await report_if_unsubmitted(state, artifacts.user_spoke(), artifacts.call_id)
            await finalize_call(
                state,
                artifacts.call_id,
                artifacts.messages,
                artifacts.started_at,
                artifacts.recording_path if artifacts.recording_saved else None,
            )
            logger.info(
                f"CALL SUMMARY | call_uuid={artifacts.call_id} run={state.run_id} "
                f"ai_call={state.ai_call_id} submitted={state.submitted} "
                f"status_reported={state.status_reported} user_spoke={artifacts.user_spoke()} "
                f"messages={len(artifacts.messages)} end_reason={state.end_reason or 'pipeline_finished'}"
            )
            logger.remove(sink_id)


async def bot(runner_args: RunnerArguments):
    """Main bot entry point."""
    body = getattr(runner_args, "body", None) or {}

    required_env = (
        "GOOGLE_API_KEY",
        "DEEPGRAM_API_KEY",
        "CARTESIA_API_KEY",
        "LARAVEL_BASE_URL",
        "AUTOCRM_AGENT_TOKEN",
    )
    missing_env = [key for key in required_env if not os.getenv(key)]
    if missing_env:
        raise RuntimeError("Missing required environment variables: " + ", ".join(missing_env))

    agent_id = body.get("agent_id")
    if not agent_id:
        raise RuntimeError("agent_id missing in /start body")

    try:
        config = await fetch_agent_config(agent_id, build_variables(body))
    except Exception as e:
        logger.error(f"Failed to fetch agent config: {e}")
        await post_call_status(
            body.get("run_id"),
            "failed",
            call_uuid=body.get("call_uuid"),
            ai_call_id=body.get("ai_call_id"),
        )
        raise

    if not (config.get("voice_settings") or {}).get("voice_id") and not os.getenv("CARTESIA_VOICE_ID"):
        raise RuntimeError("Voice ID missing: configure agent voice_settings or CARTESIA_VOICE_ID")

    noise_filter = make_noise_filter(config)
    transport_params = {
        "plivo": lambda: FastAPIWebsocketParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            audio_in_filter=noise_filter,
        ),
    }

    transport = await create_transport(runner_args, transport_params)
    await run_bot(transport, runner_args.handle_sigint, body, config)


if __name__ == "__main__":
    from pipecat.runner.run import main

    main()
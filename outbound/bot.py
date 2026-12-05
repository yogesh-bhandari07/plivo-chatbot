#
# Copyright (c) 2025, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""bot.py - config-driven voice agent.

Prompt, opening line, tools, form aur voice settings sab Laravel (AutoCRM) se aate hain.
/start body me chahiye: agent_id, run_id, variables (aur phone_number, user_name...).
"""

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
from pipecat.frames.frames import Frame, LLMRunFrame, TranscriptionFrame, TTSSpeakFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.audio.audio_buffer_processor import AudioBufferProcessor
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response import LLMFullResponseAggregator
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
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
except ImportError:  # purane pipecat versions
    from pipecat.adapters.schemas.tools_schema import ToolsSchema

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

# Required .env values:
# GOOGLE_API_KEY, DEEPGRAM_API_KEY, CARTESIA_API_KEY
# LARAVEL_BASE_URL, AUTOCRM_AGENT_TOKEN, AUTOCRM_WEBHOOK_SECRET (optional)
# CARTESIA_VOICE_ID   (agar agent ke voice settings me voice_id nahi hai)
# Optional: CARTESIA_MODEL, CARTESIA_SPEED, CARTESIA_VOLUME, CARTESIA_EMOTION
# Optional VAD tuning (noise se bot beech me na ruke): VAD_CONFIDENCE=0.8  VAD_MIN_VOLUME=0.7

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


def write_user_log(line: str):
    """Append one line to the legacy plain-text call log."""
    with open(USER_INPUT_LOG_FILE, "a", encoding="utf-8") as log_file:
        log_file.write(line + "\n")


def safe_filename(value: str) -> str:
    """Return a filesystem-safe identifier for call-specific files."""
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", value or "")
    return cleaned[:120] or str(uuid.uuid4())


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


class UserInputLogger(FrameProcessor):
    """Save final STT transcriptions to both text log and call JSON transcript."""

    def __init__(self, artifacts: CallArtifacts):
        super().__init__()
        self.artifacts = artifacts

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if isinstance(frame, TranscriptionFrame):
            text = (frame.text or "").strip()
            if text:
                now = datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S")
                write_user_log(f"[{now}] USER: {text}")
                self.artifacts.add_message("user", text)
                logger.info(f"User said: {text}")

        await self.push_frame(frame, direction)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def make_noise_filter(config: dict):
    """Agent me noise_filter on ho toh caller ki incoming audio saaf karo (RNNoise).

    Install: pip install "pipecat-ai[rnnoise]"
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


def build_variables(body: dict) -> dict:
    """Laravel ke bheje variables + purane top-level keys (user_name, provider)."""
    variables = {k: body[k] for k in ("user_name", "provider") if body.get(k)}
    variables.update(body.get("variables") or {})
    return variables


# ---------------------------------------------------------------------------
# Bot
# ---------------------------------------------------------------------------
async def run_bot(transport: BaseTransport, handle_sigint: bool, body: dict, config: dict):
    user_name = body.get("user_name") or "Unknown"
    phone_number = body.get("phone_number") or "Unknown"
    logger.info(f"Call details: agent={config.get('agent_id')} run={body.get('run_id')} user={user_name}")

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

    # ---- LLM ----
    llm = GoogleLLMService(
        api_key=os.getenv("GOOGLE_API_KEY"),
        settings=GoogleLLMService.Settings(
            model=config.get("llm_model") or "gemini-2.5-flash",
            system_instruction=config["system_prompt"],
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
    logger.info(f"Tools: {[t.name for t in tools]}")

    # ---- STT ----
    # nova-3 + "multi" understands Hindi and English (Hinglish) in the same call
    stt = DeepgramSTTService(
        api_key=os.getenv("DEEPGRAM_API_KEY"),
        settings=DeepgramSTTService.Settings(model="nova-3", language="multi"),
    )

    # ---- TTS ----
    # language=None: call English se shuru hoti hai aur caller ki language follow karti hai.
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

    user_input_logger = UserInputLogger(artifacts)
    assistant_text_logger = LLMFullResponseAggregator()

    @assistant_text_logger.event_handler("on_completion")
    async def on_assistant_completion(aggregator, completion: str, completed: bool):
        if completion and completion.strip():
            artifacts.add_message("assistant", completion)
            write_user_log(f"[BOT] {completion.strip()}")

    # Stereo WAV: caller ek channel, bot dusra.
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
    user_aggregator, assistant_aggregator = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(vad_analyzer=make_vad()),
    )

    pipeline = Pipeline(
        [
            transport.input(),
            stt,
            user_input_logger,
            user_aggregator,
            llm,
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
        logger.info("Starting outbound call conversation")
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        write_user_log(
            f"\n===== CALL STARTED [{now}] | call_uuid: {artifacts.call_id} | run: {state.run_id} "
            f"| name: {user_name} | phone: {phone_number} ====="
        )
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
        logger.info("Outbound call ended")
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        write_user_log(f"===== CALL ENDED [{now}] | call_uuid: {artifacts.call_id} =====")
        artifacts.finish()
        # Form submit nahi hua (user ne kaat diya / form nahi hai) toh Laravel ko status bhejo
        await report_if_unsubmitted(state, artifacts.user_spoke())
        await runner.cancel()

    try:
        await runner.run()
    finally:
        # Pipeline band ho chuki hai, recording file save ho chuki hai.
        # (user ne kaata ho ya bot ne, dono raaste yahin aate hain)
        artifacts.finish()
        await finalize_call(
            state,
            artifacts.call_id,
            artifacts.messages,
            artifacts.started_at,
            artifacts.recording_path if artifacts.recording_saved else None,
        )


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
        raise RuntimeError("agent_id /start body me nahi aaya")

    # Config pehle laao, kyunki noise_filter transport banane se pehle chahiye
    try:
        config = await fetch_agent_config(agent_id, build_variables(body))
    except Exception as e:
        logger.error(f"Agent config nahi mila: {e}")
        # Call connect ho chuki hai par bot chal nahi sakta: flow ko retry path pe bhejo
        await post_call_status(body.get("run_id"), "failed")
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
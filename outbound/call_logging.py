"""call_logging.py - har call ka poora event log, sirf user input nahi.

Teen jagah likhta hai:
  logs/events/<call_id>.jsonl   -> har event ek line (machine readable, debugging ke liye best)
  logs/bot.log                  -> loguru ka rotating text log (poori service ki)
  logs/user_inputs.log          -> purana human-readable log (compatible rakha hai)

Kya log hota hai (call_id ke saath):
  STT interim + final (language ke saath), user bola/chup hua, bot bola/chup hua, interruption,
  LLM ka poora jawab, tool call + result, TTS start/stop, TTS language switch,
  latency metrics (TTFB, processing), token usage, har error, idle/voicemail/timeout guards,
  call ka end reason aur final state.
"""

from __future__ import annotations

import json
import time
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

from loguru import logger
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    CancelFrame,
    EndFrame,
    ErrorFrame,
    FunctionCallInProgressFrame,
    FunctionCallResultFrame,
    InterimTranscriptionFrame,
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    MetricsFrame,
    TranscriptionFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    TTSUpdateSettingsFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.observers.base_observer import BaseObserver, FramePushed

IST = timezone(timedelta(hours=5, minutes=30))
MAX_FIELD_CHARS = 1500


def _clip(value, limit: int = MAX_FIELD_CHARS):
    if isinstance(value, str) and len(value) > limit:
        return value[:limit] + f"...(+{len(value) - limit} chars)"
    return value


def _jsonable(value):
    """Kuch bhi ho (pydantic, enum, dataclass), JSON me daal do."""
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        return _clip(value)
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(v) for v in value]
    if hasattr(value, "model_dump"):
        try:
            return _jsonable(value.model_dump())
        except Exception:
            pass
    return _clip(str(value))


class CallEventLog:
    """Ek call ka event stream. Har add() ek JSONL line + ek loguru line likhta hai."""

    def __init__(self, call_id: str, log_dir: Path, context: dict | None = None, sink=None):
        self.call_id = call_id
        self.sink = sink  # sink(event, record): har event SQLite store me bhi jaata hai
        self.path = log_dir / "events" / f"{call_id}.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._t0 = time.monotonic()
        self.counts: Counter = Counter()
        self.latencies: dict[str, list[float]] = {}
        self.errors: list[str] = []
        self.add("call_log_started", **(context or {}))

    def elapsed(self) -> float:
        return round(time.monotonic() - self._t0, 3)

    def add(self, event: str, **data) -> None:
        self.counts[event] += 1
        record = {
            "ts": datetime.now(IST).isoformat(timespec="milliseconds"),
            "t": self.elapsed(),
            "call": self.call_id,
            "event": event,
            **{k: _jsonable(v) for k, v in data.items()},
        }
        try:
            with open(self.path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        except Exception as e:  # logging kabhi call nahi girayega
            logger.warning(f"event log write failed: {e}")

        if self.sink:
            try:
                self.sink(event, record)
            except Exception as e:
                logger.warning(f"event sink failed: {e}")

        short = ", ".join(f"{k}={_clip(str(v), 160)}" for k, v in data.items())
        if event == "error" or event.endswith("_error"):
            self.errors.append(short)
            logger.error(f"[{self.call_id}] {event} {short}")
        else:
            logger.info(f"[{self.call_id}] {event} {short}")

    def record_latency(self, name: str, seconds: float) -> None:
        self.latencies.setdefault(name, []).append(float(seconds))

    def summary(self) -> dict:
        def stats(values: list[float]) -> dict:
            ordered = sorted(values)
            return {
                "n": len(ordered),
                "avg": round(sum(ordered) / len(ordered), 3),
                "p95": round(ordered[min(len(ordered) - 1, int(len(ordered) * 0.95))], 3),
                "max": round(ordered[-1], 3),
            }

        return {
            "duration_s": self.elapsed(),
            "event_counts": dict(self.counts),
            "latency": {k: stats(v) for k, v in self.latencies.items() if v},
            "errors": self.errors[-20:],
        }


class CallEventObserver(BaseObserver):
    """Pipeline ke saare frames dekhta hai aur kaam ke events CallEventLog me daalta hai.

    Har frame pipeline ke har hop par dobara dikhta hai, isliye sirf first_push par log karte hain.
    """

    def __init__(self, log: CallEventLog):
        super().__init__()
        self.log = log
        self._llm_text: list[str] = []
        self._llm_started_at: float | None = None

    async def on_push_frame(self, data: FramePushed):
        if not getattr(data, "first_push", True):
            return
        frame = data.frame
        log = self.log

        if isinstance(frame, InterimTranscriptionFrame):
            log.add("stt_interim", text=frame.text, language=frame.language)
        elif isinstance(frame, TranscriptionFrame):
            log.add("stt_final", text=frame.text, language=frame.language)
        elif isinstance(frame, UserStartedSpeakingFrame):
            log.add("user_speech_start")
        elif isinstance(frame, UserStoppedSpeakingFrame):
            log.add("user_speech_stop")
        elif isinstance(frame, BotStartedSpeakingFrame):
            log.add("bot_speech_start")
        elif isinstance(frame, BotStoppedSpeakingFrame):
            log.add("bot_speech_stop")
        elif isinstance(frame, InterruptionFrame):
            log.add("interruption")
        elif isinstance(frame, LLMFullResponseStartFrame):
            self._llm_text = []
            self._llm_started_at = time.monotonic()
            log.add("llm_start")
        elif isinstance(frame, LLMTextFrame):
            self._llm_text.append(frame.text or "")
        elif isinstance(frame, LLMFullResponseEndFrame):
            took = round(time.monotonic() - self._llm_started_at, 3) if self._llm_started_at else None
            log.add("llm_response", text="".join(self._llm_text).strip(), took_s=took)
            self._llm_text = []
            self._llm_started_at = None
        elif isinstance(frame, FunctionCallInProgressFrame):
            log.add("tool_call", name=frame.function_name, args=frame.arguments)
        elif isinstance(frame, FunctionCallResultFrame):
            log.add("tool_result", name=frame.function_name, result=frame.result, error=frame.error)
        elif isinstance(frame, TTSStartedFrame):
            log.add("tts_start")
        elif isinstance(frame, TTSStoppedFrame):
            log.add("tts_stop")
        elif isinstance(frame, TTSUpdateSettingsFrame):
            log.add("tts_settings_update", delta=frame.delta or frame.settings)
        elif isinstance(frame, MetricsFrame):
            for item in frame.data or []:
                kind = type(item).__name__
                payload = _jsonable(item)
                log.add("metrics", kind=kind, **(payload if isinstance(payload, dict) else {"value": payload}))
                value = payload.get("value") if isinstance(payload, dict) else None
                processor = payload.get("processor", "") if isinstance(payload, dict) else ""
                if isinstance(value, (int, float)) and kind in ("TTFBMetricsData", "ProcessingMetricsData"):
                    log.record_latency(f"{kind}:{processor}", value)
        elif isinstance(frame, ErrorFrame):
            log.add(
                "error",
                message=frame.error,
                fatal=frame.fatal,
                processor=str(frame.processor) if frame.processor else None,
            )
        elif isinstance(frame, EndFrame):
            log.add("pipeline_end", frame="EndFrame")
        elif isinstance(frame, CancelFrame):
            log.add("pipeline_end", frame="CancelFrame")
"""Assembles the long-lived Pipecat pipeline of one voice session.

``transport.input() -> control -> persistence gate -> stt -> transcripts
-> user aggregator -> context sync -> llm -> context sync -> tts
-> reply binding -> wire events -> transport.output() -> captions settled
-> assistant aggregator``

Captions (``assistant_text``) are sent after sentence synthesis completes and
urgently, independently of audio playback, which the output transport paces in
real time. The transport records successful caption writes and snapshots
pending captions when it processes an interruption.

Turn boundaries come either from a VAD analyzer in the user aggregator
(``speech.turn_detection=vad``: the user turn starts on speech and ends after a
pause once a transcript arrived) or from the client (``user_started_speaking`` /
``user_stopped_speaking``) through Pipecat's external turn strategies. Either
way the user aggregator, interruption handling and the assistant aggregator are
stock Pipecat; only the OneCX pieces (control, persistence gate, wire events,
persistence) are custom.

The pipeline is one *run* of a voice session: a disconnect ends it, and a
resume or an STT restart builds a new one with fresh services.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable

from fastapi import WebSocket
from pipecat.adapters.schemas.tools_schema import ToolsSchema
from pipecat.audio.vad.vad_analyzer import VADAnalyzer
from pipecat.frames.frames import (
    BotSpeakingFrame,
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    InterimTranscriptionFrame,
    OutputTransportMessageUrgentFrame,
    TranscriptionFrame,
    TTSTextFrame,
    UserSpeakingFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.processors.frame_processor import FrameProcessor
from pipecat.transports.websocket.fastapi import (
    FastAPIWebsocketParams,
    FastAPIWebsocketTransport,
)
from pipecat.turns.user_stop import SpeechTimeoutUserTurnStopStrategy
from pipecat.turns.user_turn_strategies import ExternalUserTurnStrategies, UserTurnStrategies

from onecx_pipecat.config import Settings
from onecx_pipecat.pipeline.captions import (
    CaptionLedger,
    CaptionWebsocketOutputTransport,
    install_caption_transport,
)
from onecx_pipecat.pipeline.entries import EntryWriter
from onecx_pipecat.pipeline.persistence import attach_persistence
from onecx_pipecat.pipeline.processors import PersistenceGate, SessionControl, WireEvents
from onecx_pipecat.pipeline.serializer import OnecxFrameSerializer
from onecx_pipecat.protocol import Command, EndReason, ErrorEvent, Event

_ERROR_MESSAGES = {
    "stt_failed": "speech recognition failed",
    "llm_failed": "language model failed",
    "tts_failed": "speech synthesis failed",
}


_ACTIVITY_FRAMES = (
    BotSpeakingFrame,
    UserSpeakingFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)


def build_llm_context(
    system_prompt: str, history: list[dict[str, str]], tools: ToolsSchema
) -> LLMContext:
    return LLMContext(
        messages=[{"role": "system", "content": system_prompt}, *history],
        **({"tools": tools} if tools.standard_tools else {}),
    )


def set_system_prompt(context: LLMContext, system_prompt: str) -> None:
    """Replace the system message at the head of ``context``; the rest of the history is kept."""
    context.set_messages([{"role": "system", "content": system_prompt}, *context.messages[1:]])


def build_voice_pipeline(
    *,
    websocket: WebSocket,
    session_id: str,
    settings: Settings,
    context: LLMContext,
    llm: FrameProcessor,
    stt: FrameProcessor,
    tts: FrameProcessor,
    writer: EntryWriter,
    key_prefix: str,
    dispatch: Callable[[Command], Awaitable[list[Event]]],
    fatal_context_failure: Callable[[Exception], Awaitable[None]],
    limit_exceeded: Callable[[EndReason], None] | None = None,
    vad_analyzer: VADAnalyzer | None = None,
    on_disconnected: Callable[[], None] | None = None,
    on_stt_unusable: Callable[[], bool] | None = None,
    on_user_turn_started: Callable[[], None] | None = None,
) -> PipelineWorker:
    sample_rate = settings.speech.sample_rate_hz
    transport = FastAPIWebsocketTransport(
        websocket,
        FastAPIWebsocketParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            audio_in_sample_rate=sample_rate,
            audio_out_sample_rate=sample_rate,
            audio_out_auto_silence=False,
            audio_out_end_silence_secs=0,
            serializer=OnecxFrameSerializer(sample_rate, settings.pipeline.max_audio_message_bytes),
        ),
    )

    async def emit(event: Event) -> None:
        await worker.queue_frame(OutputTransportMessageUrgentFrame(message=event.model_dump()))

    aggregators = LLMContextAggregatorPair(context, user_params=_user_params(vad_analyzer))
    user, assistant = aggregators.user(), aggregators.assistant()
    captions = CaptionLedger()
    install_caption_transport(transport, captions)
    assert isinstance(transport.output(), CaptionWebsocketOutputTransport)
    context_in, context_out, reply_binding = attach_persistence(
        user,
        assistant,
        writer,
        emit,
        key_prefix=key_prefix,
        captions=captions,
        context=context,
        fatal_context_failure=fatal_context_failure,
    )
    if on_user_turn_started is not None:

        @user.event_handler("on_user_turn_started")
        async def on_turn_started(_aggregator, _strategy) -> None:
            on_user_turn_started()

    pipeline = Pipeline(
        [
            transport.input(),
            SessionControl(
                dispatch,
                emit,
                audio_too_large=(lambda: limit_exceeded("audio_message_too_large"))
                if limit_exceeded
                else None,
            ),
            PersistenceGate(lambda: writer.blocked),
            stt,
            WireEvents(urgent=(InterimTranscriptionFrame, TranscriptionFrame)),
            user,
            context_in,
            llm,
            context_out,
            tts,
            reply_binding,
            WireEvents(
                urgent=(
                    BotStartedSpeakingFrame,
                    BotStoppedSpeakingFrame,
                    UserStartedSpeakingFrame,
                    UserStoppedSpeakingFrame,
                    TTSTextFrame,
                ),
            ),
            transport.output(),
            captions.settled,
            assistant,
        ]
    )
    worker = PipelineWorker(
        pipeline,
        params=PipelineParams(audio_in_sample_rate=sample_rate, audio_out_sample_rate=sample_rate),
        enable_rtvi=False,
        idle_timeout_secs=settings.pipeline.idle_timeout_secs or None,
        # Activity is VAD speech, bot speech and user turns. Client turn detection
        # (push-to-talk) has no VAD, so without the turn frames it would look idle.
        idle_timeout_frames=_ACTIVITY_FRAMES,
        # The session ends itself, with a typed outcome, from ``on_idle_timeout``.
        cancel_on_idle_timeout=False,
    )

    @worker.event_handler("on_idle_timeout")
    async def on_idle_timeout(_worker) -> None:
        if limit_exceeded is not None:
            limit_exceeded("session_idle_timeout")

    sources = {id(stt): "stt_failed", id(llm): "llm_failed", id(tts): "tts_failed"}

    @worker.event_handler("on_pipeline_error")
    async def on_pipeline_error(_worker, frame) -> None:
        code = sources.get(id(frame.processor))
        if code is None:
            return
        # A failed recognition drops only that utterance: the session keeps
        # running and the next one is recognized again. When the STT service
        # gave up for good, the session restarts the run with a fresh one and
        # reports the failure itself, since this run is about to end.
        if (
            code == "stt_failed"
            and on_stt_unusable is not None
            and not stt.is_usable
            and on_stt_unusable()
        ):
            return
        await emit(
            ErrorEvent(code=code, message=_ERROR_MESSAGES[code], retryable=code == "stt_failed")
        )

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(_transport, _websocket) -> None:
        if on_disconnected is not None:
            on_disconnected()
        await worker.cancel(reason="client_disconnected")

    return worker


def _user_params(vad_analyzer: VADAnalyzer | None) -> LLMUserAggregatorParams:
    if vad_analyzer is None:
        return LLMUserAggregatorParams(user_turn_strategies=ExternalUserTurnStrategies())
    # Default start strategies (VAD, transcription); the turn stops after a
    # pause once a transcript arrived, without loading a turn-detection model.
    return LLMUserAggregatorParams(
        vad_analyzer=vad_analyzer,
        user_turn_strategies=UserTurnStrategies(stop=[SpeechTimeoutUserTurnStopStrategy()]),
    )

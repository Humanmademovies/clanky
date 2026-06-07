#
# SPDX-License-Identifier: BSD 2-Clause License
#
"""Clanky - Pipecat voice agent, 100% local (Whisper + LM Studio + Kokoro)."""
import os
from pathlib import Path

from dotenv import load_dotenv
from loguru import logger
from pipecat.audio.vad.silero import SileroVADAnalyzer
import re
from pipecat.frames.frames import LLMRunFrame, LLMTextFrame, LLMFullResponseStartFrame
from pipecat.processors.frame_processor import FrameProcessor, FrameDirection
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.runner.types import RunnerArguments, SmallWebRTCRunnerArguments
from pipecat.services.whisper.stt import WhisperSTTService
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.services.kokoro.tts import KokoroTTSService
from pipecat.transcriptions.language import Language
from pipecat.transports.base_transport import BaseTransport, TransportParams
from pipecat.transports.smallwebrtc.connection import SmallWebRTCConnection
from pipecat.transports.smallwebrtc.transport import SmallWebRTCTransport
from pipecat.workers.runner import WorkerRunner
from pipecat.runner.types import WebSocketRunnerArguments
from pipecat.transports.websocket.fastapi import (
    FastAPIWebsocketTransport,
    FastAPIWebsocketParams,
)
from raw_serializer import RawPCMSerializer

_EMOJI = re.compile(r"^\s*([\U0001F300-\U0001FAFF\U00002600-\U000027BF])\s*")


class ExpressionExtractor(FrameProcessor):
    def __init__(self, send_emotion):
        super().__init__()
        self._send_emotion = send_emotion
        self._armed = False

    async def process_frame(self, frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, LLMFullResponseStartFrame):
            self._armed = True
        if isinstance(frame, LLMTextFrame) and self._armed:
            match = _EMOJI.match(frame.text)
            if match:
                await self._send_emotion(match.group(1))
                frame.text = frame.text[match.end():]
                self._armed = False
                if not frame.text:
                    return
        await self.push_frame(frame, direction)

load_dotenv(override=True)


async def run_bot(transport: BaseTransport):
    logger.info("Starting bot")

    # STT — Whisper local
    stt = WhisperSTTService(
        model="medium",
        device="cuda",
        compute_type="int8",
        language=Language.FR,
    )

    # TTS — Kokoro local
    tts = KokoroTTSService(
        settings=KokoroTTSService.Settings(
            voice="ff_siwis",
            language="fr-fr",
        ),
    )

    # LLM — LM Studio (OpenAI-compatible), sur la même machine
    llm = OpenAILLMService(
        base_url="http://192.168.1.120:1234/v1",
        api_key="lm-studio",            # ignoré par LM Studio, mais doit être non vide
        model="google/gemma-4-e4b",             # <-- mets l'ID renvoyé par: curl http://localhost:1234/v1/models
    )

    context = LLMContext()
    context.add_message(
        {
            "role": "system",
            "content": (
                "Tu es Clanky, un compagnon IA qui parle à voix haute en français. "
                "Commence TOUJOURS ta réponse par un seul emoji de visage qui exprime ton émotion "
                "(par exemple 😊 🤔 😮 😢 😎 😐), suivi d'un espace, puis ta réponse. "
                "Tes réponses seront lues par une synthèse vocale : après l'emoji initial, "
                "pas d'autres emojis, pas de listes, pas de mise en forme. "
                "Réponds brièvement et naturellement."
            ),
        }
    )
    user_aggregator, assistant_aggregator = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(
            vad_analyzer=SileroVADAnalyzer(),
        ),
    )

    async def send_emotion(emoji: str):
        logger.info(f"Clanky expression: {emoji}")
        await worker.rtvi.send_server_message({"type": "emotion", "emoji": emoji})

    expression = ExpressionExtractor(send_emotion=send_emotion)

    pipeline = Pipeline(
        [
            transport.input(),
            stt,
            user_aggregator,
            llm,
            expression,
            tts,
            transport.output(),
            assistant_aggregator,
        ]
    )

    worker = PipelineWorker(
        pipeline,
        params=PipelineParams(
            enable_metrics=True,
            enable_usage_metrics=True,
        ),
        observers=[],
    )

    @worker.rtvi.event_handler("on_client_ready")
    async def on_client_ready(rtvi):
        context.add_message(
            {"role": "user", "content": "Présente-toi brièvement."}
        )
        await worker.queue_frames([LLMRunFrame()])

    @transport.event_handler("on_client_connected")
    async def on_client_connected(transport, client):
        logger.info("Client connected")

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport, client):
        logger.info("Client disconnected")
        await worker.cancel()

    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)
    await runner.run()


async def bot(runner_args: RunnerArguments):
    transport = None

    match runner_args:
        case SmallWebRTCRunnerArguments():
            webrtc_connection: SmallWebRTCConnection = runner_args.webrtc_connection
            transport = SmallWebRTCTransport(
                webrtc_connection=webrtc_connection,
                params=TransportParams(
                    audio_in_enabled=True,
                    audio_out_enabled=True,
                ),
            )
        case WebSocketRunnerArguments():
            transport = FastAPIWebsocketTransport(
                websocket=runner_args.websocket,
                params=FastAPIWebsocketParams(
                    audio_in_enabled=True,
                    audio_out_enabled=True,
                    audio_in_sample_rate=16000,
                    audio_out_sample_rate=16000,
                    serializer=RawPCMSerializer(sample_rate=16000),
                ),
            )

        case _:
            logger.error(f"Unsupported runner arguments type: {type(runner_args)}")
            return

    await run_bot(transport)



if __name__ == "__main__":
    from pipecat.runner.run import main
    main()
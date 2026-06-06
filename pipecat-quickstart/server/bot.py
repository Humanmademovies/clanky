#
# SPDX-License-Identifier: BSD 2-Clause License
#
"""Clanky - Pipecat voice agent, 100% local (Whisper + LM Studio + Kokoro)."""
import os
from pathlib import Path

_nv = Path(__file__).parent / ".venv" / "Lib" / "site-packages" / "nvidia"
for _sub in ("cublas", "cudnn"):
    _bin = _nv / _sub / "bin"
    if _bin.is_dir():
        os.add_dll_directory(str(_bin))

from dotenv import load_dotenv
from loguru import logger
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.frames.frames import LLMRunFrame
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

load_dotenv(override=True)


async def run_bot(transport: BaseTransport):
    logger.info("Starting bot")

    # STT — Whisper local
    stt = WhisperSTTService(
        model="medium",
        device="cuda",
        compute_type="float16",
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
        base_url="http://localhost:1234/v1",
        api_key="lm-studio",            # ignoré par LM Studio, mais doit être non vide
        model="google/gemma-4-e4b",             # <-- mets l'ID renvoyé par: curl http://localhost:1234/v1/models
    )

    context = LLMContext()
    context.add_message(
        {
            "role": "system",
            "content": (
                "Tu es Clanky, un compagnon IA qui parle à voix haute en français. "
                "Tes réponses seront lues par une synthèse vocale : pas d'emojis, "
                "pas de listes, pas de mise en forme. Réponds brièvement et naturellement."
            ),
        }
    )

    user_aggregator, assistant_aggregator = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(
            vad_analyzer=SileroVADAnalyzer(),
        ),
    )

    pipeline = Pipeline(
        [
            transport.input(),
            stt,
            user_aggregator,
            llm,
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
        case _:
            logger.error(f"Unsupported runner arguments type: {type(runner_args)}")
            return

    await run_bot(transport)


if __name__ == "__main__":
    from pipecat.runner.run import main
    main()
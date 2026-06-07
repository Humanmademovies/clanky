"""Sérialiseur PCM brut + émotion JSON pour la T-QT."""
import json

from pipecat.frames.frames import (
    Frame,
    InputAudioRawFrame,
    OutputAudioRawFrame,
    OutputTransportMessageFrame,
    OutputTransportMessageUrgentFrame,
    StartFrame,
)
from pipecat.serializers.base_serializer import FrameSerializer


class RawPCMSerializer(FrameSerializer):
    def __init__(self, sample_rate: int = 16000):
        super().__init__()
        self._sample_rate = sample_rate

    async def setup(self, frame: StartFrame):
        pass

    async def serialize(self, frame: Frame) -> str | bytes | None:
        # Audio sortant (TTS) → octets bruts
        if isinstance(frame, OutputAudioRawFrame):
            return frame.audio
        # Émotion → texte JSON (la T-QT le lira comme message texte)
        if isinstance(frame, (OutputTransportMessageFrame, OutputTransportMessageUrgentFrame)):
            msg = frame.message
            if isinstance(msg, dict) and msg.get("type") == "emotion":
                return json.dumps(msg)
        return None

    async def deserialize(self, data: str | bytes) -> Frame | None:
        # Octets entrants = PCM du micro
        if isinstance(data, (bytes, bytearray)):
            return InputAudioRawFrame(
                audio=bytes(data),
                sample_rate=self._sample_rate,
                num_channels=1,
            )
        return None
"""Sérialiseur PCM brut + image d'émotion pour la T-QT.

Protocole binaire (préfixe 1 octet) :
  0x01 + PCM 16 bits 16 kHz mono  -> audio
  0x02 + 96*96 RGB565 big-endian  -> image d'émotion
"""
from pipecat.frames.frames import (
    Frame,
    InputAudioRawFrame,
    OutputAudioRawFrame,
    OutputTransportMessageFrame,
    OutputTransportMessageUrgentFrame,
    StartFrame,
)
from pipecat.serializers.base_serializer import FrameSerializer

from emoji_render import render_emoji_rgb565

TYPE_AUDIO = b"\x01"
TYPE_IMAGE = b"\x02"


class RawPCMSerializer(FrameSerializer):
    def __init__(self, sample_rate: int = 16000):
        super().__init__()
        self._sample_rate = sample_rate

    async def setup(self, frame: StartFrame):
        pass

    async def serialize(self, frame: Frame) -> str | bytes | None:
        # Audio sortant (TTS) -> 0x01 + octets PCM
        if isinstance(frame, OutputAudioRawFrame):
            return TYPE_AUDIO + frame.audio

        # Émotion -> rendu emoji en pixels -> 0x02 + RGB565
        if isinstance(frame, (OutputTransportMessageFrame, OutputTransportMessageUrgentFrame)):
            msg = frame.message
            if isinstance(msg, dict) and msg.get("type") == "emotion":
                emoji = msg.get("emoji", "")
                if emoji:
                    pixels = render_emoji_rgb565(emoji)
                    return TYPE_IMAGE + pixels
        return None

    async def deserialize(self, data: str | bytes) -> Frame | None:
        # Octets entrants = PCM du micro (la T-QT n'envoie que de l'audio)
        if isinstance(data, (bytes, bytearray)):
            return InputAudioRawFrame(
                audio=bytes(data),
                sample_rate=self._sample_rate,
                num_channels=1,
            )
        return None
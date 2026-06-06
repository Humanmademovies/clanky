from pipecat.services.whisper.stt import WhisperSTTService
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.services.kokoro.tts import KokoroTTSService
from pipecat.transcriptions.language import Language

stt = WhisperSTTService(model="small", language=Language.FR)

llm = OpenAILLMService(
    base_url="http://192.168.1.120:1234/v1",
    api_key="lm-studio",          # LM Studio ignore la valeur, mais elle doit être non vide
    model="google/gemma-4-31b",   # celui renvoyé par le curl de l'étape 0
)

tts = KokoroTTSService(
    voice_id="ff_siwis",
    params=KokoroTTSService.InputParams(language=Language.FR),
)
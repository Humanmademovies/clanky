# Base CUDA 12 + cuDNN : fournit cublas/cudnn au niveau système
# (supprime le besoin du LD_LIBRARY_PATH bricolé en natif)
FROM nvidia/cuda:12.2.2-cudnn8-runtime-ubuntu22.04

# Dépendances système :
# - espeak-ng : phonémisation FR pour Kokoro
# - libgl1 / libglib2.0-0 : requis par OpenCV (cv2), importé par le transport WebRTC
# - git / curl : outils de build
RUN apt-get update && apt-get install -y --no-install-recommends \
    espeak-ng \
    libgl1 \
    libglib2.0-0 \
    fonts-noto-color-emoji \
    git \
    curl \
    && rm -rf /var/lib/apt/lists/*

# uv
RUN curl -LsSf https://astral.sh/uv/install.sh | sh
ENV PATH="/root/.local/bin:${PATH}"

# On épingle Python 3.13 (version validée ; évite la dérive vers 3.14)
RUN uv python install 3.13

WORKDIR /app/server

# Dépendances d'abord (cache Docker) — le .venv local est exclu via .dockerignore
COPY server/pyproject.toml server/uv.lock* ./
RUN uv sync --no-install-project --python 3.13

# Puis le code
COPY server/ ./

# Cache des modèles Whisper/Kokoro (monté en volume via compose)
ENV HF_HOME=/app/models

EXPOSE 7860

CMD ["uv", "run", "--python", "3.13", "bot.py", "--host", "0.0.0.0"]
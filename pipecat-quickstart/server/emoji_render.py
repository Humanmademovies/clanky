"""Rendu d'un emoji en pixels RGB565 (big-endian) pour l'écran T-QT."""
import struct
from PIL import Image, ImageDraw, ImageFont

_FONT_PATH = "/usr/share/fonts/truetype/noto/NotoColorEmoji.ttf"
_NATIVE_SIZE = 109          # seule taille bitmap dispo dans NotoColorEmoji
_TARGET = 96                # taille finale affichée sur l'ecran
_BG = (0, 0, 0)             # fond noir

# Police chargée une seule fois
_font = ImageFont.truetype(_FONT_PATH, _NATIVE_SIZE)


def render_emoji_rgb565(emoji: str) -> bytes:
    """Retourne 96*96*2 = 18432 octets, RGB565 big-endian, fond noir."""
    # 1. Rendu sur un canvas a la taille native du glyphe
    img = Image.new("RGB", (_NATIVE_SIZE, _NATIVE_SIZE), _BG)
    draw = ImageDraw.Draw(img)
    draw.text(
        (_NATIVE_SIZE // 2, _NATIVE_SIZE // 2),
        emoji,
        font=_font,
        anchor="mm",
        embedded_color=True,
    )

    # 2. Redimensionnement vers la taille ecran
    img = img.resize((_TARGET, _TARGET), Image.LANCZOS)

    # 3. Conversion RGB888 -> RGB565 big-endian
    out = bytearray()
    for (r, g, b) in img.getdata():
        rgb565 = ((r & 0xF8) << 8) | ((g & 0xFC) << 3) | (b >> 3)
        out += struct.pack(">H", rgb565)   # >H = big-endian unsigned short

    return bytes(out)
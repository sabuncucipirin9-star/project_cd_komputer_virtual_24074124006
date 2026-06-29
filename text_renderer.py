import os

import cv2
import numpy as np

import config

try:
    from PIL import Image, ImageDraw, ImageFont
    _PIL_OK = True
except ImportError:
    _PIL_OK = False

_font_cache = {}


def _load_font(size):
    """Load & cache font TTF custom pada ukuran (px) tertentu.

    Return None kalau Pillow tidak terinstall atau file font tidak
    ditemukan, supaya pemanggil otomatis fallback ke font bawaan OpenCV.
    """

    if not _PIL_OK:
        return None

    path = config.CUSTOM_FONT_PATH

    if not path or not os.path.isfile(path):
        return None

    key = (path, size)

    if key not in _font_cache:
        try:
            _font_cache[key] = ImageFont.truetype(path, size)
        except Exception:
            _font_cache[key] = False 

    font = _font_cache[key]

    return font if font else None


def custom_font_active():
    """True kalau font custom berhasil dimuat dan akan dipakai untuk render."""

    return _load_font(config.TEXT_SIZE["DEFAULT"]) is not None


def text_size(text, size):
    """Ukur lebar & tinggi teks (px) sesuai font yang sedang aktif sekarang.

    Dipakai untuk menengahkan label di tombol keyboard, dsb.
    """

    font = _load_font(size)

    if font is not None:
        bbox = font.getbbox(text)
        return bbox[2] - bbox[0], bbox[3] - bbox[1]

    scale = size / 32.0
    (width, height), _ = cv2.getTextSize(
        text, config.FONT_FACE, scale, config.FONT_THICKNESS
    )
    return width, height


def draw_texts(frame, items):
    """Gambar banyak teks sekaligus dalam SATU kali konversi PIL<->OpenCV
    (bukan per teks), supaya tidak membebani FPS.

    items: list of dict, masing-masing:
        text  : str
        pos   : (x, y)  -> pojok kiri-atas kotak teks
        size  : ukuran font dalam piksel
        color : (B, G, R)

    Kalau font custom tidak tersedia, otomatis fallback ke cv2.putText
    (font Hershey bawaan OpenCV) satu per satu.
    """

    if not items:
        return frame

    if not custom_font_active():

        for item in items:

            scale = item["size"] / 32.0
            x, y = item["pos"]

            baseline_y = y + item["size"]

            cv2.putText(
                frame, item["text"], (x, baseline_y),
                config.FONT_FACE, scale, item["color"], config.FONT_THICKNESS
            )

        return frame

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    draw = ImageDraw.Draw(pil_img)

    for item in items:

        font = _load_font(item["size"])
        b, g, r = item["color"]

        draw.text(item["pos"], item["text"], font=font, fill=(r, g, b))

    result_rgb = np.array(pil_img)
    frame[:, :, :] = cv2.cvtColor(result_rgb, cv2.COLOR_RGB2BGR)

    return frame

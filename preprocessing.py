import cv2
import numpy as np

import config


def enhance(gray_img):
    """Tahap 1: Image Enhancement via Histogram Equalization.

    Meratakan histogram supaya kontras citra tangan lebih baik,
    terutama membantu pada kondisi cahaya kurang merata.
    """

    return cv2.equalizeHist(gray_img)


def detect_edges(enhanced_img):
    """Tahap 2: Edge Detection via Canny.

    Dijalankan pada citra HASIL enhancement (bukan citra mentah),
    supaya tepi jari/tangan yang terdeteksi lebih bersih.
    """

    return cv2.Canny(enhanced_img, threshold1=50, threshold2=150)


def preprocess_for_model(bgr_crop, img_size=None, return_stages=False):
    """Ubah crop tangan (BGR, ukuran bebas) jadi tensor input CNN.

    Parameters
    ----------
    bgr_crop : np.ndarray
        Hasil crop bounding box tangan, format BGR (langsung dari OpenCV).
    img_size : int, optional
        Ukuran sisi persegi target. Default: config.GESTURE_IMG_SIZE.
    return_stages : bool
        Kalau True, ikut mengembalikan citra tiap tahap (untuk visualisasi
        pipeline di UI / laporan), bukan cuma tensor akhirnya.

    Returns
    -------
    Kalau return_stages=False:
        np.ndarray shape (img_size, img_size, 2), dtype float32, range [0,1]
    Kalau return_stages=True:
        (tensor, dict_stages) dengan dict_stages berisi:
            "resized_gray", "enhanced", "edges" (semua uint8, 2D)
    """

    if img_size is None:
        img_size = config.GESTURE_IMG_SIZE

    if bgr_crop is None or bgr_crop.size == 0:
        raise ValueError("bgr_crop kosong/None -- tidak bisa diproses.")

    resized = cv2.resize(bgr_crop, (img_size, img_size), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)

    enhanced = enhance(gray)
    edges = detect_edges(enhanced)

    stacked = np.stack([enhanced, edges], axis=-1).astype(np.float32) / 255.0

    if return_stages:
        stages = {
            "resized_gray": gray,
            "enhanced": enhanced,
            "edges": edges,
        }
        return stacked, stages

    return stacked

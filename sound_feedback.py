import sys
import threading

try:
    import winsound
    _SOUND_AVAILABLE = sys.platform == "win32"
except ImportError:
    _SOUND_AVAILABLE = False


def _click_sound():
    try:
        winsound.MessageBeep(winsound.MB_OK)
    except Exception:
        pass


def _toggle_sound():
    try:
        winsound.MessageBeep(winsound.MB_ICONASTERISK)
    except Exception:
        pass


def play_click():
    """Mainkan bunyi klik singkat untuk feedback tombol ditekan.

    Dijalankan di thread terpisah (non-blocking) supaya tidak menahan
    loop utama kamera/deteksi tangan.
    """

    if not _SOUND_AVAILABLE:
        return

    threading.Thread(target=_click_sound, daemon=True).start()


def play_toggle():
    """Bunyi sedikit berbeda untuk aksi toggle (misal SHIFT ON/OFF)."""

    if not _SOUND_AVAILABLE:
        return

    threading.Thread(target=_toggle_sound, daemon=True).start()
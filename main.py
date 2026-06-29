import time
from collections import deque

import cv2
import numpy as np

import config
import text_renderer
import gesture_classifier
from hand_tracker import HandTracker, crop_bbox
from keyboard_ui import VirtualKeyboard
from desktop_typing import press
from sound_feedback import play_click, play_toggle


def build_panel_items(frame, typed_text, os_typing_enabled, shift_active):
    """Gambar latar panel teks (shape, langsung ke frame) dan kembalikan
    daftar item teks untuk panel tersebut (dirender belakangan, dibatch)."""

    h, w, _ = frame.shape

    panel_y1 = h - 70
    panel_y2 = h - 20

    overlay = frame.copy()
    cv2.rectangle(overlay, (20, panel_y1), (w - 20, panel_y2), config.BLACK, -1)
    cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)

    cv2.rectangle(frame, (20, panel_y1), (w - 20, panel_y2), config.WHITE, 1)

    shown_text = typed_text[-40:] if typed_text else "(mulai mengetik dengan pinch...)"

    os_text = "OS TYPING: ON (t)" if os_typing_enabled else "OS TYPING: OFF (t)"
    os_color = config.GREEN if os_typing_enabled else config.RED

    shift_text = "SHIFT: ON" if shift_active else "SHIFT: OFF"
    shift_color = config.ORANGE if shift_active else config.GRAY

    panel_size = config.TEXT_SIZE["PANEL"]
    status_size = config.TEXT_SIZE["STATUS"]

    return [
        {"text": shown_text, "pos": (30, panel_y2 - 15 - panel_size), "size": panel_size, "color": config.WHITE},
        {"text": os_text, "pos": (20, panel_y1 - 15 - status_size), "size": status_size, "color": os_color},
        {"text": shift_text, "pos": (260, panel_y1 - 15 - status_size), "size": status_size, "color": shift_color},
        {"text": "Kalibrasi:k Pipeline:v Hapus:c Keluar:q", "pos": (440, panel_y1 - 15 - status_size), "size": status_size, "color": config.WHITE},
    ]


def draw_pinch_indicator(frame, position, progress, pinch_active):
    """Menggambar lingkaran indikator pinch di ujung telunjuk.

    - Belum pinch  : lingkaran outline abu-abu kosong.
    - Sedang pinch : arc hijau yang mengisi sesuai `progress` (0..1).
    - Progress penuh (klik terdaftar): lingkaran kuning solid sesaat.
    """

    radius = 18

    if not pinch_active:
        cv2.circle(frame, position, radius, config.GRAY, 2)
        return

    if progress >= 1.0:
        cv2.circle(frame, position, radius, config.YELLOW, -1)
    else:
        angle = int(360 * progress)
        cv2.ellipse(
            frame, position, (radius, radius), -90, 0, angle,
            config.GREEN, 3
        )
        cv2.circle(frame, position, 3, config.WHITE, -1)


def resolve_char(hover_key, shift_active):
    """Menentukan karakter persis yang harus dikirim ke OS & ditampilkan,
    berdasarkan tombol yang diklik dan status SHIFT saat ini."""

    if hover_key.isdigit() and shift_active:
        return config.SYMBOL_MAP.get(hover_key, hover_key)

    if hover_key.isalpha():
        return hover_key if shift_active else hover_key.lower()

    return hover_key


def build_pipeline_window(crop, gesture_result, cnn_ready):
    """Bangun citra jendela visualisasi pipeline (Tahap 4 UAS):
    Original -> Enhanced (Tahap 1) -> Edges (Tahap 2) -> Prediksi CNN (Tahap 3).
    """

    panel = 160

    def blank_with_text(lines, n_cols=3):
        img = np.zeros((panel, panel * n_cols, 3), dtype=np.uint8)
        y = panel // 2 - 10 * (len(lines) - 1)
        for line in lines:
            cv2.putText(img, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, config.WHITE, 1)
            y += 22
        return img

    if not cnn_ready:
        return blank_with_text([
            "Model gesture CNN belum dilatih.",
            "Jalankan: collect_gesture_data.py",
            "lalu: train_gesture_cnn.py",
        ])

    if crop is None or gesture_result is None or "stages" not in gesture_result:
        return blank_with_text(["Tangan tidak terdeteksi..."])

    stages = gesture_result["stages"]

    original_resized = cv2.resize(crop, (panel, panel))
    enhanced_bgr = cv2.cvtColor(cv2.resize(stages["enhanced"], (panel, panel)), cv2.COLOR_GRAY2BGR)
    edges_bgr = cv2.cvtColor(cv2.resize(stages["edges"], (panel, panel)), cv2.COLOR_GRAY2BGR)

    combined = np.hstack([original_resized, enhanced_bgr, edges_bgr])

    for i, col_name in enumerate(["1.ORIGINAL", "2.ENHANCED", "3.EDGES"]):
        cv2.putText(combined, col_name, (i * panel + 8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, config.YELLOW, 1)

    label_text = f"PREDIKSI: {gesture_result['class_name'].upper()} ({gesture_result['confidence']*100:.0f}%)"
    cv2.putText(combined, label_text, (8, panel - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.55, config.GREEN, 2)

    return combined


def main():

    tracker = HandTracker()
    keyboard = VirtualKeyboard()

    cap = cv2.VideoCapture(config.CAMERA_ID)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)

    if not cap.isOpened():
        print("Kamera tidak dapat dibuka.")
        return

    typed_text = ""
    os_typing_enabled = True
    shift_active = False
    show_pipeline = False

    pinch_threshold = config.PINCH_DISTANCE

    hand_states = {}

    flash_keys = set()
    flash_expiry = {}

    calibrating = False
    calib_start_time = 0.0
    calib_samples = []
    calib_message = ""
    calib_message_until = 0.0

    prev_time = time.time()

    while True:

        success, frame = cap.read()

        if not success:
            print("Gagal membaca frame dari kamera.")
            break

        frame = cv2.flip(frame, 1)

        frame, hands = tracker.find_hands(frame)

        now = time.time()

        cnn_ready = gesture_classifier.is_ready()

        if calibrating:

            elapsed = now - calib_start_time
            remaining = max(config.CALIBRATION_DURATION - elapsed, 0)

            if hands:
                calib_samples.append(hands[0]["distance"])

            calib_items = [
                {
                    "text": "KALIBRASI: rapatkan jempol & telunjuk, tahan...",
                    "pos": (40, 50),
                    "size": config.TEXT_SIZE["CALIB_TITLE"],
                    "color": config.ORANGE,
                },
                {
                    "text": f"Sisa waktu: {remaining:.1f}s   Sample: {len(calib_samples)}",
                    "pos": (40, 85),
                    "size": config.TEXT_SIZE["CALIB_SUB"],
                    "color": config.WHITE,
                },
            ]
            frame = text_renderer.draw_texts(frame, calib_items)

            if elapsed >= config.CALIBRATION_DURATION:

                if calib_samples:
                    raw_threshold = min(calib_samples) * config.CALIBRATION_MULTIPLIER
                    pinch_threshold = max(
                        config.MIN_PINCH_DISTANCE,
                        min(raw_threshold, config.MAX_PINCH_DISTANCE)
                    )
                    calib_message = f"Kalibrasi selesai. Threshold baru: {int(pinch_threshold)}px"
                else:
                    calib_message = "Kalibrasi gagal: tangan tidak terdeteksi. Tekan 'k' lagi."

                calib_message_until = now + 3.0
                calibrating = False

            cv2.imshow("Virtual Keyboard - Pinch to Type", frame)

            key_pressed = cv2.waitKey(1) & 0xFF

            if key_pressed == ord('q'):
                break

            continue 


        hover_keys = []
        active_labels = set()

        pipeline_crop = None
        pipeline_result = None

        for idx, hand in enumerate(hands):

            label = hand["label"]
            active_labels.add(label)

            state = hand_states.setdefault(label, {
                "pinch_start": None,
                "triggered": False,
                "last_click_time": 0.0,
                "pinch_history": deque(maxlen=config.GESTURE_SMOOTHING_FRAMES),
            })

            ix, iy = hand["index"]
            distance = hand["distance"]
            bbox = hand["bbox"]

            hover_key = keyboard.get_hover_key(ix, iy)

            if hover_key is not None:
                hover_keys.append(hover_key)

            crop = crop_bbox(frame, bbox)
            gesture_result = None

            if cnn_ready and crop is not None:
                need_stages = show_pipeline and idx == 0
                gesture_result = gesture_classifier.predict(crop, return_stages=need_stages)

            if gesture_result is not None:
                raw_pinch_now = (
                    gesture_result["class_name"] == "pinch"
                    and gesture_result["confidence"] >= config.GESTURE_CONFIDENCE_THRESHOLD
                )
            else:
                raw_pinch_now = distance < pinch_threshold

            state["pinch_history"].append(raw_pinch_now)
            pinch_active = (
                state["pinch_history"].count(True) >= config.GESTURE_SMOOTHING_MIN_VOTES
            )

            if idx == 0:
                pipeline_crop = crop
                pipeline_result = gesture_result

            progress = 0.0

            if pinch_active:

                if state["pinch_start"] is None:
                    state["pinch_start"] = now
                    state["triggered"] = False

                elapsed_hold = now - state["pinch_start"]
                progress = min(elapsed_hold / config.HOLD_DURATION, 1.0)

                if (
                    progress >= 1.0
                    and not state["triggered"]
                    and hover_key is not None
                    and (now - state["last_click_time"]) > config.CLICK_COOLDOWN
                ):

                    if hover_key == "SHIFT":
                        shift_active = not shift_active
                        play_toggle()

                    else:
                        if hover_key == "SPACE":
                            char_for_buffer = " "
                            if os_typing_enabled:
                                press("SPACE")

                        elif hover_key == "BACKSPACE":
                            typed_text = typed_text[:-1]
                            if os_typing_enabled:
                                press("BACKSPACE")
                            char_for_buffer = None

                        elif hover_key == "ENTER":
                            char_for_buffer = "\n"
                            if os_typing_enabled:
                                press("ENTER")

                        else:
                            char_for_buffer = resolve_char(hover_key, shift_active)
                            if os_typing_enabled:
                                press(char_for_buffer)

                        if char_for_buffer is not None:
                            typed_text += char_for_buffer

                        play_click()

                    state["triggered"] = True
                    state["last_click_time"] = now
                    flash_keys.add(hover_key)
                    flash_expiry[hover_key] = now + 0.15

            else:
                state["pinch_start"] = None
                state["triggered"] = False

            draw_pinch_indicator(frame, (ix, iy), progress, pinch_active)

        for label, state in hand_states.items():
            if label not in active_labels:
                state["pinch_start"] = None
                state["triggered"] = False
                state["pinch_history"].clear()

        for key in list(flash_keys):
            if now > flash_expiry.get(key, 0):
                flash_keys.discard(key)

        active_keys = ["SHIFT"] if shift_active else []

        frame = keyboard.draw(
            frame,
            hover_keys=hover_keys,
            flash_keys=list(flash_keys),
            active_keys=active_keys
        )

        overlay_items = []

        mode_text = "Mode: CNN Gesture" if cnn_ready else "Mode: Fallback (jarak pinch)"
        mode_color = config.GREEN if cnn_ready else config.GRAY

        overlay_items.append({
            "text": mode_text,
            "pos": (20, 20),
            "size": config.TEXT_SIZE["HAND_INFO"],
            "color": mode_color,
        })

        y_offset = 46

        for hand in hands:

            label = hand["label"]
            distance = hand["distance"]

            if cnn_ready:
                info_text = f"{label}: (lihat prediksi CNN, tekan 'v')"
                info_color = config.GRAY
            else:
                pinch_active_disp = distance < pinch_threshold
                info_color = config.GREEN if pinch_active_disp else config.GRAY
                info_text = f"{label}: {int(distance)} / thr {int(pinch_threshold)}"

            overlay_items.append({
                "text": info_text,
                "pos": (20, y_offset),
                "size": config.TEXT_SIZE["HAND_INFO"],
                "color": info_color,
            })

            y_offset += 26

        if calib_message and now < calib_message_until:
            overlay_items.append({
                "text": calib_message,
                "pos": (20, y_offset + 4),
                "size": config.TEXT_SIZE["HAND_INFO"],
                "color": config.ORANGE,
            })

        curr_time = time.time()
        fps = 1 / (curr_time - prev_time) if curr_time != prev_time else 0
        prev_time = curr_time

        overlay_items.append({
            "text": f"FPS: {int(fps)}",
            "pos": (frame.shape[1] - 120, 20),
            "size": config.TEXT_SIZE["FPS"],
            "color": config.YELLOW,
        })

        overlay_items.extend(
            build_panel_items(frame, typed_text, os_typing_enabled, shift_active)
        )

        frame = text_renderer.draw_texts(frame, overlay_items)

        cv2.imshow("Virtual Keyboard - Pinch to Type", frame)

        if show_pipeline:
            pipeline_img = build_pipeline_window(pipeline_crop, pipeline_result, cnn_ready)
            cv2.imshow("Pipeline Visualization (Tahap 1-3)", pipeline_img)

        key_pressed = cv2.waitKey(1) & 0xFF

        if key_pressed == ord('q'):
            break

        elif key_pressed == ord('c'):
            typed_text = ""

        elif key_pressed == ord('t'):
            os_typing_enabled = not os_typing_enabled

        elif key_pressed == ord('k'):
            calibrating = True
            calib_start_time = time.time()
            calib_samples = []

        elif key_pressed == ord('v'):
            show_pipeline = not show_pipeline
            if not show_pipeline:
                cv2.destroyWindow("Pipeline Visualization (Tahap 1-3)")

    cap.release()
    tracker.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
import os
import time

import cv2

import config
from hand_tracker import HandTracker, crop_bbox


def ensure_dataset_dirs():
    for class_name in config.GESTURE_CLASSES:
        path = os.path.join(config.GESTURE_DATASET_DIR, class_name)
        os.makedirs(path, exist_ok=True)


def count_images(class_name):
    path = os.path.join(config.GESTURE_DATASET_DIR, class_name)
    if not os.path.isdir(path):
        return 0
    return len([f for f in os.listdir(path) if f.lower().endswith(".jpg")])


def main():

    ensure_dataset_dirs()

    tracker = HandTracker()

    cap = cv2.VideoCapture(config.CAMERA_ID)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)

    if not cap.isOpened():
        print("Kamera tidak dapat dibuka.")
        return

    active_class_idx = 0
    recording = False

    save_interval = 0.12
    last_save_time = 0.0

    counts = {c: count_images(c) for c in config.GESTURE_CLASSES}

    print("Jumlah gambar saat ini:", counts)

    while True:

        success, frame = cap.read()

        if not success:
            print("Gagal membaca frame dari kamera.")
            break

        frame = cv2.flip(frame, 1)

        frame, hands = tracker.find_hands(frame)

        active_class = config.GESTURE_CLASSES[active_class_idx]

        crop = None

        if hands:

            bbox = hands[0]["bbox"]
            x1, y1, x2, y2 = bbox

            box_color = config.GREEN if recording else config.WHITE
            cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)

            crop = crop_bbox(frame, bbox)

            now = time.time()

            if recording and crop is not None and (now - last_save_time) > save_interval:

                filename = f"{active_class}_{int(now*1000)}.jpg"
                save_path = os.path.join(config.GESTURE_DATASET_DIR, active_class, filename)
                cv2.imwrite(save_path, crop)

                counts[active_class] += 1
                last_save_time = now

        # ===== Overlay info =====
        cv2.putText(
            frame,
            f"Kelas aktif: {active_class.upper()} (tekan 1/2/3 ganti)",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8,
            config.ORANGE, 2
        )

        rec_text = "REKAM (tekan r untuk stop)" if recording else "BERHENTI (tekan r untuk mulai)"
        rec_color = config.GREEN if recording else config.GRAY

        cv2.putText(
            frame,
            rec_text,
            (20, 75),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7,
            rec_color, 2
        )

        y = 110

        for c in config.GESTURE_CLASSES:
            marker = ">> " if c == active_class else "   "
            cv2.putText(
                frame,
                f"{marker}{c}: {counts[c]} gambar",
                (20, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                config.WHITE, 2
            )
            y += 30

        if hands and crop is not None:
            # Tampilkan preview crop kecil di pojok, biar kelihatan persis
            # apa yang akan disimpan ke dataset.
            preview = cv2.resize(crop, (120, 120))
            frame[10:130, frame.shape[1]-130:frame.shape[1]-10] = preview

        cv2.imshow("Pengumpulan Dataset Gesture", frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            break

        elif key == ord('r'):
            recording = not recording

        elif key == ord('1'):
            active_class_idx = 0
            recording = False

        elif key == ord('2'):
            active_class_idx = 1
            recording = False

        elif key == ord('3'):
            active_class_idx = 2
            recording = False

    cap.release()
    tracker.close()
    cv2.destroyAllWindows()

    print("Selesai. Jumlah akhir gambar per kelas:", counts)


if __name__ == "__main__":
    main()

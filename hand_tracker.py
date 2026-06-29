import cv2
import math
import mediapipe as mp

import config


class HandTracker:

    def __init__(self):
        self.mp_hands = mp.solutions.hands

        self.mp_draw = mp.solutions.drawing_utils

        self.mp_style = mp.solutions.drawing_styles

        self.hands = self.mp_hands.Hands(
            static_image_mode=False,          
            max_num_hands=2,                  
            min_detection_confidence=0.7,     
            min_tracking_confidence=0.7       
        )

    def find_hands(self, frame):
        """
        Fungsi untuk mendeteksi tangan pada frame kamera.
        Mengembalikan:
        1. frame yang sudah diberi gambar landmark
        2. data tangan yang terdeteksi
        """

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        results = self.hands.process(rgb)

        output = []

        h, w, _ = frame.shape

        if results.multi_hand_landmarks:

            for hand_landmarks, handedness in zip(
                results.multi_hand_landmarks,
                results.multi_handedness
            ):

                self.mp_draw.draw_landmarks(
                    frame,
                    hand_landmarks,
                    self.mp_hands.HAND_CONNECTIONS,
                    self.mp_style.get_default_hand_landmarks_style(),
                    self.mp_style.get_default_hand_connections_style()
                )

                label = handedness.classification[0].label

                index_tip = hand_landmarks.landmark[8]

                thumb_tip = hand_landmarks.landmark[4]

                cx = int(index_tip.x * w)
                cy = int(index_tip.y * h)

                tx = int(thumb_tip.x * w)
                ty = int(thumb_tip.y * h)

                distance = math.hypot(cx - tx, cy - ty)

                xs = [int(lm.x * w) for lm in hand_landmarks.landmark]
                ys = [int(lm.y * h) for lm in hand_landmarks.landmark]

                pad = config.HAND_BBOX_PADDING

                x1 = max(min(xs) - pad, 0)
                y1 = max(min(ys) - pad, 0)
                x2 = min(max(xs) + pad, w)
                y2 = min(max(ys) + pad, h)

                cv2.circle(frame, (cx, cy), 10, (0, 255, 0), -1)

                cv2.circle(frame, (tx, ty), 10, (255, 0, 255), -1)

                cv2.line(
                    frame,
                    (cx, cy),
                    (tx, ty),
                    (255, 255, 255),
                    2
                )

                output.append({

                    "label": label,

                    "index": (cx, cy),

                    "thumb": (tx, ty),

                    "distance": distance,

                    "bbox": (x1, y1, x2, y2)

                })

        return frame, output

    def close(self):
        self.hands.close()

def crop_bbox(frame, bbox):
    """Crop region frame sesuai bounding box (x1,y1,x2,y2).

    Return None kalau bbox tidak valid (lebar/tinggi <= 0), supaya
    pemanggil bisa skip frame tersebut dengan aman tanpa crash.
    """

    x1, y1, x2, y2 = bbox

    if x2 <= x1 or y2 <= y1:
        return None

    return frame[y1:y2, x1:x2].copy()
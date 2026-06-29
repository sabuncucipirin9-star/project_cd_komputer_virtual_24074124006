import os

import cv2

CAMERA_ID = 0

FRAME_WIDTH = 1280
FRAME_HEIGHT = 720

FONT_FACE = cv2.FONT_HERSHEY_DUPLEX

BUTTON_WIDTH = 55
BUTTON_HEIGHT = 55
BUTTON_GAP = 5

START_X = 625
START_Y = 100

ROW_OFFSETS = [
    0,  # Baris pertama (1-0)
    20, # Baris kedua (Q-P)
    40, # Baris ketiga (A-L)
    60, # Baris keempat (Z-M)
    80  # Baris kelima (SPACE-BACKSPACE-ENTER)
]

_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CUSTOM_FONT_PATH = os.path.join(_BASE_DIR, "fonts", "JetBrainsMono-Regular.ttf")

TEXT_SIZE = {
    "DEFAULT": 26,
    "BACKSPACE": 20,
    "ENTER": 22,
    "SPACE": 22,
    "SHIFT": 20,
    "PANEL": 22,
    "STATUS": 17,
    "HAND_INFO": 19,
    "FPS": 19,
    "CALIB_TITLE": 24,
    "CALIB_SUB": 20,
}

FONT_THICKNESS = 2

LABELS = {
    "BACKSPACE": "DEL",
    "SPACE": "SPACE",
    "ENTER": "ENTER",
    "SHIFT": "SHIFT",
}

SYMBOL_MAP = {
    '1': '!', '2': '@', '3': '#', '4': '$', '5': '%',
    '6': '^', '7': '&', '8': '*', '9': '(', '0': ')',
}

PINCH_DISTANCE = 35

HOLD_DURATION = 0.18

CLICK_COOLDOWN = 0.25

CALIBRATION_DURATION = 2.0

CALIBRATION_MULTIPLIER = 1.6

MIN_PINCH_DISTANCE = 15
MAX_PINCH_DISTANCE = 90

WHITE = (255,255,255)
BLACK = (0,0,0)

GREEN = (0,255,0)
RED = (0,0,255)
BLUE = (255,0,0)

GRAY = (180,180,180)
YELLOW = (0,255,255)
PURPLE = (255,0,255)
ORANGE = (0,140,255)

GESTURE_CLASSES = ["fist", "open", "pinch"]

HAND_BBOX_PADDING = 25

GESTURE_IMG_SIZE = 64

GESTURE_DATASET_DIR = os.path.join(_BASE_DIR, "gesture_dataset")

GESTURE_MODEL_DIR = os.path.join(_BASE_DIR, "models")
GESTURE_MODEL_PATH = os.path.join(GESTURE_MODEL_DIR, "gesture_cnn.h5")
GESTURE_CLASSNAMES_PATH = os.path.join(GESTURE_MODEL_DIR, "class_names.json")

GESTURE_CONFIDENCE_THRESHOLD = 0.90

GESTURE_SMOOTHING_FRAMES = 4
GESTURE_SMOOTHING_MIN_VOTES = 3

KEYBOARD = [

['1','2','3','4','5','6','7','8','9','0'],

['Q','W','E','R','T','Y','U','I','O','P'],

['A','S','D','F','G','H','J','K','L'],

['SHIFT','Z','X','C','V','B','N','M'],

['SPACE','BACKSPACE','ENTER']

]
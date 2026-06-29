import cv2

import config
import text_renderer


class VirtualKeyboard:

    def __init__(self):

        self.buttons = []

        self.create_buttons()

    def create_buttons(self):

        self.buttons.clear()

        y = config.START_Y

        for row_index, row in enumerate(config.KEYBOARD):

            x = config.START_X + config.ROW_OFFSETS[row_index]

            for key in row:

                if key == "SPACE":
                    w = config.BUTTON_WIDTH * 4

                elif key == "BACKSPACE":
                    w = config.BUTTON_WIDTH * 2

                elif key == "ENTER":
                    w = config.BUTTON_WIDTH * 2

                elif key == "SHIFT":
                    w = config.BUTTON_WIDTH * 2

                else:
                    w = config.BUTTON_WIDTH

                self.buttons.append({

                    "key": key,

                    "x": x,

                    "y": y,

                    "w": w,

                    "h": config.BUTTON_HEIGHT

                })

                x += w + config.BUTTON_GAP

            y += config.BUTTON_HEIGHT + config.BUTTON_GAP


    def draw(self, frame, hover_keys=None, flash_keys=None, active_keys=None):

        hover_keys = hover_keys or []
        flash_keys = flash_keys or []
        active_keys = active_keys or []

        overlay = frame.copy()

        for button in self.buttons:

            color = config.WHITE

            if button["key"] in flash_keys:
                color = config.YELLOW

            elif button["key"] in active_keys:
                color = config.ORANGE

            elif button["key"] in hover_keys:
                color = config.GREEN

            cv2.rectangle(
                overlay,
                (button["x"], button["y"]),
                (
                    button["x"] + button["w"],
                    button["y"] + button["h"]
                ),
                color,
                -1
            )

        alpha = 0.6
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

        text_items = []

        for button in self.buttons:

            cv2.rectangle(
                frame,
                (button["x"], button["y"]),
                (
                    button["x"] + button["w"],
                    button["y"] + button["h"]
                ),
                config.BLACK,
                2
            )

            size = config.TEXT_SIZE.get(button["key"], config.TEXT_SIZE["DEFAULT"])

            label = config.LABELS.get(button["key"], button["key"])

            text_w, text_h = text_renderer.text_size(label, size)

            tx = button["x"] + (button["w"] - text_w) // 2
            ty = button["y"] + (button["h"] - text_h) // 2

            text_items.append({
                "text": label,
                "pos": (tx, ty),
                "size": size,
                "color": config.BLACK,
            })

        frame = text_renderer.draw_texts(frame, text_items)

        return frame

    def get_hover_key(self, x, y):

        for button in self.buttons:

            if (button["x"] <= x <= button["x"] + button["w"] and
                button["y"] <= y <= button["y"] + button["h"]):

                return button["key"]

        return None

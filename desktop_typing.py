from pynput.keyboard import Controller, Key

keyboard = Controller()


def press(value):

    if value == "SPACE":
        keyboard.press(Key.space)
        keyboard.release(Key.space)

    elif value == "ENTER":
        keyboard.press(Key.enter)
        keyboard.release(Key.enter)

    elif value == "BACKSPACE":
        keyboard.press(Key.backspace)
        keyboard.release(Key.backspace)

    else:
        keyboard.press(value)
        keyboard.release(value)
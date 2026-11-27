import sys
import time

import cv2
import easyocr
import numpy as np

import config

LETTER_ROWS = ["QWERTYUIOP", "ASDFGHJKL", "ZXCVBNM"]
ROW_START = [2.0, 2.25, 2.75]

LAYOUT = {}
for row, (letters, start) in enumerate(zip(LETTER_ROWS, ROW_START), start=1):
    for i, letter in enumerate(letters):
        LAYOUT[letter] = ((start + i) * config.KEY_PITCH, row * config.KEY_PITCH)
LAYOUT[" "] = (7.0 * config.KEY_PITCH, 4 * config.KEY_PITCH)

reader = easyocr.Reader(["en"], gpu=False, verbose=False)


def find_letter_boxes(gray):
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (31, 31))
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
    _, binary = cv2.threshold(tophat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    count, _, stats, _ = cv2.connectedComponentsWithStats(binary)

    boxes = []
    for x, y, w, h, area in stats[1:count]:
        if area >= 25 and config.LETTER_MIN_HEIGHT <= h <= config.LETTER_MAX_HEIGHT and w <= config.LETTER_MAX_HEIGHT:
            boxes.append((x, y, w, h))
    return boxes


def read_letters(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    letters = []
    for x, y, w, h in find_letter_boxes(gray):
        crop = gray[max(0, y - 8):y + h + 8, max(0, x - 8):x + w + 8]
        crop = cv2.resize(crop, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
        crop = 255 - crop
        result = reader.recognize(crop, allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ", detail=1)
        if result:
            _, text, confidence = result[0]
            if len(text) == 1 and confidence > 0.5:
                letters.append((text, x + w / 2, y + h / 2))
    return letters


def fit_keyboard(letters):
    if len(letters) < 4:
        raise ValueError(f"only {len(letters)} letters were read, need at least 4")
    layout_mm = np.array([LAYOUT[text] for text, _, _ in letters], dtype=float)
    pixels = np.array([(u, v) for _, u, v in letters], dtype=float)

    H, mask = cv2.findHomography(layout_mm, pixels, cv2.RANSAC, 12.0)
    if H is None:
        raise ValueError("the letters read do not fit a keyboard")
    agree = mask.ravel().astype(bool)
    if agree.sum() < 6:
        raise ValueError(f"only {agree.sum()} letters agree with the keyboard layout, need at least 6")
    return H, agree


def layout_to_pixel(H, mm):
    u, v, w = H @ [mm[0], mm[1], 1.0]
    return u / w, v / w


def find_keys(image, text="hello world"):
    start = time.time()
    letters = read_letters(image)
    H, agree = fit_keyboard(letters)
    pixels = {key: layout_to_pixel(H, mm) for key, mm in LAYOUT.items()}
    print(f"read {len(letters)} letters, {agree.sum()} agree with the layout ({time.time() - start:.1f} s)")
    return pixels, draw(image, letters, agree, pixels, text)


def draw(image, letters, agree, pixels, text):
    out = image.copy()
    for (_, u, v), ok in zip(letters, agree):
        cv2.circle(out, (int(u), int(v)), 6, (0, 255, 0) if ok else (0, 0, 255), 2)
    for key in dict.fromkeys(text.upper()):
        if key not in pixels:
            continue
        u, v = pixels[key]
        cv2.circle(out, (int(u), int(v)), 12, (0, 255, 255), 2)
        cv2.putText(out, "SPACE" if key == " " else key, (int(u) + 14, int(v) - 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
    return out


if __name__ == "__main__":
    image = cv2.imread(sys.argv[1])
    pixels, overlay = find_keys(image)
    for key in "HELO WRD":
        print(repr(key), np.round(pixels[key]))
    cv2.imwrite("read_keys_result.png", overlay)
    print("saved read_keys_result.png")

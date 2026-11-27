import argparse
import os
import time

import cv2

import config

HERE = os.path.dirname(os.path.abspath(__file__))


class Camera:
    def __init__(self, index=config.CAMERA_INDEX):
        self.cap = cv2.VideoCapture(index)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open camera {index}. Try: uv run python Python/camera.py --list")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.CAMERA_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.CAMERA_HEIGHT)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        for _ in range(10):
            self.cap.read()

    def read(self):
        ok, frame = self.cap.read()
        if not ok:
            raise RuntimeError("camera read failed")
        return frame

    def snap(self):
        time.sleep(config.SETTLE_S)
        for _ in range(5):
            self.cap.grab()
        return self.read()

    def release(self):
        self.cap.release()


def save_image(image, name):
    folder = os.path.join(HERE, config.CAPTURE_DIR)
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, name)
    cv2.imwrite(path, image)
    print("saved", path)
    return path


def list_cameras():
    for index in range(5):
        cap = cv2.VideoCapture(index)
        if not cap.isOpened():
            continue
        for _ in range(10):
            ok, frame = cap.read()
        if ok:
            print(f"camera {index}")
            cv2.putText(frame, f"index {index}", (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 4)
            cv2.imshow("cameras", frame)
            cv2.waitKey(2000)
        cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()

    if args.list:
        list_cameras()
    else:
        camera = Camera()
        while True:
            cv2.imshow("camera  (s = save, q = quit)", camera.read())
            key = cv2.waitKey(1) & 0xFF
            if key == ord("s"):
                save_image(camera.read(), time.strftime("photo_%H%M%S.png"))
            if key == ord("q"):
                break
        camera.release()
        cv2.destroyAllWindows()

import argparse
import json
import os
import sys

import cv2
import numpy as np

import config
import kinematics
import pinhole
from camera import Camera, save_image

HERE = os.path.dirname(os.path.abspath(__file__))
CALIBRATION_PATH = os.path.join(HERE, config.CALIBRATION_FILE)

STEPS_MM = [0.5, 1.0, 2.0, 5.0, 10.0]
MOVES = {"w": (1, 0, 0), "s": (-1, 0, 0), "a": (0, 1, 0), "d": (0, -1, 0), "r": (0, 0, 1), "f": (0, 0, -1)}
ENTER = (10, 13)


def load_calibration():
    if not os.path.exists(CALIBRATION_PATH):
        return {}
    with open(CALIBRATION_PATH) as f:
        return json.load(f)


def save_calibration(calibration):
    with open(CALIBRATION_PATH, "w") as f:
        json.dump(calibration, f, indent=2)
    print("saved", CALIBRATION_PATH)


def apply_homography(H, pixel):
    u, v, w = np.array(H) @ [pixel[0], pixel[1], 1.0]
    return u / w, v / w


def pixel_to_robot(calibration, pixel):
    x, y = apply_homography(calibration["H"], pixel)
    a, b, c = calibration["plane"]
    z = a * x + b * y + c
    return np.array([x + config.KEY_OFFSET_X, y + config.KEY_OFFSET_Y, z + config.KEY_OFFSET_Z])


def write_lines(image, lines):
    for i, line in enumerate(lines):
        position = (10, 30 + 26 * i)
        cv2.putText(image, line, position, cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 4)
        cv2.putText(image, line, position, cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)


def connect_robot():
    from MyRobot import MyRobot
    return MyRobot(home=True)


def scan():
    calibration = load_calibration()
    robot = connect_robot()
    camera = Camera()
    if "scan_pose_servo" in calibration:
        robot.move_j(*calibration["scan_pose_servo"])

    limp = False
    while True:
        frame = camera.read()
        write_lines(frame, [
            "LIMP - HOLD THE ARM" if limp else "holding",
            "t: limp / hold     p: save this pose     q: quit",
            "Goal: H E L O W R D and the space bar all visible, as big as possible",
        ])
        cv2.imshow("scan pose", frame)
        key = cv2.waitKey(30) & 0xFF

        if key == ord("t"):
            if limp:
                robot.hold_current_pose()
            else:
                robot.torque_off()
            limp = not limp
        elif key == ord("p"):
            if limp:
                robot.hold_current_pose()
                limp = False
            pose = [float(a) for a in robot.read_angles()]
            try:
                robot.move_j(*pose)
            except ValueError as e:
                print("Not saved:", e)
                continue
            save_image(camera.snap(), "scan_pose.png")
            calibration = {"scan_pose_servo": pose}
            save_calibration(calibration)
            print("Scan pose saved. Next: calibrate.py touch")
        elif key == ord("q"):
            break

    camera.release()
    cv2.destroyAllWindows()
    robot.close()


def compute(points):
    pixels = np.array([p["pixel"] for p in points], dtype=float)
    xyz = np.array([p["xyz"] for p in points], dtype=float)

    H, _ = cv2.findHomography(pixels, xyz[:, :2], 0)
    errors = [np.hypot(*(np.array(apply_homography(H, px)) - xy)) for px, xy in zip(pixels, xyz[:, :2])]

    A = np.c_[xyz[:, 0], xyz[:, 1], np.ones(len(xyz))]
    plane, *_ = np.linalg.lstsq(A, xyz[:, 2], rcond=None)
    plane_errors = A @ plane - xyz[:, 2]

    camera_R, camera_position = pinhole.camera_pose(points)
    pinhole_errors = [np.hypot(*(pinhole.hit_plane(camera_R, camera_position, plane, p["pixel"])[:2] - p["xyz"][:2]))
                      for p in points]

    print(f"homography error: rms {np.sqrt(np.mean(np.square(errors))):.1f} mm, max {max(errors):.1f} mm")
    print(f"pinhole error:    rms {np.sqrt(np.mean(np.square(pinhole_errors))):.1f} mm, max {max(pinhole_errors):.1f} mm")
    print(f"camera position: {np.round(camera_position, 1)} mm")
    print(f"keytop plane: z = {plane[0]:.3f} x + {plane[1]:.3f} y + {plane[2]:.1f}, "
          f"rms {np.sqrt(np.mean(plane_errors ** 2)):.1f} mm")
    return {
        "H": H.tolist(),
        "plane": plane.tolist(),
        "camera_R": camera_R.tolist(),
        "camera_position": camera_position.tolist(),
    }


def touch():
    calibration = load_calibration()
    if "scan_pose_servo" not in calibration:
        sys.exit("No scan pose yet. Run: calibrate.py scan")

    robot = connect_robot()
    camera = Camera()
    robot.move_j(*calibration["scan_pose_servo"])
    photo = camera.snap()
    save_image(photo, "scan_pose.png")

    points = []
    click = []
    target = None
    limp = False
    step = 1

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            click[:] = [(x, y)]

    window = "touch calibration"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window, on_mouse)

    while True:
        image = photo.copy()
        for i, p in enumerate(points, start=1):
            u, v = map(int, p["pixel"])
            cv2.circle(image, (u, v), 7, (0, 255, 0), 2)
            cv2.putText(image, str(i), (u + 8, v - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        if click:
            cv2.drawMarker(image, click[0], (0, 0, 255), cv2.MARKER_CROSS, 24, 2)
        write_lines(image, [
            f"points: {len(points)}   step: {STEPS_MM[step]} mm   {'LIMP - HOLD THE ARM' if limp else ''}",
            "1) click a key centre in this photo",
            "2) t: limp, put the stylus on that key by hand, t: hold",
            "3) w/s a/d r/f: move until the tip JUST touches the key   [ ]: step size",
            "4) Enter: record   u: undo   c: compute and save (6-8 points)   q: quit",
        ])
        cv2.imshow(window, image)
        key = cv2.waitKey(50) & 0xFF

        if key == ord("t"):
            if limp:
                robot.hold_current_pose()
                x, y, z = robot.read_tip_xyz()
                target = np.array([x, y, z + 3.0])
                try:
                    robot.move_xyz(*target, timeout_s=2)
                except (kinematics.IKError, ValueError) as e:
                    print("cannot point the stylus down here:", e)
                    target = None
            else:
                robot.torque_off()
            limp = not limp
        elif key == ord("["):
            step = max(0, step - 1)
        elif key == ord("]"):
            step = min(len(STEPS_MM) - 1, step + 1)
        elif chr(key) in MOVES and target is not None and not limp:
            new_target = target + STEPS_MM[step] * np.array(MOVES[chr(key)])
            try:
                robot.move_xyz(*new_target, timeout_s=2)
                target = new_target
            except (kinematics.IKError, ValueError) as e:
                print("cannot move there:", e)
        elif key in ENTER:
            if not click or target is None or limp:
                print("First click the key in the photo, then put the stylus on it.")
                continue
            points.append({"pixel": [float(c) for c in click[0]], "xyz": [float(c) for c in target]})
            print(f"point {len(points)}: pixel {click[0]} -> robot {np.round(target, 1)} mm")
            click.clear()
            try:
                robot.move_xyz(*(target + [0, 0, 15.0]), timeout_s=2)
                target = target + [0, 0, 15.0]
            except (kinematics.IKError, ValueError) as e:
                print("cannot lift 15 mm here, use r to go up:", e)
        elif key == ord("u") and points:
            points.pop()
            print("removed the last point")
        elif key == ord("c"):
            if len(points) < 4:
                print("Need at least 4 points (6-8 is better).")
                continue
            calibration.update(compute(points))
            calibration["touch_points"] = points
            calibration["arm_lengths"] = [config.D1, config.A2, config.A3, config.STYLUS_LENGTH]
            calibration["pitch"] = config.TYPE_PITCH
            save_calibration(calibration)
            robot.move_j(*calibration["scan_pose_servo"])
            print("Next: type_text.py --dry-run")
            break
        elif key == ord("q"):
            break

    camera.release()
    cv2.destroyAllWindows()
    robot.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["scan", "touch"])
    args = parser.parse_args()
    if args.step == "scan":
        scan()
    else:
        touch()

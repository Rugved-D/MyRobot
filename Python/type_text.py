import argparse
import sys
import time

import cv2
import numpy as np

import config
import calibrate
import kinematics
import pinhole
from camera import Camera, save_image


def press(robot, target):
    x, y, z = target
    above = (x, y, z + config.TRAVEL_HEIGHT)
    near = (x, y, z + config.APPROACH_HEIGHT)
    down = (x, y, z - config.PRESS_DEPTH)

    robot.set_speed(config.ROBOT_SPEED)
    robot.move_xyz(*above)
    robot.move_xyz(*near, timeout_s=3)

    robot.set_speed(config.PRESS_SPEED)
    robot.move_xyz(*down, wait=False)
    time.sleep(config.PRESS_HOLD_S)
    robot.move_xyz(*near, timeout_s=1)

    robot.set_speed(config.ROBOT_SPEED)
    robot.move_xyz(*above)


def hover(robot, target, key):
    x, y, z = target
    shift = np.zeros(2)
    robot.set_speed(config.ROBOT_SPEED)
    robot.move_xyz(x, y, z + config.TRAVEL_HEIGHT)
    while True:
        try:
            robot.move_xyz(x + shift[0], y + shift[1], z + config.APPROACH_HEIGHT, timeout_s=3)
        except kinematics.IKError as e:
            print("cannot go there:", e)
        typed = input(f"  above {key!r}, shifted {shift} mm. Type w/a/s/d letters (1 mm each, e.g. dd) "
                      f"+ Enter to move, or just Enter if centred: ").strip().lower()
        if not typed:
            break
        for letter in typed:
            if letter in "wasd":
                shift += calibrate.MOVES[letter][:2]
    robot.move_xyz(x + shift[0], y + shift[1], z + config.TRAVEL_HEIGHT)
    return np.array([shift[0], shift[1], 0.0])


AIM_STEPS_MM = [0.5, 1.0, 2.0, 5.0]


def aim(robot, overlay, pixel, target, key):
    position = np.array(target) + [0, 0, config.APPROACH_HEIGHT]
    step = 1
    robot.set_speed(config.ROBOT_SPEED)
    robot.move_xyz(*(np.array(target) + [0, 0, config.TRAVEL_HEIGHT]))
    robot.move_xyz(*position, timeout_s=3)

    while True:
        image = overlay.copy()
        cv2.circle(image, (int(pixel[0]), int(pixel[1])), 28, (0, 0, 255), 3)
        shift = position - target
        calibrate.write_lines(image, [
            f"key {'SPACE' if key == ' ' else key}   step {AIM_STEPS_MM[step]} mm   "
            f"shift x {shift[0]:+.1f}  y {shift[1]:+.1f}  z {shift[2]:+.1f} mm",
            "w/s a/d: move   r/f: up/down   [ ]: step size",
            "goal: the tip JUST touches the centre of the letter",
            "p: test press straight down   Enter: accept   n: skip key   q: stop",
        ])
        cv2.imshow("aim", image)
        key_code = cv2.waitKey(50) & 0xFF

        if chr(key_code) in calibrate.MOVES:
            new_position = position + AIM_STEPS_MM[step] * np.array(calibrate.MOVES[chr(key_code)])
            try:
                robot.move_xyz(*new_position, timeout_s=2)
                position = new_position
            except (kinematics.IKError, ValueError) as e:
                print("cannot move there:", e)
        elif key_code == ord("["):
            step = max(0, step - 1)
        elif key_code == ord("]"):
            step = min(len(AIM_STEPS_MM) - 1, step + 1)
        elif key_code == ord("p"):
            robot.set_speed(config.PRESS_SPEED)
            robot.move_xyz(*(position - [0, 0, config.PRESS_DEPTH]), wait=False)
            time.sleep(config.PRESS_HOLD_S)
            robot.move_xyz(*position, timeout_s=1)
            robot.set_speed(config.ROBOT_SPEED)
            for _ in range(10):
                cv2.waitKey(20)
        elif key_code in calibrate.ENTER:
            result = position - target
            break
        elif key_code == ord("n"):
            result = None
            break
        elif key_code == ord("q"):
            raise KeyboardInterrupt

    robot.move_xyz(*(position + [0, 0, config.TRAVEL_HEIGHT]))
    return result


def save_offset(shifts):
    mean = np.mean(shifts, axis=0)
    new = {
        "KEY_OFFSET_X": round(config.KEY_OFFSET_X + mean[0], 1),
        "KEY_OFFSET_Y": round(config.KEY_OFFSET_Y + mean[1], 1),
        "KEY_OFFSET_Z": round(config.KEY_OFFSET_Z + mean[2], 1),
    }
    print(f"\nAverage correction over {len(shifts)} letters: "
          f"x {mean[0]:+.1f} mm, y {mean[1]:+.1f} mm, z {mean[2]:+.1f} mm")
    print("New offsets:", "  ".join(f"{name} = {value}" for name, value in new.items()))
    if input("Save them into config.py? [y/N] ").strip().lower() != "y":
        return
    path = calibrate.os.path.join(calibrate.HERE, "config.py")
    with open(path) as f:
        lines = f.read().splitlines()
    for i, line in enumerate(lines):
        for name, value in new.items():
            if line.startswith(name + " ="):
                lines[i] = f"{name} = {value}"
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("saved", path)


def reachable(target):
    x, y, z = target
    for height in (config.TRAVEL_HEIGHT, config.APPROACH_HEIGHT, -config.PRESS_DEPTH):
        try:
            kinematics.ik_servo(x, y, z + height)
        except kinematics.IKError:
            return False
    return True


def click_keys(image, text):
    pixels = {}
    click = []

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            click[:] = [(x, y)]

    window = "click the keys"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window, on_mouse)
    for key in dict.fromkeys(text.upper()):
        click.clear()
        while not click:
            shown = image.copy()
            name = "SPACE BAR" if key == " " else key
            cv2.putText(shown, f"Click the centre of {name}", (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
            cv2.imshow(window, shown)
            cv2.waitKey(50)
        pixels[key] = click[0]
    cv2.destroyWindow(window)
    return pixels


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", default="hello world")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--hover", action="store_true")
    parser.add_argument("--aim", action="store_true")
    parser.add_argument("--image")
    parser.add_argument("--click", action="store_true")
    parser.add_argument("--homography", action="store_true")
    args = parser.parse_args()
    text = args.text.upper()

    calibration = calibrate.load_calibration()
    if "camera_R" not in calibration:
        sys.exit("No calibration yet. Run calibrate.py scan, then calibrate.py touch.")
    if args.homography:
        method, to_robot, other = "homography", calibrate.pixel_to_robot, pinhole.pixel_to_robot
    else:
        method, to_robot, other = "pinhole", pinhole.pixel_to_robot, calibrate.pixel_to_robot
    lengths = [config.D1, config.A2, config.A3, config.STYLUS_LENGTH]
    if calibration.get("arm_lengths", lengths) != lengths:
        sys.exit(f"The arm lengths in config.py changed since calibration "
                 f"(was {calibration['arm_lengths']}, now {lengths}). Run calibrate.py touch again.")

    robot = None
    if not args.dry_run:
        from MyRobot import MyRobot
        robot = MyRobot(home=True)
        if not robot.move_j(*calibration["scan_pose_servo"]):
            print("WARNING: the arm did not reach the scan pose, so the photo may be taken from the wrong place.")

    if args.image:
        photo = cv2.imread(args.image)
        if photo is None:
            sys.exit(f"Could not read the image {args.image}")
    else:
        camera = Camera()
        photo = camera.snap()
        camera.release()
    save_image(photo, "last_scan.png")

    if args.click:
        pixels = click_keys(photo, text)
        overlay = photo.copy()
    else:
        import read_keys
        pixels, overlay = read_keys.find_keys(photo, text)
    save_image(overlay, "plan_overlay.png")

    targets = {}
    print(f"\nPlan for {args.text!r} (pixel -> mm with the {method} model):")
    for key in dict.fromkeys(text):
        if key not in pixels:
            print(f"  {key!r}: not on the keyboard model, skipped")
            continue
        target = to_robot(calibration, pixels[key]) + np.array(config.KEY_FIX.get(key, (0.0, 0.0, 0.0)))
        gap = np.linalg.norm(target[:2] - other(calibration, pixels[key])[:2])
        ok = reachable(target)
        print(f"  {key!r}: pixel {np.round(pixels[key])} -> robot {np.round(target, 1)} mm  "
              f"{'OK' if ok else 'UNREACHABLE'}  (other model differs by {gap:.1f} mm)")
        if ok:
            targets[key] = target

    if robot is None:
        print("\nDry run: nothing moved. Look at Python/captures/plan_overlay.png")
        return

    if input("\nStart? [y/N] ").strip().lower() != "y":
        robot.close()
        return
    adjusting = args.hover or args.aim
    if not adjusting:
        print("Click into the TextEdit window now. Starting in 5 seconds...")
        time.sleep(5)

    keys = list(dict.fromkeys(text)) if adjusting else text
    shifts = []
    try:
        for i, key in enumerate(keys, start=1):
            if key not in targets:
                continue
            print(f"[{i}/{len(keys)}] {key!r}")
            if not adjusting:
                press(robot, targets[key])
                continue
            if args.aim:
                shift = aim(robot, overlay, pixels[key], targets[key], key)
            else:
                shift = hover(robot, targets[key], key)
            if shift is not None and key != " ":
                shifts.append(shift)
        robot.move_j(*calibration["scan_pose_servo"])
        print("Done.")
    except KeyboardInterrupt:
        print("\nStopped. Holding the current pose.")
        robot.hold_current_pose()
    finally:
        cv2.destroyAllWindows()
        robot.close()

    if shifts:
        save_offset(shifts)


if __name__ == "__main__":
    main()

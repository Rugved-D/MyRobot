import json
import math
import os
import sys

import cv2
import numpy as np

import config
import kinematics

HERE = os.path.dirname(os.path.abspath(__file__))
INTRINSICS_PATH = os.path.join(HERE, config.INTRINSICS_FILE)

with open(INTRINSICS_PATH) as f:
    lens = json.load(f)
K = np.array(lens["K"])
DIST = np.array(lens["dist"])

if tuple(lens["image_size"]) != (config.CAMERA_WIDTH, config.CAMERA_HEIGHT):
    sys.exit(f"{config.INTRINSICS_FILE} is for {lens['image_size']} photos, "
             f"but the camera is set to {config.CAMERA_WIDTH}x{config.CAMERA_HEIGHT}")


def pixel_ray(pixel):
    x, y = cv2.undistortPoints(np.array([[pixel]], dtype=float), K, DIST).ravel()
    return np.array([x, y, 1.0])


def camera_pose(points):
    xyz = np.array([p["xyz"] for p in points], dtype=float)
    pixels = np.array([p["pixel"] for p in points], dtype=float)
    _, rvec, tvec = cv2.solvePnP(xyz, pixels, K, DIST, flags=cv2.SOLVEPNP_SQPNP)
    _, rvec, tvec = cv2.solvePnP(xyz, pixels, K, DIST, rvec, tvec, True, cv2.SOLVEPNP_ITERATIVE)
    R = cv2.Rodrigues(rvec)[0]
    return R.T, (-R.T @ tvec).ravel()


def fit_plane(points):
    xyz = np.array([p["xyz"] for p in points], dtype=float)
    A = np.c_[xyz[:, 0], xyz[:, 1], np.ones(len(xyz))]
    plane, *_ = np.linalg.lstsq(A, xyz[:, 2], rcond=None)
    return plane


def hit_plane(camera_R, camera_position, plane, pixel):
    o = np.array(camera_position)
    d = np.array(camera_R) @ pixel_ray(pixel)
    a, b, c = plane
    s = (a * o[0] + b * o[1] + c - o[2]) / (d[2] - a * d[0] - b * d[1])
    return o + s * d


def pixel_to_robot(calibration, pixel):
    x, y, z = hit_plane(calibration["camera_R"], calibration["camera_position"], calibration["plane"], pixel)
    return np.array([x + config.KEY_OFFSET_X, y + config.KEY_OFFSET_Y, z + config.KEY_OFFSET_Z])


def compare(points):
    from calibrate import apply_homography

    pinhole, homography = [], []
    for i, p in enumerate(points):
        rest = points[:i] + points[i + 1:]
        R, position = camera_pose(rest)
        guess = hit_plane(R, position, fit_plane(rest), p["pixel"])
        pinhole.append(np.hypot(*(guess[:2] - p["xyz"][:2])))

        H, _ = cv2.findHomography(np.array([q["pixel"] for q in rest], dtype=float),
                                  np.array([q["xyz"][:2] for q in rest], dtype=float), 0)
        homography.append(np.hypot(*(np.array(apply_homography(H, p["pixel"])) - p["xyz"][:2])))
        print(f"  without point {i + 1}: pinhole misses it by {pinhole[-1]:.1f} mm, homography by {homography[-1]:.1f} mm")

    rms = lambda e: np.sqrt(np.mean(np.square(e)))
    print(f"leave-one-out rms: pinhole {rms(pinhole):.1f} mm, homography {rms(homography):.1f} mm")


def wrist_pose(servo):
    q1, q2, q3, q4 = np.radians(kinematics.servo_to_dh(servo))
    return (kinematics.dh_matrix(q1, config.D1, 0, -math.pi / 2)
            @ kinematics.dh_matrix(q2, 0, config.A2, 0)
            @ kinematics.dh_matrix(q3, 0, config.A3, 0)
            @ kinematics.dh_matrix(q4, 0, 0, 0))


def handeye(folder=os.path.join(HERE, "data", "handeye"), square_mm=25.0):
    board = np.array([[col * square_mm, row * square_mm, 0] for row in range(6) for col in range(9)], dtype=float)
    wrists, boards = [], []
    with open(os.path.join(folder, "records.jsonl")) as f:
        for line in f:
            record = json.loads(line)
            _, rvec, tvec = cv2.solvePnP(board, np.array(record["corners"], dtype=float), K, DIST)
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = cv2.Rodrigues(rvec)[0], tvec.ravel()
            wrists.append(wrist_pose(record["servo_deg"]))
            boards.append(T)

    R, t = cv2.calibrateHandEye([W[:3, :3] for W in wrists], [W[:3, 3] for W in wrists],
                                [B[:3, :3] for B in boards], [B[:3, 3] for B in boards],
                                method=cv2.CALIB_HAND_EYE_PARK)
    mount = np.eye(4)
    mount[:3, :3], mount[:3, 3] = R, t.ravel()

    corners = np.array([(W @ mount @ B)[:3, 3] for W, B in zip(wrists, boards)])
    spread = np.linalg.norm(corners - corners.mean(axis=0), axis=1)
    print(f"{len(wrists)} photos. Camera in the wrist frame: {np.round(t.ravel(), 1)} mm")
    print(f"The board did not move, so its corner should land on the same spot every time.")
    print(f"It lands within rms {np.sqrt(np.mean(spread ** 2)):.1f} mm, max {spread.max():.1f} mm of the average.")
    return mount


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "handeye":
        handeye()
    else:
        from calibrate import load_calibration
        compare(load_calibration()["touch_points"])

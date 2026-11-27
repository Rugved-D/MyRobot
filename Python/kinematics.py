import math

import numpy as np

import config


class IKError(ValueError):
    pass


def dh_to_servo(q):
    return np.array(config.SERVO_SIGN) * (np.array(q, dtype=float) + np.array(config.SERVO_OFFSET))


def servo_to_dh(servo):
    return np.array(servo, dtype=float) / np.array(config.SERVO_SIGN) - np.array(config.SERVO_OFFSET)


def dh_matrix(theta, d, a, alpha):
    ct, st = math.cos(theta), math.sin(theta)
    ca, sa = math.cos(alpha), math.sin(alpha)
    return np.array([
        [ct, -st * ca, st * sa, a * ct],
        [st, ct * ca, -ct * sa, a * st],
        [0, sa, ca, d],
        [0, 0, 0, 1],
    ])


def fk(q):
    q1, q2, q3, q4 = np.radians(q)
    T = (dh_matrix(q1, config.D1, 0, -math.pi / 2)
         @ dh_matrix(q2, 0, config.A2, 0)
         @ dh_matrix(q3, 0, config.A3, 0)
         @ dh_matrix(q4, 0, config.STYLUS_LENGTH, 0))
    return T[:3, 3]


def ik(x, y, z, pitch=None):
    if pitch is None:
        pitch = config.TYPE_PITCH
    p = math.radians(pitch)

    q1 = math.atan2(y, x)
    r = math.hypot(x, y)

    X = r - config.STYLUS_LENGTH * math.cos(p)
    Y = config.D1 - (z + config.STYLUS_LENGTH * math.sin(p))

    c3 = (X * X + Y * Y - config.A2 ** 2 - config.A3 ** 2) / (2 * config.A2 * config.A3)
    if abs(c3) > 1:
        raise IKError(f"({x:.0f}, {y:.0f}, {z:.0f}) is out of reach")
    q3 = math.acos(c3)

    corner = math.atan2(config.A3 * math.sin(q3), config.A2 + config.A3 * math.cos(q3))
    q2 = math.atan2(Y, X) - corner

    q4 = p - q2 - q3

    q = np.degrees([q1, q2, q3, q4])
    q[3] = (q[3] + 180) % 360 - 180
    return q


def ik_servo(x, y, z, pitch=None):
    servo = dh_to_servo(ik(x, y, z, pitch))
    for angle, (low, high) in zip(servo, config.SERVO_LIMITS):
        if not low <= angle <= high:
            raise IKError(f"({x:.0f}, {y:.0f}, {z:.0f}) needs servo angles {np.round(servo, 1)}, outside the limits")
    return servo


if __name__ == "__main__":
    np.set_printoptions(precision=2, suppress=True)

    if (config.D1, config.A2, config.A3, config.STYLUS_LENGTH) != (50.0, 93.0, 93.0, 50.0):
        print("Arm lengths differ from the report (50, 93, 93, 50), so the report q(0) check is skipped.")
    else:
        q = ik(150, 32, 120, pitch=0)
        print("report q(0):", q, "expected [12.04 -81.94 95.68 -13.74]")
        assert np.allclose(q, [12.04, -81.94, 95.68, -13.74], atol=0.02)

    worst = 0.0
    for x in range(60, 220, 10):
        for y in range(-120, 121, 20):
            for z in (-40, -20, 0, 20, 40):
                try:
                    q = ik(x, y, z)
                except IKError:
                    continue
                worst = max(worst, np.linalg.norm(fk(q) - [x, y, z]))
    print(f"IK -> FK round trip: worst error {worst:.1e} mm")
    assert worst < 1e-6

    print("Self-test passed.")

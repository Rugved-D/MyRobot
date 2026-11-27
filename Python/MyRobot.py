import time

import numpy as np
from dynamixel_sdk import PacketHandler, PortHandler

import config
import kinematics

ADDR_TORQUE_ENABLE = 24
ADDR_CW_MARGIN = 26
ADDR_CCW_MARGIN = 27
ADDR_CW_SLOPE = 28
ADDR_CCW_SLOPE = 29
ADDR_GOAL_POSITION = 30
ADDR_MOVING_SPEED = 32
ADDR_TORQUE_LIMIT = 34
ADDR_PRESENT_POSITION = 36

MOTOR_IDS = [1, 2, 3, 4]
DEG_PER_TICK = 0.29
CENTER_DEG = 150

SERVO_ERRORS = {1: "voltage", 2: "angle limit", 4: "overheating", 8: "range",
                16: "checksum", 32: "overload", 64: "instruction"}


class MyRobot:
    def __init__(self, home=True):
        self.port = PortHandler(config.PORT)
        self.packet = PacketHandler(1.0)
        if not self.port.openPort():
            raise RuntimeError(f"Could not open {config.PORT}. Check robot power, USB and config.PORT.")
        self.port.setBaudRate(1_000_000)

        self.angles = np.zeros(4)
        self.set_speed(config.ROBOT_SPEED)
        for motor in MOTOR_IDS:
            self.write2(motor, ADDR_TORQUE_LIMIT, 1023)
            self.write1(motor, ADDR_CW_MARGIN, config.COMPLIANCE_MARGIN)
            self.write1(motor, ADDR_CCW_MARGIN, config.COMPLIANCE_MARGIN)
            self.write1(motor, ADDR_CW_SLOPE, config.COMPLIANCE_SLOPE)
            self.write1(motor, ADDR_CCW_SLOPE, config.COMPLIANCE_SLOPE)

        self.hold_current_pose()
        if home:
            self.move_j(0, 0, 0, 0)

    def check(self, motor, result, error):
        if result != 0:
            raise IOError(f"servo {motor} did not answer")
        if error:
            problems = [name for bit, name in SERVO_ERRORS.items() if error & bit]
            raise IOError(f"servo {motor}: {', '.join(problems)}")

    def write1(self, motor, address, value):
        result, error = self.packet.write1ByteTxRx(self.port, motor, address, int(value))
        self.check(motor, result, error)

    def write2(self, motor, address, value):
        result, error = self.packet.write2ByteTxRx(self.port, motor, address, int(value))
        self.check(motor, result, error)

    def read2(self, motor, address):
        value, result, error = self.packet.read2ByteTxRx(self.port, motor, address)
        self.check(motor, result, error)
        return value

    def set_speed(self, speed):
        self.speed = speed
        for motor in MOTOR_IDS:
            self.write2(motor, ADDR_MOVING_SPEED, max(1, round(speed * 1023)))

    def read_angles(self):
        return np.array([self.read2(m, ADDR_PRESENT_POSITION) * DEG_PER_TICK - CENTER_DEG for m in MOTOR_IDS])

    def read_tip_xyz(self):
        return kinematics.fk(kinematics.servo_to_dh(self.read_angles()))

    def torque_off(self):
        for motor in MOTOR_IDS:
            self.write1(motor, ADDR_TORQUE_ENABLE, 0)

    def hold_current_pose(self):
        self.angles = self.read_angles()
        for motor, angle in zip(MOTOR_IDS, self.angles):
            self.write2(motor, ADDR_GOAL_POSITION, round((angle + CENTER_DEG) / DEG_PER_TICK))
        for motor in MOTOR_IDS:
            self.write1(motor, ADDR_TORQUE_ENABLE, 1)

    def move_j(self, a1, a2, a3, a4, wait=True, timeout_s=config.MOVE_TIMEOUT_S):
        target = np.array([a1, a2, a3, a4], dtype=float)
        for joint, (angle, (low, high)) in enumerate(zip(target, config.SERVO_LIMITS), start=1):
            if not low <= angle <= high:
                raise ValueError(f"joint {joint} would be at {angle:.1f} deg, allowed {low}..{high}")

        distance = np.abs(target - self.angles)
        if distance.max() > 0:
            share = np.maximum(distance / distance.max(), 0.01)
            for motor, s in zip(MOTOR_IDS, share):
                self.write2(motor, ADDR_MOVING_SPEED, max(1, round(self.speed * s * 1023)))

        for motor, angle in zip(MOTOR_IDS, target):
            self.write2(motor, ADDR_GOAL_POSITION, round((angle + CENTER_DEG) / DEG_PER_TICK))
        self.angles = target

        if not wait:
            return True
        start = time.time()
        previous = None
        still_count = 0
        while time.time() < start + timeout_s:
            time.sleep(0.05)
            try:
                now = self.read_angles()
            except IOError:
                continue
            if np.all(np.abs(now - target) < 2.0):
                return True
            if previous is not None and time.time() > start + 0.2 and np.all(np.abs(now - previous) < 0.3):
                still_count += 1
                if still_count >= 3:
                    return bool(np.all(np.abs(now - target) < 5.0))
            else:
                still_count = 0
            previous = now
        return False

    def move_xyz(self, x, y, z, **kwargs):
        return self.move_j(*kinematics.ik_servo(x, y, z), **kwargs)

    def close(self):
        self.port.closePort()

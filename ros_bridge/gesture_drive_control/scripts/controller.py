#!/usr/bin/env python3
"""Only node allowed to publish /gesture_drive_control/cmd_vel. Wall-clock watchdog survives stalled input."""
import csv
import json
import math
import os
import threading
import time
import rospy
from geometry_msgs.msg import Twist
from std_msgs.msg import String

WIRE = ("NO_COMMAND", "FORWARD", "BACKWARD", "LEFT", "RIGHT", "STOP")


class Controller:
    def __init__(self):
        self.threshold = float(rospy.get_param("~confidence_threshold", 0.8))
        self.timeout = float(rospy.get_param("~command_timeout", 0.6))
        self.max_age = float(rospy.get_param("~max_message_age", 0.75))
        self.speed = float(rospy.get_param("~linear_speed", 0.2))
        self.turn = float(rospy.get_param("~angular_speed", 0.8))
        if not (0 <= self.threshold <= 1 and 0 < self.timeout <= 2 and 0 < self.max_age <= 2
                and 0 < self.speed <= 0.5 and 0 < self.turn <= 2):
            raise ValueError("Invalid controller safety parameters")
        self.lock = threading.RLock()
        self.velocity = (0.0, 0.0)
        self.last_motion = 0.0
        self.last_stamp = 0.0
        self.publisher = rospy.Publisher("/gesture_drive_control/cmd_vel", Twist, queue_size=1)
        path = os.path.expanduser(rospy.get_param("~log_path", "~/.ros/gesture_drive_control_commands.csv"))
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        new_file = not os.path.exists(path) or os.path.getsize(path) == 0
        self.log = open(path, "a", newline="", buffering=1)
        self.writer = csv.writer(self.log)
        if new_file:
            self.writer.writerow(["wall_time", "command", "confidence", "reason", "linear_x", "angular_z", "source", "inference_ms"])
        self.subscriber = rospy.Subscriber("/gesture_drive_control/command", String, self.receive, queue_size=1)
        rospy.on_shutdown(self.shutdown)

    def emit(self):
        msg = Twist()
        msg.linear.x, msg.angular.z = self.velocity
        self.publisher.publish(msg)

    def record(self, command, confidence, reason, data):
        self.writer.writerow([time.time(), command, confidence, reason, *self.velocity,
                              str(data.get("source", ""))[:500], data.get("inference_ms", "")])

    def receive(self, msg):
        with self.lock:
            received_at = time.time()
            data, command, confidence, reason = {}, "INVALID", "", "invalid_message"
            self.velocity = (0.0, 0.0)
            try:
                if len(msg.data) > 16384:
                    raise ValueError("Message too large")
                data = json.loads(msg.data)
                if not isinstance(data, dict):
                    raise ValueError("Expected JSON object")
                command = data.get("command", "INVALID")
                if type(command) is int and 0 <= command < len(WIRE):
                    command = WIRE[command]
                elif type(command) is not str:
                    raise ValueError("Invalid command")
                if command in ("STOP", "NO_COMMAND"):
                    reason = command.lower()
                else:
                    if isinstance(data["confidence"], bool):
                        raise ValueError("Invalid confidence")
                    confidence = float(data["confidence"])
                    stamp = float(data["timestamp"])
                    if not math.isfinite(confidence) or not 0 <= confidence <= 1 or not math.isfinite(stamp):
                        raise ValueError("Invalid confidence or timestamp")
                    age = received_at - stamp
                    if data.get("accepted") is not True:
                        reason = "rejected"
                    elif confidence < self.threshold:
                        reason = "low_confidence"
                    elif not -0.25 <= age <= self.max_age:
                        reason = "stale_or_future"
                    elif stamp <= self.last_stamp:
                        reason = "out_of_order"
                    elif command not in ("FORWARD", "BACKWARD", "LEFT", "RIGHT"):
                        reason = "unknown_command"
                    else:
                        # 后退保留与前进相同的限速，其余拒识策略不变。
                        self.velocity = {"FORWARD": (self.speed, 0.0), "BACKWARD": (-self.speed, 0.0), "LEFT": (0.0, self.turn),
                                         "RIGHT": (0.0, -self.turn)}[command]
                        self.last_motion = time.monotonic()
                        self.last_stamp = stamp
                        reason = "accepted"
            except (ValueError, TypeError, KeyError, OverflowError):
                reason = "invalid_message"
            # A stop invalidates frames captured before receipt. Discarding those
            # frames must not push the cutoff forward on every delayed arrival.
            if reason not in ("accepted", "out_of_order"):
                self.last_stamp = max(self.last_stamp, received_at)
            self.emit()  # STOP does not wait for the periodic publisher.
            self.record(command, confidence, reason, data if isinstance(data, dict) else {})

    def run(self):
        while not rospy.is_shutdown():
            with self.lock:
                if self.velocity != (0.0, 0.0) and time.monotonic() - self.last_motion > self.timeout:
                    self.velocity = (0.0, 0.0)
                    self.record("WATCHDOG", "", "timeout", {})
                self.emit()
            time.sleep(0.05)

    def shutdown(self):
        with self.lock:
            self.velocity = (0.0, 0.0)
            try:
                self.emit()
            finally:
                self.log.close()

if __name__ == "__main__":
    rospy.init_node("gesture_drive_control_controller")
    Controller().run()

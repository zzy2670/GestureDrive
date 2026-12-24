#!/usr/bin/env python3
"""Stream real recognizer JSON lines to ROS. No built-in gesture classifier."""
import argparse
import json
import sys
import time
import rospy
from std_msgs.msg import String


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", help="Recognizer JSONL output; otherwise read stdin")
    parser.add_argument("--interval", type=float, default=0.4, help="File replay interval (seconds)")
    parser.add_argument("--replay", action="store_true", help="Explicitly re-stamp recorded predictions for replay")
    args = parser.parse_args(rospy.myargv()[1:])
    if args.interval < 0:
        parser.error("interval must be non-negative")
    rospy.init_node("gesture_drive_control_bridge")
    publisher = rospy.Publisher("/gesture_drive_control/command", String, queue_size=1)
    deadline = time.monotonic() + 10
    while publisher.get_num_connections() == 0 and not rospy.is_shutdown():
        if time.monotonic() > deadline:
            raise RuntimeError("Controller not connected; launch workshop first")
        time.sleep(0.05)
    stream = open(args.input) if args.input else sys.stdin
    try:
        for line in stream:
            if rospy.is_shutdown():
                break
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                if not isinstance(record, dict):
                    raise ValueError("Prediction must be an object")
                if args.replay:
                    record["original_timestamp"] = record.get("timestamp")
                    record["timestamp"] = time.time()
                    record["replay"] = True
                # Live producers must supply timestamps; never make stale input fresh implicitly.
                publisher.publish(String(data=json.dumps(record, allow_nan=False)))
                if args.input:
                    time.sleep(args.interval)
            except (ValueError, TypeError) as exc:
                rospy.logwarn("Invalid prediction: %s", exc)
                publisher.publish(String(data=json.dumps({"command": "NO_COMMAND"})))
    finally:
        publisher.publish(String(data=json.dumps({"command": "STOP"})))
        time.sleep(0.15)
        if args.input:
            stream.close()

if __name__ == "__main__":
    main()

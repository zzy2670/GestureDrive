#!/usr/bin/env python3
"""Launch the workshop with the stricter of the model and motion thresholds."""
import argparse
import json
import os
from pathlib import Path
import shutil


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--gui", choices=["true", "false"], default="true")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8-sig"))
    threshold = float(config["thresholds"]["classifier"])
    if not 0 <= threshold <= 1:
        parser.error("Invalid classifier threshold")
    if not shutil.which("roslaunch"):
        parser.error("Source the ROS workspace setup.bash before launching")
    os.environ["GAZEBO_MODEL_DATABASE_URI"] = ""
    os.execvp("roslaunch", ["roslaunch", "gesture_drive_control", "workshop.launch",
                            "gui:=" + args.gui, "confidence_threshold:=" + str(max(0.80, threshold))])


if __name__ == "__main__":
    main()

"""Emit one controller integer per RGB input."""
import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gesture_control.inference import GesturePredictor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--config", type=Path, required=True, help="Release config.json next to weights/")
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--jsonl", type=Path, help="Append one decision for the robot bridge")
    parser.add_argument("--details", action="store_true", help="Print full JSON instead of the wire integer")
    args = parser.parse_args()
    predictor = GesturePredictor(args.config, device=args.device, threads=args.threads)
    result = predictor.predict_details(args.image)
    command = result["wire"]
    if args.jsonl:
        confidence = max((h["confidence"] for h in result["hands"]
                          if h["accepted"] and h["wire"] == command), default=0.)
        event = dict(timestamp=time.time(), command=command,
                     confidence=confidence, accepted=bool(command))
        with args.jsonl.open("a", encoding="utf-8") as stream:
            print(json.dumps(event), file=stream)
    print(json.dumps(result) if args.details else command)


if __name__ == "__main__":
    main()

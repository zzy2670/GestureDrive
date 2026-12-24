"""Write live controller events as JSON Lines to stdout and optionally a file."""
import argparse
from contextlib import nullcontext
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gesture_control.stream import capture_frames, image_frames, manifest_paths, run_stream


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--camera", help="Camera number or device path")
    source.add_argument("--video", type=Path)
    source.add_argument("--images", nargs="+", type=Path, help="Files or directories in playback order")
    source.add_argument("--manifest", type=Path, help="One image path per line relative to this file")
    parser.add_argument("--interval", type=float, default=0.4, help="Minimum seconds per still image")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    parser.add_argument("--jsonl", type=Path, help="Append a copy of the output to this file")
    parser.add_argument("--show", action="store_true", help="Open preview window (Q to quit)")
    args = parser.parse_args()
    if not math.isfinite(args.interval) or args.interval < 0:
        parser.error("--interval must be finite and non-negative")
    from gesture_control.inference import GesturePredictor
    if args.camera is not None or args.video or args.show:
        try:
            import cv2
        except ImportError:
            parser.error("Install opencv-python for camera, video, or preview")
    if args.images or args.manifest:
        frames = image_frames(args.images or manifest_paths(args.manifest), args.interval)
    else:
        frames = capture_frames(camera=args.camera, video=args.video)

    predictor = GesturePredictor(args.config, device=args.device, threads=args.threads)
    if args.jsonl:
        args.jsonl.parent.mkdir(exist_ok=True, parents=True)
    with (args.jsonl.open("a", encoding="utf-8") if args.jsonl else nullcontext()) as log:
        def emit(record):
            line = json.dumps(record, allow_nan=False)
            print(line, flush=True)
            if log:
                print(line, file=log, flush=True)

        run_stream(predictor, frames, emit, args.show)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit(130)

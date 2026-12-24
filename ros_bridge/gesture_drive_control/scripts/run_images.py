#!/usr/bin/env python3
"""Run a manifest through the vision interpreter and send JSON Lines to stdout."""
import argparse
import subprocess
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, help="One relative image path per line")
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", help="Also append predictions to this JSONL file")
    parser.add_argument("--python", default=sys.executable, help="Vision Python interpreter")
    parser.add_argument("--live-script", type=Path, help="Path to scripts/live_control.py")
    args = parser.parse_args()
    script = args.live_script
    if not script:
        script = next((p / "scripts/live_control.py" for p in Path(__file__).resolve().parents
                       if (p / "scripts/live_control.py").is_file()), None)
    if not script or not script.is_file():
        parser.error("Set --live-script to the repository's scripts/live_control.py")
    command = [args.python, str(script), "--config", args.config, "--manifest", args.manifest]
    if args.output:
        command.extend(["--jsonl", args.output])
    raise SystemExit(subprocess.call(command))


if __name__ == "__main__":
    main()

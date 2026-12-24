"""Run one reproducible training or evaluation stage."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gesture_control.training import main

if __name__ == "__main__":
    main()

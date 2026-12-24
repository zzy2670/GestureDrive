"""Export per-hand Grad-CAM overlays and Conv1 to layer4 weight grids."""
import argparse
from pathlib import Path
import sys

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gesture_control.inference import GesturePredictor, crop_hand
from gesture_control.visualization import gradcam, kernels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("image", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    model = GesturePredictor(args.config)
    net = model.classifier
    image = Image.open(args.image).convert("RGB")
    for i, hand in enumerate(model.predict_details(image)["hands"]):
        crop = crop_hand(image, hand["bbox"])
        gradcam(net, crop, hand["label"]).save(args.out / f"cam_{i}.png")
    kernels(net.conv1).save(args.out / "conv1.png")
    for name in ("layer1", "layer2", "layer3", "layer4"):
        kernels(getattr(net, name)[0].conv2).save(args.out / f"{name}.png")


if __name__ == "__main__":
    main()

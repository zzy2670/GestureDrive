"""Replay three B photos and two paired windows with the packaged predictor."""

import json
import sys
from pathlib import Path


from PIL import Image, ImageFilter


vision, bundle = map(Path, sys.argv[1:3])
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gesture_control.inference import GesturePredictor, crop_hand
from gesture_control.visualization import gradcam

out = Path(".build")
out.mkdir(exist_ok=True)
model = GesturePredictor(bundle / "config.json")
photos = [
    (
        "palm/51d22cfa-5e3a-4ee4-8535-95e2fc24b60c.jpg",
        (45, 95, 215, 265),
        (190, 75, 310, 222),
    ),
    (
        "fist/3aad0584-1ba2-456f-ac87-3c2ecc3c26bd.jpg",
        (203, 21, 384, 202),
        (80, 0, 225, 187),
    ),
    (
        "like/afc0a092-228a-47ab-b9d8-9a6c7856f227.jpg",
        (98, 245, 263, 410),
        (103, 115, 244, 258),
    ),
]
frames, windows = [], []
for name, area, face in photos:
    rgb = Image.open(
        vision / "data/B_split_verified_20261102/test/images" / name
    ).convert("RGB")
    frames.append((rgb, face))
    windows.append(rgb.crop(area).resize((240, 240)))
for other in (1, 2):
    pair = Image.new("RGB", (480, 240))
    pair.paste(windows[0])
    pair.paste(windows[other], (240, 0))
    frames.append((pair, None))

results = []
for i, (rgb, face) in enumerate(frames):
    result = model.predict_details(rgb)
    hands = sorted(result["hands"], key=lambda h: h["bbox"][0])
    print(
        i,
        result["prediction"],
        [(h["label"], round(h["confidence"], 3), h["bbox"]) for h in hands],
    )
    display = rgb.copy()
    if face:
        display.paste(rgb.crop(face).filter(ImageFilter.GaussianBlur(23)), face)
    display.save(out / f"{i}.png")
    for j, h in enumerate(hands):
        crop = crop_hand(rgb, h["bbox"])
        crop.save(out / f"{i}-{j}.png")
        gradcam(model.classifier, crop, h["label"]).save(out / f"{i}-{j}c.png")
    results.append(dict(hands=hands, native=result["prediction"], wire=result["wire"]))
(out / "predictions.json").write_text(json.dumps(results, indent=2))

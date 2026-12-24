"""Extract tables from local experiment outputs, preserving the original class order."""
import csv
import hashlib
import json
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent
FULL = Path(sys.argv[1])
RUNS = FULL / "runs"
ROOT = RUNS / "MERGED_20261102"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def save(name, obj):
    (OUT / name).write_text(json.dumps(obj, indent=2) + "\n", encoding="utf8")


campaign = read(ROOT / "label_variants_cpu_benchmark.json")
cpu = {k: campaign[k] for k in (
    "batch_size", "device", "dtype", "threads", "interop_threads", "selection_split",
    "scopes", "unique_inputs_per_scope", "warmup_per_model_per_scope", "repeats",
    "model_loading_included", "classifier_preprocessing_included",
    "whole_photo_preprocessing_included", "script_sha256")}
cpu["environment"] = {k: campaign["environment"][k] for k in (
    "cpu", "physical_cpus", "logical_cpus", "python", "torch", "torchvision")}
cpu["environment"]["python"] = cpu["environment"]["python"].split()[0]
cpu["samples_ms"] = {}
models = {m["key"]: m for m in campaign["models"]}
variants, checkpoints = [], {}
analysis = {
    "native_order": ["none", "forward", "reverse", "stop", "left", "right"],
    "matrix_axes": ["true", "predicted"],
    "protocols": {
        "A": {"photos": [25468, 3185, 3180], "split": "random images"},
        "B": {"photos": [25274, 3457, 3102], "subjects": [6379, 797, 797],
              "split": "disjoint subjects"}},
    "split_order": ["train", "validation", "test"],
    "forward_labels": {"unmerged": ["peace", "peace_inverted"],
                       "merged": ["peace", "peace_inverted", "two_up", "two_up_inverted"]},
    "models": {}
}
for row in read(ROOT / "accepted_comparison_facts.json")["comparison_rows"]:
    proto, arch = row["protocol"], row["architecture"]
    variant = {"合并": "merged", "不合并": "unmerged"}[row["variant"]]
    key = f"{variant}_{proto}_{arch}"
    model = models[key]
    src = RUNS / row["source_folder"].split("runs\\")[-1].replace("\\", "/")
    package = FULL / "程序" / row["variant"] / proto / arch
    config = read(package / "config.json")
    manifest = {"archive": "gesture-drive-resnet18-merged-b.zip" if key == "merged_B_resnet18" else None,
                "thresholds": config["thresholds"], "parameters": model["classifier_params"]}
    for name, entry in config["weights"].items():
        digest = hashlib.sha256((package / entry["path"]).read_bytes()).hexdigest()
        assert digest == entry["sha256"] == model["weights"][name + "_best.pt"]
        manifest[entry["path"]] = digest
    checkpoints[key] = manifest
    cpu["samples_ms"][key] = {
        scope: [record["all_ms"] for record in repeats]
        for scope, repeats in model["measurements"].items()}
    data = {"model": key, "protocol": proto, "labels": variant, "architecture": arch}
    data.update({k: row[k] for k in (
        "whole_n", "whole_correct", "whole_accuracy", "whole_macro_f1", "oracle_n",
        "oracle_correct", "oracle_accuracy", "zero_to_motion", "stop_to_motion", "stop_to_zero")})
    for scope in ("whole", "classifier"):
        for stat in ("mean_ms", "p50_ms", "p95_ms", "sd_ms"):
            data[scope + "_" + stat] = row["cpu_" + scope][stat]
    variants.append(data)

    photos = read(src / "test_whole_photo.json")["predictions"]
    crops = read(src / "test_oracle_crop.json")["predictions"]
    by_raw = {}
    for label in analysis["forward_labels"]["merged"]:
        subset = [hand for hand in crops if hand["raw_label"] == label]
        ids = {hand["image_id"] for hand in subset}
        by_raw[label] = dict(
            hands=len(subset), photos=len(ids),
            hand_forward=sum(hand["prediction"] == 1 for hand in subset),
            photo_forward=sum(photo["prediction"] == 1 and photo["image_id"] in ids
                              for photo in photos))
    errors = [p for p in photos if p["truth"] != p["prediction"]]
    analysis["models"][key] = dict(
        whole_confusion=row["whole_confusion_matrix"], raw=by_raw,
        errors=len(errors), errors_without_detections=sum(not p["hands"] for p in errors),
        errors_with_motion_conflict=sum(
            len({h["label"] for h in p["hands"] if h["accepted"]} - {0, 3}) > 1
            and p["prediction"] == 0 for p in errors))
    print(key, analysis["models"][key]["errors_without_detections"],
          analysis["models"][key]["errors_with_motion_conflict"])
save("semantic_merge.json", analysis)
save("checkpoints.json", checkpoints)
save("cpu.json", cpu)
with (OUT / "variants.csv").open("w", encoding="utf8", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=variants[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(variants)

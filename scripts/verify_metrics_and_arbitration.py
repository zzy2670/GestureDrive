"""Audit the frozen split, test and CPU tables with the standard library."""
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from gesture_control.arbitration import arbitrate, to_native, to_wire

DATA = ROOT / "benchmarks"
# Freeze all measurements, including unrounded values and individual timings.
FROZEN = {
    "checkpoints.json": "c3ba9f0fb9a145da9fb3696d148aa765db7ebc237f5317df9099ccde6c9007f9",
    "cpu.json": "4e3d03f80be01984e9666f8d23254c7793c0f9f31a17dd11aeed1d49d90ea133",
    "replay.json": "6b063b07afc74a07d848ac17f8d037b0b38d247f7faa407f4d8de1ad73d11050",
    "semantic_merge.json": "faf0ee7db9bf8d9cd40c85bcdb54fb04de72f407d026f21a78573a9a187660bb",
    "subject_split_audit.json": "410308319688465b03a00d4ae1e16d75bea640b452ddf2e4e652deb791ea7cd6",
    "variants.csv": "49d2d5b97a0e24e72437eda63fa7bb445fbb6ac9e0512e9552c86be6efe0ea73",
}
ARCHIVE_SHA256 = "2a563e8a661ee99b8dfb494300a4c7d78d6242d5e684b42b4edc36967a5c9d33"


def load(name):
    return json.loads((DATA / name).read_text(encoding="utf8"))


def verify_arbitration():
    replay = load("replay.json")
    assert [x["wire"] for x in replay] == [2, 5, 3, 5, 0]
    for case in replay:
        for hand in case["hands"]:
            probs = hand["probabilities"]
            assert len(probs) == 6 and abs(sum(probs) - 1) < 1e-6
            assert probs.index(max(probs)) == hand["label"]
            assert to_wire(hand["label"]) == hand["wire"]
        votes = [h["wire"] for h in case["hands"] if h["accepted"]]
        assert arbitrate(votes) == case["wire"] == to_wire(case["native"])
    assert tuple(map(to_wire, range(6))) == (0, 1, 2, 5, 3, 4)
    assert all(to_native(to_wire(x)) == x for x in range(6))
    for n in range(5):
        for votes in itertools.product(range(6), repeat=n):
            motions = [v for v in range(1, 5) if v in votes]
            expected = 5 if 5 in votes else motions[0] if len(motions) == 1 else 0
            assert arbitrate(votes) == expected, votes


def verify_metrics():
    for name, digest in FROZEN.items():
        data = (DATA / name).read_bytes().replace(b"\r\n", b"\n")
        assert hashlib.sha256(data).hexdigest() == digest, f"Frozen data changed: {name}"
    with (DATA / "variants.csv").open(encoding="utf8") as f:
        records = list(csv.DictReader(f))
    cpu, study, weights = map(load, ["cpu.json", "semantic_merge.json", "checkpoints.json"])
    assert cpu["threads"] == 8 and cpu["selection_split"] == "A_val"
    assert study["protocols"]["A"]["photos"] == [25468, 3185, 3180]
    split_audit = load("subject_split_audit.json")
    split_names = ("train", "val", "test")
    protocol_b = study["protocols"]["B"]
    assert split_audit == {
        "subject_counts": dict(zip(split_names, (6379, 797, 797))),
        "image_counts": dict(zip(split_names, (25274, 3457, 3102))),
        "train_val_overlap": 0,
        "train_test_overlap": 0,
        "val_test_overlap": 0,
    }
    assert split_audit["subject_counts"] == dict(zip(split_names, protocol_b["subjects"]))
    assert split_audit["image_counts"] == dict(zip(split_names, protocol_b["photos"]))
    keys = {"_".join(x) for x in itertools.product(
        ("merged", "unmerged"), "AB", ("resnet18", "resnet34", "resnet50"))}
    assert len(records) == 12 and keys == set(weights) == set(cpu["samples_ms"])
    assert keys == set(study["models"]) == {r["model"] for r in records}
    sums = (DATA / "SHA256SUMS.txt").read_text().splitlines()
    archives = {line.split()[1]: bytes.fromhex(line.split()[0]) for line in sums}
    bundle = "gesture-drive-resnet18-merged-b.zip"
    assert len(sums) == 1 and set(archives) == {bundle}
    assert archives[bundle].hex() == ARCHIVE_SHA256
    for row in records:
        key = row["model"]
        assert key == "_".join(row[k] for k in ("labels", "protocol", "architecture"))
        assert weights[key]["archive"] == (bundle if key == "merged_B_resnet18" else None)
        for name in ("classifier", "detector"):
            assert len(bytes.fromhex(weights[key][f"weights/{name}.pt"])) == 32
        model = study["models"][key]
        matrix = model["whole_confusion"]
        n = int(row["whole_n"])
        assert sum(map(sum, matrix)) == n == study["protocols"][row["protocol"]]["photos"][2]
        assert sum(matrix[i][i] for i in range(6)) == int(row["whole_correct"]) == n - model["errors"]
        for i, field in [(0, "zero_to_motion"), (3, "stop_to_motion")]:
            assert sum(matrix[i][j] for j in (1, 2, 4, 5)) == int(row[field])
        assert matrix[3][0] == int(row["stop_to_zero"])
        for task in ("oracle", "whole"):
            assert math.isclose(int(row[task+"_correct"]) / int(row[task+"_n"]),
                                float(row[task+"_accuracy"]))
        for scope in cpu["scopes"]:
            task = scope.split("_")[0]
            repeats = cpu["samples_ms"][key][scope]
            assert len(repeats) == 3 and all(len(x) == 100 for x in repeats)
            samples = sorted(itertools.chain.from_iterable(repeats))
            for stat, value in [("mean", statistics.mean(samples)), ("sd", statistics.stdev(samples)),
                                ("p50", statistics.median(samples)),
                                ("p95", statistics.quantiles(samples, n=100, method="inclusive")[94])]:
                assert math.isclose(float(row[f"{task}_{stat}_ms"]), value), (key, stat)
    chosen = next(r for r in records if r["model"] == "merged_B_resnet18")
    assert round(float(chosen["whole_mean_ms"]), 2) == 33.07
    assert int(chosen["oracle_n"]) == 3759
    assert round(100 * float(chosen["whole_accuracy"]), 2) == 91.84
    assert round(100 * float(chosen["oracle_accuracy"]), 2) == 99.07
    assert (int(chosen["whole_correct"]), int(chosen["oracle_correct"])) == (2849, 3724)
    chosen_study = study["models"][chosen["model"]]
    assert chosen_study["errors"] == int(chosen["whole_n"]) - int(chosen["whole_correct"]) == 253
    assert chosen_study["errors_without_detections"] == 137


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Run without -O to enable verification")
    verify_metrics()
    verify_arbitration()
    print("Passed 12 models, 7,200 CPU measurements and 1,555 vote sequences")

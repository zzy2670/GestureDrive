# Training from frozen splits

Training requires a separate HaGRID data tree. Set VISION to its root and RUN to a new directory outside it. The inference ZIP contains neither the training data nor the split manifests.

- Use `data/B_split_verified_20261102/` or `data/A_split_verified_20261102/P1_random_image/` under VISION. Each train, val and test directory needs a matching manifest.csv, images and annotations/*.json keyed by image ID.
- Place TorchVision backbone weights in `pretrained/checkpoints/`. For detector reuse, supply `runs/B_20261102_TPE/detector_best.pt` (replace B with A for protocol A).

From the repository root, use the merged B ResNet-18 schedule on CUDA.

```bash
set -e
run_stage() {
  python scripts/train.py --vision "$VISION" --out "$RUN" \
    --protocol B --arch resnet18 --merged "$@"
}
run_stage smoke --device cpu
run_stage prepare
run_stage features --batch-size 128
run_stage search --epochs 18 --batch-size 512 --trials 24
run_stage finetune --epochs 18 --batch-size 128 --lr 0.0001 --patience 4
run_stage reuse-detector
run_stage calibrate --batch-size 32
run_stage evaluate --batch-size 32
```

Use a separate RUN for each choice of A/B and resnet18/34/50. The training entry point checks all three manifest hashes against [manifests.json](manifests.json). Preparation caches annotated crops for all splits. The feature cache covers train and validation only.

Remove `--merged` for the original labels. The search stage then runs Optuna TPE over optimizer, learning rate, weight decay, dropout, smoothing and class weighting. It ranks heads by validation macro-F1. With `--merged`, the same stage trains one fresh head with the paired unmerged optimum from [frozen_heads.json](frozen_heads.json), extracted from the six archived TPE summaries. The two extra two-finger labels move from other to forward. Fine-tuning updates layer4 and the head.

The shared detector comes from the chosen protocol and passes a SHA-256 check. To train a new detector, replace the reuse stage with `run_stage detector --epochs 16 --batch-size 24 --lr 0.003`. Calibration chooses thresholds on validation and records both weight digests. Evaluation checks the digests and saves oracle-crop, detector and whole-photo results with native class indices. The optional latency stage times 100 photos locally. The published campaign used a separate matched benchmark.

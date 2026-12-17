"""Checks that the demo gives the same answers as the evaluation reported in the thesis.

Runs every one of the 455 corn test images through the demo's own path -- the original photo file,
inference.preprocess, the saved checkpoints, on the CPU -- and compares each prediction with the
holdout predictions saved by evaluate.py (outputs/runs/<holdout-tag>/holdout/<model>.json).

    python -m src.demo.parity_check                 # CPU, corn-abl-A-s42 checkpoints vs. outputs/runs/corn-final
"""

import argparse
import os
import sys
import time

import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, REPO_ROOT)

from src.demo.inference import DEFAULT_CHECKPOINT_TAG, Predictor, preprocess  # noqa: E402
from src.module1_preprocessing.preprocessing import full_dataset, test_indices  # noqa: E402
from src.module2_training.run_utils import provenance, read_json, run_dir, write_json  # noqa: E402

MODELS = ("mobilenetv2", "resnet18", "vgg16")


def main(checkpoint_tag, holdout_tag, out_tag, device, batch_size):
    prov = provenance()
    predictor = Predictor(MODELS, checkpoint_tag, device=device)
    saved = {m: read_json(os.path.join(REPO_ROOT, "outputs", "runs", holdout_tag, "holdout", f"{m}.json"))
             for m in MODELS}
    paths = [full_dataset.samples[i][0] for i in test_indices]
    y_true = [full_dataset.samples[i][1] for i in test_indices]
    for m in MODELS:
        if saved[m]["predictions"]["y_true"] != y_true:
            raise SystemExit(f"{holdout_tag}/{m}: saved labels are not in test-set order; wrong holdout tag?")

    preds = {m: [] for m in MODELS}
    p_diseased = {m: [] for m in MODELS}
    start = time.time()
    for i in range(0, len(paths), batch_size):
        batch = torch.cat([preprocess(p) for p in paths[i:i + batch_size]])  # original files, not the cache
        for m in MODELS:
            probs, _ = predictor.predict_tensor(m, batch)
            preds[m].extend(probs.argmax(dim=1).tolist())
            p_diseased[m].extend(probs[:, 1].tolist())
        done = min(i + batch_size, len(paths))
        if done % (batch_size * 20) == 0 or done == len(paths):
            print(f"{done}/{len(paths)} images ({time.time() - start:.0f} s)", flush=True)

    report = {"checkpoint_tag": checkpoint_tag, "holdout_tag": holdout_tag, "device": device,
              "image_source": "original files via src.demo.inference.preprocess", "n_images": len(paths),
              "models": {}, "provenance": prov}
    for m in MODELS:
        ref = saved[m]["predictions"]["y_pred"]
        mismatches = [k for k, (a, b) in enumerate(zip(preds[m], ref)) if a != b]
        correct = sum(int(a == b) for a, b in zip(preds[m], y_true))
        report["models"][m] = {
            "matches": len(paths) - len(mismatches),
            "mismatched_test_positions": mismatches,
            "mismatch_p_diseased": [p_diseased[m][k] for k in mismatches],
            "demo_accuracy": correct / len(paths),
            "reported_accuracy": saved[m]["test_metrics"]["accuracy"],
        }
        print(f"{m:<12} {len(paths) - len(mismatches)}/{len(paths)} predictions match the thesis holdout | "
              f"accuracy {correct / len(paths):.4f} (reported {saved[m]['test_metrics']['accuracy']:.4f})")
    path = write_json(os.path.join(run_dir(out_tag), "parity.json"), report)
    print(f"Saved {path}")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Check the demo against the thesis holdout predictions.")
    parser.add_argument("--checkpoint-tag", default=DEFAULT_CHECKPOINT_TAG)
    parser.add_argument("--holdout-tag", default="corn-final", help="Run whose holdout/<model>.json to compare against.")
    parser.add_argument("--out-tag", default="demo-parity")
    parser.add_argument("--device", default="cpu", help="cpu (as the GUI runs) or cuda.")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    main(args.checkpoint_tag, args.holdout_tag, args.out_tag, args.device, args.batch_size)

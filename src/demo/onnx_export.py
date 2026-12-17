"""Exports the evaluated checkpoints to ONNX and checks the export is the same model.

For each model:
  1. export saved_models/<tag>/<model>_best.pth to saved_models/<tag>/onnx/<model>.onnx (dynamic batch)
     and validate it with onnx.checker;
  2. compare ONNX Runtime logits with PyTorch on the same inputs;
  3. run all 455 corn test images through the PyTorch-free path (onnx_predict.preprocess + ONNX Runtime)
     and compare every prediction with the thesis holdout predictions;
  4. time ONNX Runtime on the CPU with the thesis protocol (batch 1, 50 warm-up + 100 timed images,
     4 threads, two passes in opposite model orders).
Also checks onnx_predict's NumPy preprocessing against the evaluation pipeline.

    python -m src.demo.onnx_export
    python -m src.demo.onnx_export --latency-only --out-tag onnx-lat-r1   # re-time existing exports (S16)
"""

import argparse
import os
import sys
import time

import numpy as np
import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, REPO_ROOT)

import onnx  # noqa: E402

from src.demo import onnx_predict  # noqa: E402
from src.demo.inference import DEFAULT_CHECKPOINT_TAG, load_model, preprocess  # noqa: E402
from src.module1_preprocessing import transforms as T  # noqa: E402
from src.module1_preprocessing.preprocessing import full_dataset, test_indices  # noqa: E402
from src.module2_training.run_utils import provenance, read_json, run_dir, write_json  # noqa: E402

MODELS = ("mobilenetv2", "resnet18", "vgg16")
OPSET = 18


def export(name, checkpoint_tag, out_path):
    model = load_model(name, checkpoint_tag, "cpu")
    dummy = torch.zeros(1, 3, 224, 224)
    try:
        program = torch.onnx.export(model, (dummy,), dynamo=True, opset_version=OPSET,
                                    input_names=["input"], output_names=["logits"],
                                    dynamic_shapes=({0: torch.export.Dim("batch", min=1, max=256)},))
        program.save(out_path, external_data=False)
        exporter = "dynamo"
    except Exception as exc:  # noqa: BLE001 -- fall back to the TorchScript exporter
        print(f"{name}: dynamo export failed ({type(exc).__name__}: {exc}); using the TorchScript exporter")
        torch.onnx.export(model, (dummy,), out_path, dynamo=False, opset_version=OPSET,
                          input_names=["input"], output_names=["logits"],
                          dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}})
        exporter = "torchscript"
    onnx.checker.check_model(out_path)
    return model, exporter


def latency(sess, samples, warmup):
    times = []
    for _ in range(warmup):
        onnx_predict.predict(sess, samples[0])
    for x in samples:
        start = time.perf_counter()
        onnx_predict.predict(sess, x)
        times.append((time.perf_counter() - start) * 1000.0)
    return times


def stats(xs):
    q1, med, q3 = np.percentile(xs, [25, 50, 75])
    return {"mean": float(np.mean(xs)), "std": float(np.std(xs, ddof=1)), "median": float(med),
            "iqr": float(q3 - q1)}


def main(checkpoint_tag, holdout_tag, out_tag, threads, warmup, runs, batch_size):
    prov = provenance()
    onnx_dir = os.path.join(REPO_ROOT, "saved_models", checkpoint_tag, "onnx")
    os.makedirs(onnx_dir, exist_ok=True)
    torch.set_num_threads(threads)

    # 0. onnx_predict's constants and NumPy preprocessing must match the evaluation pipeline.
    assert onnx_predict.IMAGE_SIZE == T.IMAGE_SIZE and onnx_predict.BLUR_RADIUS == T.BLUR_RADIUS
    assert np.allclose(onnx_predict.IMAGENET_MEAN, T.IMAGENET_MEAN) and np.allclose(onnx_predict.IMAGENET_STD, T.IMAGENET_STD)
    paths = [full_dataset.samples[i][0] for i in test_indices]
    y_true = [full_dataset.samples[i][1] for i in test_indices]
    sample_diffs = [float(np.abs(onnx_predict.preprocess(p) - preprocess(p).numpy()).max()) for p in paths[:200]]
    print(f"NumPy vs evaluation preprocessing, 200 test images: max |difference| = {max(sample_diffs):.2e}")

    report = {"checkpoint_tag": checkpoint_tag, "holdout_tag": holdout_tag, "opset": OPSET,
              "onnxruntime": onnx_predict.ort.__version__, "onnx": onnx.__version__,
              "preprocessing_max_abs_diff_200_images": max(sample_diffs), "models": {}, "provenance": prov}
    sessions = {}
    for name in MODELS:
        out_path = os.path.join(onnx_dir, f"{name}.onnx")
        model, exporter = export(name, checkpoint_tag, out_path)
        sessions[name] = onnx_predict.session(out_path, threads)
        # Logit agreement on a real batch of 16 test images.
        batch = np.concatenate([onnx_predict.preprocess(p) for p in paths[:16]])
        with torch.inference_mode():
            ref = model(torch.from_numpy(batch)).numpy()
        (got,) = sessions[name].run(None, {sessions[name].get_inputs()[0].name: batch})
        report["models"][name] = {"exporter": exporter, "onnx_path": os.path.relpath(out_path, REPO_ROOT),
                                  "onnx_size_mb": os.path.getsize(out_path) / (1024 ** 2),
                                  "max_abs_logit_diff_vs_pytorch": float(np.abs(ref - got).max())}
        print(f"{name}: exported ({exporter}), {report['models'][name]['onnx_size_mb']:.2f} MB, "
              f"max |logit difference| vs PyTorch {report['models'][name]['max_abs_logit_diff_vs_pytorch']:.2e}")
        del model

    # Parity on the full test set through the PyTorch-free path.
    preds = {name: [] for name in MODELS}
    start = time.time()
    for i in range(0, len(paths), batch_size):
        batch = np.concatenate([onnx_predict.preprocess(p) for p in paths[i:i + batch_size]])
        for name in MODELS:
            preds[name].extend(onnx_predict.predict(sessions[name], batch).argmax(axis=1).tolist())
        done = min(i + batch_size, len(paths))
        if done % (batch_size * 20) == 0 or done == len(paths):
            print(f"parity {done}/{len(paths)} ({time.time() - start:.0f} s)", flush=True)
    for name in MODELS:
        saved = read_json(os.path.join(REPO_ROOT, "outputs", "runs", holdout_tag, "holdout", f"{name}.json"))
        ref = saved["predictions"]["y_pred"]
        mism = [k for k, (a, b) in enumerate(zip(preds[name], ref)) if a != b]
        acc = sum(int(a == b) for a, b in zip(preds[name], y_true)) / len(paths)
        report["models"][name].update({"matches": len(paths) - len(mism), "n_images": len(paths),
                                       "mismatched_test_positions": mism, "onnx_accuracy": acc,
                                       "reported_accuracy": saved["test_metrics"]["accuracy"]})
        print(f"{name:<12} ONNX (no PyTorch) {len(paths) - len(mism)}/{len(paths)} predictions match the thesis "
              f"holdout | accuracy {acc:.4f} (reported {saved['test_metrics']['accuracy']:.4f})")

    report["models"] = {name: {**report["models"][name], "latency": lat}
                        for name, lat in time_models(sessions, paths, runs, warmup, threads, holdout_tag).items()}
    path = write_json(os.path.join(run_dir(out_tag), "onnx_report.json"), report)
    print(f"Saved {path}")


def time_models(sessions, paths, runs, warmup, threads, holdout_tag):
    """CPU latency with the thesis protocol: batch 1, all models back to back, then in reverse order."""
    samples = [onnx_predict.preprocess(p) for p in paths[:runs]]
    passes = {name: {} for name in MODELS}
    for pass_name, order in (("pass1", MODELS), ("pass2_reversed", tuple(reversed(MODELS)))):
        for name in order:
            passes[name][pass_name] = latency(sessions[name], samples, warmup)
    out = {}
    for name in MODELS:
        p1, p2 = stats(passes[name]["pass1"]), stats(passes[name]["pass2_reversed"])
        cpu_torch = os.path.join(REPO_ROOT, "outputs", "runs", holdout_tag, "cpu_profile", f"{name}.json")
        torch_ms = read_json(cpu_torch)["pass1"]["mean"] if os.path.isfile(cpu_torch) else None
        out[name] = {
            "settings": {"batch_size": 1, "warmup": warmup, "runs": len(samples), "threads": threads,
                         "provider": "CPUExecutionProvider"},
            "pass1": {**p1, "samples": passes[name]["pass1"]},
            "pass2_reversed": {**p2, "samples": passes[name]["pass2_reversed"]},
            "passes_agree": abs(p1["mean"] - p2["mean"]) <= p1["std"],
            "pytorch_cpu_ms_mean": torch_ms,
        }
        print(f"{name:<12} ONNX Runtime CPU {p1['mean']:.2f} ms/image (pass 2: {p2['mean']:.2f})"
              + (f" | PyTorch CPU {torch_ms:.2f} ms" if torch_ms else ""))
    return out


def latency_only(checkpoint_tag, holdout_tag, out_tag, threads, warmup, runs):
    """Re-times the existing exports (scenario S16 re-measurement); no export, no parity."""
    prov = provenance()
    onnx_dir = os.path.join(REPO_ROOT, "saved_models", checkpoint_tag, "onnx")
    sessions = {name: onnx_predict.session(os.path.join(onnx_dir, f"{name}.onnx"), threads) for name in MODELS}
    paths = [full_dataset.samples[i][0] for i in test_indices]
    lat = time_models(sessions, paths, runs, warmup, threads, holdout_tag)
    path = write_json(os.path.join(run_dir(out_tag), "onnx_latency.json"),
                      {"checkpoint_tag": checkpoint_tag, "models": lat, "provenance": prov})
    print(f"Saved {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export the evaluated models to ONNX and verify the export.")
    parser.add_argument("--checkpoint-tag", default=DEFAULT_CHECKPOINT_TAG)
    parser.add_argument("--holdout-tag", default="corn-final")
    parser.add_argument("--out-tag", default="onnx")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--latency-warmup", type=int, default=50)
    parser.add_argument("--latency-runs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--latency-only", action="store_true", help="Only re-time the existing exports.")
    args = parser.parse_args()
    if args.latency_only:
        latency_only(args.checkpoint_tag, args.holdout_tag, args.out_tag, args.threads, args.latency_warmup,
                     args.latency_runs)
        sys.exit(0)
    main(args.checkpoint_tag, args.holdout_tag, args.out_tag, args.threads, args.latency_warmup,
         args.latency_runs, args.batch_size)

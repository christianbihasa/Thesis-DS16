"""Healthy / diseased predictions from an exported ONNX model, without PyTorch.

Needs only numpy, Pillow and onnxruntime -- the footprint an edge device would carry. Preprocessing
re-implements the evaluation pipeline (resize 224x224 -> Gaussian blur r=1.5 -> [0, 1] -> ImageNet
normalization); onnx_export.py checks it against src/module1_preprocessing/transforms.py.

    python -m src.demo.onnx_predict path/to/leaf.jpg path/to/folder [--model mobilenetv2]
"""

import argparse
import os
import time

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageFilter

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
# Corn-only revision: the final seed-42 checkpoints are corn-abl-<winning config>-s42, the winner read from the
# corn ablation decision (as in inference.py, without importing torch).
def _default_onnx_dir():
    import json
    with open(os.path.join(REPO_ROOT, "outputs", "reports", "corn", "ablation", "decision.json"), encoding="utf-8") as f:
        return os.path.join(REPO_ROOT, "saved_models", f"corn-abl-{json.load(f)['winner']}-s42", "onnx")


DEFAULT_ONNX_DIR = _default_onnx_dir()

# Must stay equal to src/module1_preprocessing/transforms.py (checked by onnx_export.py).
IMAGE_SIZE = (224, 224)
BLUR_RADIUS = 1.5
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
CLASS_NAMES = ["healthy", "diseased"]
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")


def preprocess(source):
    """Photo path (or PIL image) -> float32 array 1x3x224x224, matching the evaluation pipeline."""
    image = source if isinstance(source, Image.Image) else Image.open(source)
    image = image.convert("RGB").resize(IMAGE_SIZE[::-1], Image.BILINEAR)
    image = image.filter(ImageFilter.GaussianBlur(BLUR_RADIUS))
    x = np.asarray(image, dtype=np.float32) / np.float32(255.0)
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None])


def softmax(logits):
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def session(model_path, threads=4):
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    return ort.InferenceSession(model_path, options, providers=["CPUExecutionProvider"])


def predict(sess, batch):
    """batch: float32 Nx3x224x224 -> probabilities Nx2."""
    (logits,) = sess.run(None, {sess.get_inputs()[0].name: batch})
    return softmax(logits)


def expand(paths):
    for p in paths:
        if os.path.isdir(p):
            for root, _, files in os.walk(p):
                for f in sorted(files):
                    if f.lower().endswith(IMAGE_EXTENSIONS):
                        yield os.path.join(root, f)
        else:
            yield p


def main():
    parser = argparse.ArgumentParser(description="Predict healthy / diseased with an ONNX model (no PyTorch).")
    parser.add_argument("paths", nargs="+", help="Image files and/or folders.")
    parser.add_argument("--model", default="mobilenetv2", choices=["mobilenetv2", "resnet18", "vgg16"])
    parser.add_argument("--onnx-dir", default=DEFAULT_ONNX_DIR)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    sess = session(os.path.join(args.onnx_dir, f"{args.model}.onnx"), args.threads)
    for path in expand(args.paths):
        x = preprocess(path)
        start = time.perf_counter()
        probs = predict(sess, x)[0]
        ms = (time.perf_counter() - start) * 1000.0
        label = CLASS_NAMES[int(probs.argmax())]
        print(f"{label:<9} {probs.max():6.1%}  {ms:6.1f} ms  {path}")


if __name__ == "__main__":
    main()

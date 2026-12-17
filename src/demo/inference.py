"""Turns photos into healthy / diseased predictions with the evaluated checkpoints.

The GUI, the parity check and the ONNX export all go through this module, so checking it against the
holdout predictions (parity_check.py) checks exactly what the demo shows. Preprocessing is the
evaluation pipeline itself (src/module1_preprocessing/transforms.py), not a copy of it.
"""

import os
import time

import torch

from src.module1_preprocessing.transforms import base_pipeline, eval_transform, load_rgb
from src.module2_training.models import CLASS_NAMES, MODEL_BUILDERS

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
# The final configuration's seed-42 models: the ones behind every Chapter IV holdout number. In the
# corn-only revision that is corn-abl-<winner>-s42, where the winner comes from the ablation decision.
def _final_checkpoint_tag():
    import json
    decision = os.path.join(REPO_ROOT, "outputs", "reports", "corn", "ablation", "decision.json")
    if os.path.isfile(decision):
        with open(decision, encoding="utf-8") as f:
            return f"corn-abl-{json.load(f)['winner']}-s42"
    raise FileNotFoundError(f"Missing '{decision}': it names the configuration chosen by the corn ablation, whose "
                            "seed-42 checkpoints the demo loads. Pass --checkpoint-tag explicitly.")


DEFAULT_CHECKPOINT_TAG = _final_checkpoint_tag()
DEFAULT_THREADS = 4  # Same as the thesis CPU-latency protocol (plan D7).
DISEASED = CLASS_NAMES.index("diseased")


def checkpoint_path(name, checkpoint_tag=DEFAULT_CHECKPOINT_TAG):
    return os.path.join(REPO_ROOT, "saved_models", checkpoint_tag, f"{name}_best.pth")


def load_model(name, checkpoint_tag=DEFAULT_CHECKPOINT_TAG, device="cpu"):
    path = checkpoint_path(name, checkpoint_tag)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Missing checkpoint '{path}'. Copy saved_models/{checkpoint_tag}/ from the "
                                "shared drive (see README, Demo).")
    model = MODEL_BUILDERS[name](pretrained=False)
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return model.to(device).eval()


def preprocess(source):
    """Photo (path, file object or PIL image) -> normalized 1x3x224x224 tensor, as in evaluation."""
    return eval_transform(base_pipeline(load_rgb(source))).unsqueeze(0)


def display_image(source):
    """The resized 224x224 image (before blur), for showing next to a prediction or heatmap."""
    return base_pipeline.transforms[0](load_rgb(source))


class Predictor:
    """Holds the loaded models and runs them on one or many photos."""

    def __init__(self, model_names=("mobilenetv2", "resnet18", "vgg16"), checkpoint_tag=DEFAULT_CHECKPOINT_TAG,
                 device="cpu", threads=DEFAULT_THREADS, warmup=10):
        self.device = torch.device(device)
        if self.device.type == "cpu" and threads:
            torch.set_num_threads(threads)
        self.threads = torch.get_num_threads()
        self.checkpoint_tag = checkpoint_tag
        self.models = {name: load_model(name, checkpoint_tag, self.device) for name in model_names}
        # Warm-up runs absorb one-off costs (memory allocation, kernel selection) so the first image
        # a panelist sees is timed like every other one.
        dummy = torch.zeros(1, 3, 224, 224, device=self.device)
        with torch.inference_mode():
            for model in self.models.values():
                for _ in range(warmup):
                    model(dummy)

    def _sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize()

    def predict_tensor(self, name, batch):
        """Returns (probabilities Nx2, milliseconds for the whole batch)."""
        with torch.inference_mode():
            self._sync()
            start = time.perf_counter()
            logits = self.models[name](batch.to(self.device))
            self._sync()
            ms = (time.perf_counter() - start) * 1000.0
        return torch.softmax(logits, dim=1).cpu(), ms

    def predict(self, sources, name="mobilenetv2", batch_size=16):
        """Predicts every photo; returns one dict per photo, in order.

        Batch size only groups the work: models are in eval mode, so each image's result does not
        depend on the others in its batch. Reported time is per image (batch time / batch size).
        """
        results = []
        for i in range(0, len(sources), batch_size):
            chunk = sources[i:i + batch_size]
            probs, ms = self.predict_tensor(name, torch.cat([preprocess(s) for s in chunk]))
            for p in probs:
                results.append(result_row(p, ms / len(chunk)))
        return results


def result_row(probs, ms):
    p_diseased = float(probs[DISEASED])
    label = CLASS_NAMES[int(probs.argmax())]
    return {"label": label, "p_diseased": p_diseased, "confidence": max(p_diseased, 1.0 - p_diseased), "ms": ms}

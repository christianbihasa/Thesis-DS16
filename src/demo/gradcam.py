"""Grad-CAM heatmaps: which part of the photo pushed the model toward its answer.

Grad-CAM (Selvaraju et al., 2017) weights the last convolutional feature maps by the gradient of the
chosen class score and keeps the positive part. Bright regions are where the evidence came from.
"""

import numpy as np
import torch
import torch.nn.functional as F
from matplotlib import colormaps
from PIL import Image

from src.demo.inference import display_image, preprocess

# Last convolutional block of each network (its output still has spatial layout: 7x7 for 224x224 input).
TARGET_LAYERS = {
    "mobilenetv2": lambda m: m.features[-1],
    "resnet18": lambda m: m.layer4[-1],
    "vgg16": lambda m: m.features[29],  # ReLU after the last conv, before the final max-pool
}


def heatmap(model, name, source, class_index=None):
    """Returns (cam HxW in [0, 1] at 224x224, probabilities, explained class index)."""
    captured = {}

    def keep(_module, _inputs, output):
        captured["acts"] = output
        output.register_hook(lambda grad: captured.__setitem__("grads", grad))

    handle = TARGET_LAYERS[name](model).register_forward_hook(keep)
    try:
        with torch.enable_grad():
            device = next(model.parameters()).device
            logits = model(preprocess(source).to(device))
            probs = torch.softmax(logits, dim=1)[0].detach().cpu()
            class_index = int(probs.argmax()) if class_index is None else class_index
            model.zero_grad(set_to_none=True)
            logits[0, class_index].backward()
    finally:
        handle.remove()

    acts, grads = captured["acts"].detach(), captured["grads"].detach()
    weights = grads.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * acts).sum(dim=1, keepdim=True))
    cam = F.interpolate(cam, size=(224, 224), mode="bilinear", align_corners=False)[0, 0]
    cam = cam - cam.min()
    cam = cam / cam.max() if cam.max() > 0 else cam
    model.zero_grad(set_to_none=True)
    return cam.cpu().numpy(), probs, class_index


def overlay(source, cam, alpha=0.45):
    """Blends the heatmap (turbo colormap) over the resized photo."""
    base = np.asarray(display_image(source), dtype=np.float32) / 255.0
    colored = colormaps["turbo"](cam)[..., :3]
    blended = (1 - alpha) * base + alpha * colored
    return Image.fromarray((blended * 255).clip(0, 255).astype(np.uint8))

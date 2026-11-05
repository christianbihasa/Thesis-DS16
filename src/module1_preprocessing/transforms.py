"""Image transforms shared by training, evaluation and the demo.

Kept free of the dataset (no manifest, no cache) so anything that only needs to turn a photo into a
model input -- the demo GUI, the ONNX export -- can import it without loading 24,703 images.
preprocessing.py re-exports every name here, so existing imports keep working.
"""

import torchvision.transforms as transforms
from PIL import Image, ImageFilter

IMAGE_SIZE = (224, 224)
BLUR_RADIUS = 1.5
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


# 1. Custom Gaussian Blur
# Defines a callable transformation class to perform noise reduction on PIL Image objects.
class GaussianBlur:
    def __init__(self, radius=BLUR_RADIUS):
        # Sets the standard deviation radius for spatial Gaussian smoothing.
        self.radius = radius

    def __call__(self, img):
        # Applies PIL's GaussianBlur filter to suppress high-frequency image noise before feature extraction.
        return img.filter(ImageFilter.GaussianBlur(self.radius))

    def __repr__(self):
        return f"GaussianBlur(radius={self.radius})"


# 2. Pre-processing Pipeline
# Module 1 steps shared by every split: Resizing -> Noise Reduction. These are deterministic, so
# build_cache.py can store their output once; ManifestDataset then applies only the rest.
base_pipeline = transforms.Compose([
    # Resizes all input crop images to 224x224 pixels required by MobileNetV2, ResNet, and VGG16.
    transforms.Resize(IMAGE_SIZE),

    # Executes the custom noise reduction filter to smooth out environmental artifacts.
    GaussianBlur(radius=BLUR_RADIUS),
])

# Validation / test: Tensor Conversion -> Normalization only (no randomness).
eval_transform = transforms.Compose([
    # Converts PIL Image objects into PyTorch tensors with pixel values scaled to [0, 1].
    transforms.ToTensor(),

    # Normalizes standard RGB channels using ImageNet mean and standard deviation vectors.
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

# Training only (config C): flips, small rotations and mild colour jitter before the same
# tensor conversion and normalization. No hue jitter: leaf colour (yellowing, browning) is the
# disease signal itself. Never applied to validation, test or CV held-out folds.
train_augment_transform = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

# The complete raw-image pipeline (base + eval), kept for reference and for build_cache.py --verify.
preprocessing_pipeline = transforms.Compose(base_pipeline.transforms + eval_transform.transforms)


def load_rgb(source):
    """Opens a path or file object (or passes a PIL image through) as RGB, exactly like the dataset does."""
    image = source if isinstance(source, Image.Image) else Image.open(source)
    return image.convert("RGB")

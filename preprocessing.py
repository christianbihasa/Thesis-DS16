import torch
import torchvision.transforms as transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import random_split, DataLoader
from PIL import ImageFilter

# 1. Custom Gaussian Blur
# Defines a callable transformation class to perform noise reduction on PIL Image objects.
class GaussianBlur:
    def __init__(self, radius=1.5):
        # Sets the standard deviation radius for spatial Gaussian smoothing.
        self.radius = radius

    def __call__(self, img):
        # Applies PIL's GaussianBlur filter to suppress high-frequency image noise before feature extraction.
        return img.filter(ImageFilter.GaussianBlur(self.radius))

# 2. Pre-processing Pipeline
# Chaining Module 1 operations: Resizing -> Noise Reduction -> Tensor Conversion -> Normalization.
preprocessing_pipeline = transforms.Compose([
    # Resizes all input crop images to 224x224 pixels required by MobileNetV2, ResNet, and VGG16.
    transforms.Resize((224, 224)),
    
    # Executes the custom noise reduction filter to smooth out environmental artifacts.
    GaussianBlur(radius=1.5),
    
    # Converts PIL Image objects into PyTorch tensors with pixel values scaled to [0, 1].
    transforms.ToTensor(),
    
    # Normalizes standard RGB channels using ImageNet mean and standard deviation vectors.
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# 3. Load Dataset
# Specifies the target directory holding crop dataset folders.
dataset_path = "./datasets"

# ImageFolder automatically reads subfolders inside './datasets' ('rice', 'corn', 'coconut'),
# assigns integer labels based on folder names, and applies the pre-processing pipeline.
full_dataset = ImageFolder(
    root=dataset_path,
    transform=preprocessing_pipeline
)

# 4. Check Classes
# Prints the detected class names mapped from 'rice', 'corn', and 'coconut' and the total dataset count.
print("Classes:", full_dataset.classes)
print("Number of images:", len(full_dataset))

# 5. Split Dataset
# Calculates absolute image counts for the required 80% Training, 10% Validation, and 10% Testing splits.
total_size = len(full_dataset)

train_size = int(0.8 * total_size)
val_size = int(0.1 * total_size)
test_size = total_size - train_size - val_size

# Randomly partitions the full dataset according to calculated split sizes with a seed for exact reproducibility.
train_dataset, val_dataset, test_dataset = random_split(
    full_dataset,
    [train_size, val_size, test_size],
    generator=torch.Generator().manual_seed(42)
)

# 6. Create DataLoaders
# Wraps data splits into batched iterators for execution during Module 2 model training and testing.
batch_size = 32

# Shuffles training samples every epoch to prevent sequence bias during gradient descent.
train_loader = DataLoader(
    train_dataset,
    batch_size=batch_size,
    shuffle=True
)

# Keeps validation samples in fixed order for consistent evaluation criteria across iterations.
val_loader = DataLoader(
    val_dataset,
    batch_size=batch_size,
    shuffle=False
)

# Keeps testing samples in fixed order for final benchmark data gathering.
test_loader = DataLoader(
    test_dataset,
    batch_size=batch_size,
    shuffle=False
)

# 7. Verify the Pipeline
# Pulls a single training batch to verify output shapes and label assignments before feeding Module 2.
images, labels = next(iter(train_loader))

# Displays the image tensor dimensions [batch_size, channels, height, width] and target class indices.
print("Batch image shape:", images.shape)
print("Batch labels:", labels)
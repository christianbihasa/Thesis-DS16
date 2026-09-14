import torch
import torchvision.transforms as transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import random_split, DataLoader
from PIL import ImageFilter

# Custom transform block for Noise Reduction
# This explicitly addresses the "Noise Reduction" block shown in Module 1[cite: 2].
class GaussianBlur(object):
    def __init__(self, radius=2):
        self.radius = radius

    def __call__(self, img):
        # Applies a Gaussian blur filter to the PIL Image to reduce high-frequency environmental noise[cite: 2].
        return img.filter(ImageFilter.GaussianBlur(self.radius))

# 1. Define the Pre-processing Pipeline
# This composition handles Resizing, Noise Reduction, and Normalization sequentially before feeding to the models[cite: 2].
preprocessing_pipeline = transforms.Compose([
    # Resizing: Scales images to 224x224, which is the standard optimal input size for MobileNetV2, ResNet, and VGG16[cite: 2].
    transforms.Resize((224, 224)),
    
    # Noise Reduction: Applies the custom Gaussian Blur to smooth the image and remove artifacts[cite: 2].
    GaussianBlur(radius=1.5),
    
    # Converts the PIL Image to a PyTorch Tensor for framework compatibility
    transforms.ToTensor(),
    
    # Normalization: Standardizes pixel values using ImageNet channel means and standard deviations to stabilize training[cite: 2].
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# 2. Labeling and Data Loading
# PyTorch's ImageFolder automatically handles the "Labeling" step by assigning class labels based on the folder structure[cite: 2].
# (e.g., folders named 'Healthy_Rice', 'Diseased_Corn' automatically become distinct classes).
dataset_path = "./datasets" 
full_dataset = ImageFolder(root=dataset_path, transform=preprocessing_pipeline)

# 3. Dataset Splitting
# Calculates the exact number of images required for the 80% training, 10% validation, and 10% testing partitions[cite: 2].
total_size = len(full_dataset)
train_size = int(0.8 * total_size)
val_size = int(0.1 * total_size)
test_size = total_size - train_size - val_size

# Randomly partitions the dataset into the defined 80/10/10 split to ensure unbiased model training and evaluation[cite: 2].
train_dataset, val_dataset, test_dataset = random_split(
    full_dataset, 
    [train_size, val_size, test_size],
    generator=torch.Generator().manual_seed(42) # Seed set for reproducibility across tests
)

# 4. DataLoader Initialization
# Wraps the split datasets into iterables that feed batches of processed images into the CNN architectures during Module 2[cite: 2].
batch_size = 32

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
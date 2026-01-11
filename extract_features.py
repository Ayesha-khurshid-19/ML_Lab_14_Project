import os
import numpy as np
import torch
from torchvision import transforms
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
from PIL import Image
from tqdm import tqdm

# ROOT directory (VERY IMPORTANT)
IMAGE_ROOT = r"F:\7th_sem\ML\LAB\lab_14\dataset\sentinel"

# Output files
OUTPUT_FEATURES = "features.npy"
OUTPUT_PATHS = "image_paths.npy"

device = torch.device("cpu")

# Load pretrained EfficientNet
weights = EfficientNet_B0_Weights.DEFAULT
model = efficientnet_b0(weights=weights)
model.classifier = torch.nn.Identity()
model.eval()
model.to(device)

# Image preprocessing
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

features = []
image_paths = []

# Walk through ALL subfolders
for root, dirs, files in os.walk(IMAGE_ROOT):
    for file in files:
        if file.lower().endswith((".jpg", ".png", ".jpeg", ".tif")):
            img_path = os.path.join(root, file)

            try:
                img = Image.open(img_path).convert("RGB")
                img = transform(img).unsqueeze(0).to(device)

                with torch.no_grad():
                    feat = model(img)
                    feat = feat.squeeze().numpy()

                features.append(feat)
                image_paths.append(img_path)

            except Exception as e:
                print("Skipping:", img_path)

features = np.array(features)

np.save(OUTPUT_FEATURES, features)
np.save(OUTPUT_PATHS, image_paths)

print("Feature extraction completed")
print("Total images processed:", len(features))
print("Feature shape:", features.shape)
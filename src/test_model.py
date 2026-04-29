import torch
import timm
from torchvision import transforms
from PIL import Image
import os

# -------------------------
# CONFIG
# -------------------------
MODEL_PATH = "../saved_model/model.pth"
NUM_CLASSES = 4

# ⚠️ IMPORTANT: use YOUR dataset class names
CLASS_NAMES = ["cylindrical_bottle", "rectangle_box", "rectangular_bottle_curved", "tube"]

DEVICE = "cpu"

# -------------------------
# LOAD MODEL (FIXED)
# -------------------------
# 🔥 THIS IS THE FIX → use convnext_tiny
model = timm.create_model("convnext_tiny", pretrained=False, num_classes=NUM_CLASSES)

model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.to(DEVICE)
model.eval()

# -------------------------
# TRANSFORM (same as training)
# -------------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# -------------------------
# INPUT IMAGE
# -------------------------
image_path = input("📂 Enter image path: ")

if not os.path.exists(image_path):
    print("❌ Image not found. Check path again.")
    exit()

# -------------------------
# LOAD IMAGE
# -------------------------
image = Image.open(image_path).convert("RGB")

# -------------------------
# PREDICTION
# -------------------------
image_tensor = transform(image).unsqueeze(0).to(DEVICE)

with torch.no_grad():
    outputs = model(image_tensor)
    probs = torch.softmax(outputs, dim=1)
    pred = torch.argmax(probs, dim=1).item()
    confidence = probs[0][pred].item()

# -------------------------
# OUTPUT
# -------------------------
print("\n🔍 RESULT")
print("----------------------")
print(f"Predicted Class: {CLASS_NAMES[pred]}")
print(f"Confidence: {confidence*100:.2f}%")
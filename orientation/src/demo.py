import torch
import cv2
import os
from torchvision import transforms
import matplotlib.pyplot as plt
import timm
import torch.nn as nn

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Load EfficientNet (best model)
model = timm.create_model("efficientnet_b0", pretrained=False)
model.classifier = nn.Linear(model.classifier.in_features, 4)

# Load your trained model
model.load_state_dict(torch.load("artifacts/efficientnet.pth", map_location=DEVICE))model.to(DEVICE)
model.eval()

# Transform
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

def predict_and_rotate(image_path):
    img = cv2.imread(image_path)
    input_tensor = transform(img).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        output = model(input_tensor)
        pred = torch.argmax(output, 1).item()

    # Rotate
    if pred == 1:
        rotated = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    elif pred == 2:
        rotated = cv2.rotate(img, cv2.ROTATE_180)
    elif pred == 3:
        rotated = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    else:
        rotated = img

    return img, rotated, pred

# Test on few images
test_folder = "../data/orientation_dataset/90"

for file in os.listdir(test_folder)[:3]:
    path = os.path.join(test_folder, file)

    original, corrected, pred = predict_and_rotate(path)

    plt.figure(figsize=(8,4))

    plt.subplot(1,2,1)
    plt.imshow(cv2.cvtColor(original, cv2.COLOR_BGR2RGB))
    plt.title("Original")

    plt.subplot(1,2,2)
    plt.imshow(cv2.cvtColor(corrected, cv2.COLOR_BGR2RGB))
    plt.title(f"Corrected (Pred: {pred*90}°)")

    plt.show()
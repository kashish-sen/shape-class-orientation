import torch
import cv2
import os
from torchvision import transforms
import timm
import torch.nn as nn

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

model = timm.create_model("efficientnet_b0", pretrained=False)
model.classifier = nn.Linear(model.classifier.in_features, 4)
model.load_state_dict(torch.load("../artifacts/efficientnet.pth", map_location=DEVICE))
model.to(DEVICE)
model.eval()

transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

idx_to_angle = {
    0: 0,
    1: 90,
    2: 180,
    3: 270
}

def predict_and_rotate(image_path):
    img = cv2.imread(image_path)
    input_tensor = transform(img).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        output = model(input_tensor)
        pred = torch.argmax(output, 1).item()

    angle = idx_to_angle[pred]

    if angle == 90:
        rotated = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    elif angle == 180:
        rotated = cv2.rotate(img, cv2.ROTATE_180)
    elif angle == 270:
        rotated = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    else:
        rotated = img

    return img, rotated, angle

# Test
folder = "../data/orientation_dataset/90"

for file in os.listdir(folder)[:3]:
    path = os.path.join(folder, file)
    original, corrected, angle = predict_and_rotate(path)
    print(file, "Predicted:", angle)
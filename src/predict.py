import torch
import timm
from torchvision import transforms
from PIL import Image

MODEL_PATH = "../saved_model/model.pth"
NUM_CLASSES = 4
CLASS_NAMES = ["circle", "square", "triangle", "star"]
DEVICE = "cpu"

model = timm.create_model("convnext_tiny", pretrained=False, num_classes=NUM_CLASSES)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

def predict_image(image, threshold):

    image = transform(image).unsqueeze(0)

    with torch.no_grad():
        outputs = model(image)
        probs = torch.softmax(outputs, dim=1)

        confidence, pred = torch.max(probs, dim=1)

    if confidence.item() < threshold:
        return "Uncertain", confidence.item()

    return CLASS_NAMES[pred.item()], confidence.item()
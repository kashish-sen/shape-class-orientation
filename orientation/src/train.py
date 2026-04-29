import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
import timm
import mlflow
import mlflow.pytorch
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import os
import numpy as np
import pandas as pd

mlflow.enable_system_metrics_logging()

DATA_DIR = "../data/orientation_dataset"
BATCH_SIZE = 32
EPOCHS = 10
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

dataset = datasets.ImageFolder(DATA_DIR, transform=transform)

# ✅ ADD THIS (IMPORTANT FOR STREAMLIT FIX)
print("Class to index mapping:", dataset.class_to_idx)

train_loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

num_classes = len(dataset.classes)
class_names = dataset.classes


def get_model(name):
    if name == "efficientnet":
        model = timm.create_model("efficientnet_b0", pretrained=True)
        model.classifier = nn.Linear(model.classifier.in_features, num_classes)

    elif name == "resnet":
        model = models.resnet50(pretrained=True)
        model.fc = nn.Linear(model.fc.in_features, num_classes)

    # ❌ REMOVED mobilenet part

    return model.to(DEVICE)


def train_model(model_name):
    model = get_model(model_name)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    all_preds = []
    all_labels = []
    loss_list = []

    with mlflow.start_run(run_name=model_name):

        mlflow.log_param("model", model_name)

        for epoch in range(EPOCHS):
            total_loss = 0
            correct = 0
            total = 0

            model.train()

            for images, labels in train_loader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)

                outputs = model(images)
                loss = criterion(outputs, labels)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                total_loss += loss.item()

                _, preds = torch.max(outputs, 1)

                correct += (preds == labels).sum().item()
                total += labels.size(0)

                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

            acc = correct / total
            avg_loss = total_loss / len(train_loader)
            loss_list.append(avg_loss)

            print(f"{model_name} | Epoch {epoch+1} | Loss: {avg_loss:.4f} | Acc: {acc:.4f}")

            # ✅ THIS GUARANTEES OVERVIEW METRICS
            mlflow.log_metric("accuracy", acc, step=epoch)
            mlflow.log_metric("loss", avg_loss, step=epoch)

        # ✅ SAVE MODEL
        os.makedirs("../artifacts", exist_ok=True)
        model_path = f"../artifacts/{model_name}.pth"
        torch.save(model.state_dict(), model_path)

        mlflow.pytorch.log_model(model, model_name)

        # ✅ CONFUSION MATRIX
        cm = confusion_matrix(all_labels, all_preds)
        plt.figure(figsize=(6,5))
        sns.heatmap(cm, annot=True, fmt="d",
                    xticklabels=class_names,
                    yticklabels=class_names)
        plt.xlabel("Predicted")
        plt.ylabel("Actual")

        cm_path = f"../artifacts/{model_name}_cm.png"
        plt.savefig(cm_path)
        plt.close()
        mlflow.log_artifact(cm_path)

        # ✅ LOSS CURVE
        plt.plot(loss_list)
        plt.title("Loss Curve")
        loss_path = f"../artifacts/{model_name}_loss.png"
        plt.savefig(loss_path)
        plt.close()
        mlflow.log_artifact(loss_path)

        # ✅ MODEL METRICS TAB FIX
        df = pd.DataFrame({
            "label": np.array(all_labels),
            "prediction": np.array(all_preds)
        })

        mlflow.evaluate(
            data=df,
            targets="label",
            predictions="prediction",
            model_type="classifier"
        )


for m in ["efficientnet"]:   # 🔥 KEEP ONLY BEST MODEL
    train_model(m)
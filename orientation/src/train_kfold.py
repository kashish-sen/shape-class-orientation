import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import KFold
from sklearn.metrics import accuracy_score, confusion_matrix
import timm
import mlflow
import mlflow.pytorch
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns

mlflow.enable_system_metrics_logging()

DATA_DIR = "../data/orientation_dataset"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
EPOCHS = 5
BATCH_SIZE = 32
K = 5

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

dataset = datasets.ImageFolder(DATA_DIR, transform=transform)
print("Class mapping:", dataset.class_to_idx)

kfold = KFold(n_splits=K, shuffle=True, random_state=42)

def get_model():
    model = timm.create_model("efficientnet_b0", pretrained=True)
    model.classifier = nn.Linear(model.classifier.in_features, 4)
    return model.to(DEVICE)

for fold, (train_idx, val_idx) in enumerate(kfold.split(dataset)):

    train_loader = DataLoader(Subset(dataset, train_idx), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(Subset(dataset, val_idx), batch_size=BATCH_SIZE)

    model = get_model()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    all_preds, all_labels = [], []
    loss_list = []

    with mlflow.start_run(run_name=f"fold_{fold}"):

        mlflow.log_param("fold", fold)

        for epoch in range(EPOCHS):
            model.train()
            total_loss = 0

            for images, labels in train_loader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)

                outputs = model(images)
                loss = criterion(outputs, labels)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                total_loss += loss.item()

            avg_loss = total_loss / len(train_loader)
            loss_list.append(avg_loss)

            # VALIDATION
            model.eval()
            preds, targets = [], []

            with torch.no_grad():
                for images, labels in val_loader:
                    images = images.to(DEVICE)
                    outputs = model(images)
                    pred = torch.argmax(outputs, 1).cpu().numpy()

                    preds.extend(pred)
                    targets.extend(labels.numpy())

            acc = accuracy_score(targets, preds)

            mlflow.log_metric("loss", avg_loss, step=epoch)
            mlflow.log_metric("accuracy", acc, step=epoch)

            all_preds.extend(preds)
            all_labels.extend(targets)

        # SAVE MODEL
        os.makedirs("../artifacts", exist_ok=True)
        model_path = f"../artifacts/model_fold_{fold}.pth"
        torch.save(model.state_dict(), model_path)

        mlflow.pytorch.log_model(model, f"model_fold_{fold}")

        # CONFUSION MATRIX
        cm = confusion_matrix(all_labels, all_preds)
        plt.figure(figsize=(6,5))
        sns.heatmap(cm, annot=True, fmt="d")
        cm_path = f"../artifacts/cm_fold_{fold}.png"
        plt.savefig(cm_path)
        plt.close()
        mlflow.log_artifact(cm_path)

        # LOSS CURVE
        plt.plot(loss_list)
        loss_path = f"../artifacts/loss_fold_{fold}.png"
        plt.savefig(loss_path)
        plt.close()
        mlflow.log_artifact(loss_path)
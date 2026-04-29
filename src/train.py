import torch
import mlflow
import mlflow.pytorch
import timm
import os

from torchvision import datasets, transforms
from torch import nn, optim
from torch.utils.data import DataLoader, Subset
from sklearn.metrics import accuracy_score
from sklearn.model_selection import KFold

from utils import plot_loss, plot_accuracy, plot_confusion_matrix

# -------------------------
# MLFLOW
# -------------------------
mlflow.enable_system_metrics_logging()
mlflow.set_experiment("Shape Classification")

DEVICE = "cpu"

# -------------------------
# CONFIG
# -------------------------
DATA_DIR = "../"
BATCH_SIZE = 32
EPOCHS = 10
LR = 3e-4
NUM_CLASSES = 4

# -------------------------
# TRANSFORMS
# -------------------------
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(25),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# -------------------------
# DATA
# -------------------------
full_data = datasets.ImageFolder(f"{DATA_DIR}/train", transform=train_transform)

kf = KFold(n_splits=5, shuffle=True, random_state=42)

# -------------------------
# TRAIN FUNCTION
# -------------------------
def train_model(model_name, train_loader, val_loader, fold):

    run = mlflow.start_run(run_name=f"{model_name}_fold_{fold}")

    try:
        mlflow.log_params({
            "model": model_name,
            "batch_size": BATCH_SIZE,
            "epochs": EPOCHS,
            "learning_rate": LR,
            "fold": fold
        })

        model = timm.create_model(model_name, pretrained=True, num_classes=NUM_CLASSES)
        model.to(DEVICE)

        # Freeze backbone
        for param in model.parameters():
            param.requires_grad = False

        for param in model.get_classifier().parameters():
            param.requires_grad = True

        criterion = nn.CrossEntropyLoss()
        optimizer = optim.AdamW(model.parameters(), lr=LR)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.5)

        best_acc = 0
        patience = 3
        trigger = 0

        train_losses = []
        val_accuracies = []

        for epoch in range(EPOCHS):

            print(f"📌 Fold {fold} | Epoch {epoch+1}/{EPOCHS}")

            # -------- TRAIN --------
            model.train()
            running_loss = 0

            for images, labels in train_loader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)

                optimizer.zero_grad()
                outputs = model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

                running_loss += loss.item()

            train_loss = running_loss / len(train_loader)
            train_losses.append(train_loss)

            # -------- VALIDATION --------
            model.eval()
            preds, true = [], []

            with torch.no_grad():
                for images, labels in val_loader:
                    images = images.to(DEVICE)
                    outputs = model(images)

                    pred = torch.argmax(outputs, dim=1).cpu().numpy()
                    preds.extend(pred)
                    true.extend(labels.numpy())

            acc = accuracy_score(true, preds)
            val_accuracies.append(acc)

            mlflow.log_metric("train_loss", train_loss, step=epoch)
            mlflow.log_metric("val_accuracy", acc, step=epoch)

            # TRACE LOGGING
            mlflow.log_dict({
                "epoch": epoch,
                "train_loss": train_loss,
                "val_accuracy": acc
            }, f"trace_epoch_{epoch}.json")

            # -------- SAVE BEST --------
            if acc > best_acc:
                best_acc = acc
                trigger = 0

                print("💾 Saving best model...")

                os.makedirs("../saved_model", exist_ok=True)
                torch.save(model.state_dict(), "../saved_model/model.pth")

                # ✅ FIXED (NO pt2 ERROR)
                mlflow.pytorch.log_model(model, "model")

            else:
                trigger += 1
                print(f"⏳ Early stopping counter: {trigger}/{patience}")

                if trigger >= patience:
                    print("🛑 Early stopping triggered!")
                    break

            scheduler.step()

        # -------- ARTIFACTS --------
        loss_path = plot_loss(train_losses)
        acc_path = plot_accuracy(val_accuracies)
        cm_path = plot_confusion_matrix(true, preds)

        mlflow.log_artifact(loss_path)
        mlflow.log_artifact(acc_path)
        mlflow.log_artifact(cm_path)

        print("✅ Run completed!")

    finally:
        # ✅ FIXES "RUNNING FOREVER" ISSUE
        mlflow.end_run()


# -------------------------
# MAIN
# -------------------------
if __name__ == "__main__":

    print("🔥 TRAINING STARTED")

    models = ["convnext_tiny"]

    for model_name in models:
        for fold, (train_idx, val_idx) in enumerate(kf.split(full_data)):

            print(f"\n🔁 STARTING FOLD {fold}")

            train_subset = Subset(full_data, train_idx)
            val_subset = Subset(full_data, val_idx)

            train_loader = DataLoader(train_subset, batch_size=BATCH_SIZE, shuffle=True)
            val_loader = DataLoader(val_subset, batch_size=BATCH_SIZE)

            train_model(model_name, train_loader, val_loader, fold)

    print("✅ ALL DONE")
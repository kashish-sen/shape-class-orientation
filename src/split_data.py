import os
import shutil
import random

SOURCE = "../train"
VAL = "../val"

split_ratio = 0.2

for label in os.listdir(SOURCE):
    label_path = os.path.join(SOURCE, label)

    if not os.path.isdir(label_path):
        continue

    images = os.listdir(label_path)
    random.shuffle(images)

    split_index = int(len(images) * split_ratio)
    val_images = images[:split_index]

    os.makedirs(os.path.join(VAL, label), exist_ok=True)

    for img in val_images:
        src = os.path.join(label_path, img)
        dst = os.path.join(VAL, label, img)

        shutil.move(src, dst)

print("✅ Done splitting data!")
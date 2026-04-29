import cv2
import os

SOURCE = "../data/Orientation_sample2"
DEST = "../data/orientation_dataset"

angles = [0, 90, 180, 270]

# Create folders
for angle in angles:
    os.makedirs(f"{DEST}/{angle}", exist_ok=True)

# Generate dataset
for file in os.listdir(SOURCE):
    if file.endswith(".jpg"):
        img = cv2.imread(os.path.join(SOURCE, file))

        for angle in angles:
            if angle == 0:
                rotated = img
            elif angle == 90:
                rotated = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
            elif angle == 180:
                rotated = cv2.rotate(img, cv2.ROTATE_180)
            elif angle == 270:
                rotated = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)

            cv2.imwrite(f"{DEST}/{angle}/{file}", rotated)

print("✅ Dataset created!")
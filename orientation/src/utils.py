import torch
import cv2

idx_to_angle = {
    0: 0,
    1: 90,
    2: 180,
    3: 270
}

def predict_with_confidence(model, img, transform, device, threshold=0.7):
    """
    Returns (pred_idx, confidence, all_probs_dict) or (None, confidence, all_probs_dict)
    if confidence is below threshold.
    """
    input_tensor = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(input_tensor)
        probs = torch.softmax(output, dim=1)[0]  # shape: (4,)
        confidence, pred = torch.max(probs, 0)

    confidence = confidence.item()
    pred = pred.item()

    all_probs = {idx_to_angle[i]: round(probs[i].item() * 100, 2) for i in range(4)}

    if confidence < threshold:
        return None, confidence, all_probs

    return pred, confidence, all_probs


def rotate_image(img, angle):
    """Rotate image to correct orientation (inverse of detected rotation)."""
    if angle == 90:
        return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    elif angle == 180:
        return cv2.rotate(img, cv2.ROTATE_180)
    elif angle == 270:
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    return img
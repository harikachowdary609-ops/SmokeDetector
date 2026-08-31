import cv2
import numpy as np

def extract_image_features(image_bgr):
    if image_bgr is None:
        raise ValueError("The image could not be decoded.")

    image = cv2.resize(image_bgr, (224, 224))
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    features = []

    for channel in range(3):
        hist = cv2.calcHist([rgb], [channel], None, [16], [0, 256]).flatten()
        hist = hist / (hist.sum() + 1e-8)
        features.extend(hist.tolist())

    edges = cv2.Canny(gray, 100, 200)
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)

    features.extend([
        float(gray.mean()) / 255.0,
        float(gray.std()) / 255.0,
        float(np.percentile(gray, 25)) / 255.0,
        float(np.percentile(gray, 50)) / 255.0,
        float(np.percentile(gray, 75)) / 255.0,
        float((edges > 0).mean()),
        float(laplacian.var()) / 10000.0,
    ])

    for channel in range(3):
        features.extend([
            float(hsv[:, :, channel].mean()) / 255.0,
            float(hsv[:, :, channel].std()) / 255.0,
        ])

    return np.asarray(features, dtype=np.float32)

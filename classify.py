import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.mobilenet import preprocess_input

MODEL_PATH = "models/mobilenet_classifier.h5"
IMG_SIZE = 224
CLASSES = ["caries", "deep_caries", "healthy", "lesion"]

MODEL = tf.keras.models.load_model(MODEL_PATH) if os.path.exists(MODEL_PATH) else None


def classify(image_path):
    if MODEL is None:
        return "unknown", 0.0

    if not os.path.exists(image_path):
        return "unknown", 0.0

    img = cv2.imread(image_path)
    if img is None:
        return "unknown", 0.0

    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = img.astype("float32")
    img = preprocess_input(img)
    img = np.expand_dims(img, axis=0)

    pred = MODEL.predict(img, verbose=0)[0]

    print("\nPrediction probabilities:")
    for i, c in enumerate(CLASSES):
        print(f"{c}: {pred[i]:.4f}")

    idx = int(np.argmax(pred))
    label = CLASSES[idx]
    confidence = float(pred[idx]) * 100.0

    return label, confidence
import os
import cv2
import joblib
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input

MODEL_PATH = "models/hybrid_model.pkl"
CLASSES_PATH = "models/hybrid_classes.pkl"
IMG_SIZE = 224

feature_extractor = MobileNetV2(
    weights="imagenet",
    include_top=False,
    pooling="avg",
    input_shape=(IMG_SIZE, IMG_SIZE, 3)
)

clf = joblib.load(MODEL_PATH) if os.path.exists(MODEL_PATH) else None
class_names = joblib.load(CLASSES_PATH) if os.path.exists(CLASSES_PATH) else None


def hybrid_classify(image_path):
    if clf is None or class_names is None:
        return "unknown", 0.0

    if not os.path.exists(image_path):
        return "unknown", 0.0

    img = cv2.imread(image_path)
    if img is None:
        return "unknown", 0.0

    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype("float32")
    img = preprocess_input(img)
    img = np.expand_dims(img, axis=0)

    features = feature_extractor.predict(img, verbose=0)

    pred_label = clf.predict(features)[0]

    if hasattr(clf, "predict_proba"):
        probs = clf.predict_proba(features)[0]
        confidence = float(np.max(probs)) * 100.0

        print("\nHybrid prediction probabilities:")
        for i, c in enumerate(clf.classes_):
            print(f"{c}: {probs[i]:.4f}")
    else:
        confidence = 0.0

    return pred_label, confidence
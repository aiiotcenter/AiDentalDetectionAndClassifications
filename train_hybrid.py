import os
import cv2
import joblib
import numpy as np
import tensorflow as tf

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input

# =========================
# PATHS
# =========================
TRAIN_DIR = "dataset/classification/train"
VAL_DIR = "dataset/classification/val"
TEST_DIR = "dataset/classification/test"

MODEL_SAVE_PATH = "models/hybrid_model.pkl"
CLASS_NAMES_SAVE_PATH = "models/hybrid_classes.pkl"

# =========================
# SETTINGS
# =========================
IMG_SIZE = 224
CLASS_NAMES = ["caries", "deep_caries", "healthy", "lesion"]

# =========================
# LOAD FEATURE EXTRACTOR
# =========================
feature_extractor = MobileNetV2(
    weights="imagenet",
    include_top=False,
    pooling="avg",
    input_shape=(IMG_SIZE, IMG_SIZE, 3)
)


def load_images_and_labels(base_dir):
    images = []
    labels = []

    for class_name in CLASS_NAMES:
        class_dir = os.path.join(base_dir, class_name)

        if not os.path.exists(class_dir):
            print(f"Warning: missing folder -> {class_dir}")
            continue

        for file_name in os.listdir(class_dir):
            file_path = os.path.join(class_dir, file_name)

            img = cv2.imread(file_path)
            if img is None:
                continue

            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = img.astype("float32")
            img = preprocess_input(img)

            images.append(img)
            labels.append(class_name)

    return np.array(images), np.array(labels)


def extract_features(images):
    features = feature_extractor.predict(images, verbose=0)
    return features


def main():
    print("Loading training data...")
    X_train_img, y_train = load_images_and_labels(TRAIN_DIR)

    print("Loading validation data...")
    X_val_img, y_val = load_images_and_labels(VAL_DIR)

    print("Loading test data...")
    X_test_img, y_test = load_images_and_labels(TEST_DIR)

    print(f"Train images: {len(X_train_img)}")
    print(f"Val images: {len(X_val_img)}")
    print(f"Test images: {len(X_test_img)}")

    print("Extracting MobileNetV2 features for training data...")
    X_train = extract_features(X_train_img)

    print("Extracting MobileNetV2 features for validation data...")
    X_val = extract_features(X_val_img)

    print("Extracting MobileNetV2 features for test data...")
    X_test = extract_features(X_test_img)

    print("Training Random Forest classifier...")
    clf = RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        class_weight="balanced"
    )
    clf.fit(X_train, y_train)

    print("Evaluating on validation set...")
    y_val_pred = clf.predict(X_val)
    val_acc = accuracy_score(y_val, y_val_pred)
    print(f"\nValidation Accuracy: {val_acc:.4f}")
    print("\nValidation Classification Report:")
    print(classification_report(y_val, y_val_pred))

    print("Evaluating on test set...")
    y_test_pred = clf.predict(X_test)
    test_acc = accuracy_score(y_test, y_test_pred)
    print(f"\nTest Accuracy: {test_acc:.4f}")
    print("\nTest Classification Report:")
    print(classification_report(y_test, y_test_pred))

    os.makedirs("models", exist_ok=True)
    joblib.dump(clf, MODEL_SAVE_PATH)
    joblib.dump(CLASS_NAMES, CLASS_NAMES_SAVE_PATH)

    print("\nHybrid model trained and saved successfully.")


if __name__ == "__main__":
    main()
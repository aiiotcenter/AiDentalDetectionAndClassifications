import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay, accuracy_score
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications.mobilenet import preprocess_input

# =========================
# PATHS
# =========================
MODEL_PATH = "models/mobilenet_classifier.h5"
TEST_DIR = "dataset/classification/test"
OUTPUT_DIR = "evaluation_outputs"

# =========================
# SETTINGS
# =========================
IMG_SIZE = (224, 224)
BATCH_SIZE = 16

os.makedirs(OUTPUT_DIR, exist_ok=True)

# =========================
# LOAD MODEL
# =========================
model = tf.keras.models.load_model(MODEL_PATH)

# =========================
# LOAD TEST DATA
# =========================
test_datagen = ImageDataGenerator(preprocessing_function=preprocess_input)

test_generator = test_datagen.flow_from_directory(
    TEST_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=False
)

# =========================
# PREDICT
# =========================
pred_probs = model.predict(test_generator, verbose=1)
y_pred = np.argmax(pred_probs, axis=1)
y_true = test_generator.classes
class_names = list(test_generator.class_indices.keys())

# =========================
# METRICS
# =========================
acc = accuracy_score(y_true, y_pred)
report = classification_report(y_true, y_pred, target_names=class_names, digits=4)
cm = confusion_matrix(y_true, y_pred)

print("\n========== TEST ACCURACY ==========")
print(f"Accuracy: {acc:.4f}")

print("\n========== CLASSIFICATION REPORT ==========")
print(report)

# save report
with open(os.path.join(OUTPUT_DIR, "classification_report.txt"), "w", encoding="utf-8") as f:
    f.write(f"Accuracy: {acc:.4f}\n\n")
    f.write(report)

# =========================
# CONFUSION MATRIX FIGURE
# =========================
plt.figure(figsize=(8, 8))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
disp.plot(cmap="Blues", values_format="d")
plt.title("Confusion Matrix - MobileNet")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "confusion_matrix.png"))
plt.show()

# =========================
# CONFIDENCE DISTRIBUTION
# =========================
max_conf = np.max(pred_probs, axis=1) * 100

plt.figure(figsize=(8, 5))
plt.hist(max_conf, bins=10, edgecolor="black")
plt.title("Prediction Confidence Distribution")
plt.xlabel("Confidence (%)")
plt.ylabel("Number of Test Images")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "confidence_distribution.png"))
plt.show()

print(f"\nFiles saved in: {OUTPUT_DIR}")
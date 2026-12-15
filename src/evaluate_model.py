import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)


# ============================================================
# PATHS
# ============================================================

PROJECT_DIR = r"C:\Users\Rashmi Mondhe\Downloads\ASL_Sign_Language_Project"

MODEL_PATH = os.path.join(
    PROJECT_DIR,
    "models",
    "sign_language_model.keras"
)

TEST_DIR = r"C:\Users\Rashmi Mondhe\Downloads\ASL-HG American Sign Language Hand Gesture Image D\ASL-HG American Sign Language Hand Gesture Image D\ASL_HG_36000\ASL_Processed_Images\asl_processed\test"

RESULTS_DIR = os.path.join(
    PROJECT_DIR,
    "results"
)

os.makedirs(RESULTS_DIR, exist_ok=True)


# ============================================================
# SETTINGS
# ============================================================

IMG_SIZE = (128, 128)
BATCH_SIZE = 32


# ============================================================
# LOAD MODEL
# ============================================================

print("\nLoading trained model...")

model = tf.keras.models.load_model(MODEL_PATH)

print("Model loaded successfully!")


# ============================================================
# LOAD TEST DATASET
# IMPORTANT:
# DO NOT NORMALIZE HERE.
# The model already contains Rescaling(1./255).
# ============================================================

print("\nLoading test dataset...")

test_dataset = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False
)

class_names = test_dataset.class_names

print("\nClasses:")
print(class_names)

print("\nNumber of classes:", len(class_names))


# ============================================================
# MODEL EVALUATION
# ============================================================

print("\nEvaluating model...")

test_loss, test_accuracy = model.evaluate(
    test_dataset,
    verbose=1
)


print("\n========================================")
print("MODEL EVALUATION RESULTS")
print("========================================")

print(f"Test Loss     : {test_loss:.6f}")
print(f"Test Accuracy : {test_accuracy * 100:.2f}%")

print("========================================")


# ============================================================
# GENERATE PREDICTIONS
# ============================================================

print("\nGenerating predictions...")

y_true = []
y_pred = []


for images, labels in test_dataset:

    predictions = model.predict(
        images,
        verbose=0
    )

    predicted_classes = np.argmax(
        predictions,
        axis=1
    )

    y_true.extend(labels.numpy())
    y_pred.extend(predicted_classes)


y_true = np.array(y_true)
y_pred = np.array(y_pred)


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

print("\nGenerating classification report...")

report = classification_report(
    y_true,
    y_pred,
    target_names=class_names,
    digits=4,
    zero_division=0
)


print("\n========================================")
print("CLASSIFICATION REPORT")
print("========================================")

print(report)


# ============================================================
# SAVE CLASSIFICATION REPORT
# ============================================================

report_path = os.path.join(
    RESULTS_DIR,
    "classification_report.txt"
)

with open(report_path, "w") as file:

    file.write(
        "ASL SIGN LANGUAGE RECOGNITION\n"
    )

    file.write(
        "MODEL EVALUATION REPORT\n"
    )

    file.write(
        "=" * 60 + "\n\n"
    )

    file.write(
        f"Test Accuracy: {test_accuracy * 100:.2f}%\n"
    )

    file.write(
        f"Test Loss: {test_loss:.6f}\n\n"
    )

    file.write(
        f"Number of Test Images: {len(y_true)}\n\n"
    )

    file.write(
        "Classification Report\n"
    )

    file.write(
        "=" * 60 + "\n"
    )

    file.write(report)


# ============================================================
# CONFUSION MATRIX
# ============================================================

print("\nGenerating confusion matrix...")

cm = confusion_matrix(
    y_true,
    y_pred
)


fig, ax = plt.subplots(
    figsize=(18, 18)
)


disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=class_names
)


disp.plot(
    ax=ax,
    cmap="Blues",
    xticks_rotation=90,
    colorbar=True
)


plt.title(
    "Confusion Matrix - ASL Sign Language Recognition"
)

plt.xlabel(
    "Predicted Class"
)

plt.ylabel(
    "Actual Class"
)

plt.tight_layout()


confusion_path = os.path.join(
    RESULTS_DIR,
    "confusion_matrix.png"
)


plt.savefig(
    confusion_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ============================================================
# SAVE EVALUATION SUMMARY
# ============================================================

summary_path = os.path.join(
    RESULTS_DIR,
    "evaluation_results.txt"
)


with open(summary_path, "w") as file:

    file.write(
        "ASL SIGN LANGUAGE RECOGNITION\n"
    )

    file.write(
        "MODEL EVALUATION RESULTS\n"
    )

    file.write(
        "=" * 50 + "\n\n"
    )

    file.write(
        f"Number of Classes : {len(class_names)}\n"
    )

    file.write(
        f"Number of Test Images : {len(y_true)}\n"
    )

    file.write(
        f"Test Accuracy : {test_accuracy * 100:.2f}%\n"
    )

    file.write(
        f"Test Loss : {test_loss:.6f}\n"
    )


# ============================================================
# FINISHED
# ============================================================

print("\n========================================")
print("EVALUATION COMPLETED SUCCESSFULLY!")
print("========================================")

print("\nFiles saved in the results folder:")

print("1. classification_report.txt")
print("2. confusion_matrix.png")
print("3. evaluation_results.txt")

print("\nModel evaluation is complete.")
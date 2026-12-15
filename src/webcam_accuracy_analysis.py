import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path


# ============================================================
# 1. FILE PATHS
# ============================================================

CSV_PATH = Path("results/webcam_accuracy_results.csv")
RESULTS_FOLDER = Path("results")

RESULTS_FOLDER.mkdir(exist_ok=True)


# ============================================================
# 2. CHECK CSV
# ============================================================

if not CSV_PATH.exists():

    print("ERROR: Webcam accuracy results file not found.")
    print("Expected file:")
    print(CSV_PATH)

    exit()


# ============================================================
# 3. LOAD RESULTS
# ============================================================

df = pd.read_csv(CSV_PATH)

print()
print("==========================================")
print("WEBCAM ACCURACY ANALYSIS")
print("==========================================")


# ============================================================
# 4. DISPLAY BASIC INFORMATION
# ============================================================

total_attempts = len(df)

correct_attempts = (
    df["Correct"]
    .astype(str)
    .str.lower()
    .eq("true")
    .sum()
)

incorrect_attempts = total_attempts - correct_attempts

overall_accuracy = (
    correct_attempts / total_attempts
) * 100


print()
print("Total Attempts :", total_attempts)
print("Correct        :", correct_attempts)
print("Incorrect      :", incorrect_attempts)
print(
    f"Overall Accuracy : {overall_accuracy:.2f}%"
)


# ============================================================
# 5. PER-CLASS ACCURACY
# ============================================================

class_results = []

for target in df["Target Sign"].unique():

    class_df = df[
        df["Target Sign"] == target
    ]

    total = len(class_df)

    correct = (
        class_df["Correct"]
        .astype(str)
        .str.lower()
        .eq("true")
        .sum()
    )

    accuracy = (
        correct / total
    ) * 100

    class_results.append(
        {
            "Class": target,
            "Total Attempts": total,
            "Correct": correct,
            "Incorrect": total - correct,
            "Accuracy": accuracy
        }
    )


class_accuracy_df = pd.DataFrame(
    class_results
)


# ============================================================
# 6. SORT CLASSES
# ============================================================

class_accuracy_df = (
    class_accuracy_df
    .sort_values("Class")
    .reset_index(drop=True)
)


# ============================================================
# 7. DISPLAY CLASS RESULTS
# ============================================================

print()
print("==========================================")
print("PER-CLASS ACCURACY")
print("==========================================")

print(
    class_accuracy_df.to_string(
        index=False
    )
)


# ============================================================
# 8. SAVE PER-CLASS RESULTS
# ============================================================

class_accuracy_path = (
    RESULTS_FOLDER /
    "webcam_class_accuracy.csv"
)

class_accuracy_df.to_csv(
    class_accuracy_path,
    index=False
)

print()
print(
    "Class accuracy saved to:"
)

print(class_accuracy_path)


# ============================================================
# 9. FIND INCORRECT PREDICTIONS
# ============================================================

incorrect_df = df[
    df["Correct"]
    .astype(str)
    .str.lower()
    .eq("false")
]


print()
print("==========================================")
print("INCORRECT PREDICTIONS")
print("==========================================")

if len(incorrect_df) == 0:

    print("No incorrect predictions.")

else:

    print(
        incorrect_df[
            [
                "Target Sign",
                "Attempt",
                "Predicted Sign",
                "Confidence"
            ]
        ].to_string(index=False)
    )


# ============================================================
# 10. SAVE INCORRECT PREDICTIONS
# ============================================================

incorrect_path = (
    RESULTS_FOLDER /
    "webcam_incorrect_predictions.csv"
)

incorrect_df.to_csv(
    incorrect_path,
    index=False
)

print()
print(
    "Incorrect predictions saved to:"
)

print(incorrect_path)


# ============================================================
# 11. GRAPH 1 - OVERALL ACCURACY
# ============================================================

plt.figure(figsize=(7, 5))

plt.bar(
    ["Correct", "Incorrect"],
    [
        correct_attempts,
        incorrect_attempts
    ]
)

plt.title(
    "Webcam Recognition Results"
)

plt.ylabel(
    "Number of Attempts"
)

plt.tight_layout()

overall_graph = (
    RESULTS_FOLDER /
    "webcam_overall_results.png"
)

plt.savefig(
    overall_graph,
    dpi=300
)

plt.show()


# ============================================================
# 12. GRAPH 2 - CLASS ACCURACY
# ============================================================

plt.figure(figsize=(15, 7))

plt.bar(
    class_accuracy_df["Class"],
    class_accuracy_df["Accuracy"]
)

plt.axhline(
    overall_accuracy,
    linestyle="--",
    label=f"Overall Accuracy: {overall_accuracy:.2f}%"
)

plt.title(
    "Webcam Accuracy for Each ASL Class"
)

plt.xlabel(
    "ASL Class"
)

plt.ylabel(
    "Accuracy (%)"
)

plt.ylim(
    0,
    105
)

plt.legend()

plt.tight_layout()

class_graph = (
    RESULTS_FOLDER /
    "webcam_class_accuracy.png"
)

plt.savefig(
    class_graph,
    dpi=300
)

plt.show()


# ============================================================
# 13. SAVE TEXT SUMMARY
# ============================================================

summary_path = (
    RESULTS_FOLDER /
    "webcam_accuracy_summary.txt"
)

with open(
    summary_path,
    "w",
    encoding="utf-8"
) as file:

    file.write(
        "WEBCAM ACCURACY TEST SUMMARY\n"
    )

    file.write(
        "============================\n\n"
    )

    file.write(
        f"Total Attempts: {total_attempts}\n"
    )

    file.write(
        f"Correct: {correct_attempts}\n"
    )

    file.write(
        f"Incorrect: {incorrect_attempts}\n"
    )

    file.write(
        f"Overall Accuracy: "
        f"{overall_accuracy:.2f}%\n\n"
    )

    file.write(
        "PER-CLASS ACCURACY\n"
    )

    file.write(
        "==================\n"
    )

    file.write(
        class_accuracy_df.to_string(
            index=False
        )
    )

    file.write(
        "\n\nINCORRECT PREDICTIONS\n"
    )

    file.write(
        "======================\n"
    )

    if len(incorrect_df) > 0:

        file.write(
            incorrect_df[
                [
                    "Target Sign",
                    "Attempt",
                    "Predicted Sign",
                    "Confidence"
                ]
            ].to_string(index=False)
        )

    else:

        file.write(
            "No incorrect predictions."
        )


# ============================================================
# 14. FINAL MESSAGE
# ============================================================

print()
print("==========================================")
print("ANALYSIS COMPLETED")
print("==========================================")

print()
print(
    f"Overall Webcam Accuracy: "
    f"{overall_accuracy:.2f}%"
)

print()
print("Files created:")

print(
    "1. webcam_class_accuracy.csv"
)

print(
    "2. webcam_incorrect_predictions.csv"
)

print(
    "3. webcam_overall_results.png"
)

print(
    "4. webcam_class_accuracy.png"
)

print(
    "5. webcam_accuracy_summary.txt"
)

print()
print("All files are inside the results folder.")
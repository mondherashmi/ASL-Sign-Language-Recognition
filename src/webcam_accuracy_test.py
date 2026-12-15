import os
import csv
import cv2
import time
import tensorflow as tf
import numpy as np
import mediapipe as mp
from collections import deque, Counter


# ============================================================
# 1. PATHS
# ============================================================

PROJECT_DIR = r"C:\Users\Rashmi Mondhe\Downloads\ASL_Sign_Language_Project"

MODEL_PATH = os.path.join(
    PROJECT_DIR,
    "models",
    "sign_language_model.keras"
)

RESULTS_DIR = os.path.join(
    PROJECT_DIR,
    "results"
)

CSV_PATH = os.path.join(
    RESULTS_DIR,
    "webcam_accuracy_results.csv"
)

os.makedirs(RESULTS_DIR, exist_ok=True)


# ============================================================
# 2. LOAD MODEL
# ============================================================

print()
print("Loading model...")

model = tf.keras.models.load_model(
    MODEL_PATH
)

print("Model loaded successfully!")


# ============================================================
# 3. CLASS NAMES
# ============================================================

class_names = [
    '0', '1', '2', '3', '4', '5', '6', '7', '8', '9',
    'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J',
    'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T',
    'U', 'V', 'W', 'X', 'Y', 'Z'
]

print(
    "Number of classes:",
    len(class_names)
)


# ============================================================
# 4. SETTINGS
# ============================================================

IMG_SIZE = (128, 128)

SMOOTHING_FRAMES = 10

CONFIDENCE_THRESHOLD = 60.0

STABLE_COUNT = 5

ATTEMPTS_PER_CLASS = 10


# ============================================================
# 5. MEDIAPIPE
# ============================================================

mp_hands = mp.solutions.hands

mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)

print("MediaPipe started!")


# ============================================================
# 6. PREDICTION HISTORY
# ============================================================

prediction_history = deque(
    maxlen=SMOOTHING_FRAMES
)

stable_prediction = "No Hand"

stable_confidence = 0.0


# ============================================================
# 7. CREATE PROCESSED HAND
# SAME PREPROCESSING AS YOUR WORKING WEBCAM
# ============================================================

def create_processed_hand(crop):

    image = crop.copy()

    # --------------------------------------------------------
    # HSV
    # --------------------------------------------------------

    hsv = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2HSV
    )

    lower_skin = np.array(
        [0, 20, 40],
        dtype=np.uint8
    )

    upper_skin = np.array(
        [35, 255, 255],
        dtype=np.uint8
    )

    skin_mask = cv2.inRange(
        hsv,
        lower_skin,
        upper_skin
    )

    # --------------------------------------------------------
    # YCrCb
    # --------------------------------------------------------

    ycrcb = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2YCrCb
    )

    lower_ycrcb = np.array(
        [0, 130, 70],
        dtype=np.uint8
    )

    upper_ycrcb = np.array(
        [255, 180, 140],
        dtype=np.uint8
    )

    ycrcb_mask = cv2.inRange(
        ycrcb,
        lower_ycrcb,
        upper_ycrcb
    )

    # --------------------------------------------------------
    # Combine masks
    # --------------------------------------------------------

    mask = cv2.bitwise_and(
        skin_mask,
        ycrcb_mask
    )

    # --------------------------------------------------------
    # Clean mask
    # --------------------------------------------------------

    kernel = np.ones(
        (5, 5),
        np.uint8
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        kernel
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        kernel
    )

    mask = cv2.dilate(
        mask,
        kernel,
        iterations=1
    )

    # --------------------------------------------------------
    # Fallback
    # --------------------------------------------------------

    if cv2.countNonZero(mask) < 500:

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )

        _, mask = cv2.threshold(
            gray,
            220,
            255,
            cv2.THRESH_BINARY_INV
        )

        mask = cv2.morphologyEx(
            mask,
            cv2.MORPH_CLOSE,
            kernel
        )

    # --------------------------------------------------------
    # White background
    # --------------------------------------------------------

    white_background = np.full_like(
        image,
        255
    )

    processed = np.where(
        mask[:, :, None] > 0,
        image,
        white_background
    )

    return processed.astype(
        np.uint8
    )


# ============================================================
# 8. OPEN WEBCAM
# ============================================================

camera = cv2.VideoCapture(0)

if not camera.isOpened():

    print()
    print("ERROR: Webcam could not be opened.")

    hands.close()

    exit()


print()
print("Webcam started successfully!")


# ============================================================
# 9. TEST RESULTS
# ============================================================

test_results = []

current_class_index = 0

current_attempt = 1

total_correct = 0

total_attempts = 0

waiting_for_release = False

start_time = time.time()


# ============================================================
# 10. CREATE CSV FILE
# ============================================================

csv_header = [
    "Target Sign",
    "Attempt",
    "Predicted Sign",
    "Confidence",
    "Correct"
]


# ============================================================
# 11. MAIN LOOP
# ============================================================

while current_class_index < len(class_names):

    target_sign = class_names[
        current_class_index
    ]

    success, frame = camera.read()

    if not success:

        print(
            "Could not read webcam frame."
        )

        break

    # --------------------------------------------------------
    # Mirror webcam
    # --------------------------------------------------------

    frame = cv2.flip(
        frame,
        1
    )

    display_frame = frame.copy()

    frame_height, frame_width, _ = frame.shape

    # --------------------------------------------------------
    # RGB
    # --------------------------------------------------------

    rgb_frame = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    # --------------------------------------------------------
    # MediaPipe
    # --------------------------------------------------------

    results = hands.process(
        rgb_frame
    )

    current_prediction = None

    current_confidence = 0.0

    # ========================================================
    # HAND DETECTED
    # ========================================================

    if results.multi_hand_landmarks:

        hand_landmarks = (
            results.multi_hand_landmarks[0]
        )

        # ----------------------------------------------------
        # Draw landmarks
        # ----------------------------------------------------

        mp_drawing.draw_landmarks(
            display_frame,
            hand_landmarks,
            mp_hands.HAND_CONNECTIONS
        )

        # ----------------------------------------------------
        # Bounding box
        # ----------------------------------------------------

        x_coordinates = []
        y_coordinates = []

        for landmark in hand_landmarks.landmark:

            x = int(
                landmark.x * frame_width
            )

            y = int(
                landmark.y * frame_height
            )

            x_coordinates.append(x)
            y_coordinates.append(y)

        x_min = min(
            x_coordinates
        )

        x_max = max(
            x_coordinates
        )

        y_min = min(
            y_coordinates
        )

        y_max = max(
            y_coordinates
        )

        margin = 50

        x_min = max(
            0,
            x_min - margin
        )

        y_min = max(
            0,
            y_min - margin
        )

        x_max = min(
            frame_width,
            x_max + margin
        )

        y_max = min(
            frame_height,
            y_max + margin
        )

        # ----------------------------------------------------
        # Bounding box
        # ----------------------------------------------------

        cv2.rectangle(
            display_frame,
            (x_min, y_min),
            (x_max, y_max),
            (0, 255, 0),
            2
        )

        # ----------------------------------------------------
        # Crop
        # ----------------------------------------------------

        hand_crop = frame[
            y_min:y_max,
            x_min:x_max
        ]

        if hand_crop.size != 0:

            # ------------------------------------------------
            # Process hand
            # ------------------------------------------------

            processed_hand = (
                create_processed_hand(
                    hand_crop
                )
            )

            # ------------------------------------------------
            # Resize
            # ------------------------------------------------

            model_image = cv2.resize(
                processed_hand,
                IMG_SIZE
            )

            # ------------------------------------------------
            # RGB
            # ------------------------------------------------

            model_image = cv2.cvtColor(
                model_image,
                cv2.COLOR_BGR2RGB
            )

            # ------------------------------------------------
            # Float
            # IMPORTANT:
            # DO NOT DIVIDE BY 255.
            # The trained model already has Rescaling.
            # ------------------------------------------------

            model_image = np.array(
                model_image,
                dtype=np.float32
            )

            # ------------------------------------------------
            # Batch
            # ------------------------------------------------

            model_image = np.expand_dims(
                model_image,
                axis=0
            )

            # ------------------------------------------------
            # Prediction
            # ------------------------------------------------

            prediction = model.predict(
                model_image,
                verbose=0
            )

            predicted_index = np.argmax(
                prediction[0]
            )

            current_prediction = (
                class_names[
                    predicted_index
                ]
            )

            current_confidence = (
                prediction[0][predicted_index]
                * 100
            )

            # ------------------------------------------------
            # Smoothing
            # ------------------------------------------------

            if (
                current_confidence
                >= CONFIDENCE_THRESHOLD
            ):

                prediction_history.append(
                    current_prediction
                )

            # ------------------------------------------------
            # Stable prediction
            # ------------------------------------------------

            if len(
                prediction_history
            ) > 0:

                counter = Counter(
                    prediction_history
                )

                most_common_prediction, count = (
                    counter.most_common(1)[0]
                )

                if count >= STABLE_COUNT:

                    stable_prediction = (
                        most_common_prediction
                    )

                    stable_confidence = (
                        current_confidence
                    )

            # ------------------------------------------------
            # Processed hand preview
            # ------------------------------------------------

            preview = cv2.resize(
                processed_hand,
                (180, 180)
            )

            cv2.imshow(
                "Processed Hand",
                preview
            )

    else:

        # ----------------------------------------------------
        # No hand
        # ----------------------------------------------------

        prediction_history.clear()

        stable_prediction = "No Hand"

        stable_confidence = 0.0

        current_prediction = None

        # User must release hand after every attempt
        waiting_for_release = False


    # ========================================================
    # 12. DISPLAY TARGET
    # ========================================================

    cv2.rectangle(
        display_frame,
        (10, 10),
        (frame_width - 10, 125),
        (255, 255, 255),
        -1
    )

    cv2.putText(
        display_frame,
        f"TARGET SIGN: {target_sign}",
        (20, 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 0, 255),
        2
    )

    cv2.putText(
        display_frame,
        f"Attempt: {current_attempt}/{ATTEMPTS_PER_CLASS}",
        (20, 78),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 0, 0),
        2
    )

    cv2.putText(
        display_frame,
        f"Prediction: {stable_prediction}",
        (20, 108),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 120, 0),
        2
    )


    # ========================================================
    # 13. CONFIDENCE
    # ========================================================

    cv2.putText(
        display_frame,
        f"Confidence: {stable_confidence:.1f}%",
        (frame_width - 250, 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 0, 0),
        2
    )


    # ========================================================
    # 14. INSTRUCTIONS
    # ========================================================

    cv2.putText(
        display_frame,
        "Show TARGET sign and wait for stable prediction",
        (20, frame_height - 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2
    )

    cv2.putText(
        display_frame,
        "ENTER = Record | Release hand after recording | Q = Quit",
        (20, frame_height - 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        2
    )


    # ========================================================
    # 15. SHOW WINDOW
    # ========================================================

    cv2.imshow(
        "ASL Webcam Accuracy Test",
        display_frame
    )


    # ========================================================
    # 16. KEYBOARD
    # ========================================================

    key = cv2.waitKey(1) & 0xFF


    # --------------------------------------------------------
    # Q = Quit
    # --------------------------------------------------------

    if key == ord('q'):

        print()
        print("Testing stopped by user.")

        break


    # --------------------------------------------------------
    # ENTER = Record attempt
    # --------------------------------------------------------

    elif key == 13:

        # Don't record twice without releasing hand
        if waiting_for_release:

            continue

        # Need valid stable prediction
        if (
            stable_prediction == "No Hand"
            or current_prediction is None
        ):

            print()
            print(
                "Please show the target sign "
                "and wait for a stable prediction."
            )

            continue

        # ----------------------------------------------------
        # Determine correctness
        # ----------------------------------------------------

        predicted_sign = stable_prediction

        confidence = stable_confidence

        correct = (
            predicted_sign == target_sign
        )

        # ----------------------------------------------------
        # Save result
        # ----------------------------------------------------

        result = {
            "Target Sign": target_sign,
            "Attempt": current_attempt,
            "Predicted Sign": predicted_sign,
            "Confidence": round(
                confidence,
                2
            ),
            "Correct": correct
        }

        test_results.append(
            result
        )

        total_attempts += 1

        if correct:

            total_correct += 1

        # ----------------------------------------------------
        # Print result
        # ----------------------------------------------------

        print()
        print("----------------------------------------")

        print(
            f"Target     : {target_sign}"
        )

        print(
            f"Attempt    : {current_attempt}"
        )

        print(
            f"Prediction : {predicted_sign}"
        )

        print(
            f"Confidence : {confidence:.2f}%"
        )

        print(
            f"Result     : "
            f"{'CORRECT' if correct else 'INCORRECT'}"
        )

        print("----------------------------------------")

        # ----------------------------------------------------
        # Require hand release
        # ----------------------------------------------------

        waiting_for_release = True

        # ----------------------------------------------------
        # Move to next attempt
        # ----------------------------------------------------

        if current_attempt < ATTEMPTS_PER_CLASS:

            current_attempt += 1

        else:

            current_class_index += 1

            current_attempt = 1

            print()
            print(
                f"Completed sign: {target_sign}"
            )

            # ------------------------------------------------
            # Calculate class accuracy
            # ------------------------------------------------

            class_results = [
                r for r in test_results
                if r["Target Sign"]
                == target_sign
            ]

            class_correct = sum(
                1 for r in class_results
                if r["Correct"]
            )

            class_total = len(
                class_results
            )

            class_accuracy = (
                class_correct
                / class_total
                * 100
            )

            print(
                f"{target_sign} Accuracy: "
                f"{class_accuracy:.2f}%"
            )

        # ----------------------------------------------------
        # Clear smoothing history
        # ----------------------------------------------------

        prediction_history.clear()

        stable_prediction = "No Hand"

        stable_confidence = 0.0


# ============================================================
# 17. SAVE CSV
# ============================================================

camera.release()

hands.close()

cv2.destroyAllWindows()


print()
print("========================================")
print("SAVING WEBCAM TEST RESULTS")
print("========================================")


with open(
    CSV_PATH,
    "w",
    newline=""
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=csv_header
    )

    writer.writeheader()

    writer.writerows(
        test_results
    )


# ============================================================
# 18. FINAL ACCURACY
# ============================================================

if total_attempts > 0:

    overall_accuracy = (
        total_correct
        / total_attempts
        * 100
    )

else:

    overall_accuracy = 0.0


# ============================================================
# 19. PRINT FINAL RESULTS
# ============================================================

print()
print("========================================")
print("WEBCAM ACCURACY TEST RESULTS")
print("========================================")

print(
    f"Total Attempts : {total_attempts}"
)

print(
    f"Correct        : {total_correct}"
)

print(
    f"Incorrect      : "
    f"{total_attempts - total_correct}"
)

print(
    f"Overall Accuracy : "
    f"{overall_accuracy:.2f}%"
)

print("========================================")

print()
print(
    "Results saved to:"
)

print(
    CSV_PATH
)

print()
print(
    "Webcam accuracy testing completed."
)
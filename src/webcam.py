import cv2
import tensorflow as tf
import numpy as np
import mediapipe as mp
from collections import deque, Counter
import time


# ============================================================
# 1. LOAD MODEL
# ============================================================

MODEL_PATH = "models/sign_language_model.keras"

model = tf.keras.models.load_model(MODEL_PATH)

print(" Model loaded successfully!")


# ============================================================
# 2. CLASS NAMES
# ============================================================

class_names = [
    '0', '1', '2', '3', '4', '5', '6', '7', '8', '9',
    'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J',
    'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T',
    'U', 'V', 'W', 'X', 'Y', 'Z'
]

print("Number of classes:", len(class_names))


# ============================================================
# 3. MEDIAPIPE HAND DETECTION
# ============================================================

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)

print(" MediaPipe started!")


# ============================================================
# 4. SMOOTHING SETTINGS
# ============================================================

SMOOTHING_FRAMES = 10
CONFIDENCE_THRESHOLD = 60.0
STABLE_COUNT = 5

prediction_history = deque(
    maxlen=SMOOTHING_FRAMES
)

stable_prediction = "No Hand"
stable_confidence = 0.0


# ============================================================
# 5. WORD FORMATION VARIABLES
# ============================================================

recognized_text = ""

last_added_letter = ""

letter_added = False

# Prevent very fast duplicate predictions
last_add_time = 0

ADD_COOLDOWN = 1.2


# ============================================================
# 6. CREATE WHITE-BACKGROUND HAND IMAGE
# ============================================================

def create_processed_hand(crop):

    image = crop.copy()

    # HSV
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

    # YCrCb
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

    # Combine masks
    mask = cv2.bitwise_and(
        skin_mask,
        ycrcb_mask
    )

    # Clean mask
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

    # Fallback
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

    # White background
    white_background = np.full_like(
        image,
        255
    )

    processed = np.where(
        mask[:, :, None] > 0,
        image,
        white_background
    )

    return processed.astype(np.uint8)


# ============================================================
# 7. WEBCAM
# ============================================================

camera = cv2.VideoCapture(0)

if not camera.isOpened():

    print(" Webcam could not be opened.")
    exit()

print(" Webcam started!")
print()
print("Show one ASL gesture at a time.")
print("Release your hand between letters.")
print()
print("SPACE = Add space")
print("BACKSPACE = Delete last character")
print("C = Clear text")
print("Q = Quit")


# ============================================================
# 8. MAIN LOOP
# ============================================================

while True:

    success, frame = camera.read()

    if not success:

        print(" Could not read webcam frame.")
        break

    # Mirror webcam
    frame = cv2.flip(
        frame,
        1
    )

    display_frame = frame.copy()

    frame_height, frame_width, _ = frame.shape

    # RGB conversion
    rgb_frame = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    # MediaPipe
    results = hands.process(
        rgb_frame
    )

    current_prediction = None
    current_confidence = 0.0

    # ========================================================
    # 9. HAND DETECTED
    # ========================================================

    if results.multi_hand_landmarks:

        hand_landmarks = results.multi_hand_landmarks[0]

        # Draw landmarks
        mp_drawing.draw_landmarks(
            display_frame,
            hand_landmarks,
            mp_hands.HAND_CONNECTIONS
        )

        # ----------------------------------------------------
        # Find bounding box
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

        x_min = min(x_coordinates)
        x_max = max(x_coordinates)

        y_min = min(y_coordinates)
        y_max = max(y_coordinates)

        # Margin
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

        # Bounding box
        cv2.rectangle(
            display_frame,
            (x_min, y_min),
            (x_max, y_max),
            (0, 255, 0),
            2
        )

        # ----------------------------------------------------
        # Crop hand
        # ----------------------------------------------------

        hand_crop = frame[
            y_min:y_max,
            x_min:x_max
        ]

        if hand_crop.size != 0:

            # Process hand
            processed_hand = create_processed_hand(
                hand_crop
            )

            # Resize
            model_image = cv2.resize(
                processed_hand,
                (128, 128)
            )

            # RGB
            model_image = cv2.cvtColor(
                model_image,
                cv2.COLOR_BGR2RGB
            )

            # Float
            model_image = np.array(
                model_image,
                dtype=np.float32
            )

            # Batch dimension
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

            current_prediction = class_names[
                predicted_index
            ]

            current_confidence = (
                prediction[0][predicted_index]
                * 100
            )

            # ------------------------------------------------
            # Add prediction to history
            # ------------------------------------------------

            if current_confidence >= CONFIDENCE_THRESHOLD:

                prediction_history.append(
                    current_prediction
                )

            # ------------------------------------------------
            # Stable prediction
            # ------------------------------------------------

            if len(prediction_history) > 0:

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
            # SHOW PROCESSED HAND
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

        # ====================================================
        # NO HAND
        # ====================================================

        prediction_history.clear()

        stable_prediction = "No Hand"

        stable_confidence = 0.0

        current_prediction = None

        # Allow another letter after hand is removed
        letter_added = False

        last_added_letter = ""


    # ========================================================
    # 10. ADD STABLE LETTER TO TEXT
    # ========================================================

    if (
        stable_prediction != "No Hand"
        and stable_confidence >= CONFIDENCE_THRESHOLD
        and not letter_added
        and current_prediction is not None
    ):

        current_time = time.time()

        if (
            current_time - last_add_time
            >= ADD_COOLDOWN
        ):

            recognized_text += stable_prediction

            last_added_letter = stable_prediction

            letter_added = True

            last_add_time = current_time

            print(
                "Added:",
                stable_prediction
            )

            print(
                "Text:",
                recognized_text
            )


    # ========================================================
    # 11. DISPLAY STABLE SIGN
    # ========================================================

    cv2.putText(
        display_frame,
        f"Stable Sign: {stable_prediction}",
        (20, 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 255, 0),
        2
    )

    # Confidence
    cv2.putText(
        display_frame,
        f"Confidence: {stable_confidence:.1f}%",
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 255, 0),
        2
    )

    # Current prediction
    if current_prediction is not None:

        cv2.putText(
            display_frame,
            f"Current: {current_prediction}",
            (20, 110),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 0),
            2
        )


    # ========================================================
    # 12. DISPLAY RECOGNIZED TEXT
    # ========================================================

    cv2.rectangle(
        display_frame,
        (10, 135),
        (frame_width - 10, 200),
        (255, 255, 255),
        -1
    )

    cv2.putText(
        display_frame,
        "TEXT:",
        (20, 165),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 0, 0),
        2
    )

    # Limit displayed text
    display_text = recognized_text

    if len(display_text) > 25:

        display_text = display_text[-25:]

    cv2.putText(
        display_frame,
        display_text,
        (90, 168),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 0, 0),
        2
    )


    # ========================================================
    # 13. INSTRUCTIONS
    # ========================================================

    cv2.putText(
        display_frame,
        "Release hand between letters",
        (20, frame_height - 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2
    )

    cv2.putText(
        display_frame,
        "SPACE=Space | C=Clear | Backspace=Delete | Q=Quit",
        (20, frame_height - 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (255, 255, 255),
        1
    )


    # ========================================================
    # 14. SHOW WINDOW
    # ========================================================

    cv2.imshow(
        "Real-Time ASL Recognition",
        display_frame
    )


    # ========================================================
    # 15. KEYBOARD CONTROLS
    # ========================================================

    key = cv2.waitKey(1) & 0xFF

    # --------------------------------------------------------
    # Q = Quit
    # --------------------------------------------------------

    if key == ord('q'):

        break


    # --------------------------------------------------------
    # SPACE = Add space
    # --------------------------------------------------------

    elif key == 32:

        if len(recognized_text) > 0:

            recognized_text += " "

            print(
                "Added space"
            )


    # --------------------------------------------------------
    # C = Clear
    # --------------------------------------------------------

    elif key == ord('c'):

        recognized_text = ""

        print(
            " Text cleared"
        )


    # --------------------------------------------------------
    # BACKSPACE = Delete
    # --------------------------------------------------------

    elif key == 8:

        if len(recognized_text) > 0:

            recognized_text = (
                recognized_text[:-1]
            )

            print(
                "Deleted last character"
            )


# ============================================================
# 16. CLOSE
# ============================================================

camera.release()

hands.close()

cv2.destroyAllWindows()

print()
print("========================================")
print("FINAL RECOGNIZED TEXT:")
print(recognized_text)
print("========================================")
print(" Webcam closed successfully!")
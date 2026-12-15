from flask import Flask, render_template, request, redirect, url_for, session, jsonify
from werkzeug.security import generate_password_hash, check_password_hash

import os
import sqlite3
import base64
import cv2
import numpy as np
import tensorflow as tf
import mediapipe as mp

from collections import deque, Counter
import time


# ============================================================
# FLASK APPLICATION
# ============================================================

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

app.secret_key = "asl_project_secret_key_change_this"


# ============================================================
# DATABASE
# ============================================================

def get_db_connection():
    connection = sqlite3.connect(os.path.join(BASE_DIR, "users.db"))
    connection.row_factory = sqlite3.Row
    return connection


def create_database():

    connection = get_db_connection()

    connection.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            username TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL
        )
    """)

    connection.commit()
    connection.close()


# ============================================================
# LOAD ASL MODEL
# ============================================================

MODEL_PATH = os.path.join(BASE_DIR, "models", "sign_language_model.keras")

print("Loading ASL model...")

model = tf.keras.models.load_model(MODEL_PATH)

print("ASL model loaded successfully!")


# ============================================================
# CLASS NAMES
# ============================================================

class_names = [
    '0', '1', '2', '3', '4', '5', '6', '7', '8', '9',
    'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J',
    'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T',
    'U', 'V', 'W', 'X', 'Y', 'Z'
]


# ============================================================
# MEDIAPIPE
# ============================================================

mp_hands = mp.solutions.hands

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)


# ============================================================
# SMOOTHING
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
# WORD FORMATION
# ============================================================

recognized_text = ""

letter_added = False

last_add_time = 0

ADD_COOLDOWN = 1.2


# ============================================================
# CREATE PROCESSED HAND
# SAME PROCESSING AS YOUR WEBCAM.PY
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

    return processed.astype(np.uint8)


# ============================================================
# HELPERS
# ============================================================

def reset_state():
    global stable_prediction, stable_confidence
    global recognized_text, letter_added, last_add_time

    prediction_history.clear()
    stable_prediction = "No Hand"
    stable_confidence = 0.0
    recognized_text = ""
    letter_added = False
    last_add_time = 0


def login_required_json():
    """Return a 401 response if the user is not logged in, else None."""
    if "username" not in session:
        return jsonify({"success": False, "error": "Please log in first."}), 401
    return None


# ============================================================
# HOME PAGE
# ============================================================

@app.route("/")
def home():
    return redirect(url_for("live"))


# ============================================================
# REGISTER
# ============================================================

@app.route("/register", methods=["GET", "POST"])
def register():

    if request.method == "POST":

        name = request.form["name"].strip()
        username = request.form["username"].strip()
        password = request.form["password"]
        confirm_password = request.form["confirm_password"]

        if password != confirm_password:

            return render_template(
                "register.html",
                error="Passwords do not match."
            )

        connection = get_db_connection()

        existing_user = connection.execute(
            "SELECT * FROM users WHERE LOWER(username) = LOWER(?)",
            (username,)
        ).fetchone()

        if existing_user:

            connection.close()

            return render_template(
                "register.html",
                error="Username already exists."
            )

        hashed_password = generate_password_hash(password)

        connection.execute(
            """
            INSERT INTO users
            (name, username, password)
            VALUES (?, ?, ?)
            """,
            (
                name,
                username,
                hashed_password
            )
        )

        connection.commit()
        connection.close()

        return redirect(url_for("login"))

    return render_template("register.html")


# ============================================================
# LOGIN
# ============================================================

@app.route("/login", methods=["GET", "POST"])
def login():

    if request.method == "POST":

        username = request.form["username"].strip()
        password = request.form["password"]

        connection = get_db_connection()

        user = connection.execute(
            """
            SELECT *
            FROM users
            WHERE LOWER(username) = LOWER(?)
            """,
            (username,)
        ).fetchone()

        connection.close()

        if user:

            if check_password_hash(
                user["password"],
                password
            ):

                session["username"] = user["username"]
                session["name"] = user["name"]

                return redirect(url_for("home"))

        return render_template(
            "login.html",
            error="Invalid username or password."
        )

    return render_template("login.html")


# ============================================================
# LOGOUT
# ============================================================

@app.route("/logout")
def logout():

    session.clear()

    return redirect(url_for("login"))


# ============================================================
# LIVE RECOGNITION PAGE
# ============================================================

@app.route("/live")
def live():
    return render_template("live.html")


# ============================================================
# PREDICT CAMERA FRAME
# ============================================================

@app.route("/predict", methods=["POST"])
def predict():
    """Process one browser frame using the SAME pipeline as webcam.py."""
    global stable_prediction, stable_confidence
    global recognized_text, letter_added, last_add_time

    try:
        data = request.get_json(silent=True)
        if not data or "image" not in data:
            return jsonify({"success": False, "error": "No image received."}), 400

        image_data = data["image"]
        if "," in image_data:
            image_data = image_data.split(",", 1)[1]
        try:
            image_bytes = base64.b64decode(image_data, validate=True)
        except Exception:
            return jsonify({"success": False, "error": "Invalid image data."}), 400

        image_array = np.frombuffer(image_bytes, dtype=np.uint8)
        frame = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
        if frame is None:
            return jsonify({"success": False, "error": "Could not decode image."}), 400

        # EXACT SAME STEPS AS webcam.py
        frame = cv2.flip(frame, 1)
        frame_height, frame_width, _ = frame.shape
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb_frame)

        current_prediction = None
        current_confidence = 0.0
        preview_b64 = None

        if results.multi_hand_landmarks:
            hand_landmarks = results.multi_hand_landmarks[0]

            x_coordinates = [int(lm.x * frame_width) for lm in hand_landmarks.landmark]
            y_coordinates = [int(lm.y * frame_height) for lm in hand_landmarks.landmark]

            x_min = max(0, min(x_coordinates) - 50)
            y_min = max(0, min(y_coordinates) - 50)
            x_max = min(frame_width, max(x_coordinates) + 50)
            y_max = min(frame_height, max(y_coordinates) + 50)

            hand_crop = frame[y_min:y_max, x_min:x_max]

            if hand_crop.size != 0:
                # SAME preprocessing function as webcam.py
                processed_hand = create_processed_hand(hand_crop)

                # Small preview of what the model really sees (for the web page)
                preview_img = cv2.resize(processed_hand, (128, 128))
                ok, buffer = cv2.imencode(".jpg", preview_img)
                if ok:
                    preview_b64 = "data:image/jpeg;base64," + base64.b64encode(buffer).decode()

                # SAME model input as webcam.py
                model_image = cv2.resize(processed_hand, (128, 128))
                model_image = cv2.cvtColor(model_image, cv2.COLOR_BGR2RGB)
                model_image = np.asarray(model_image, dtype=np.float32)
                model_image = np.expand_dims(model_image, axis=0)

                # No /255 here because the Keras model already contains Rescaling(1./255).
                prediction = model.predict(model_image, verbose=0)[0]
                predicted_index = int(np.argmax(prediction))
                current_prediction = class_names[predicted_index]
                current_confidence = float(prediction[predicted_index] * 100.0)

                # SAME smoothing as webcam.py
                if current_confidence >= CONFIDENCE_THRESHOLD:
                    prediction_history.append(current_prediction)

                if prediction_history:
                    counter = Counter(prediction_history)
                    most_common_prediction, count = counter.most_common(1)[0]
                    if count >= STABLE_COUNT:
                        stable_prediction = most_common_prediction
                        stable_confidence = current_confidence

        else:
            prediction_history.clear()
            stable_prediction = "No Hand"
            stable_confidence = 0.0
            current_prediction = None
            current_confidence = 0.0
            letter_added = False

        # Add stable letter once; next letter is enabled after hand removal.
        if (
            stable_prediction != "No Hand"
            and stable_confidence >= CONFIDENCE_THRESHOLD
            and not letter_added
            and current_prediction is not None
        ):
            current_time = time.time()
            if current_time - last_add_time >= ADD_COOLDOWN:
                recognized_text += stable_prediction
                letter_added = True
                last_add_time = current_time

        return jsonify({
            "success": True,
            "prediction": current_prediction or "No Hand",
            "confidence": round(current_confidence, 2),
            "stable_prediction": stable_prediction,
            "stable_confidence": round(stable_confidence, 2),
            "text": recognized_text,
            "preview": preview_b64
        })

    except Exception as error:
        print("Prediction error:", repr(error))
        return jsonify({"success": False, "error": str(error)}), 500


# ============================================================
# TEXT CONTROLS
# ============================================================

@app.route("/text_action", methods=["POST"])
def text_action():

    global recognized_text

    data = request.get_json(silent=True) or {}
    action = data.get("action")

    if action == "clear":
        recognized_text = ""

    elif action == "space":
        # no leading space and no double spaces
        if recognized_text and not recognized_text.endswith(" "):
            recognized_text += " "

    elif action == "backspace":
        recognized_text = recognized_text[:-1]

    # NOTE: letter_added is NOT touched here. If it were reset, the sign
    # that is still in front of the camera would be added again.

    return jsonify({"success": True, "text": recognized_text})


# ============================================================
# RESET RECOGNITION
# ============================================================

@app.route("/reset_recognition", methods=["POST"])
def reset_recognition():

    global stable_prediction
    global stable_confidence
    global recognized_text
    global letter_added

    prediction_history.clear()

    stable_prediction = "No Hand"

    stable_confidence = 0.0

    recognized_text = ""

    letter_added = False

    return jsonify({

        "success": True,

        "text": ""

    })


# ============================================================
# START APPLICATION
# ============================================================

if __name__ == "__main__":

    create_database()

    print()
    print("==========================================")
    print(" ASL RECOGNITION WEBSITE")
    print("==========================================")
    print("Server starting...")
    print("Open: http://127.0.0.1:5000")
    print("==========================================")
    print()

    # debug=False / use_reloader=False -> the TensorFlow model is loaded only once.
    # threaded=False -> frames are processed one at a time (MediaPipe + Keras are not thread-safe).
    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False,
        use_reloader=False,
        threaded=False
    )
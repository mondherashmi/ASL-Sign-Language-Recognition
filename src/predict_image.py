import tensorflow as tf
import numpy as np
from PIL import Image
import os

# ==============================
# 1. Model path
# ==============================

model_path = "models/sign_language_model.keras"

# ==============================
# 2. Test image path
# ==============================

image_path = r"C:\Users\Rashmi Mondhe\Downloads\ASL-HG American Sign Language Hand Gesture Image D\ASL-HG American Sign Language Hand Gesture Image D\ASL_HG_36000\ASL_Processed_Images\asl_processed\test\A\P1_A_12.jpg"

# ==============================
# 3. Class names
# ==============================

class_names = [
    '0', '1', '2', '3', '4', '5', '6', '7', '8', '9',
    'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J',
    'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T',
    'U', 'V', 'W', 'X', 'Y', 'Z'
]

# ==============================
# 4. Load model
# ==============================

model = tf.keras.models.load_model(model_path)

print(" Model loaded successfully!")

# ==============================
# 5. Load image
# ==============================

image = Image.open(image_path).convert("RGB")

print("Image loaded successfully!")
print("Original image size:", image.size)

# Resize to model input size
image = image.resize((128, 128))

# Convert to NumPy array
image_array = np.array(image)

# Add batch dimension
image_array = np.expand_dims(image_array, axis=0)

# ==============================
# 6. Prediction
# ==============================

prediction = model.predict(image_array, verbose=0)

predicted_index = np.argmax(prediction[0])

predicted_class = class_names[predicted_index]

confidence = prediction[0][predicted_index] * 100

# ==============================
# 7. Display result
# ==============================

print("\n==============================")
print("PREDICTION RESULT")
print("==============================")

print("Predicted Sign:", predicted_class)
print(f"Confidence: {confidence:.2f}%")

print("==============================")
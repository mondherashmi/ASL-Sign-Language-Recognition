import tensorflow as tf
import matplotlib.pyplot as plt
import os

# ==============================
# 1. Dataset paths
# ==============================

dataset_path = r"C:\Users\Rashmi Mondhe\Downloads\ASL-HG American Sign Language Hand Gesture Image D\ASL-HG American Sign Language Hand Gesture Image D\ASL_HG_36000\ASL_Processed_Images\asl_processed"

train_path = os.path.join(dataset_path, "train")
test_path = os.path.join(dataset_path, "test")

# ==============================
# 2. Settings
# ==============================

IMG_SIZE = (128, 128)
BATCH_SIZE = 32
EPOCHS = 10

# ==============================
# 3. Load dataset
# ==============================

train_dataset = tf.keras.utils.image_dataset_from_directory(
    train_path,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=True
)

test_dataset = tf.keras.utils.image_dataset_from_directory(
    test_path,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False
)

class_names = train_dataset.class_names

print("\nClasses:")
print(class_names)

print("\nNumber of classes:", len(class_names))

# ==============================
# 4. Improve data loading speed
# ==============================

AUTOTUNE = tf.data.AUTOTUNE

train_dataset = train_dataset.prefetch(buffer_size=AUTOTUNE)
test_dataset = test_dataset.prefetch(buffer_size=AUTOTUNE)

# ==============================
# 5. Data augmentation
# ==============================

data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.1),
    tf.keras.layers.RandomZoom(0.1)
])

# ==============================
# 6. CNN Model
# ==============================

model = tf.keras.Sequential([
    
    tf.keras.layers.Input(shape=(128, 128, 3)),

    data_augmentation,

    tf.keras.layers.Rescaling(1./255),

    # CNN Block 1
    tf.keras.layers.Conv2D(32, (3, 3), activation="relu"),
    tf.keras.layers.MaxPooling2D(),

    # CNN Block 2
    tf.keras.layers.Conv2D(64, (3, 3), activation="relu"),
    tf.keras.layers.MaxPooling2D(),

    # CNN Block 3
    tf.keras.layers.Conv2D(128, (3, 3), activation="relu"),
    tf.keras.layers.MaxPooling2D(),

    # Flatten
    tf.keras.layers.Flatten(),

    # Fully connected layer
    tf.keras.layers.Dense(128, activation="relu"),

    # Dropout
    tf.keras.layers.Dropout(0.5),

    # Output layer
    tf.keras.layers.Dense(len(class_names), activation="softmax")
])

# ==============================
# 7. Compile model
# ==============================

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# ==============================
# 8. Display model
# ==============================

model.summary()

# ==============================
# 9. Train model
# ==============================

history = model.fit(
    train_dataset,
    validation_data=test_dataset,
    epochs=EPOCHS
)

# ==============================
# 10. Evaluate model
# ==============================

test_loss, test_accuracy = model.evaluate(test_dataset)

print("\n==============================")
print("TEST ACCURACY:", test_accuracy)
print("TEST LOSS:", test_loss)
print("==============================")

# ==============================
# 11. Save model
# ==============================

os.makedirs("models", exist_ok=True)

model.save("models/sign_language_model.keras")

print("\n Model saved successfully!")

# ==============================
# 12. Accuracy graph
# ==============================

plt.figure(figsize=(8, 5))

plt.plot(history.history["accuracy"], label="Training Accuracy")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy")

plt.title("Training and Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()

plt.savefig("accuracy_graph.png")
plt.show()

# ==============================
# 13. Loss graph
# ==============================

plt.figure(figsize=(8, 5))

plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")

plt.title("Training and Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()

plt.savefig("loss_graph.png")
plt.show()

print("\n Training completed!")
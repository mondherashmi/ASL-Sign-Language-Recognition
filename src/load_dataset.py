import tensorflow as tf

dataset_path = r"C:\Users\Rashmi Mondhe\Downloads\ASL-HG American Sign Language Hand Gesture Image D\ASL-HG American Sign Language Hand Gesture Image D\ASL_HG_36000\ASL_Processed_Images\asl_processed"

train_path = dataset_path + r"\train"
test_path = dataset_path + r"\test"

IMG_SIZE = (128, 128)
BATCH_SIZE = 32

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

print("\n Dataset loaded successfully!")

print("\nClasses:")
print(train_dataset.class_names)

print("\nNumber of classes:", len(train_dataset.class_names))

for images, labels in train_dataset.take(1):
    print("\nImage batch shape:", images.shape)
    print("Label batch shape:", labels.shape)
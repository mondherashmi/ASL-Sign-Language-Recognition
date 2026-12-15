import os
from PIL import Image

dataset_path = r"C:\Users\Rashmi Mondhe\Downloads\ASL-HG American Sign Language Hand Gesture Image D\ASL-HG American Sign Language Hand Gesture Image D\ASL_HG_36000\ASL_Processed_Images\asl_processed"

train_path = os.path.join(dataset_path, "train")

# Select one class
class_name = "A"

class_path = os.path.join(train_path, class_name)

images = os.listdir(class_path)

print("Class:", class_name)
print("Number of images:", len(images))

# Open first image
image_path = os.path.join(class_path, images[0])

image = Image.open(image_path)

print("Image path:", image_path)
print("Image size:", image.size)
print("Image mode:", image.mode)

image.show()
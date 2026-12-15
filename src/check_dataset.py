import os

dataset_path = r"C:\Users\Rashmi Mondhe\Downloads\ASL-HG American Sign Language Hand Gesture Image D\ASL-HG American Sign Language Hand Gesture Image D\ASL_HG_36000\ASL_Processed_Images\asl_processed"

train_path = os.path.join(dataset_path, "train")
test_path = os.path.join(dataset_path, "test")

print("Checking ASL dataset...\n")

# Check TRAIN folder
if os.path.exists(train_path):
    print("TRAIN folder found")
else:
    print("TRAIN folder NOT found")

# Check TEST folder
if os.path.exists(test_path):
    print("TEST folder found")
else:
    print("TEST folder NOT found")

# Show training classes
if os.path.exists(train_path):
    print("\nTraining classes:")
    print(sorted(os.listdir(train_path)))

# Show testing classes
if os.path.exists(test_path):
    print("\nTesting classes:")
    print(sorted(os.listdir(test_path)))
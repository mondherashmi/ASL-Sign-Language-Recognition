# Real-Time American Sign Language Recognition Using Deep Learning and Computer Vision

## 📌 Project Overview

This project presents a real-time American Sign Language (ASL) recognition system using Deep Learning and Computer Vision.

The system recognizes American Sign Language hand gestures from a webcam and converts the recognized gestures into corresponding letters. Multiple recognized letters can be combined to form words in real time.

The project uses a Convolutional Neural Network (CNN) trained on the ASL-HG American Sign Language Hand Gesture Image Dataset. MediaPipe is used for real-time hand detection, while OpenCV is used to capture and process webcam frames.

---

## 🎯 Objectives

The main objectives of this project are:

- To develop a real-time ASL hand gesture recognition system.
- To recognize 36 ASL classes consisting of A–Z and 0–9.
- To use Deep Learning for image-based hand gesture classification.
- To use Computer Vision for real-time hand detection.
- To process webcam input and predict ASL signs.
- To combine individual predictions to form words.
- To evaluate the model using test-dataset accuracy.
- To evaluate the system using real-time webcam testing.

---

## 📊 Dataset

The project uses the:

**ASL-HG: American Sign Language Hand Gesture Image Dataset**

Dataset source:

https://data.mendeley.com/datasets/j4y5w2c8w9/1

### Dataset Details

- Total images: **36,000**
- Number of classes: **36**
- Classes: **A–Z and 0–9**
- Images per class: **1,000**
- Image format: **JPG**
- Training/Test split: **80% / 20%**
- Test images: **7,200**

The project uses the processed ASL images for model training and evaluation.

---

## 🧠 Technologies Used

### Programming Language

- Python 3.11

### Deep Learning

- TensorFlow
- Keras
- Convolutional Neural Network (CNN)

### Computer Vision

- OpenCV
- MediaPipe

### Data Processing

- NumPy
- Pandas
- Pillow

### Machine Learning / Evaluation

- Scikit-learn

### Visualization

- Matplotlib

### Development Environment

- Visual Studio Code

---

## 🏗️ System Architecture

The system follows the following pipeline:

Webcam Input  
↓  
Frame Capture using OpenCV  
↓  
Hand Detection using MediaPipe  
↓  
Hand Region Extraction  
↓  
Image Preprocessing  
↓  
CNN Model  
↓  
ASL Gesture Prediction  
↓  
Prediction Smoothing  
↓  
Letter Recognition  
↓  
Word Formation

---

## 🔬 Model Architecture

A Convolutional Neural Network (CNN) was developed for ASL classification.

The main layers include:

1. Image Rescaling
2. Data Augmentation
3. Convolutional Layer
4. Max Pooling
5. Convolutional Layer
6. Max Pooling
7. Convolutional Layer
8. Max Pooling
9. Flatten Layer
10. Dense Layer
11. Dropout Layer
12. Output Layer with 36 classes

The model uses the Adam optimizer and sparse categorical cross-entropy loss.

---

## 🖼️ Image Preprocessing

The input images are resized to:

**128 × 128 pixels**

The preprocessing pipeline includes:

- Image resizing
- Image normalization
- Data augmentation
- Hand-region extraction
- Skin-region segmentation for webcam input
- White-background hand processing

Data augmentation is used during training to improve the model's ability to generalize.

---

## 📁 Project Structure

```text
ASL_Sign_Language_Project
│
├── dataset
│
├── models
│   └── sign_language_model.keras
│
├── notebooks
│
├── results
│   ├── accuracy_graph.png
│   ├── loss_graph.png
│   ├── classification_report.txt
│   ├── confusion_matrix.png
│   ├── webcam_accuracy_results.csv
│   ├── webcam_accuracy_summary.txt
│   ├── webcam_class_accuracy.csv
│   ├── webcam_class_accuracy.png
│   ├── webcam_incorrect_predictions.csv
│   └── webcam_overall_results.png
│
├── screenshots
│
├── src
│   ├── check_dataset.py
│   ├── check_images.py
│   ├── load_dataset.py
│   ├── visualize_dataset.py
│   ├── train_model.py
│   ├── predict_image.py
│   ├── evaluate_model.py
│   ├── test_webcam.py
│   ├── webcam.py
│   ├── webcam_accuracy_test.py
│   └── webcam_accuracy_analysis.py
│
├── venv
│
├── requirements.txt
└── README.md
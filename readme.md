# Image Classification using Machine Learning and OpenCV

A simple image classification project built using **OpenCV** and **Scikit-learn**. This project classifies grayscale images of **cats** and **dogs** using a **Support Vector Machine (SVM)** classifier.

The objective of this project is to demonstrate the complete traditional machine learning pipeline for image classification, including image preprocessing, feature extraction, feature scaling, model training, evaluation, and visualization.

---

## Features

- Image preprocessing using OpenCV
- Grayscale image conversion
- Image resizing to 64 × 64 pixels
- Feature extraction using flattened pixel values
- Feature scaling with StandardScaler
- Image classification using Support Vector Machine (SVM)
- Model evaluation on a test dataset
- Data visualization using Matplotlib

---

## Technologies Used

- Python
- OpenCV
- NumPy
- Scikit-learn
- Matplotlib

---

## Project Structure

```
image-classification-ml-opencv/
│
├── dataset/
│   ├── cats/
│   └── dogs/
│
├── main.py
├── .gitignore
└── README.md
```

---

## Dataset Structure

```
dataset/
│
├── cats/
│   ├── cat1.jpg
│   ├── cat2.jpg
│   └── ...
│
└── dogs/
    ├── dog1.jpg
    ├── dog2.jpg
    └── ...
```

---

## Workflow

```
Dataset
   │
   ▼
Read Images (OpenCV)
   │
   ▼
Convert to Grayscale
   │
   ▼
Resize (64×64)
   │
   ▼
Flatten Image
   │
   ▼
Feature Scaling
   │
   ▼
Train-Test Split
   │
   ▼
Support Vector Machine (SVM)
   │
   ▼
Prediction & Evaluation
```

---

## Installation

Clone the repository:

```bash
git clone https://github.com/Krish01-bit/image-classification-ml-opencv.git
```

Move into the project directory:

```bash
cd image-classification-ml-opencv
```

Install the required libraries:

```bash
pip install opencv-python numpy matplotlib scikit-learn
```

---

## Run the Project

```bash
python main.py
```

---

## Output

The program displays:

- Model Accuracy
- Mean and Standard Deviation of pixel values
- Train vs Test class distribution
- Pixel intensity histogram
- Sample image predictions

Example output:

```
Accuracy : 56.0%

Mean : 117.36

Standard Deviation : 63.61
```

Prediction format:

```
P = Predicted Label
A = Actual Label

0 → Cat
1 → Dog
```

---

## Results

This implementation uses **raw grayscale pixel values** as features for classification.

Although the model successfully demonstrates the complete traditional machine learning workflow, raw pixel features provide limited representation of image characteristics, resulting in moderate classification accuracy.

---

## Future Improvements

- Implement HOG (Histogram of Oriented Gradients) feature extraction
- Perform hyperparameter tuning for SVM
- Compare SVM with KNN and Random Forest
- Add Confusion Matrix
- Add Precision, Recall and F1-score
- Perform Cross Validation
- Build a CNN-based classifier using PyTorch

---

## Learning Outcomes

Through this project, I learned:

- Image preprocessing using OpenCV
- Feature extraction from images
- Feature scaling using StandardScaler
- Training an SVM classifier
- Model evaluation and prediction
- Data visualization using Matplotlib
- Traditional machine learning workflow for image classification

---

## Sample Output

### Prediction Results

![Prediction](image-2.png)

### Pixel Intensity Distribution

![Histogram](image-1.png)

### Train vs Test Distribution

![train vs test class](image.png)
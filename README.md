# Handwritten Character Recognition ✍️

## CodeAlpha Machine Learning Internship — Task 3

### Overview
Recognize handwritten digits (0-9) using a **Convolutional Neural Network (CNN)** trained on the **MNIST dataset** containing 70,000 grayscale images.

### Model Architecture
```
Conv2D(32) → BatchNorm → MaxPool → Dropout(0.25)
Conv2D(64) → BatchNorm → MaxPool → Dropout(0.25)
Conv2D(128) → BatchNorm → Dropout(0.25)
Flatten → Dense(128) → Dropout(0.5) → Dense(10, softmax)
```

### Features
- Full EDA: sample digits, class distribution, average pixel intensity
- CNN with Batch Normalization and Dropout for regularization
- Training accuracy/loss curves
- Confusion matrix analysis
- Sample prediction visualization (correct vs incorrect)
- Fallback to RandomForest if TensorFlow unavailable

### Tech Stack
- Python, TensorFlow/Keras, Scikit-learn, Matplotlib, Seaborn

### How to Run
```bash
pip install -r requirements.txt
python handwritten_recognition.py
```

### Author
**Imran Ali Memon** — MUET Jamshoro '26

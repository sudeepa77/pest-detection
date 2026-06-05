# 🐛 AI-Powered Pest Detection System

A deep learning-based pest classification system built using **MobileNetV2 Transfer Learning** and deployed for future integration with an **AI-powered autonomous agricultural robot**.

This project classifies agricultural pests into 12 categories using image data and provides detailed performance analysis through confusion matrices, per-class accuracy metrics, and evaluation reports.

Google Colab :
https://colab.research.google.com/drive/1LYL3KEahlLnBfpm2RLL7eowhQgZ-0ouj?usp=drive_link


---

## 📌 Project Overview

Early pest identification is critical in modern agriculture to reduce crop damage and improve productivity.

This project uses a Convolutional Neural Network (CNN) based approach through **MobileNetV2 Transfer Learning** to automatically classify pest images into different categories.

The trained model can be deployed on edge devices such as **Raspberry Pi** and integrated with autonomous robots for real-time field monitoring.

---

## 🚀 Features

* Deep Learning based Pest Classification
* MobileNetV2 Transfer Learning
* 12 Pest Categories
* Training & Validation Analysis
* Confusion Matrix Visualization
* Per-Class Accuracy Analysis
* Precision, Recall & F1 Score Evaluation
* TensorFlow Lite Model for Raspberry Pi Deployment
* Future Integration with Autonomous Agricultural Robot

---

## 🏗️ Model Architecture

* Base Model: MobileNetV2
* Framework: TensorFlow / Keras
* Image Size: 224 × 224
* Transfer Learning
* Fine Tuning
* Softmax Multi-Class Classification

---

## 📊 Dataset Information

Dataset contains approximately **5,494 images** distributed across **12 pest classes**:

| Pest Class  | Images |
| ----------- | ------ |
| Ants        | 499    |
| Bees        | 500    |
| Beetle      | 416    |
| Caterpillar | 434    |
| Earthworms  | 323    |
| Earwig      | 466    |
| Grasshopper | 485    |
| Moth        | 497    |
| Slug        | 391    |
| Snail       | 500    |
| Wasp        | 498    |
| Weevil      | 485    |

Total Images: **5,494**

---

## 🧠 Training Strategy

### Phase 1

* MobileNetV2 frozen
* Classification head trained

### Phase 2

* Fine-tuning of top MobileNetV2 layers
* Lower learning rate
* Performance optimization

---

## 📈 Results

### Final Performance

| Metric                   | Value  |
| ------------------------ | ------ |
| Best Validation Accuracy | 88.13% |
| Overall Accuracy         | 87.76% |
| Total Epochs             | 35     |

---

### Best Performing Classes

| Class  | Accuracy |
| ------ | -------- |
| Bees   | 100%     |
| Snail  | 100%     |
| Ants   | 99%      |
| Moth   | 99%      |
| Wasp   | 99%      |
| Weevil | 97.9%    |

---

### Challenging Classes

| Class       | Accuracy |
| ----------- | -------- |
| Caterpillar | 61.6%    |
| Beetle      | 69.9%    |
| Slug        | 70.5%    |

These classes share similar visual characteristics and remain an area for future improvement.

---

## 📷 Training Curves

Add image here:

```markdown
![Training Curves](plots/training_curves.png)
```

---

## 📷 Confusion Matrix

Add image here:

```markdown
![Confusion Matrix](plots/confusion_matrix.png)
```

---

## 📷 Per-Class Accuracy

Add image here:

```markdown
![Per Class Accuracy](plots/per_class_accuracy.png)
```

---

## 📂 Project Structure

```text
pest-detection-project/

├── notebooks/
│   └── pest_detection_training.ipynb

├── analysis/
│   └── analysis.py

├── models/
│   ├── pest_model.tflite
│   └── class_labels.json

├── results/
│   ├── classification_report.csv
│   ├── confusion_matrix.csv
│   ├── per_class_accuracy.csv
│   ├── predictions.csv
│   └── training_history.csv

├── plots/
│   ├── training_curves.png
│   ├── confusion_matrix.png
│   └── per_class_accuracy.png

├── README.md
└── requirements.txt
```

---

## ⚙️ Technologies Used

* Python
* TensorFlow
* Keras
* MobileNetV2
* NumPy
* Pandas
* Matplotlib
* Seaborn
* Scikit-Learn
* Google Colab
* VS Code

---

## 🔬 Future Improvements

* YOLO-based Real-Time Pest Detection
* Bounding Box Localization
* Grad-CAM Explainability
* Raspberry Pi Live Camera Integration
* Autonomous Agricultural Robot Deployment
* Mobile Application for Farmers

---

## 🤖 Autonomous Robot Integration

This pest detection model is designed as part of an AI-powered autonomous agricultural robot.

The future robotic platform will:

* Navigate agricultural fields
* Capture crop images
* Detect pests in real time
* Assist farmers in early intervention
* Support precision agriculture


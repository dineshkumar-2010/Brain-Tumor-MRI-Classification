# 🧠 Brain Tumor MRI Classification Using Deep Learning

## 📌 Project Overview

Brain Tumor MRI Classification is a deep learning-based medical imaging project that classifies brain MRI scans into four categories:

* Glioma
* Meningioma
* Pituitary Tumor
* No Tumor

The project uses Convolutional Neural Networks (CNN) and Transfer Learning techniques to automatically identify tumor types from MRI images. A Streamlit web application is developed to provide real-time predictions through an easy-to-use interface.

---

## 🎯 Problem Statement

Early and accurate detection of brain tumors is crucial for effective treatment planning and patient care. Manual MRI analysis can be time-consuming and dependent on expert interpretation. This project aims to develop an AI-powered classification system capable of assisting in brain tumor diagnosis by automatically classifying MRI images into multiple tumor categories.

---

## 🛠️ Technologies Used

* Python
* TensorFlow / Keras
* NumPy
* Matplotlib
* Seaborn
* Scikit-learn
* Pillow (PIL)
* Streamlit

---

## 📂 Dataset

The dataset contains MRI brain scan images categorized into:

1. Glioma
2. Meningioma
3. Pituitary
4. No Tumor

The images were organized into training and validation folders for model development and evaluation.

---

## ⚙️ Data Preprocessing

The following preprocessing steps were performed:

* Image resizing to 224 × 224 pixels
* Pixel value normalization (0–1 range)
* Data augmentation:

  * Rotation
  * Horizontal flipping
  * Zooming
  * Width shifting
  * Height shifting

These techniques help improve model generalization and reduce overfitting.

---

## 🧠 Model Development

### Custom CNN

A Convolutional Neural Network was built from scratch using:

* Convolutional Layers
* Max Pooling Layers
* Batch Normalization
* Dropout Layers
* Dense Layers

### Transfer Learning

MobileNetV2 pretrained on ImageNet was used as a feature extractor.

Key steps:

* Loaded pretrained MobileNetV2 weights
* Removed original classification layers
* Added custom dense layers for tumor classification
* Trained on MRI image dataset

---

## 📊 Model Evaluation

Evaluation metrics used:

* Accuracy
* Precision
* Recall
* F1-Score
* Confusion Matrix

### Final MobileNetV2 Performance

| Metric    | Score |
| --------- | ----- |
| Accuracy  | 91%   |
| Precision | 91%   |
| Recall    | 91%   |
| F1-Score  | 90%   |

### Class-wise Performance

| Class      | Precision | Recall | F1-Score |
| ---------- | --------- | ------ | -------- |
| Glioma     | 0.94      | 0.96   | 0.95     |
| Meningioma | 0.87      | 0.75   | 0.81     |
| No Tumor   | 0.92      | 0.92   | 0.92     |
| Pituitary  | 0.89      | 1.00   | 0.94     |

---

## 🔍 Model Comparison

| Model       | Validation Accuracy |
| ----------- | ------------------- |
| Custom CNN  | ~33%                |
| MobileNetV2 | ~91%                |

Transfer Learning significantly outperformed the custom CNN model and was selected for deployment.

---

## 🚀 Streamlit Web Application

The project includes a Streamlit application that allows users to:

* Upload MRI images
* Predict tumor type
* View confidence score
* Perform real-time classification

### Run Locally

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

---

## 📁 Project Structure

```text
Brain-Tumor-MRI-Classification/
│
├── app.py
├── brain_tumor_model.keras
├── requirements.txt
├── README.md
├── tumor.ipynb
├── train/
└── valid/
```

---

## 📈 Results

The MobileNetV2 model achieved approximately 91% validation accuracy and demonstrated strong performance across all tumor categories, making it suitable for deployment as an AI-assisted diagnostic support tool.

---

## 🔮 Future Enhancements

* Deploy on Streamlit Community Cloud
* Implement Grad-CAM visualization
* Add support for additional MRI datasets
* Improve classification accuracy through fine-tuning
* Integrate model explainability features

---

## 👨‍💻 Author

Dinesh

Brain Tumor MRI Classification using Deep Learning and Transfer Learning (MobileNetV2).

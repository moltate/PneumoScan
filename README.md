<p align="center">
  <img src="https://img.shields.io/badge/Python-3.9%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/TensorFlow-2.15%2B-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white" />
  <img src="https://img.shields.io/badge/Flask-3.x-000000?style=for-the-badge&logo=flask&logoColor=white" />
  <img src="https://img.shields.io/badge/OpenCV-4.8%2B-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white" />
  <img src="https://img.shields.io/badge/License-MIT-green?style=for-the-badge" />
</p>

<h1 align="center">🫁 PneumoScan — AI-Powered Pneumonia Detection</h1>

<p align="center">
  <strong>A deep learning-based web application that detects pneumonia from chest X-ray images with symptom-based risk assessment.</strong>
</p>

<p align="center">
  <em>Built with MobileNetV2 transfer learning • Flask web interface • Real-time analysis</em>
</p>

---

## 🔍 Overview

**PneumoScan** is an intelligent pneumonia detection system that combines:

- 🧠 **Deep Learning** — Fine-tuned MobileNetV2 CNN for chest X-ray classification
- 📋 **Symptom Analysis** — Weighted scoring system for clinical symptoms  
- 🎯 **Hybrid Decision** — Combines image prediction + symptom risk for final assessment
- 🌐 **Web Interface** — Beautiful, responsive Flask UI with dark/light theme support

> ⚠️ **Disclaimer:** This tool is for educational and preliminary screening purposes only. Always consult a qualified healthcare professional for medical diagnosis.

---

## ✨ Features

| Feature | Description |
|---------|-------------|
| 🖼️ **X-Ray Classification** | Upload chest X-rays and get instant NORMAL/PNEUMONIA predictions |
| 📊 **Confidence Score** | Model outputs probability-based confidence for each prediction |
| 🌡️ **Symptom Checker** | Assess risk level based on fever, cough, breathlessness, chest pain, fatigue |
| 🎨 **Modern UI** | Glassmorphism design with dark/light theme toggle |
| 📱 **Responsive** | Works on desktop, tablet, and mobile devices |
| 🔬 **GradCAM Visualization** | Highlights lung regions the model focuses on (CLI mode) |

---

## 🏗️ Project Architecture

```
Pneumo_project/
├── app.py                  # Flask web application (main entry point)
├── train_cnn.py            # CNN training script (MobileNetV2 transfer learning)
├── main_system.py          # CLI-based detection system with GradCAM
├── evaluate_model.py       # Model evaluation on test dataset
├── metrics.py              # Confusion matrix & classification report
├── symptom_checker.py      # Standalone symptom risk calculator
├── requirements.txt        # Python dependencies
├── templates/
│   └── index.html          # Web UI template (dark/light theme)
├── static/                 # Uploaded images & static assets
├── models/                 # Trained model files (.keras, .h5)
│   ├── pneumonia_model.keras
│   ├── best_phase1.keras
│   ├── best_phase2.keras
│   └── ...
└── dataset/                # Training/validation/test datasets
    ├── train/
    │   ├── NORMAL/
    │   └── PNEUMONIA/
    ├── val/
    └── test/
```

---

## 🚀 Getting Started

### Prerequisites

- Python 3.9 – 3.12
- pip (Python package manager)
- Git

### Installation

**1. Clone the repository**
```bash
git clone https://github.com/YOUR_USERNAME/Pneumo_project.git
cd Pneumo_project
```

**2. Create a virtual environment**
```bash
python3 -m venv venv
source venv/bin/activate        # Linux/macOS
# OR
.\venv\Scripts\Activate         # Windows
```

**3. Install dependencies**
```bash
pip install -r requirements.txt
```

**4. Download the dataset**

Download the [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) dataset from Kaggle and place it in the `dataset/` folder with the following structure:
```
dataset/
├── train/
│   ├── NORMAL/
│   └── PNEUMONIA/
├── val/
│   ├── NORMAL/
│   └── PNEUMONIA/
└── test/
    ├── NORMAL/
    └── PNEUMONIA/
```

**5. Train the model** (optional — if pre-trained model is not available)
```bash
python train_cnn.py
```

**6. Run the web app**
```bash
python app.py
```

**7. Open in browser**
```
http://127.0.0.1:5000
```

---

## 🧠 Model Details

### Architecture
- **Base Model:** MobileNetV2 (pre-trained on ImageNet)
- **Input Size:** 224 × 224 × 3
- **Output:** Binary classification (NORMAL / PNEUMONIA)

### Training Strategy (2-Phase Transfer Learning)

| Phase | Description | Learning Rate | Epochs |
|-------|-------------|--------------|--------|
| **Phase 1** | Train classifier head only (base frozen) | 1e-3 | 15 |
| **Phase 2** | Fine-tune top MobileNetV2 layers (from layer 100+) | 1e-5 | 25 |

### Data Augmentation
- Random horizontal flip
- Random rotation (±5°)
- Random zoom (10%)
- Random contrast adjustment

### Callbacks
- Early stopping (monitors val_auc)
- Learning rate reduction on plateau
- Model checkpointing (saves best weights)

---

## 📊 Symptom Risk Scoring

| Symptom | Weight |
|---------|--------|
| 🌡️ Fever | +2 |
| 🫁 Cough | +2 |
| 💨 Breathlessness | +3 |
| ❤️ Chest Pain | +3 |
| 😔 Fatigue | +1 |

| Total Score | Risk Level |
|------------|------------|
| ≥ 7 | 🔴 HIGH RISK |
| 4 – 6 | 🟡 MEDIUM RISK |
| 0 – 3 | 🟢 LOW RISK |

---

## 🖥️ Available Scripts

| Script | Command | Description |
|--------|---------|-------------|
| **Web App** | `python app.py` | Launch the Flask web interface |
| **CLI System** | `python main_system.py` | Terminal-based detection with GradCAM |
| **Train Model** | `python train_cnn.py` | Train/retrain the CNN model |
| **Evaluate** | `python evaluate_model.py` | Run evaluation on test dataset |
| **Metrics** | `python metrics.py` | Generate confusion matrix & classification report |
| **Symptoms** | `python symptom_checker.py` | Standalone symptom risk checker |

---

## 🛠️ Tech Stack

- **Backend:** Python, Flask
- **Deep Learning:** TensorFlow / Keras
- **Image Processing:** OpenCV, NumPy
- **ML Metrics:** scikit-learn
- **Frontend:** HTML5, CSS3 (custom dark/light theme)
- **Model:** MobileNetV2 (Transfer Learning)

---

## 📝 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgments

- [Kaggle Chest X-Ray Dataset](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) by Paul Mooney
- [MobileNetV2](https://arxiv.org/abs/1801.04381) architecture by Google
- [TensorFlow](https://www.tensorflow.org/) and [Keras](https://keras.io/) teams

---

<p align="center">
  Made with ❤️ for better healthcare accessibility
</p>

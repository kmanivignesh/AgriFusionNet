# 🌾 AgriFusionNet

**An Attention-Enhanced Multi-Modal Fusion Framework for Paddy Leaf Disease Detection**

> *Amrita Vishwa Vidyapeetham, Bengaluru — Team 19*

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.20-orange?logo=tensorflow)](https://www.tensorflow.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.60-red?logo=streamlit)](https://streamlit.io/)
[![License](https://img.shields.io/badge/License-MIT-green)](#license)

---

## 📌 Overview

AgriFusionNet classifies **12 paddy leaf diseases + 1 healthy class (13 total)** by fusing:

| Modality | Processing |
|---|---|
| 🖼️ RGB leaf image | DenseNet201 backbone → 128-d embedding |
| 🌱 Paddy variety | Label encoding → 8-d learnable embedding → Dense 32 |
| 📅 Crop age (days) | Min-Max scaling → Dense 16 |

The 192-d fused vector is refined by a **Squeeze-and-Excitation (SE) attention** block and classified by a shared MLP head.

**Best model accuracy: 89.17 %** on the Paddy Doctor dataset (13 classes, 3 120 training images).

---

## 🗂️ Repository Structure

```
AgriFusionNet/
│
├── app.py                          # Streamlit inference app (main entry point)
├── requirements.txt                # Python dependencies
├── README.md                       # This file
├── .gitignore                      # Files excluded from Git
│
├── densenet201_metadata_final.h5   # Trained model weights (best model)
├── label_encoder.pkl               # Fitted LabelEncoder for disease classes
├── age_scaler.pkl                  # Fitted MinMaxScaler for crop age
│
├── .streamlit/
│   └── config.toml                 # Streamlit theme & server config
│
├── notebooks/
│   ├── densenet/
│   │   ├── densenet-metadata.ipynb            # DenseNet201 + metadata training
│   │   ├── densenet_metadata_accuracy.png
│   │   ├── densenet_metadata_loss.png
│   │   ├── densenet_metadata_confusion_matrix.png
│   │   ├── gradcam_results/                   # Sample Grad-CAM outputs
│   │   ├── image_analysis_results/            # Detailed per-image analyses
│   │   └── shap_results/                      # SHAP feature importance plots
│   │
│   ├── DenseNet_Attention/
│   │   └── densenet-metadata-attention.ipynb  # DenseNet + SE / CBAM attention
│   │
│   ├── mobilenet/
│   │   └── mobilenetv2-metadata.ipynb         # MobileNetV2 + metadata baseline
│   │
│   ├── MobileNet_Attention/
│   │   └── mobilenetv2-metadata-attention.ipynb
│   │
│   ├── inception/
│   │   └── inceptionnetv3-metadata.ipynb
│   │
│   ├── convnext/
│   │   └── convnext-meta-data.ipynb
│   │
│   ├── nasnet/
│   │   └── nasnetmobile-metadata.ipynb
│   │
│   ├── resnet/
│   │   └── resnet-metadata.ipynb
│   │
│   ├── VIT/
│   │   └── vitmetadata.ipynb                  # Vision Transformer baseline
│   │
│   ├── xception/
│   │   └── xception-metadata.ipynb
│   │
│   └── meta-data-analysis.ipynb               # EDA on agronomic metadata
```

---

## 🚀 Quick Start

### 1. Clone the repo

```bash
git clone https://github.com/<your-username>/AgriFusionNet.git
cd AgriFusionNet
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Add model weights

Place the following files in the project root (they are excluded from Git via `.gitignore` due to file size):

| File | Description |
|---|---|
| `densenet201_metadata_final.h5` | Trained model (~80 MB) |
| `label_encoder.pkl` | Disease class encoder |
| `age_scaler.pkl` | Crop age MinMax scaler |

> Download them from the shared Google Drive / release page *(add your link here)*.

### 4. Run the app

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

---

## 🖥️ App Features

| Tab | Description |
|---|---|
| 📊 Prediction | Probability bar chart for all 13 classes |
| 🔥 Grad-CAM | Heatmap showing disease-relevant leaf regions |
| 📈 Metadata Sensitivity | How confidence shifts with variety / age |
| ℹ️ Model Info | Architecture summary and performance table |

**Inputs (sidebar):**
- Upload a `.jpg` / `.png` paddy leaf image
- Select paddy variety (8 cultivars)
- Adjust crop age with a slider (45 – 80 days)

---

## 🧬 Disease Classes (12 Diseases + 1 Normal = 13 Total)

| # | Class | Type | Description |
|---|---|---|---|
| 0 | Bacterial Leaf Blight | 🦠 Disease | Water-soaked lesions along leaf margins (*Xanthomonas oryzae*) |
| 1 | Bacterial Leaf Streak | 🦠 Disease | Narrow inter-veinal streaks |
| 2 | Bacterial Panicle Blight | 🦠 Disease | Spikelet discoloration & sterility |
| 3 | Black Stem Borer | 🐛 Disease | 'Deadheart' / 'Whiteear' symptoms |
| 4 | Blast | 🍄 Disease | Spindle-shaped lesions (*Magnaporthe oryzae*) |
| 5 | Brown Spot | 🍄 Disease | Oval brown spots (*Helminthosporium oryzae*) |
| 6 | Downy Mildew | 🍄 Disease | Yellow patches (*Sclerophthora macrospora*) |
| 7 | Hispa | 🐛 Disease | White streaks from beetle leaf-mining |
| 8 | Leaf Roller | 🐛 Disease | Rolled leaves, reduced photosynthesis |
| 9 | Tungro | 🦠 Disease | Viral stunting / yellowing |
| 10 | White Stem Borer | 🐛 Disease | Stem borer — vegetative stage |
| 11 | Yellow Stem Borer | 🐛 Disease | Most damaging borer |
| 12 | Normal | ✅ Healthy | No disease detected |

---

## 📐 Model Architecture

```
Image (224×224×3)
    └─ DenseNet201 (ImageNet, top removed)
         └─ GlobalAveragePooling2D
              └─ Dense(512) → Dense(256) → Dense(128)  ──► Image Embedding (128-d)
                                                                        │
Variety (label-encoded)                                                 │
    └─ Embedding(8) → Dense(32)  ──────────────────────────────────────┤
                                                                        │ concat
Age (Min-Max scaled)                                                    │
    └─ Dense(16)  ──────────────────────────────────────────────────────┤
                                                                        │
                                                            Fused (192-d)
                                                                        │
                                                        SE Attention Block (r=8)
                                                                        │
                                                    Dense(256)→Dense(128)→Dense(64)
                                                                        │
                                                            Softmax(13 classes)
```

---

## 📊 Results Summary

### Image-Only Baselines

| Model | Accuracy | F1 |
|---|---|---|
| NASNet Mobile | 0.53 | 0.53 |
| MobileNetV2 | 0.53 | 0.54 |
| ConvNeXt | 0.56 | 0.56 |
| InceptionV3 | 0.67 | 0.66 |
| DenseNet201 | 0.69 | 0.69 |

### With Metadata Fusion

| Model | Accuracy | F1 |
|---|---|---|
| ViT + Metadata | 0.77 | 0.77 |
| NASNet + Metadata | 0.80 | 0.79 |
| ConvNeXt + Metadata | 0.81 | 0.81 |
| Xception + Metadata | 0.82 | 0.83 |
| InceptionV3 + Metadata | 0.83 | 0.83 |
| MobileNetV2 + Metadata | 0.84 | 0.84 |
| **DenseNet201 + Metadata** | **0.88** | **0.88** |

### Attention Ablation (DenseNet201 + Metadata)

| Variant | Accuracy | F1 |
|---|---|---|
| No Attention | 0.88 | 0.88 |
| + CBAM | 0.85 | 0.85 |
| **+ SE (ours)** | **0.89** | **0.89** |

---

## 🔬 Explainability

- **Grad-CAM** visualisations confirm SE attention directs focus toward infected leaf regions rather than background.
- **SHAP** analysis (see `densenet/shap_results/`) quantifies metadata feature contributions.

---

## 🔮 Future Work

- Deploy on mobile / drone platforms for in-field use
- Incorporate environmental metadata (temperature, humidity, soil health)
- Model compression via knowledge distillation for edge deployment
- Expand dataset across seasons, growth stages, and geographic regions

---

## 📦 Dataset

**Paddy Doctor Visual Image Dataset** — [IEEE DataPort](https://ieee-dataport.org/)  
5 200 RGB images · 13 classes (**12 disease + 1 normal**) · 400 images per class · Agronomic metadata (variety + age)


---

## � Author

**K. Mani Vignesh**  
Department of Computer Science and Engineering  
Amrita School of Computing, Bengaluru  
Amrita Vishwa Vidyapeetham, India  
📧 bl.en.u4aie23014@bl.students.amrita.edu

---

## 📄 License

This project is licensed under the **MIT License** — see [`LICENSE`](LICENSE) for details.

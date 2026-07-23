# 📓 Notebooks

This folder contains all training and analysis notebooks for the AgriFusionNet project.

## Structure

| Notebook / Folder | Description |
|---|---|
| `meta-data-analysis.ipynb` | Exploratory data analysis on the Paddy Doctor agronomic metadata (variety distribution, age statistics, class balance) |
| `densenet/` | **Best model** — DenseNet201 + metadata fusion training, evaluation, Grad-CAM & SHAP explainability |
| `DenseNet_Attention/` | DenseNet201 + metadata + SE / CBAM attention ablation study |
| `mobilenet/` | MobileNetV2 + metadata baseline |
| `MobileNet_Attention/` | MobileNetV2 + metadata + attention variants |
| `inception/` | InceptionV3 + metadata baseline |
| `convnext/` | ConvNeXt + metadata baseline |
| `nasnet/` | NASNet Mobile + metadata baseline |
| `resnet/` | ResNet50 + metadata baseline |
| `VIT/` | Vision Transformer (ViT) + metadata baseline |
| `xception/` | Xception + metadata baseline |

## How to Run

1. Install dependencies from the project root:
   ```bash
   pip install -r ../requirements.txt
   pip install jupyter
   ```
2. Launch Jupyter:
   ```bash
   jupyter notebook
   ```
3. Open any notebook and run all cells (`Kernel → Restart & Run All`).

> **Note:** Notebooks expect the Paddy Doctor dataset mounted at `Small-80/` relative to the project root. Update `DATA_PATH` at the top of each notebook if your dataset path differs.

## Outputs

Each model folder contains:
- `*_accuracy.png` — Training vs. validation accuracy curve
- `*_loss.png` — Training vs. validation loss curve
- `*_confusion_matrix.png` — Class-wise confusion matrix on the test set

The `densenet/` folder additionally contains:
- `gradcam_results/` — Grad-CAM overlays for 5 sample images
- `image_analysis_results/` — Detailed per-image prediction breakdowns
- `shap_results/` — SHAP feature importance analysis for metadata features

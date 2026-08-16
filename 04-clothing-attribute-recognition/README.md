# Clothing Attribute Recognition

## Overview

This notebook implements a clothing attribute recognition pipeline using **YOLOv8** for CCTV surveillance footage. The project applies a **domain adaptation** technique that converts high-resolution clothing images into realistic CCTV-style degraded images (simulating low resolution, motion blur, sensor noise, JPEG compression, and poor lighting), then trains a YOLOv8 model to recognize clothing attributes on the degraded data.

The project is part of a broader **Chain Snatching Detection** system using ML, where person attribute analysis serves as a foundational component.

## Objectives

1. **Build a CCTV degradation pipeline** that simulates realistic surveillance camera conditions (low resolution, blur, noise, compression, lighting variations) at three severity levels: light, medium, and heavy.
2. **Convert high-resolution images to CCTV-style** by applying random combinations of degradations per image (3 augmented versions per original image).
3. **Prepare a YOLO-format dataset** with train/validation/test splits (70%/20%/10%).
4. **Train a YOLOv8 model** on 20 clothing attribute classes.
5. **Evaluate** the trained model using mAP, precision, and recall metrics.
6. **Run inference** on CCTV-style frames for attribute prediction.
7. **Export** the model to deployment formats (ONNX, TorchScript).

## Features / Attributes

The model predicts **20 clothing attribute classes** organized into four categories:

| Category | Attributes | Class IDs |
|---|---|---|
| **Clothing Type** | shirt, pants, jacket, coat, dress, skirt | 0–5 |
| **Color** | red, blue, black, white, green, yellow, brown | 6–12 |
| **Pattern** | solid, striped, checked, printed | 13–16 |
| **Demographic** | male, female, child | 17–19 |

Each detected region is classified into one of these 20 attribute categories.

## Datasets

- **Dataset Name**: `clothing-attributes-dataset` (mahdiehhajian)
- **Source**: Kaggle
- **Usage**: Used as the source of high-resolution clothing images. The same dataset path is also referenced for CCTV frames.
- **How it was used**: Images are loaded, explored, and then passed through the CCTV degradation pipeline to generate synthetic surveillance-style training data.

> **Note**: Datasets are NOT included in this GitHub repository. The original notebook was developed on Kaggle and references Kaggle input paths (`/kaggle/input/...`). See [How to Run](#how-to-run) for details on downloading datasets.

## Methodology

The workflow follows these stages:

```
Dataset (Kaggle)
  → Dataset Exploration (image count, folder structure, samples)
  → CCTV Degradation Pipeline (3 levels × 3 augmentations per image = 3× expansion)
  → YOLO Format Preparation (train/val/test split: 70%/20%/10%)
  → Model Configuration (YOLOv8n pretrained, 20 classes, SGD optimizer)
  → Training (50 epochs, image size 640, batch size 16, AMP, early stopping)
  → Evaluation (mAP50, mAP50-95, precision, recall, loss/metric plots)
  → Inference (per-image attribute prediction on CCTV frames)
  → Export (ONNX, TorchScript)
```

### CCTV Degradation

The `CCTVDegradation` class applies realistic degradations at three levels:

| Level | Downscale | Blur Kernel | Noise Variance | JPEG Quality | Brightness | Contrast | Apply Probability |
|---|---|---|---|---|---|---|---|
| Light | 0.7–0.9× | 3–5 | 2–8 | 70–90 | 0.9–1.1 | 0.9–1.1 | 0.5 |
| Medium | 0.5–0.75× | 5–9 | 8–20 | 50–75 | 0.7–1.2 | 0.8–1.3 | 0.7 |
| Heavy | 0.3–0.5× | 9–15 | 20–40 | 30–55 | 0.5–1.3 | 0.6–1.4 | 0.85 |

Six degradation operations are applied in random combinations:
1. **Downscale + upscale** — simulates low-resolution camera sensors
2. **Motion blur** — simulates camera shake and moving subjects
3. **Gaussian blur** — simulates out-of-focus or low-quality lenses
4. **ISO noise** — simulates sensor noise in low-light conditions
5. **JPEG compression** — simulates compression artifacts
6. **Brightness/contrast adjustment** — simulates poor or variable lighting

### Data Split

- **Train**: 70% of images
- **Validation**: 20% of images
- **Test**: 10% of images
- Images are shuffled using a fixed random seed (42)

## Model Architecture

The notebook uses **YOLOv8n (nano)** — the smallest YOLOv8 variant — loaded from the pretrained checkpoint `yolov8n.pt`.

- **Architecture**: YOLOv8n (Ultralytics)
- **Input image size**: 640 × 640
- **Number of classes**: 20 (as defined above)
- **Pretrained**: Yes (`yolov8n.pt`)

> **Note**: The notebook mentions that larger variants (`yolov8s.pt`, `yolov8m.pt`) could be used for better accuracy at the cost of speed, but only `yolov8n.pt` is configured as the active model.

The notebook header mentions "Real-time Inference" as a goal. However, the implemented `ClothingAttributePredictor` class performs **per-image inference** only — it processes individual images rather than real-time video streams. Real-time video stream processing is not implemented in this notebook.

## Technologies Used

- **Python** — main language
- **PyTorch** — deep learning framework
- **Torchvision** — PyTorch vision utilities
- **Ultralytics YOLO** — YOLOv8 object detection and classification
- **OpenCV** (`cv2`) — image processing and degradation pipeline
- **NumPy** — numerical operations
- **Pandas** — data handling and results CSV parsing
- **Matplotlib** — visualization and plotting
- **Seaborn** — statistical visualization (imported)
- **tqdm** — progress bars
- **PyYAML** — YAML configuration for YOLO data paths

## Training

| Parameter | Value |
|---|---|
| Model | YOLOv8n (`yolov8n.pt`) |
| Image size | 640 × 640 |
| Batch size | 16 |
| Epochs | 50 |
| Optimizer | SGD |
| Initial learning rate | 0.01 |
| Loss function | YOLO built-in composite loss (box loss + classification loss + distribution focal loss) |
| Learning rate scheduler | Not explicitly specified (YOLO uses its default schedule) |
| Data augmentation | CCTV degradation pipeline (3 levels, 3 augmentations per image) |
| Early stopping patience | 10 epochs |
| Mixed precision (AMP) | Enabled |
| GPU / CUDA | Used if available (`device=0` when CUDA is detected, otherwise CPU) |
| Random seed | 42 (for `random`, `numpy`, `torch`) |

> The notebook header mentions a learning rate scheduler column (`lr/SGD`) in the results CSV, indicating YOLO's built-in learning rate schedule is used. No custom scheduler is configured in the notebook.

## Evaluation

The notebook evaluates the trained model using YOLO's built-in validation metrics:

- **mAP@50** — mean Average Precision at IoU threshold 0.5
- **mAP@50-95** — mean Average Precision averaged over IoU thresholds 0.5 to 0.95
- **Precision** — mean precision across classes
- **Recall** — mean recall across classes

Training progress is visualized by plotting:
- **Box loss**, **classification loss**, and **DFL loss** over epochs
- **Precision**, **Recall**, **mAP50**, and **mAP50-95** over epochs
- **Learning rate** schedule over epochs

> **Note**: No specific numerical results are hardcoded in the notebook — all metrics are computed at runtime from the actual trained model.

## Model Output / Checkpoints

When training is executed, the following artifacts are produced in `/kaggle/working/clothing_attribute_model/`:

| Artifact | Description |
|---|---|
| `clothing_attributes_v1/weights/best.pt` | Best model checkpoint (lowest validation loss) in YOLO native format |
| `clothing_attributes_v1/weights/last.pt` | Final model checkpoint after all epochs in YOLO native format |
| `clothing_attributes_v1/results.csv` | Per-epoch training metrics (losses, mAP, precision, recall, LR) |
| `clothing_attribute_model/training_results.png` | Plot of training losses, metrics, and learning rate |
| `clothing_attribute_model/prediction_*.png` | Sample inference visualizations on test images |
| `clothing_attribute_model/batch_predictions/predictions.json` | Batch inference results in JSON format |
| `clothing_attribute_model/batch_predictions/pred_*.png` | Batch inference visualization outputs |

Additional exports (when the export cell is run):
| Format | File |
|---|---|
| ONNX | `best.onnx` |
| TorchScript | `best.torchscript` |

> `best.pt` and `last.pt` are YOLO-format checkpoint files (not `.pth`). The `best.pt` file contains the model weights and architecture state at the epoch with the best validation performance.
>
> **No checkpoint `.pth` files are generated.** Model checkpoints are saved as `.pt` (YOLO native format) and optionally exported to `.onnx` and `.torchscript`.

## Project Structure

```
04-clothing-attribute-recognition/
├── clothing_attribute_recognition.ipynb
├── README.md
└── requirements.txt
```

## How to Run

This notebook was originally developed in **Kaggle**. It contains Kaggle-specific paths that must be adapted for local execution.

### Prerequisites

1. Install the required packages:
   ```bash
   pip install -r requirements.txt
   ```

2. Download the required dataset:
   - The notebook expects the Kaggle dataset `clothing-attributes-dataset` by `mahdiehhajian`.
   - On Kaggle, this dataset is available at: `/kaggle/input/datasets/mahdiehhajian/clothing-attributes-dataset`
   - To run locally, you must download the dataset from Kaggle (using the Kaggle API or the Kaggle website) and update the path:
     ```python
     CLOTHING_DATASET = "/path/to/your/local/clothing-attributes-dataset"
     ```

3. A CUDA-compatible GPU is recommended for training (the notebook checks for CUDA availability and falls back to CPU if unavailable, but training on CPU will be significantly slower).

### Execution

Open and run `clothing_attribute_recognition.ipynb` from top to bottom. Training is conditional on the dataset being present — if the dataset path does not exist, data preparation and training cells will print a warning and skip execution.

> **Important**: The notebook uses `/kaggle/working` as the output directory. When running locally, update `WORKING_DIR` to a writable local path:
> ```python
> WORKING_DIR = "/path/to/your/writable/directory"
> ```

## Reproducibility

To reproduce the results, you need:

- **Python**: 3.8+
- **Packages**: Listed in `requirements.txt`
- **Dataset**: `clothing-attributes-dataset` from Kaggle (must be downloaded separately)
- **GPU**: Recommended (CUDA-compatible NVIDIA GPU for reasonable training time)
- **Environment**: The notebook can be run in Kaggle Notebooks (recommended for GPU access) or locally with appropriate setup
- **Random seed**: 42 is set for `random`, `numpy`, and `torch` to ensure reproducible data splitting and degradation

## Limitations

1. **Kaggle dependency**: The notebook uses Kaggle-specific paths (`/kaggle/input/...`, `/kaggle/working`). These must be manually updated for local execution.
2. **Dataset not included**: The `clothing-attributes-dataset` is not provided in this repository and must be downloaded separately from Kaggle.
3. **Model weights not included**: Trained `.pt` checkpoint files are not included in this GitHub repository. Training must be run to generate model weights.
4. **Training time**: Training for 50 epochs on 20 classes requires a GPU and will take considerable time on CPU.
5. **Single-image inference**: Despite the notebook header claiming "Real-time Inference," the implemented inference processes individual images only. No real-time video stream processing is implemented.
6. **Single-label per detection**: Each detected region is assigned one attribute class. The model does not simultaneously predict multiple attributes (type + color + pattern) for the same detection, as would be expected in true multi-label attribute recognition.
7. **Attribute annotations**: The notebook defines attribute class labels but does not include explicit attribute annotation loading logic — it assumes the dataset directory contains images that are used with synthetic labels derived from filenames or folder structure. The exact label mapping mechanism depends on the dataset structure and is not explicitly documented in the notebook.

## Future Improvements

The following are proposed future improvements (not implemented in the current notebook):

1. **True multi-label attribute recognition**: Extend the model to predict multiple attributes (type, color, pattern, demographic) simultaneously for each detected person.
2. **Real-time video stream processing**: Implement video stream inference (e.g., from RTSP/CCTV feeds) using the exported ONNX or TorchScript model with a video processing pipeline.
3. **Person detection integration**: Combine with a dedicated person detector (e.g., YOLO person class) to first detect people, then apply attribute recognition to the cropped person regions.
4. **Temporal action recognition**: Add LSTM or temporal convolution layers for detecting snatching motion patterns in video sequences.
5. **Object tracking**: Integrate DeepSORT or ByteTrack for multi-person tracking across frames.
6. **Alert system**: Build a real-time alert mechanism when suspicious actions (e.g., snatching) are detected.
7. **Edge deployment**: Deploy the exported ONNX model on edge devices (e.g., NVIDIA Jetson, Raspberry Pi) for on-camera inference.
8. **Higher-capacity models**: Experiment with YOLOv8s or YOLOv8m for improved accuracy if latency permits.

## Disclaimer

This repository contains work completed during an **AI/ML internship** as part of a Chain Snatching Detection project. The datasets and trained model weights (checkpoint `.pt` files) are **not** included in this repository — they must be obtained separately. This work was originally developed on the Kaggle platform and retains Kaggle-specific configuration paths.

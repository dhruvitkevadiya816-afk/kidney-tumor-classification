# Multi-Model Kidney Disease Classification Using Deep Learning

An academic research project comparing four Convolutional Neural Network architectures (**VGG16**, **ResNet50**, **DenseNet121**, and **EfficientNetB0**) on axial CT scans of the kidney.

---

## 1. Project Overview

This research study evaluates four transfer learning architectures under controlled, identical experimental conditions to classify kidney CT slices into four categories:
1. **Normal** (`label: 0`)
2. **Cyst** (`label: 1`)
3. **Tumor** (`label: 2`)
4. **Stone** (`label: 3`)

### Dataset Characteristics
- **Original Dataset Images:** 12,446
- **After Exact Duplicate Removal (Cryptographic Hash):** 11,929 unique CT slices
- **Corrupted Images:** 0
- **Class Breakdown:**
  - `Normal`: 5,002 images (41.9%)
  - `Cyst`: 3,284 images (27.5%)
  - `Tumor`: 2,283 images (19.1%)
  - `Stone`: 1,360 images (11.4%)

### Verified Partition Splits (Manifest: `data/splits/dataset_manifest.csv`)
| Partition | Number of Slices | Proportion | Fixed Random Seed |
|---|---:|---:|:---:|
| **Training** | 8,349 | ~70% | 42 |
| **Validation** | 1,790 | ~15% | 42 |
| **Testing** | 1,790 | ~15% | 42 |
| **Total** | **11,929** | **100%** | |

> [!IMPORTANT]
> The manifest file (`data/splits/dataset_manifest.csv`) is strictly read-only. It is never regenerated or overwritten. All four architectures evaluate on the exact same test records.

---

## 2. Academic Research Methodology & Limitation Disclosure

In keeping with academic research methodology:
> **Methodological Disclosure:** The public CT Kidney Dataset provides de-identified axial slices without patient-level metadata (such as PatientID, SeriesUID, or StudyDate). Consequently, data partitioning was conducted at the image slice level rather than the patient level. Cryptographic hash deduplication (`image_hash`) eliminated all duplicate images, though potential correlation between adjacent slices of the same anatomical volume cannot be ruled out. All four models are benchmarked on the exact same manifest records to ensure fair comparison.

---

## 3. Project Directory Architecture

```text
kidney-multi-model-classification/
├── config/
│   └── config.yaml               # Master research configuration
├── data/
│   ├── raw/                      # Raw CT images (or Google Drive mount)
│   └── splits/
│       └── dataset_manifest.csv  # Verified split manifest
├── src/
│   ├── data/
│   │   ├── dataset_loader.py     # Reusable tf.data pipeline (AUTOTUNE, batch=16)
│   │   ├── preprocessing.py      # Architecture-specific preprocessors
│   │   ├── augmentation.py       # Medically sound CT augmentation (Train set only)
│   │   └── validation.py         # Manifest verification & research disclosures
│   ├── models/
│   │   ├── vgg16.py              # VGG16 model & Stage 2 fine-tuning
│   │   ├── resnet50.py           # ResNet50 model & Stage 2 fine-tuning
│   │   ├── densenet121.py        # DenseNet121 model & Stage 2 fine-tuning
│   │   ├── efficientnetb0.py     # EfficientNetB0 model & Stage 2 fine-tuning
│   │   └── model_factory.py      # Factory & stage transition manager
│   ├── training/
│   │   ├── callbacks.py          # EarlyStopping, Checkpoint, ReduceLROnPlateau
│   │   ├── trainer.py            # Two-stage training orchestrator & GPU cleanup
│   │   ├── train_model.py        # CLI for single model training
│   │   └── train_all.py          # Sequential training for all 4 models
│   ├── evaluation/
│   │   ├── metrics.py            # Macro/Weighted F1, Recall, Precision, OvR ROC-AUC
│   │   ├── visualizations.py     # 300 DPI Confusion Matrices & ROC Curves
│   │   ├── evaluate_model.py     # Single checkpoint evaluation engine
│   │   └── compare_models.py     # Cross-model benchmark & champion selection
│   ├── inference/
│   │   └── predictor.py          # Production prediction engine
│   ├── tracking/
│   │   └── mlflow_tracker.py     # Optional MLflow tracking
│   └── utils/
│       ├── paths.py              # Dynamic path resolver (Windows <-> Colab Drive)
│       ├── logger.py             # Thread-safe console & file logging
│       └── reproducibility.py    # Seed initialization (seed=42)
├── api/
│   ├── main.py                   # FastAPI application with CORS
│   └── schemas.py                # Pydantic request/response schemas
├── frontend/                     # Full Next.js + Tailwind CSS Dashboard
│   ├── src/app/
│   │   ├── page.tsx              # Executive Overview Dashboard
│   │   ├── predict/page.tsx      # Interactive CT Image Inference
│   │   ├── comparison/page.tsx   # Side-by-Side Model Benchmark Table
│   │   ├── metrics/page.tsx      # Confusion Matrices & Medical Metrics
│   │   └── about/page.tsx        # Methodology & Research Limitations
│   ├── package.json
│   └── tailwind.config.js
├── notebooks/
│   ├── 01_dataset_validation.ipynb  # Manifest verification & preprocessing inspection
│   ├── 02_model_training.ipynb      # Google Colab GPU training workbook
│   └── 03_model_comparison.ipynb    # Benchmark visualization & champion analysis
├── tests/                           # Complete automated pytest test suite
├── models/checkpoints/              # Trained weights (.keras / .h5)
├── results/
│   ├── figures/                  # Publication plots (Confusion matrices, ROC curves)
│   └── metrics/                  # Benchmark CSVs & champion JSON reports
├── logs/                         # Execution logs
├── requirements.txt
├── package.json                  # Root npm runner delegating to frontend
├── .env.example
├── .gitignore
└── README.md
```

---

## 4. Architecture-Specific Preprocessing

Pretrained ImageNet backbones require strict, distinct input transformations:

| Architecture | Mode | Pixel Range | Channel Order | Normalization Details |
|---|---|---|---|---|
| **VGG16** | Caffe | `[-128, 128]` | BGR | RGB $\rightarrow$ BGR, subtracts ImageNet mean `[103.939, 116.779, 123.680]` |
| **ResNet50** | Caffe | `[-128, 128]` | BGR | RGB $\rightarrow$ BGR, subtracts ImageNet mean |
| **DenseNet121** | Torch | `[-2.1, 2.6]` | RGB | Scales to `[0, 1]`, standardizes with mean `[0.485, 0.456, 0.406]` & std `[0.229, 0.224, 0.225]` |
| **EfficientNetB0**| Pass-through | `[0, 255]` | RGB | Raw float32; Keras includes internal `Rescaling(1./255)` in model graph |

> [!WARNING]
> Never apply generic `/ 255` normalization before `EfficientNetB0`. Doing so causes **double normalization** ($x / 65025.0$), crushing the gradient signal and destroying training accuracy.

---

## 5. Development vs Training Environments

### A. Local Development (Windows 11)
Used for authoring code, running unit tests, developing the FastAPI backend, and running the Next.js frontend.
```powershell
# 1. Install Python requirements
pip install -r requirements.txt

# 2. Run unit tests
python -m pytest tests/ -v
```

### B. GPU Training (Google Colab with Tesla T4)
Training requires an NVIDIA GPU (Tesla T4 with 15GB VRAM). Run training in Google Colab with Google Drive mounted:

1. Open `notebooks/02_model_training.ipynb` in Google Colab.
2. Set runtime type to **T4 GPU**.
3. Mount Google Drive:
   ```python
   from google.colab import drive
   drive.mount('/content/drive')
   ```
4. Verify manifest and start training:
   ```bash
   # Train all four models sequentially
   python -m src.training.train_all
   ```
   Checkpoints are automatically saved to:
   `/content/drive/MyDrive/Kidney_Multi_Model_Project/models/checkpoints/`

---

## 6. How to Run the Full Stack Application

### 1. Start the FastAPI Backend
In your terminal, launch the Uvicorn server:
```powershell
uvicorn api.main:app --reload --host 127.0.0.1 --port 8000
```
- Interactive API Docs: `http://127.0.0.1:8000/docs`
- Health check: `http://127.0.0.1:8000/health`

### 2. Start the Next.js Frontend
In a second terminal, start the Next.js development server:
```powershell
npm run dev
```
Open **`http://localhost:3000`** in your browser to access:
- **Dashboard:** Dataset breakdown & model status
- **Live Predictor:** Drag-and-drop CT image inference
- **Model Comparison:** Benchmark comparison table & charts
- **Evaluation & Metrics:** Confusion matrix and clinical metric guide
- **Methodology:** Transfer learning protocol and academic disclosures

---

## 7. Model Evaluation & Benchmark Comparison

To evaluate trained checkpoints and select the champion architecture:
```powershell
python -m src.evaluation.compare_models
```
This script:
1. Evaluates all models on the **Validation Set** to select the Champion based on **Validation Macro F1**.
2. Evaluates models on the untouched **Test Set**.
3. Exports:
   - `results/metrics/model_comparison_table.csv`
   - `results/metrics/champion_model.json`
   - `results/figures/model_comparison_bar.png`

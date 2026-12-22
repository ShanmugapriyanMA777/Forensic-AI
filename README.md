# AIML-FIS — AI Image Manipulation Localization & Forensic Intelligence System

A full-stack, research-grade digital image forensics platform combining **hybrid PyTorch deep learning** (CNN + differentiable SRM/Bayar/FFT Forensic Signal Stem + Transformer Context Encoder + Attention-Gated FPN Decoder), **spatial & frequency-domain signal forensics**, **Explainable AI (Grad-CAM++ & Attention)**, **interactive pixel-level localization UI**, **ReportLab PDF forensic reporting**, and **FastAPI / Docker / CI deployment**.

> **Disclaimer:** Model outputs are probabilistic forensic indicators, **not definitive proof** of authenticity or tampering.

## Highlights
- **7 Real PyTorch Architectures:** `unet`, `unetpp`, `attention_unet`, `deeplabv3plus`, `fpn`, `transformer_seg` (Swin/ViT), and **`aimlfis_hybrid`** (dual-stream CNN + SRM/Bayar/FFT + Transformer Multi-Task network) supporting `resnet18/34/50`, `efficientnet_b0/b4`, `convnext_nano/tiny/small`, `swin_tiny/small`, and `vit_tiny/small`.
- **Dedicated Forensic Signal Module (`ml/forensics/features.py`):** Multi-quality ELA, double-JPEG DCT AC comb score, SRM 5-kernel noise residuals, Bayar constrained prediction-error conv, local noise inconsistency, 8×8 DCT high-frequency ratio, 2D FFT spectral log-magnitude & radial anomaly, Bayer CFA demosaicing residual, edge/texture discontinuity, and Lab lighting/chrominance inconsistency.
- **Verified Real Dataset Pipeline (`ml/datasets/`):** `1,158` deduplicated real image+mask pairs across **13 public benchmarks** (`CASIA_V1`, `CASIA_V2`, `Columbia_Gray`, `Coverage`, `IMD2020`, `IMD2020_RealLife`, `COCO_Inpaint`, `OpenSDID SD1.5/SDXL`, `TGIF2_flux1dev`, `CocoGlide`, `HiFi_IFDL`, `NIST16`) with zero `sha256` / `dhash` / `source_group` leakage across splits.
- **Multi-Task & Combined Loss:** Pixel localization mask + auxiliary boundary band + 3-way calibrated authenticity (`authentic` / `manipulated` / `uncertain` with energy OOD flag) + 9-class manipulation taxonomy with `unknown_other` abstention.
- **Explainable AI (clearly distinct from masks):** Grad-CAM, Grad-CAM++, Transformer attention rollout, and pixel confidence maps.
- **Production FastAPI Backend + 10-Page React Dashboard:** Dark `Public Sans` Data-Terminal UI featuring live client-side threshold re-computation on lossless raw probability maps, `(x, y, P, confidence)` pixel inspection on hover, draggable split-curtain comparison, zoom/pan, suspicious-region highlighting, PDF report export, batch processing, JWT auth, and admin checkpoint switching.
- **MLOps:** `unet.onnx` exported & verified against PyTorch (`max_abs_diff = 1.43e-6`); note `aimlfis_hybrid` uses `aten::fft_fft2` (unsupported in ONNX opset 17), so PyTorch runtime serves the full hybrid model. Docker Compose (PostgreSQL + Backend + Nginx Frontend), Hugging Face Spaces Dockerfile, and GitHub Actions CI included.

## Verified Experimental Snapshot (CPU Benchmark, 3 epochs, `160` train / `112` test / `170` cross-test)

| Model | Backbone | Params | Test Dice | Forged Dice | Test IoU | Boundary F1 | Pixel AUROC | Image AUROC | Cross-DS Dice |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| U-Net Baseline | `resnet18` | 13.52M | 0.3654 | 0.1928 | 0.3506 | 0.2755 | 0.6677 | 0.5609 | 0.0258 |
| Attention U-Net | `resnet18` | 13.64M | 0.3600 | **0.1988** | 0.3417 | 0.2637 | 0.6886 | 0.6129 | **0.0494** |
| DeepLabV3+ (ASPP) | `resnet18` | 14.57M | **0.4890** | 0.1607 | **0.4792** | 0.4119 | 0.6451 | 0.6090 | 0.0026 |
| Transformer-Seg | `swin_tiny` | 28.37M | 0.4399 | 0.1682 | 0.4318 | 0.3669 | **0.7200** | 0.6328 | 0.0000 |
| **AIML-FIS Hybrid** | `resnet18` | 17.79M | 0.4761 | 0.1243 | 0.4607 | **0.4137** | 0.6132 | **0.6849** | 0.0005 |

Full tables, ablations, per-category metrics, robustness curves, and qualitative/failure-case notes: [docs/RESEARCH_REPORT.md](docs/RESEARCH_REPORT.md).

## Quickstart (Local)

```powershell
# 1. Install Python dependencies
pip install -r requirements.txt

# 2. Install Frontend dependencies
cd frontend
npm install
cd ..

# 3. Launch Backend (port 8000) & Frontend (port 5173)
.\start.ps1
# Or manually with custom ports:
#   $env:PYTHONPATH="."; python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 18090
#   cd frontend; $env:VITE_PORT="15190"; $env:VITE_API_TARGET="http://127.0.0.1:18090"; npm run dev
```

Default seeded local dev accounts (change secrets in production via `.env`):
- Analyst: `analyst@aiml-fis.local` / `aimlfis-analyst-2026`
- Admin: `admin@aiml-fis.local` / `aimlfis-admin-2026`

## CLI, Training, Evaluation & Tests
```bash
# Run full automated test suite (ML + live FastAPI inference + PDF report)
PYTHONPATH=. pytest tests/ -v

# Single-image CLI inference
PYTHONPATH=. python -m ml.inference.infer_cli path/to/image.jpg --checkpoint checkpoints/aimlfis_hybrid_best.pt

# Build processed leak-free dataset from downloaded parquet shards
PYTHONPATH=. python -m ml.datasets.download_datasets --raw-dir data/raw/data --out-dir data/processed

# Train / resume 5-model benchmark + 3 ablations + qualitative/failure panels
PYTHONPATH=. python -m ml.training.experiments --manifest data/processed/manifest.csv --data-root data/processed --epochs 3 --img-size 224

# Run GPU research profile (EfficientNet-B4 / ConvNeXt / ResNet50)
PYTHONPATH=. python -m ml.training.train --arch aimlfis_hybrid --backbone efficientnet_b4 --img-size 384 --epochs 40 --batch-size 16

# Robustness evaluation (14 realistic degradations) & loss weight tuning
PYTHONPATH=. python -m ml.training.robustness --checkpoint checkpoints/aimlfis_hybrid_best.pt
PYTHONPATH=. python -m ml.training.tune_loss_weights

# Export ONNX (CNN/UNet architectures) & verify numerical parity
PYTHONPATH=. python -m ml.inference.export_onnx --checkpoint checkpoints/unet_best.pt --out checkpoints/unet.onnx
```

## Documentation
- [docs/API.md](docs/API.md) — Complete REST API specification
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — Dual-stream CNN + Forensic + Transformer architecture & loss
- [docs/RESEARCH_REPORT.md](docs/RESEARCH_REPORT.md) — Full measured benchmark, ablation, cross-dataset & robustness report
- [ml/datasets/DATASET_DOCUMENTATION.md](ml/datasets/DATASET_DOCUMENTATION.md) — Verified dataset sources, licenses & limitations
- [deploy/HF_SPACES_README.md](deploy/HF_SPACES_README.md) — Hugging Face Spaces deployment guide

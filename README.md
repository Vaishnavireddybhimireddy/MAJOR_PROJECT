# Wheat Disease Classification & Segmentation

Research-quality deep learning system and interactive full-stack pipeline explorer for 9-class wheat leaf disease classification and diseased-region segmentation.

## Environment & Hardware Profile

- **Active Runtime Environment:** WSL2 **Ubuntu 26.04.1 LTS (Resolute)** stored on `D:\WSL\Ubuntu` (`/mnt/d/MAJOR_PROJECT`)
  - **Host OS:** Windows 11 Pro (`10.0.26300`, 64-bit)
  - **CPU:** 13th Gen Intel Core i7-13800H (14 cores, 20 logical processors)
  - **RAM:** 15.69 GB host RAM (~7.6 GiB allocated to WSL2 VM + 2.0 GiB swap)
  - **GPU:** NVIDIA RTX A500 Laptop GPU (4,096 MiB VRAM, Driver `573.44`, CUDA `12.8`)
  - **Storage:** `D:\` workspace drive (263+ GB free)
- **Portability & Resource Constraints:** Codebase supports CUDA acceleration on the RTX A500 (4 GB VRAM, small configurable batches and optional AMP) while maintaining full CPU-only compatibility (`device="auto"` / `"cpu"`), configurable DataLoader workers, checkpoint resume, and a lightweight smoke-test mode.
- **Virtual Environment:** `/home/dell/.venvs/wheat` (Python `3.14.4`, `torch==2.11.0+cu128`, `torchvision==0.26.0+cu128`)
- **Raw Dataset:** `/mnt/d/MAJOR_PROJECT/Datasets` (`d:\MAJOR_PROJECT\Datasets`, kept read-only and unmodified)

## Project Progress Checklist

- [x] **Step 0:** Inspect workspace, disk space, OS/hardware, and verify dataset availability
- [x] **Step 1:** Set up WSL2 Ubuntu 26.04.1, create `/home/dell/.venvs/wheat`, install CUDA 12.8 PyTorch + ML/backend dependencies, and verify GPU execution
- [x] **Step 2:** Implement `src/config.py`, reproducibility/hardware utilities, and experiment storage
- [x] **Step 3:** Implement dataset inspection (`src/data/inspect.py`) and generate summary report
- [x] **Step 4:** Implement exact & perceptual duplicate detection (`src/data/duplicate_detection.py`)
- [x] **Step 5:** Implement group-aware stratified dataset splitting (`src/data/split_dataset.py`)
- [x] **Step 6:** Implement 14-stage image preprocessing (`src/data/preprocessing.py`) and tests
- [x] **Step 7:** Implement FastAPI backend core + preprocessing/inspection endpoints + frontend Pipeline Explorer
- [x] **Step 8:** Integrate duplicate analysis, splitting, and augmentation visualizers
- [x] **Step 9:** Conduct segmentation mask-generation research (`20` images/class) & Segmentation Lab
- [x] **Step 10:** Implement and validate model components individually (`EfficientNet-B0`, `CBAM`, `Enhanced U-Net`, `MultiTask`) + Feature Map Inspector
- [x] **Step 11:** Implement losses, metrics, checkpointing, and run smoke-test + training benchmark
- [x] **Step 12:** Integrate Training Dashboard, Evaluation, Grad-CAM Explainability, and Prediction Studio
- [x] **Step 13:** End-to-end testing and research documentation

## Verified Experimental & Dataset Summary

- **Dataset Audit (`src/data/inspect.py`):** `9,690` valid images across `9` wheat classes (`0` corrupted files, `808` non-default EXIF rotations, `RGB`/`RGBA`/`P`/`CMYK`).
- **Deduplication (`src/data/duplicate_detection.py`):** `1,500` exact same-class duplicates removed, `104` cross-class exact conflict groups (`288` images) + `29` cross-class near-duplicate images held for review, `7,873` cleaned images across `7,082` connected-component groups.
- **Stratified Group Split (`src/data/split_dataset.py`):** `5,511` train (`70.00%`) / `787` val (`10.00%`) / `1,575` test (`20.01%`) with zero `image_id`/`rel_path`/`sha256`/`group_id` overlaps.
- **5-Epoch GPU Run (`multitask_unet`, RTX A500 CUDA AMP, `batch_size=16`):**
  - Validation (`787` images): **Accuracy `92.63%`**, **Macro F1 `0.9144`**, **Weighted F1 `0.9272`**
  - Holdout Test (`1,575` images): **Accuracy `92.32%`**, **Macro F1 `0.9082`**, **Weighted F1 `0.9254`**
  - Segmentation: `segmentation_supervised=false` until masks are manually verified in the Segmentation Lab (`0/180` verified).

## Running the Research Workbench (WSL2 Ubuntu)

### 1. Run Tests
```bash
/home/dell/.venvs/wheat/bin/pytest -v /mnt/d/MAJOR_PROJECT/tests
```

### 2. Start Backend API (`http://127.0.0.1:8000`)
```bash
cd /mnt/d/MAJOR_PROJECT
/home/dell/.venvs/wheat/bin/uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

### 3. Start Frontend UI (`http://localhost:5173`)
```bash
cd /mnt/d/MAJOR_PROJECT/frontend
PATH="/home/dell/.local/node/bin:$PATH" npm run dev
```

### 4. CLI Training & Evaluation
```bash
cd /mnt/d/MAJOR_PROJECT
/home/dell/.venvs/wheat/bin/python -m src.training.train --arch multitask_unet --epochs 5 --batch-size 16 --device cuda
/home/dell/.venvs/wheat/bin/python -m src.evaluation.evaluate --checkpoint checkpoints/<run_id>/best_checkpoint.pt --split val --device cuda
```

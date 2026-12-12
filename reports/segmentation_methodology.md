# Segmentation Mask Generation Research & Weak-Supervision Methodology

## Empirical Summary on Representative Train Subset

- **Sampled Images:** 180 (~20 per class across 9 classes; test split untouched)
- **Verified Ground-Truth Masks:** 0
- **Unverified Candidate Masks:** 180
- **Unverified Healthy Mean Foreground % (HSV/LAB):** 22.94% (demonstrates why unverified heuristics must NOT be treated as ground truth — healthy leaves can trigger false positives from soil/shadows/specular highlights)
- **Unverified Diseased Mean Foreground % (HSV/LAB):** 35.88%

## Algorithm Comparison

| Algorithm | Mean Latency (ms) | Mean Foreground % | Characteristics |
| --- | ---: | ---: | --- |
| `hsv_lab_color_texture` | 1.98 | 34.45% | Fast color/texture lesion detector; sensitive to brownish backgrounds or dry healthy tips without leaf isolation. |
| `otsu_morphology` | 1.15 | 29.05% | Adaptive excess-red/LAB-a thresholding; struggles when image contrast is low or healthy leaf occupies entire frame. |
| `grabcut` | 123.89 | 61.76% | Refines boundary coherence around HSV/LAB priors, ~5-10x slower; inherits prior bias if background resembles lesion hues. |

## SAM / SAM2 Feasibility & Limitations

- **Feasibility on Hardware:** With 4 GB VRAM (RTX A500), SAM-ViT-B / SAM2-tiny can run inference on single images when prompted with interactive points/boxes, but unprompted automatic mask generation segments entire leaves, stalks, and soil patches rather than specifically diseased lesions.
- **Strict Training Supervision Policy:**
  1. Generated heuristic masks are stored strictly as `unverified_generated` (`mask_verified=False`).
  2. Missing segmentation masks are NEVER treated as empty masks (`has_mask=False`).
  3. Classification loss runs on all images; segmentation loss is masked strictly to samples with `mask_verified=True`.
  4. Healthy images receive empty all-zero masks ONLY when explicitly verified/adopted via the Segmentation Lab.

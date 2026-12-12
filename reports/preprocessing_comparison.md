# Preprocessing Comparison & Caching Analysis

## Method Comparison

| Aspect | Naive Direct Squash (256x256) | Aspect-Preserving LANCZOS + ImageNet-Mean Pad (Selected) |
| --- | --- | --- |
| EXIF Orientation | Ignored unless explicit | Corrected first via `ImageOps.exif_transpose` (fixes 808 rotated images) |
| Color Modes | Must convert RGBA/P/CMYK | Explicitly converted to 3-channel `RGB` |
| Aspect Distortion | Up to 2.39x stretching on sampled images | **1.00x** (zero geometric distortion) |
| Padding Fill | N/A | ImageNet mean RGB `(124, 116, 104)` minimizes border activation spikes after normalization |
| Output Shape / Dtype | `(3, 256, 256)` `float32` | `(3, 256, 256)` `float32` |

## On-the-Fly Raw Decode vs 256x256 Lossless PNG Cache Benchmark

- **Sampled Images (high-res DSLR + EXIF-rotated + RGBA + standard):** 19
- **Raw On-the-Fly Mean Latency:** 224.05 ms (max 488.08 ms)
- **Cached 256x256 PNG Mean Latency:** 4.23 ms (max 14.4 ms)
- **Measured Speedup:** 52.95x faster
- **Mean Cached PNG Size:** 69.4 KB (~533.7 MB estimated for all 7,873 cleaned images, well within 263+ GB free disk space)
- **Cache Equivalence Check:** Exact tensor match (`atol=1e-6`) verified across all sampled images.

# Class Imbalance & Loss Weighting Report (Train Split)

- **Strategy:** `inverse_frequency_weighted_crossentropy`
- **Combined with WeightedRandomSampler:** `False`
- **Total Train Samples:** 5511
- **Max/Min Imbalance Ratio:** 5.0x

| Class Folder | Display Name | Train Count | Inverse-Freq Weight |
| --- | --- | ---: | ---: |
| `Brown Rust` | Brown Rust | 913 | 0.6707 |
| `Fusarium Head Blight` | Fusarium Head Blight | 626 | 0.9782 |
| `Healthy` | Healthy | 803 | 0.7626 |
| `Leaf Blight  Spot Blotch` | Leaf Blight Spot Blotch | 706 | 0.8673 |
| `Powdery Mildew` | Powdery Mildew | 790 | 0.7751 |
| `Septoria Leaf Blotch` | Septoria Leaf Blotch | 244 | 2.5096 |
| `Stem Rust` | Stem Rust | 202 | 3.0314 |
| `Wheat Blast` | Wheat Blast | 217 | 2.8218 |
| `Yellow Rust` | Yellow Rust | 1010 | 0.6063 |
